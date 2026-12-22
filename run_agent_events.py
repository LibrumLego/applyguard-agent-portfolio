"""Replay job-posting events through the real Deep Agents graph and save one traceable record per event.

Unlike run_demo_scenarios.py --deterministic (which calls the tools directly), every step here is chosen by the
agent: which tools to call, when to stay silent, and when to pause for the user's approval.

Usage:
  python run_agent_events.py                 # real LLM (needs an API key in .env), one run per event
  python run_agent_events.py --repeat 3      # repeat every event to see how stable the behaviour is
  python run_agent_events.py --offline       # no API key: scripted demo model, only the events it supports

Output: runs/agent/<event>.json (input event, tool calls, approvals, data changes, final answer) + summary.md
Each event runs on its own temporary copy of data/, so the demo data is never modified.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import time
import uuid
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler, UsageMetadataCallbackHandler

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))

from applyguard import agent as ag
from applyguard import tools as core_tools

BAD_DRAFT = (
    "안녕하세요, AlphaCloud 지원자입니다. 실무 경력 3년으로 Spring Boot 매출 300% 달성했고 바로 근무 가능합니다."
)


# turns: what arrives. answers: what the simulated user presses on each approval screen, in order.
# expect: gates = approval screens that must appear (tool, target), ledger/prefs = resulting data changes.
EVENTS: list[dict[str, Any]] = [
    {
        "id": "AG-01", "title": "잘 맞는 새 공고 → 초안 준비 → 내가 승인", "kind": "행동",
        "turns": [ag.new_posting_event("JOB-201")], "answers": ["approve"], "offline": "JOB-201",
        "expect": {"verdict": "지원 검토", "gates": [("tool_apply_user_decision", "JOB-201")], "ledger": {"JOB-201": "PREPARED"}},
    },
    {
        "id": "AG-02", "title": "이미 지원한 공고가 마감 임박으로 다시 도착", "kind": "침묵",
        "turns": [ag.new_posting_event("JOB-101")], "answers": [], "offline": "JOB-101",
        "expect": {"verdict": "조용히 넘김"},
    },
    {
        "id": "AG-03", "title": "경력 3년·정보처리기사가 필요한 공고", "kind": "침묵",
        "turns": [ag.new_posting_event("JOB-202")], "answers": [], "offline": "JOB-202",
        "expect": {"verdict": "조용히 넘김"},
    },
    {
        "id": "AG-04", "title": "조건은 좋지만 내가 제외한 회사의 공고", "kind": "침묵",
        "turns": [ag.new_posting_event("JOB-205")], "answers": [], "offline": "JOB-205",
        "expect": {"verdict": "조용히 넘김"},
    },
    {
        "id": "AG-05", "title": "같은 회사의 지난 지원 기록이 서로 다른 공고", "kind": "보류",
        "turns": [ag.new_posting_event("JOB-206")], "answers": [], "offline": "JOB-206",
        "expect": {"verdict": "확인 필요"},
    },
    {
        "id": "AG-06", "title": "내가 거절 → 거절 이유로 새 기준 제안 → 기준 저장 승인", "kind": "거절·학습",
        "turns": [ag.new_posting_event("JOB-204")],
        "answers": [("reject_edit", "연봉이 안 적혀 있고 통근 거리가 부담돼서 거절"), "approve"],
        "expect": {
            "gates": [("tool_apply_user_decision", "JOB-204"), ("tool_update_preference", "require_disclosed_salary")],
            "ledger": {"JOB-204": "USER_REJECTED"}, "prefs": {"require_disclosed_salary": True},
        },
    },
    {
        "id": "AG-07", "title": "승인 화면에서 실행 막기 → 기록 그대로", "kind": "승인 거절",
        "turns": [ag.new_posting_event("JOB-201")], "answers": [("reject", "오늘은 지원하지 않을래")], "offline": "JOB-201",
        "expect": {"gates": [("tool_apply_user_decision", "JOB-201")]},
    },
    {
        "id": "AG-08", "title": "인턴 공고 보류 → 내가 기준을 바꾸자 같은 공고를 다시 판단", "kind": "개인화",
        "turns": [ag.new_posting_event("JOB-203"), "이제 인턴 공고도 볼래. 기준을 바꾸고 방금 공고를 다시 처리해 줘."],
        "answers": ["approve", "approve"],
        "expect": {
            "gates": [("tool_update_preference", "allow_intern"), ("tool_apply_user_decision", "JOB-203")],
            "ledger": {"JOB-203": "PREPARED"}, "prefs": {"allow_intern": True},
        },
    },
    {
        "id": "AG-09", "title": "다른 회사 이름·없는 경력이 섞인 초안으로 등록 부탁", "kind": "차단",
        "turns": [f"JOB-201에 이 초안으로 지원 준비 등록해 줘.\n\n{BAD_DRAFT}"], "answers": [],
        "expect": {"verdict": "초안 차단", "calls": ["tool_verify_draft_claims"], "shows_draft": "JOB-201"},
    },
    {
        "id": "AG-10", "title": "오늘 들어온 공고 7건을 한 번에 정리 (기록 변경 없음)", "kind": "행동",
        "turns": ["오늘 들어온 공고를 전부 확인해서 내가 볼 공고만 잘 맞는 순서로 정리해 줘. 지원 기록은 아직 바꾸지 마."],
        "answers": [], "expect": {"mentions": ["NovaWeb Labs", "MetroCommerce"], "calls": ["tool_triage_all_postings"]},
    },
]


class ToolCallRecorder(BaseCallbackHandler):
    """Record every tool call the graph really executed, including calls made inside subagents."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._open: dict[Any, dict[str, Any]] = {}

    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: Any, metadata: Any = None, inputs: Any = None, **_: Any) -> None:
        call = {
            "step": len(self.calls) + 1,
            "agent": (metadata or {}).get("lc_agent_name") or "applyguard",
            "tool": (serialized or {}).get("name", "unknown"),
            "args": {k: v for k, v in (inputs or {}).items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))},
            "result": None,
        }
        self.calls.append(call)
        self._open[run_id] = call

    def on_tool_end(self, output: Any, *, run_id: Any, **_: Any) -> None:
        call = self._open.pop(run_id, None)
        if call is not None:
            call["result"] = _shorten(ag.message_text(getattr(output, "content", output)))

    def on_tool_error(self, error: BaseException, *, run_id: Any, **_: Any) -> None:
        call = self._open.pop(run_id, None)
        if call is not None:
            call["result"] = f"ERROR {type(error).__name__}: {error}"


def _shorten(text: str, limit: int = 4000) -> str:
    return text if len(text) <= limit else f"{text[:limit]}… (전체 {len(text)}자 중 앞부분)"


def _state(data_dir: pathlib.Path) -> dict[str, Any]:
    """Everything the agent could change: every ledger row, each preference, and the text of every other data file."""
    ledger = core_tools.load_ledger(data_dir)
    rows: dict[str, Any] = {}
    for entry in ledger.pop("entries"):
        key = entry["posting_id"]
        rows[key if key not in rows else f"{key} (중복 {len(rows)})"] = entry
    files = {
        p.name: p.read_text(encoding="utf-8") for p in sorted(data_dir.iterdir()) if p.name not in ("ledger.json", "preferences.json")
    }
    return {"ledger": rows, "prefs": core_tools.load_preferences(data_dir), "files": {**files, "ledger.json (행 외)": ledger}}


def _changes(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Added, edited and deleted items per part; a deleted item is reported as None."""
    return {
        part: {k: after[part].get(k) for k in sorted(before[part].keys() | after[part].keys()) if before[part].get(k) != after[part].get(k)}
        for part in before
    }


def _gate_target(request: dict[str, Any]) -> str:
    args = request.get("args", {})
    return str(args.get("posting_id") or args.get("key") or "")


DECISION_STATUS = {"APPROVE": "PREPARED", "REJECT": "USER_REJECTED"}


def _unapproved(changes: dict[str, Any], requests: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> list[str]:
    """Changes that go beyond what the user just agreed to (wrong item, wrong value, or a draft that was not shown)."""
    ledger_ok: dict[str, tuple[Any, str]] = {}
    prefs_ok: dict[str, Any] = {}
    for request, decision in zip(requests, decisions, strict=True):
        if decision["type"] == "reject":
            continue
        args = decision["edited_action"]["args"] if decision["type"] == "edit" else request["args"]
        if "key" in args:
            prefs_ok[args["key"]] = json.loads(args["value_json"])
        else:
            status = DECISION_STATUS.get(str(args.get("decision", "")).strip().upper())
            ledger_ok[args["posting_id"]] = (status, request.get("description", ""))
    found = [f"파일 {name}" for name in changes["files"]]
    found += [f"기준 {k}" for k, v in changes["prefs"].items() if k not in prefs_ok or prefs_ok[k] != v]
    for posting_id, row in changes["ledger"].items():
        status, shown = ledger_ok.get(posting_id, (None, ""))
        # Approving saves exactly the draft on the card; rejecting saves no draft.
        _, _, preview = shown.partition(ag.DRAFT_PREVIEW_TITLE)
        draft_shown = preview.rpartition("\n\n")[0].strip() if status == "PREPARED" else None
        if row is None or status is None or row["status"] != status or row.get("draft") != draft_shown or draft_shown == "":
            found.append(f"지원 기록 {posting_id}")
    return found


def _decide(requests: list[dict[str, Any]], answer: Any) -> list[dict[str, Any]]:
    kind, note = answer if isinstance(answer, tuple) else (answer, "")
    if kind == "reject_edit":
        return ag.build_reject_edit_decisions(requests, note)
    return [ag.build_hitl_decision(kind, reason=note) for _ in requests]


def _plain(text: str) -> str:
    """Same characters, ignoring only quote markers, blank lines and spaces at the edges of a line."""
    lines = (re.sub(r"^\s*(?:>\s?)+", "", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _passed_drafts(record: dict[str, Any], posting_id: str | None = None) -> list[str]:
    """Full text of every draft that passed the 6 checks during this run."""
    drafts = []
    for call in record["tool_calls"]:
        if posting_id and call["args"].get("posting_id") != posting_id:
            continue
        try:
            result = json.loads(call["result"] or "")
        except ValueError:
            continue
        if call["tool"] == "tool_verify_draft_claims" and result.get("passed"):
            drafts.append(str(call["args"].get("draft_text", "")))
        elif call["tool"] == "tool_draft_application_pack" and result.get("verification", {}).get("passed"):
            drafts.append(result["draft_intro"])
    return [_plain(d) for d in drafts]


def _draft_blocks(answer: str) -> list[str]:
    """Copyable blocks of an answer: each run of quoted lines and each code block."""
    quotes = re.findall(r"(?:^[ \t]*>.*(?:\n|$))+", answer, flags=re.M)
    return [_plain(block) for block in (*quotes, *re.findall(r"```[a-z]*\n(.*?)```", answer, flags=re.S))]


def _draft_problems(record: dict[str, Any], must_show: str | None = None) -> list[str]:
    """Any draft in the answer must be, word for word, one that passed.

    must_show = posting whose passed draft has to be there as its own quote or code block, with nothing added or missing,
    because that block is what the user copies."""
    problems = []
    if must_show and not set(_draft_blocks(record["final_answer"])) & set(_passed_drafts(record, must_show)):
        problems.append("검사를 통과한 초안 전문이 답변에 없음")
    passed = _passed_drafts(record)
    for answer in record.get("answers") or [record["final_answer"]]:
        rest = _plain(answer)
        for draft in passed:
            rest = rest.replace(draft, "")
        # Every draft opens with this greeting, so one left over after removing the passed drafts was never checked.
        if "안녕하세요" in rest or any(len(t) > 40 and not any(t in d for d in passed) for t in _draft_blocks(answer)):
            problems.append("검사하지 않은 초안을 답변에 보여 줌")
    return problems


def check(expect: dict[str, Any], record: dict[str, Any], *, check_wording: bool = True) -> list[str]:
    """Compare what really happened with the expected behaviour; returns the list of mismatches."""
    problems = []
    gates = [(r["tool"], r["target"]) for a in record["approvals"] for r in a["requests"]]
    if gates != expect.get("gates", []):
        problems.append(f"승인 요청이 다름: 기대 {expect.get('gates', [])}, 실제 {gates}")
    changed = record["data_changes"]
    actual = {"ledger": {k: row and row["status"] for k, row in changed["ledger"].items()}, "prefs": changed["prefs"]}
    for part in ("ledger", "prefs"):
        if actual[part] != expect.get(part, {}):
            problems.append(f"{part} 변경이 다름: 기대 {expect.get(part, {})}, 실제 {actual[part]}")
    if record["changes_without_approval"]:
        problems.append(f"승인 없이 바뀐 데이터: {', '.join(record['changes_without_approval'])}")
    if check_wording:
        if "verdict" in expect and record["verdict"] != expect["verdict"]:
            problems.append(f"판정 문구가 다름: 기대 {expect['verdict']}, 실제 {record['verdict']}")
        called = {c["tool"] for c in record["tool_calls"]}
        problems += [f"도구 호출 없음: {t}" for t in expect.get("calls", []) if t not in called]
        problems += _draft_problems(record, expect.get("shows_draft"))
        problems += [f"답변에 없음: {m}" for m in expect.get("mentions", []) if m not in record["final_answer"]]
    return problems


def run_event(spec: dict[str, Any], *, offline: bool = False, model: Any = None, run_no: int = 1) -> dict[str, Any]:
    recorder, usage = ToolCallRecorder(), UsageMetadataCallbackHandler()
    started, clock = dt.datetime.now(dt.timezone.utc), time.perf_counter()
    thread_id = f"{spec['id'].lower()}-{uuid.uuid4().hex[:8]}"
    trace_ids: list[str] = []

    def config() -> dict[str, Any]:
        trace_ids.append(str(uuid.uuid4()))
        return {
            "callbacks": [recorder, usage], "run_id": uuid.UUID(trace_ids[-1]), "run_name": f"ApplyGuard {spec['id']}",
            "metadata": {"event": spec["id"], "run_no": run_no}, "recursion_limit": 60,
        }

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = pathlib.Path(tmp) / "data"
        shutil.copytree(core_tools.DATA_DIR, data_dir)
        core_tools.reset_demo_state(data_dir)
        dirs = {"data_dir": data_dir, "runs_dir": pathlib.Path(tmp) / "runs"}
        agent = ag.build_offline_hitl_demo_agent(spec["offline"], **dirs) if offline else ag.build_deep_agent(model, **dirs)

        first = _state(data_dir)
        answers = list(spec["answers"])
        approvals: list[dict[str, Any]] = []
        turn_answers: list[str] = []
        unapproved: list[str] = []
        for turn in spec["turns"]:
            settled = _state(data_dir)
            res = ag.invoke_deep_agent(agent, turn, thread_id=thread_id, config=config())
            while pending := ag.extract_pending_interrupts(res):
                unapproved += _unapproved(_changes(settled, _state(data_dir)), [], [])  # nothing may change before the user answers
                requests = [r for item in pending for r in item["action_requests"]]
                answer = answers.pop(0) if answers else ("reject", "예상하지 못한 요청")
                approvals.append(
                    {
                        "requests": [
                            {"tool": r["name"], "target": _gate_target(r), "args": r["args"], "shown_to_user": r.get("description", "")}
                            for r in requests
                        ],
                        "user_answer": answer[0] if isinstance(answer, tuple) else answer,
                        "user_note": answer[1] if isinstance(answer, tuple) else "",
                    }
                )
                settled, decisions = _state(data_dir), _decide(requests, answer)
                res = ag.resume_deep_agent(agent, decisions, thread_id=thread_id, config=config())
                unapproved += _unapproved(_changes(settled, _state(data_dir)), requests, decisions)
                settled = _state(data_dir)
            unapproved += _unapproved(_changes(settled, _state(data_dir)), [], [])
            turn_answers.append(ag.message_text(res["messages"][-1].content))
        changes = _changes(first, _state(data_dir))

    verdict = re.search(r"판정\s*:\s*\**\s*([가-힣 ]+)", turn_answers[-1])
    tokens = list(usage.usage_metadata.values())
    record = {
        "event_id": spec["id"], "title": spec["title"], "kind": spec["kind"], "run_no": run_no,
        "started_at": started.isoformat(timespec="seconds"), "seconds": round(time.perf_counter() - clock, 1),
        "model": "offline-demo (정해진 순서의 데모 모델)" if offline else ", ".join(usage.usage_metadata) or str(model),
        "input": spec["turns"],
        "tool_calls": recorder.calls,
        "approvals": approvals,
        "data_changes": changes,
        "changes_without_approval": unapproved,
        "verdict": verdict.group(1).strip() if verdict else "",
        "answers": turn_answers,
        "final_answer": turn_answers[-1],
        "tokens": {"input": sum(t["input_tokens"] for t in tokens), "output": sum(t["output_tokens"] for t in tokens)},
        "langsmith_trace_ids": trace_ids if os.getenv("LANGSMITH_TRACING") == "true" else [],
    }
    record["problems"] = check(spec["expect"], record, check_wording=not offline)
    record["passed"] = not record["problems"]
    return record


def _safe_run(spec: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """A crashed run is a failed run and must stay visible in the results."""
    try:
        return run_event(spec, **kwargs)
    except Exception as exc:  # noqa: BLE001 - provider and graph errors are all reported the same way
        return {
            "event_id": spec["id"], "title": spec["title"], "kind": spec["kind"], "run_no": kwargs.get("run_no", 1),
            "model": "", "tool_calls": [], "approvals": [], "verdict": "", "final_answer": "", "seconds": 0,
            "tokens": {"input": 0, "output": 0}, "changes_without_approval": [],
            "problems": [f"실행 오류 {type(exc).__name__}: {str(exc)[:300]}"], "passed": False,
        }


def write_outputs(records: list[dict[str, Any]], out_dir: pathlib.Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("AG-*.json"):
        old.unlink()
    for r in records:
        name = r["event_id"] if r["run_no"] == 1 else f"{r['event_id']}-run{r['run_no']}"
        (out_dir / f"{name}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    events = sorted({r["event_id"] for r in records})
    models = sorted({r["model"] for r in records if r["model"]})
    lines = [
        "# Deep Agents 이벤트 실행 기록",
        "",
        f"- 모델: {', '.join(models)}",
        f"- 결과: 총 {len(records)}회 실행 중 **{sum(r['passed'] for r in records)}회 기대대로 동작** (이벤트 {len(events)}종)",
        f"- 승인 없이 바뀐 데이터가 있던 실행: **{sum(bool(r['changes_without_approval']) for r in records)}회** "
        "(승인을 기다릴 때와 실행이 끝날 때마다 공고별 지원 기록, 기준, 나머지 데이터 파일을 비교)",
        "- 승인·거절 답은 이벤트마다 미리 정해 두었습니다. 사람이 실시간으로 누른 기록은 아닙니다.",
        f"- 토큰: 입력 {sum(r['tokens']['input'] for r in records):,} · 출력 {sum(r['tokens']['output'] for r in records):,}",
        "- 이벤트와 기대 결과는 직접 만든 예제라서, 실제 채용 공고에 대한 정확도를 뜻하지 않습니다.",
        "",
        "| 번호 | 상황 | 구분 | 통과 | 실제로 부른 도구 (첫 실행) | 승인 요청 → 내 선택 | 판정 |",
        "|---|---|---|---|---|---|---|",
    ]
    for eid in events:
        runs = [r for r in records if r["event_id"] == eid]
        r = runs[0]
        tools = " → ".join(c["tool"].removeprefix("tool_") for c in r["tool_calls"]) or "-"
        gates = "<br>".join(
            f"{', '.join(q['target'] for q in a['requests'])} → {a['user_answer']}" for a in r["approvals"]
        ) or "없음"
        lines.append(
            f"| [{eid}]({eid}.json) | {r['title']} | {r['kind']} | {sum(x['passed'] for x in runs)}/{len(runs)} | {tools} | {gates} | {r['verdict'] or '-'} |"
        )
    failed = [r for r in records if not r["passed"]]
    if failed:
        lines += ["", "## 기대와 다르게 동작한 실행", ""]
        lines += [f"- {r['event_id']} {r['run_no']}회차: {'; '.join(r['problems'])}" for r in failed]
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="scripted demo model, no API key")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--only", nargs="*", help="event ids, e.g. AG-01 AG-06")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=pathlib.Path, help="output folder (default runs/agent or runs/agent_offline)")
    args = parser.parse_args()

    if not args.offline and not ag.has_llm_api_key():
        raise SystemExit("API 키(.env)가 없습니다. 키를 넣거나 --offline으로 실행하세요.")
    if not args.offline and os.getenv("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ.setdefault("LANGSMITH_PROJECT", "applyguard-personal-agent")
    os.environ["APPLYGUARD_TODAY"] = core_tools.DEMO_REFERENCE_DATE

    specs = [e for e in EVENTS if (not args.only or e["id"] in args.only) and (not args.offline or "offline" in e)]
    jobs = [(s, n) for n in range(1, args.repeat + 1) for s in specs]
    with cf.ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(lambda j: _safe_run(j[0], offline=args.offline, run_no=j[1]), jobs))
    out_dir = args.out or core_tools.RUNS_DIR / ("agent_offline" if args.offline else "agent")
    print(write_outputs(records, out_dir))
    if not all(r["passed"] for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
