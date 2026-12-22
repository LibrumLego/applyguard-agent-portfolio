"""Tests for the Deep Agents event runner: traces, approval checks and honest failure reporting."""
from __future__ import annotations

import json
import pathlib
import shutil
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_agent_events as events
from applyguard import agent as ag_agent
from applyguard import tools as core_tools

SPECS = {e["id"]: e for e in events.EVENTS}


def test_approved_event_records_tool_calls_approval_and_data_change(tmp_path: pathlib.Path) -> None:
    before = core_tools.load_ledger()
    record = events.run_event(SPECS["AG-01"], offline=True)
    assert record["passed"], record["problems"]
    assert [c["tool"] for c in record["tool_calls"]] == [
        "tool_triage_all_postings", "tool_draft_application_pack", "tool_apply_user_decision",
    ]
    assert all(c["result"] for c in record["tool_calls"])
    shown = record["approvals"][0]["requests"][0]["shown_to_user"]
    assert "NovaWeb Labs 신입 프론트엔드" in shown and "BorderlessMap" in shown  # user sees the draft before approving
    saved = record["data_changes"]["ledger"]["JOB-201"]
    assert saved["status"] == "PREPARED" and saved["draft"] in shown  # what was shown is what was saved
    assert core_tools.load_ledger() == before  # runs on a copy, never on the demo data

    events.write_outputs([record], tmp_path)
    assert json.loads((tmp_path / "AG-01.json").read_text(encoding="utf-8"))["tool_calls"]
    assert "1회 기대대로 동작" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_silent_and_blocked_events_change_nothing() -> None:
    for event_id in ("AG-02", "AG-07"):
        record = events.run_event(SPECS[event_id], offline=True)
        assert record["passed"], record["problems"]
        assert record["data_changes"] == {"ledger": {}, "prefs": {}, "files": {}}


def test_check_reports_wrong_behaviour_and_crash_is_a_failed_run(monkeypatch: pytest.MonkeyPatch) -> None:
    record = events.run_event(SPECS["AG-01"], offline=True)
    problems = events.check({"verdict": "조용히 넘김"}, record)
    assert len(problems) == 3  # unexpected approval request, ledger change and verdict

    monkeypatch.setattr(events, "run_event", lambda *a, **k: 1 / 0)
    failed = events._safe_run(SPECS["AG-01"], offline=True)
    assert failed["passed"] is False and "ZeroDivisionError" in failed["problems"][0]


def test_approved_draft_and_checklist_are_kept_for_the_user(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(core_tools.DATA_DIR, data)
    draft = core_tools.draft_application_pack("JOB-201", data)["draft_intro"]
    entry = core_tools.apply_user_decision("JOB-201", "APPROVE", "", data, draft_text=draft)["entry"]
    assert entry["draft"] == draft
    assert any("라이브 URL" in c for c in entry["checklist"])


def test_message_text_reads_provider_content_blocks() -> None:
    blocks = [{"type": "reasoning", "summary": []}, {"type": "text", "text": "판정: "}, {"type": "text", "text": "지원 검토"}]
    assert ag_agent.message_text(blocks) == "판정: 지원 검토"
    assert ag_agent.message_text("그대로") == "그대로"


def test_only_the_draft_that_passed_may_be_shown_as_checked() -> None:
    draft = core_tools.draft_application_pack("JOB-201")["draft_intro"]
    calls = [
        {"tool": "tool_verify_draft_claims", "args": {"posting_id": "JOB-201", "draft_text": text},
         "result": json.dumps(core_tools.verify_draft_claims("JOB-201", text), ensure_ascii=False)}
        for text in (events.BAD_DRAFT, draft)
    ]

    def problems(answer: str) -> list[str]:
        return events._draft_problems({"tool_calls": calls, "final_answer": f"판정: 초안 차단\n\n{answer}"}, "JOB-201")

    quoted = "\n".join(f"> {line}" for line in draft.splitlines())
    assert problems(quoted) == problems(f"```\n{draft}\n```") == []
    assert problems(f"{draft} 매출 300%를 달성했습니다.")  # passed text plus an unchecked sentence
    assert problems(f"{quoted}\n> 매출 300%를 달성했습니다.")
    assert problems(quoted.replace("관광", "여행"))  # reworded after the check
    assert problems(quoted.replace("52", "5-2"))  # one character differs
    assert problems("검수 통과\n\n저는 관광 서비스를 혼자 기획하고 만들어 많은 분이 쓰도록 키운 신입 개발자로서 바로 도움이 됩니다.")
    assert problems(f"검수 통과\n\n{events.BAD_DRAFT}")  # the draft that failed
    assert problems(f"{quoted}\n\n이 글도 통과했어요.\n\n{events.BAD_DRAFT}")


def test_every_kind_of_unapproved_change_is_detected(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(core_tools.DATA_DIR, data)
    before = events._state(data)
    request = {"name": "tool_apply_user_decision", "args": {"posting_id": "JOB-201", "decision": " approve "}}
    request["description"] = ag_agent._make_decision_description(data)({"args": request["args"]}, None, None)
    core_tools.apply_user_decision("JOB-201", " approve ", "", data)
    approve, reject = [ag_agent.build_hitl_decision("approve")], [ag_agent.build_hitl_decision("reject")]
    changes = events._changes(before, events._state(data))
    assert events._unapproved(changes, [request], approve) == []
    assert events._unapproved(changes, [request], reject) == ["지원 기록 JOB-201"]
    assert events._unapproved(changes, [{**request, "description": ""}], approve) == ["지원 기록 JOB-201"]  # draft not shown
    row = changes["ledger"]["JOB-201"]
    for cut in ("", row["draft"].splitlines()[0]):  # saved text must equal the card, not just be part of it
        cut_changes = {**changes, "ledger": {"JOB-201": {**row, "draft": cut}}}
        assert events._unapproved(cut_changes, [request], approve) == ["지원 기록 JOB-201"]

    ledger = core_tools.load_ledger(data)
    approved = events._state(data)
    doubled = {**ledger, "entries": [{**ledger["entries"][0], "note": "복사본"}, *ledger["entries"]], "extra": 1}
    (data / "ledger.json").write_text(json.dumps(doubled, ensure_ascii=False), encoding="utf-8")
    assert len(events._unapproved(events._changes(approved, events._state(data)), [], [])) == 3  # both rows and the extra field
    ledger["entries"][-1]["draft"] += " 매출 300%"  # same status, different draft
    del ledger["entries"][0]
    (data / "ledger.json").write_text(json.dumps(ledger, ensure_ascii=False), encoding="utf-8")
    (data / "profile.json").write_text("{}", encoding="utf-8")
    core_tools.update_preference("allow_intern", True, data)
    found = events._unapproved(events._changes(approved, events._state(data)), [], [])
    assert found == ["파일 profile.json", "기준 allow_intern", "지원 기록 JOB-101", "지원 기록 JOB-201"]


def test_agent_steps_never_show_a_waiting_or_blocked_change_as_done(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(core_tools.DATA_DIR, data)
    for decision, expected in (("approve", "done"), ("reject", "blocked")):
        core_tools.reset_demo_state(data)
        agent = ag_agent.build_offline_hitl_demo_agent("JOB-201", data_dir=data)
        paused = ag_agent.invoke_deep_agent(agent, "실행", thread_id=decision)
        assert ag_agent.agent_steps(paused)[-1] == ("tool_apply_user_decision", "waiting")
        resumed = ag_agent.resume_deep_agent(agent, [ag_agent.build_hitl_decision(decision)], thread_id=decision)
        assert ag_agent.agent_steps(resumed)[-1] == ("tool_apply_user_decision", expected)


def test_execution_log_tool_survives_non_json_evidence(tmp_path: pathlib.Path) -> None:
    log_tool = next(t for t in ag_agent.make_applyguard_tools(tmp_path, tmp_path) if t.name == "tool_record_execution_log")
    args = {"scenario_id": "X", "title": "t", "posting_id": "JOB-201", "action": "a", "summary": "s"}
    assert json.loads(log_tool.invoke({**args, "evidence_json": "그냥 문장"}))["evidence"] == ["그냥 문장"]
    assert json.loads(log_tool.invoke({**args, "evidence_json": '["a", 1]'}))["evidence"] == ["a", "1"]
