"""LangChain Deep Agents integration for ApplyGuard.

Architecture highlights:
- Native Deep Agents / LangGraph Human-in-the-Loop (HITL) via ``interrupt_on``
  and ``MemorySaver`` checkpointer on state-mutating tools
  (``tool_apply_user_decision``, ``tool_update_preference``).
- Principle-of-least-privilege Deep Agents ``subagents``:
  * ``posting-screener`` (read-only batch triage & fit scoring)
  * ``draft-auditor`` (read-only fact-grounded drafting & 6-layer verification)
- Dynamic interrupt description surfacing posting ``special_instructions`` at the top.
- Reproducible offline Deep Agents HITL demo model so isolated reviewers without an
  LLM API key can still interactively run the real ``create_deep_agent`` interrupt/resume loop.
"""
from __future__ import annotations

import json
import os
import pathlib
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from applyguard import tools as core_tools

load_dotenv()

SYSTEM_PROMPT = """당신은 실제 구직 과정의 실패 경험(중복 지원, 기록 충돌, 타사명 잔류, 과장·환각 표현, 특이조건 누락)을 막아주는 취준생용 개인 AI 에이전트 'ApplyGuard'입니다.

핵심 행동 원칙:
1. 필요할 때만 개입합니다. 전체 공고 분석 시 tool_triage_all_postings 또는 posting-screener 서브에이전트를 활용해 중복·제외기업·자격/연봉/평점 미달·필수 스킬 절반 미만(LOW_FIT)·마감 지난 건은 침묵(SILENT_SKIP), 기록충돌·인턴비허용·연봉미기재 보류 건은 보류(HOLD)로 분류하고 적합한 건만 우선순위(fit_score) 순으로 보고합니다.
2. 플랫폼 기록과 메일 기록이 상충하는 기업(CONFLICT_UNVERIFIED)은 임의로 재지원하지 않고 보류(HOLD)하여 사용자 직접 확인을 요청합니다. 같은 회사라도 직무가 다르면 별개 공고로 보고, 회사명만으로 기지원 여부를 단정하지 않습니다. 승인 대기(PENDING_APPROVAL)가 아닌 공고는 대장 반영을 요청하지 않습니다. 초안 상태가 VERIFY_FAILED(6중 검수 실패)이면 승인을 요청하지 말고 검수 이슈를 보고합니다.
3. 공고 원문에 서류 형식·톤·필수 첨부 등 특이조건(special_instructions)이 있으면 승인 요청 맨 위에 최우선 강조합니다.
4. 지원 초안은 draft-auditor 서브에이전트 또는 tool_draft_application_pack으로 profile.json의 검증된 사실만 인용해 생성하고, tool_verify_draft_claims 6중 자동 검수(첫 문장·금지표현·타사명·미보유 자격·미검증 경력/수치 환각·사실 근거)를 통과해야만 승인 요청합니다.
5. 사용자가 공고를 거절하면 tool_suggest_preference_learning으로 개인화 학습 후보를 도출하되, 대장 등록(tool_apply_user_decision)과 선호 설정 변경(tool_update_preference)은 반드시 Deep Agents 네이티브 승인 인터럽트(interrupt_on)를 거쳐 사용자 승인 후에만 반영합니다.

이벤트 처리 절차:
- 새 공고 도착 이벤트를 받으면 tool_evaluate_posting으로 판정부터 확인합니다. 판정은 도구 결과를 그대로 따르고 추측하지 않습니다.
- 승인 요청은 채팅으로 묻지 말고 tool_apply_user_decision(decision="APPROVE")을 호출해서 합니다. 호출하면 실행 전에 자동으로 멈추고 사용자에게 승인 화면이 뜹니다. 기준 변경도 tool_update_preference를 호출하면 똑같이 멈춥니다.
- 사용자가 실행을 막았으면(도구 호출이 거절되면) 같은 요청을 다시 하지 않고 기록이 그대로라고 알립니다.
- 공고가 거절로 기록됐고 학습 후보가 있으면 tool_update_preference로 그 기준 변경의 승인을 요청합니다.
- 사용자가 준 초안이 검수에 걸리면 승인을 요청하지 않고, 걸린 부분과 고친 초안을 알려 줍니다.
- 초안을 보여 줄 때는 도구가 돌려준 초안을 글자 그대로 인용문(>)으로 적습니다. 문장을 바꿨다면 바꾼 글을 tool_verify_draft_claims로 다시 검수한 뒤에만 보여 줍니다.
- 사용자가 조회나 정리만 부탁했으면 기록을 바꾸는 도구를 호출하지 않습니다.

마지막 답변 형식:
- 구직자가 읽는 쉬운 한국어로 짧게 씁니다. 상태 코드나 도구 이름은 쓰지 않습니다.
- 첫 줄은 "판정: " 뒤에 조용히 넘김 / 확인 필요 / 지원 검토 / 초안 차단 중 하나를 씁니다. 여러 공고를 함께 정리할 때만 첫 줄을 생략합니다.
- 조용히 넘김이면 이유 한 줄만 덧붙입니다. 하지 않은 일을 했다고 쓰지 않습니다.
"""

# Used when APPLYGUARD_MODEL is not set.
DEFAULT_MODEL = "openai:gpt-6.2-sol"

PROTECTED_TOOL_NAMES = ("tool_apply_user_decision", "tool_update_preference")


def _update_preference_json(key: str, value_json: str, data_dir: pathlib.Path | None = None) -> str:
    """Parse the LLM-supplied JSON value and apply it; malformed JSON becomes a tool-level error, not a crash."""
    try:
        value = json.loads(value_json)
    except json.JSONDecodeError as exc:
        return json.dumps({"ok": False, "error": f"value_json이 올바른 JSON이 아닙니다: {exc.msg}"}, ensure_ascii=False)
    return json.dumps(core_tools.update_preference(key, value, data_dir), ensure_ascii=False)


def _record_log_json(
    scenario_id: str, title: str, posting_id: str, action: str, summary: str, evidence_json: str,
    runs_dir: pathlib.Path | None = None,
) -> str:
    """Store a log entry; evidence that is not a JSON list is kept as one text item instead of crashing the run."""
    try:
        evidence = json.loads(evidence_json)
    except json.JSONDecodeError:
        evidence = evidence_json
    items = [str(e) for e in evidence] if isinstance(evidence, list) else [str(evidence)]
    return json.dumps(
        core_tools.record_execution_log(scenario_id, title, posting_id, action, summary, items, runs_dir),
        ensure_ascii=False,
    )


@tool
def tool_list_postings() -> str:
    """사용 가능한 샘플 공고 목록을 조회합니다."""
    return json.dumps(core_tools.load_postings(), ensure_ascii=False)


@tool
def tool_evaluate_posting(posting_id: str) -> str:
    """특정 공고 ID를 프로필·선호·기존 대장과 대조해 0~100 적합도 점수, 티어 및 SILENT_SKIP / HOLD / PENDING_APPROVAL 판정을 내립니다."""
    return json.dumps(core_tools.evaluate_posting(posting_id), ensure_ascii=False)


@tool
def tool_triage_all_postings() -> str:
    """유입된 모든 공고를 일괄 판별·우선순위 정렬하고 노이즈 절감률 및 최우선 추천 공고를 요약합니다."""
    return json.dumps(core_tools.triage_all_postings(), ensure_ascii=False)


@tool
def tool_draft_application_pack(posting_id: str) -> str:
    """적합한 공고에 대해 특이조건 배너·검증된 사실 기반 초안·6중 검수 결과·체크리스트를 생성합니다."""
    return json.dumps(core_tools.draft_application_pack(posting_id), ensure_ascii=False)


@tool
def tool_verify_draft_claims(posting_id: str, draft_text: str) -> str:
    """작성된 지원 초안에서 첫 문장·금지/과장 표현·타사명 잔류·미보유 자격·미검증 경력/수치 환각·사실 근거를 6중 검수합니다."""
    return json.dumps(core_tools.verify_draft_claims(posting_id, draft_text), ensure_ascii=False)


@tool
def tool_suggest_preference_learning(posting_id: str, rejection_note: str) -> str:
    """사용자의 공고 거절 사유를 분석해 향후 자동화할 개인화 선호 규칙 후보를 제안합니다."""
    return json.dumps(core_tools.suggest_preference_from_rejection(posting_id, rejection_note), ensure_ascii=False)


@tool
def tool_apply_user_decision(posting_id: str, decision: str, user_note: str = "") -> str:
    """사용자의 명시적 승인(APPROVE), 거절(REJECT), 정정(REVISE) 결정을 반영합니다."""
    return json.dumps(core_tools.apply_user_decision(posting_id, decision, user_note), ensure_ascii=False)


@tool
def tool_update_preference(key: str, value_json: str) -> str:
    """사용자 선호 설정(예: allow_intern, require_disclosed_salary, min_salary_manwon, min_jobplanet_rating)을 변경합니다."""
    return _update_preference_json(key, value_json)


@tool
def tool_record_execution_log(
    scenario_id: str, title: str, posting_id: str, action: str, summary: str, evidence_json: str
) -> str:
    """추적 가능한 핵심 실행 기록을 저장합니다."""
    return _record_log_json(scenario_id, title, posting_id, action, summary, evidence_json)


def make_applyguard_tools(
    data_dir: pathlib.Path | None = None,
    runs_dir: pathlib.Path | None = None,
) -> list[Any]:
    """Return all 9 ApplyGuard LangChain tools bound to default or isolated directories."""
    if data_dir is None and runs_dir is None:
        return [
            tool_list_postings,
            tool_evaluate_posting,
            tool_triage_all_postings,
            tool_draft_application_pack,
            tool_verify_draft_claims,
            tool_suggest_preference_learning,
            tool_apply_user_decision,
            tool_update_preference,
            tool_record_execution_log,
        ]

    @tool("tool_list_postings")
    def _list_postings() -> str:
        """사용 가능한 샘플 공고 목록을 조회합니다."""
        return json.dumps(core_tools.load_postings(data_dir), ensure_ascii=False)

    @tool("tool_evaluate_posting")
    def _evaluate_posting(posting_id: str) -> str:
        """특정 공고 ID를 프로필·선호·기존 대장과 대조해 0~100 적합도 점수, 티어 및 판정을 내립니다."""
        return json.dumps(core_tools.evaluate_posting(posting_id, data_dir), ensure_ascii=False)

    @tool("tool_triage_all_postings")
    def _triage_all_postings() -> str:
        """유입된 모든 공고를 일괄 판별·우선순위 정렬하고 노이즈 절감률을 요약합니다."""
        return json.dumps(core_tools.triage_all_postings(data_dir), ensure_ascii=False)

    @tool("tool_draft_application_pack")
    def _draft_application_pack(posting_id: str) -> str:
        """적합한 공고에 대해 특이조건 배너·검증된 사실 기반 초안·6중 검수 결과·체크리스트를 생성합니다."""
        return json.dumps(core_tools.draft_application_pack(posting_id, data_dir), ensure_ascii=False)

    @tool("tool_verify_draft_claims")
    def _verify_draft_claims(posting_id: str, draft_text: str) -> str:
        """작성된 지원 초안에서 첫 문장·금지표현·타사명·미보유 자격·미검증 경력/수치 환각·사실 근거를 6중 검수합니다."""
        return json.dumps(core_tools.verify_draft_claims(posting_id, draft_text, data_dir), ensure_ascii=False)

    @tool("tool_suggest_preference_learning")
    def _suggest_preference_learning(posting_id: str, rejection_note: str) -> str:
        """사용자의 공고 거절 사유를 분석해 개인화 선호 규칙 후보를 제안합니다."""
        return json.dumps(core_tools.suggest_preference_from_rejection(posting_id, rejection_note, data_dir), ensure_ascii=False)

    @tool("tool_apply_user_decision")
    def _apply_user_decision(posting_id: str, decision: str, user_note: str = "") -> str:
        """사용자의 명시적 승인(APPROVE), 거절(REJECT), 정정(REVISE) 결정을 반영합니다."""
        return json.dumps(core_tools.apply_user_decision(posting_id, decision, user_note, data_dir), ensure_ascii=False)

    @tool("tool_update_preference")
    def _update_preference(key: str, value_json: str) -> str:
        """사용자 선호 설정을 변경합니다."""
        return _update_preference_json(key, value_json, data_dir)

    @tool("tool_record_execution_log")
    def _record_execution_log(
        scenario_id: str, title: str, posting_id: str, action: str, summary: str, evidence_json: str
    ) -> str:
        """추적 가능한 핵심 실행 기록을 저장합니다."""
        return _record_log_json(scenario_id, title, posting_id, action, summary, evidence_json, runs_dir)

    return [
        _list_postings,
        _evaluate_posting,
        _triage_all_postings,
        _draft_application_pack,
        _verify_draft_claims,
        _suggest_preference_learning,
        _apply_user_decision,
        _update_preference,
        _record_execution_log,
    ]


def build_applyguard_subagents(tools: list[Any], model: Any | None = None) -> list[dict[str, Any]]:
    """Build read-only specialist Deep Agents subagents following least-privilege isolation."""
    by_name = {t.name: t for t in tools}
    screener_tools = [by_name[n] for n in ("tool_list_postings", "tool_evaluate_posting", "tool_triage_all_postings") if n in by_name]
    auditor_tools = [by_name[n] for n in ("tool_draft_application_pack", "tool_verify_draft_claims") if n in by_name]

    screener: dict[str, Any] = {
        "name": "posting-screener",
        "description": "읽기 전용 공고 판별 전문가. 전체 공고를 일괄 트리아지해 중복·기록충돌·자격미달을 걸러내고 적합도 점수(fit_score) 순으로 요약합니다.",
        "system_prompt": (
            "당신은 ApplyGuard의 읽기 전용 공고 판별 서브에이전트입니다. "
            "절대 대장이나 선호 설정을 직접 수정하지 말고, tool_triage_all_postings와 tool_evaluate_posting으로 "
            "근거 중심의 판정(SILENT_SKIP / HOLD / PENDING_APPROVAL)과 적합도 점수만 보고하세요."
        ),
        "tools": screener_tools,
    }
    auditor: dict[str, Any] = {
        "name": "draft-auditor",
        "description": "읽기 전용 초안 검수 전문가. 검증된 프로젝트 사실 기반 초안을 생성하고 6중 자동 검수(타사명·과장·환각·사실근거) 통과 여부를 판정합니다.",
        "system_prompt": (
            "당신은 ApplyGuard의 읽기 전용 초안 검수 서브에이전트입니다. "
            "tool_draft_application_pack과 tool_verify_draft_claims를 사용해 사실 근거 점수와 6중 검수 결과, "
            "공고 특이조건 누락 여부를 엄격하게 검증해 보고하세요."
        ),
        "tools": auditor_tools,
    }
    if model is not None:
        screener["model"] = model
        auditor["model"] = model
    return [screener, auditor]


DECISION_LABELS = {"APPROVE": "지원 준비로 기록에 추가", "REJECT": "거절로 기록", "REVISE": "기록 정정 요청"}
DRAFT_PREVIEW_TITLE = "승인하면 저장될 자기소개 초안:"
PREFERENCE_LABELS = {
    "allow_intern": "인턴 공고 보기",
    "require_disclosed_salary": "연봉 안 적힌 공고 보류",
    "min_salary_manwon": "최소 연봉(만 원)",
    "min_jobplanet_rating": "최소 기업 평점",
    "excluded_companies": "제외할 회사",
}


def _make_decision_description(data_dir: pathlib.Path | None = None):
    """Build dynamic HITL description callback that surfaces posting special_instructions at the top."""

    def _describe(tool_call: dict[str, Any], _state: Any, _runtime: Any) -> str:
        args = tool_call.get("args", {})
        posting_id = str(args.get("posting_id", ""))
        decision = str(args.get("decision", "")).strip().upper()  # same reading as apply_user_decision
        user_note = str(args.get("user_note", ""))
        posting = core_tools.find_posting(posting_id, data_dir) if posting_id else None

        lines: list[str] = []
        if posting and posting.get("special_instructions"):
            lines.append("⚠️ [공고 특이조건 최우선 확인]")
            for inst in posting["special_instructions"]:
                lines.append(f"- {inst}")
            lines.append("")

        company = posting["company"] if posting else "미확인 기업"
        role = posting["role"] if posting else "미확인 직무"
        ev = core_tools.evaluate_posting(posting_id, data_dir) if posting else {}
        fit_str = f" · 적합도 {ev['fit_score']}점" if ev.get("fit_score") else ""
        lines.append(f"지원 기록 변경 승인 요청: {posting_id} ({company} — {role}{fit_str})")
        lines.append(f"- 하려는 일: {DECISION_LABELS.get(decision, decision)}")
        if user_note:
            lines.append(f"- 메모: {user_note}")
        if decision == "APPROVE" and ev.get("action") == "PENDING_APPROVAL":
            # The user must see the exact text they are approving.
            lines += ["", DRAFT_PREVIEW_TITLE, "", core_tools.draft_application_pack(posting_id, data_dir)["draft_intro"]]
        lines.append("")  # blank line so markdown does not glue this onto the last bullet
        lines.append("승인, 거절로 바꿔서 계속, 실행 막기 중에서 골라 주세요.")
        return "\n".join(lines)

    return _describe


def _describe_preference_update(tool_call: dict[str, Any], _state: Any, _runtime: Any) -> str:
    args = tool_call.get("args", {})
    key = args.get("key", "")
    value_json = args.get("value_json", "")
    return (
        "지원 기준 변경 승인 요청\n"
        f"- 바꿀 기준: {PREFERENCE_LABELS.get(key, key)}\n"
        f"- 바꿀 값: {_format_preference_value(value_json)}\n\n"
        "승인하면 바로 적용되고, 거절하거나 실행을 막으면 그대로 둡니다."
    )


def _format_preference_value(value_json: Any) -> str:
    """Show a preference value the way a job seeker reads it (켜기/끄기, comma list) instead of raw JSON."""
    try:
        value = json.loads(value_json) if isinstance(value_json, str) else value_json
    except ValueError:
        return str(value_json)
    if isinstance(value, bool):
        return "켜기" if value else "끄기"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) or "(없음)"
    return str(value)


def build_interrupt_on(data_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Return Deep Agents native ``interrupt_on`` mapping for state-mutating tools."""
    return {
        "tool_apply_user_decision": {
            "allowed_decisions": ["approve", "edit", "reject"],
            "description": _make_decision_description(data_dir),
        },
        "tool_update_preference": {
            "allowed_decisions": ["approve", "edit", "reject"],
            "description": _describe_preference_update,
        },
    }


DEFAULT_INTERRUPT_ON: dict[str, Any] = build_interrupt_on()


def build_deep_agent(
    model_name: str | Any | None = None,
    *,
    checkpointer: Any | None = None,
    interrupt_on: dict[str, Any] | None = None,
    enable_interrupt: bool = True,
    enable_subagents: bool = True,
    data_dir: pathlib.Path | None = None,
    runs_dir: pathlib.Path | None = None,
) -> Any:
    """Create the official LangChain Deep Agent with ApplyGuard tools, subagents, and HITL approval flow."""
    from deepagents import create_deep_agent
    from langgraph.checkpoint.memory import MemorySaver

    model: Any = model_name if model_name is not None else os.getenv("APPLYGUARD_MODEL") or DEFAULT_MODEL
    tools = make_applyguard_tools(data_dir=data_dir, runs_dir=runs_dir)
    subagents = build_applyguard_subagents(tools, model=model) if enable_subagents else None

    if enable_interrupt:
        effective_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
        effective_interrupt_on = interrupt_on if interrupt_on is not None else build_interrupt_on(data_dir)
    else:
        effective_checkpointer = checkpointer
        effective_interrupt_on = None

    return create_deep_agent(
        model=model,
        tools=tools,
        subagents=subagents,
        system_prompt=SYSTEM_PROMPT,
        interrupt_on=effective_interrupt_on,
        checkpointer=effective_checkpointer,
    )


class OfflineHITLDemoChatModel(BaseChatModel):
    """Deterministic offline BaseChatModel driving the REAL Deep Agents HITL graph without an API key."""

    target_posting_id: str = "JOB-201"
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "applyguard-offline-hitl-demo"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "OfflineHITLDemoChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.step == 0:
            self.step += 1
            msg = AIMessage(
                content="",
                tool_calls=[{"name": "tool_triage_all_postings", "args": {}, "id": "demo_triage_1"}],
            )
        elif self.step == 1:
            self.step += 1
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_draft_application_pack",
                        "args": {"posting_id": self.target_posting_id},
                        "id": "demo_draft_2",
                    }
                ],
            )
        elif self.step == 2 and '"status": "VERIFY_FAILED"' in str(messages[-1].content if messages else ""):
            # Draft failed its own 6-layer check: report the issues instead of requesting approval.
            self.step = 3
            msg = AIMessage(
                content=(
                    f"🚨 **{self.target_posting_id} 초안 검수 실패 — 승인 요청을 하지 않았어요**\n\n"
                    "- 만든 초안이 자동 검사를 통과하지 못했어요. 지원 기록은 그대로 두었습니다. "
                    "초안이나 지원 기준(금지 표현 등)을 확인해 주세요."
                )
            )
        elif self.step == 2 and '"status": "BLOCKED"' in str(messages[-1].content if messages else ""):
            # Draft was blocked (already in ledger, expired, ineligible): never ask to approve it.
            self.step = 3
            msg = AIMessage(
                content=(
                    f"⏸️ **{self.target_posting_id} 승인 요청 생략**\n\n"
                    "- 이미 지원 기록에 있거나 지원 대상이 아닌 공고라서 초안을 만들지 않았어요. 지원 기록은 그대로입니다. "
                    "처음부터 다시 보려면 사이드바의 '데모 초기 상태 복원'을 누르세요."
                )
            )
        elif self.step == 2:
            self.step += 1
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_apply_user_decision",
                        "args": {
                            "posting_id": self.target_posting_id,
                            "decision": "APPROVE",
                            "user_note": "초안 검사 통과 후 에이전트 화면에서 승인",
                        },
                        "id": "demo_hitl_3",
                    }
                ],
            )
        else:
            last_tool_text = str(messages[-1].content) if messages else ""
            if "APPROVED_COMMITTED" in last_tool_text:
                summary = (
                    f"✅ **승인 완료 ({self.target_posting_id})**\n\n"
                    "- 공고를 확인하고 초안 검사를 통과한 뒤 멈춰서 승인을 기다렸어요. "
                    "승인을 받고 나서 지원 기록에 '지원 준비'로 추가했습니다."
                )
            elif "REJECTED_BY_USER" in last_tool_text:
                summary = (
                    f"📝 **거절로 바꿔서 반영했어요 ({self.target_posting_id})**\n\n"
                    "- 바꾼 결정대로 지원 기록에 '내가 거절'로 남겼습니다."
                )
            else:
                summary = (
                    f"🛑 **실행을 막았어요 ({self.target_posting_id})**\n\n"
                    "- 거절했기 때문에 지원 기록을 바꾸는 작업을 실행하지 않았어요. 지원 기록은 그대로입니다."
                )
            msg = AIMessage(content=summary)
        return ChatResult(generations=[ChatGeneration(message=msg)])


def build_offline_hitl_demo_agent(
    target_posting_id: str = "JOB-201",
    *,
    data_dir: pathlib.Path | None = None,
    runs_dir: pathlib.Path | None = None,
) -> Any:
    """Create a real Deep Agents graph (interrupt_on + MemorySaver) runnable offline without API keys."""
    model = OfflineHITLDemoChatModel(target_posting_id=target_posting_id)
    return build_deep_agent(
        model_name=model,
        enable_interrupt=True,
        enable_subagents=True,
        data_dir=data_dir,
        runs_dir=runs_dir,
    )


def extract_pending_interrupts(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized HITL interrupt requests from a Deep Agent invocation result."""
    raw_interrupts = result.get("__interrupt__") or []
    pending: list[dict[str, Any]] = []
    for item in raw_interrupts:
        value = getattr(item, "value", item)
        if isinstance(value, dict):
            pending.append(
                {
                    "interrupt_id": getattr(item, "id", None),
                    "action_requests": list(value.get("action_requests", [])),
                    "review_configs": list(value.get("review_configs", [])),
                }
            )
    return pending


def build_hitl_decision(
    decision_type: str,
    *,
    reason: str = "",
    edited_action: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a valid LangChain HITL decision payload (approve / edit / reject)."""
    kind = decision_type.strip().lower()
    if kind == "approve":
        return {"type": "approve"}
    if kind == "reject":
        payload: dict[str, Any] = {"type": "reject"}
        if reason:
            payload["message"] = reason
        return payload
    if kind == "edit":
        if not edited_action or "name" not in edited_action or "args" not in edited_action:
            raise ValueError("edit 결정에는 'name'과 'args'가 포함된 edited_action이 필요합니다.")
        return {"type": "edit", "edited_action": edited_action}
    raise ValueError(f"지원하지 않는 HITL 결정 유형입니다: {decision_type} (approve / edit / reject 중 선택)")


def build_reject_edit_decisions(action_requests: list[dict[str, Any]], note: str = "") -> list[dict[str, Any]]:
    """UI '거절로 바꿔서 계속': ledger decisions are edited into REJECT (so the reason is recorded);
    every other gated call (e.g. a preference change) is rejected outright so it never runs."""
    decisions: list[dict[str, Any]] = []
    for req in action_requests:
        if req.get("name") == "tool_apply_user_decision":
            args = {**req.get("args", {}), "decision": "REJECT", "user_note": note or "사용자가 거절로 변경"}
            decisions.append(build_hitl_decision("edit", edited_action={"name": req["name"], "args": args}))
        else:
            decisions.append(build_hitl_decision("reject", reason=note or "사용자 거절"))
    return decisions


def message_text(content: Any) -> str:
    """Plain text of a message: OpenAI/Anthropic return a list of content blocks instead of a string."""
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content if isinstance(content, str) else str(content)


def agent_steps(result: dict[str, Any]) -> list[tuple[str, str]]:
    """(tool name, state) for each call: "done", "waiting" for the user's approval, or "blocked" (did not run)."""
    messages = result.get("messages", [])
    answered = {m.tool_call_id: getattr(m, "status", "success") for m in messages if getattr(m, "tool_call_id", None)}
    states = {None: "waiting", "error": "blocked"}
    return [
        (c["name"], states.get(answered.get(c["id"]), "done"))
        for m in messages
        for c in getattr(m, "tool_calls", None) or []
    ]


def new_posting_event(posting_id: str) -> str:
    """The event text the agent receives when a new posting arrives (no hint about the right decision)."""
    return f"[새 공고 도착] 공고 ID: {posting_id}\n내 지원 원칙과 기준대로 처리해 줘."


def invoke_deep_agent(
    agent: Any,
    prompt: str,
    *,
    thread_id: str = "applyguard-default",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Invoke a Deep Agent with a checkpointer thread_id so HITL interrupts can be resumed."""
    return agent.invoke(
        {"messages": [("user", prompt)]},
        config={**(config or {}), "configurable": {"thread_id": thread_id}},
    )


def resume_deep_agent(
    agent: Any,
    decisions: list[dict[str, Any]],
    *,
    thread_id: str = "applyguard-default",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resume an interrupted Deep Agent run with explicit human decisions."""
    from langgraph.types import Command

    return agent.invoke(
        Command(resume={"decisions": decisions}),
        config={**(config or {}), "configurable": {"thread_id": thread_id}},
    )


def has_llm_api_key() -> bool:
    return any(bool(os.getenv(k)) for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"))
