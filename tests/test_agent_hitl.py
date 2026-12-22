"""Tests for LangChain Deep Agents native interrupt_on & checkpointer HITL approval flow."""
from __future__ import annotations

import pathlib
import shutil
import sys
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from applyguard import agent as ag_agent
from applyguard import tools as core_tools


class DeterministicToolChatModel(BaseChatModel):
    """Offline fake BaseChatModel that replays scripted tool calls & responses for real deepagents tests."""

    responses: list[AIMessage]
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "deterministic-tool-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "DeterministicToolChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.cursor >= len(self.responses):
            msg = AIMessage(content="완료되었습니다.")
        else:
            msg = self.responses[self.cursor]
            self.cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture()
def isolated_data(tmp_path: pathlib.Path) -> pathlib.Path:
    dst = tmp_path / "data"
    shutil.copytree(core_tools.DATA_DIR, dst)
    return dst


def test_default_interrupt_on_protects_state_mutating_tools() -> None:
    cfg = ag_agent.DEFAULT_INTERRUPT_ON
    assert set(cfg.keys()) == {"tool_apply_user_decision", "tool_update_preference"}
    for name in ag_agent.PROTECTED_TOOL_NAMES:
        assert cfg[name]["allowed_decisions"] == ["approve", "edit", "reject"]
        assert callable(cfg[name]["description"])


def test_read_only_tools_run_without_interrupt(isolated_data: pathlib.Path) -> None:
    model = DeterministicToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "tool_evaluate_posting", "args": {"posting_id": "JOB-201"}, "id": "call_eval_1"}
                ],
            ),
            AIMessage(content="JOB-201 평가 완료: 승인 대기(PENDING_APPROVAL) 상태입니다."),
        ]
    )
    deep_agent = ag_agent.build_deep_agent(model_name=model, data_dir=isolated_data)
    res = ag_agent.invoke_deep_agent(deep_agent, "JOB-201 평가해줘", thread_id="readonly-thread")

    assert ag_agent.extract_pending_interrupts(res) == []
    assert "PENDING_APPROVAL" in res["messages"][-1].content


def test_interrupt_on_decision_approve_commits_to_ledger(isolated_data: pathlib.Path) -> None:
    model = DeterministicToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_apply_user_decision",
                        "args": {
                            "posting_id": "JOB-201",
                            "decision": "APPROVE",
                            "user_note": "검수 통과 후 승인",
                        },
                        "id": "call_dec_approve",
                    }
                ],
            ),
            AIMessage(content="JOB-201 대장 등록이 완료되었습니다."),
        ]
    )
    deep_agent = ag_agent.build_deep_agent(model_name=model, data_dir=isolated_data)

    # 1. Invocation pauses before ledger write
    paused = ag_agent.invoke_deep_agent(deep_agent, "JOB-201을 승인해서 대장에 등록해줘", thread_id="hitl-approve")
    pending = ag_agent.extract_pending_interrupts(paused)
    assert len(pending) == 1
    action_req = pending[0]["action_requests"][0]
    assert action_req["name"] == "tool_apply_user_decision"
    assert action_req["args"]["posting_id"] == "JOB-201"
    # Dynamic description must surface special_instructions at the top!
    assert "공고 특이조건 최우선 확인" in action_req["description"]
    assert "라이브 URL" in action_req["description"]

    # Ledger must NOT have been mutated yet while paused
    ledger_before = core_tools.load_ledger(isolated_data)
    assert all(e["posting_id"] != "JOB-201" for e in ledger_before["entries"])

    # 2. Resume with approve decision -> commits PREPARED entry
    resumed = ag_agent.resume_deep_agent(
        deep_agent,
        [ag_agent.build_hitl_decision("approve")],
        thread_id="hitl-approve",
    )
    assert ag_agent.extract_pending_interrupts(resumed) == []
    assert "완료" in resumed["messages"][-1].content

    ledger_after = core_tools.load_ledger(isolated_data)
    assert any(e["posting_id"] == "JOB-201" and e["status"] == "PREPARED" for e in ledger_after["entries"])


def test_interrupt_on_decision_reject_blocks_ledger_mutation(isolated_data: pathlib.Path) -> None:
    model = DeterministicToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_apply_user_decision",
                        "args": {
                            "posting_id": "JOB-204",
                            "decision": "APPROVE",
                            "user_note": "대장 반영 시도",
                        },
                        "id": "call_dec_reject",
                    }
                ],
            ),
            AIMessage(content="사용자 거절로 대장 반영을 취소했습니다."),
        ]
    )
    deep_agent = ag_agent.build_deep_agent(model_name=model, data_dir=isolated_data)

    paused = ag_agent.invoke_deep_agent(deep_agent, "JOB-204 대장 등록해줘", thread_id="hitl-reject")
    pending = ag_agent.extract_pending_interrupts(paused)
    assert len(pending) == 1

    resumed = ag_agent.resume_deep_agent(
        deep_agent,
        [ag_agent.build_hitl_decision("reject", reason="연봉 미기재로 보류합니다.")],
        thread_id="hitl-reject",
    )
    assert ag_agent.extract_pending_interrupts(resumed) == []

    # Because tool execution was rejected at HITL middleware, ledger.json must remain untouched
    ledger_after = core_tools.load_ledger(isolated_data)
    assert all(e["posting_id"] != "JOB-204" for e in ledger_after["entries"])


def test_interrupt_on_decision_edit_applies_modified_args(isolated_data: pathlib.Path) -> None:
    model = DeterministicToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_apply_user_decision",
                        "args": {
                            "posting_id": "JOB-204",
                            "decision": "APPROVE",
                            "user_note": "초기 승인 시도",
                        },
                        "id": "call_dec_edit",
                    }
                ],
            ),
            AIMessage(content="수정된 결정으로 반영했습니다."),
        ]
    )
    deep_agent = ag_agent.build_deep_agent(model_name=model, data_dir=isolated_data)

    paused = ag_agent.invoke_deep_agent(deep_agent, "JOB-204 처리해줘", thread_id="hitl-edit")
    assert len(ag_agent.extract_pending_interrupts(paused)) == 1

    edited_decision = ag_agent.build_hitl_decision(
        "edit",
        edited_action={
            "name": "tool_apply_user_decision",
            "args": {
                "posting_id": "JOB-204",
                "decision": "REJECT",
                "user_note": "사용자가 HITL 단계에서 거절로 수정",
            },
        },
    )
    resumed = ag_agent.resume_deep_agent(deep_agent, [edited_decision], thread_id="hitl-edit")
    assert ag_agent.extract_pending_interrupts(resumed) == []

    ledger_after = core_tools.load_ledger(isolated_data)
    matched = [e for e in ledger_after["entries"] if e["posting_id"] == "JOB-204"]
    assert len(matched) == 1
    assert matched[0]["status"] == "USER_REJECTED"
    assert "HITL 단계에서 거절로 수정" in matched[0]["note"]


def test_interrupt_on_preference_update_gate(isolated_data: pathlib.Path) -> None:
    model = DeterministicToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_update_preference",
                        "args": {"key": "allow_intern", "value_json": "true"},
                        "id": "call_pref_1",
                    }
                ],
            ),
            AIMessage(content="allow_intern 설정을 true로 변경했습니다."),
        ]
    )
    deep_agent = ag_agent.build_deep_agent(model_name=model, data_dir=isolated_data)

    paused = ag_agent.invoke_deep_agent(deep_agent, "인턴 허용으로 바꿔줘", thread_id="hitl-pref")
    pending = ag_agent.extract_pending_interrupts(paused)
    assert len(pending) == 1
    assert pending[0]["action_requests"][0]["name"] == "tool_update_preference"
    # Not changed before approval
    assert core_tools.load_preferences(isolated_data)["allow_intern"] is False

    resumed = ag_agent.resume_deep_agent(
        deep_agent,
        [ag_agent.build_hitl_decision("approve")],
        thread_id="hitl-pref",
    )
    assert ag_agent.extract_pending_interrupts(resumed) == []
    assert core_tools.load_preferences(isolated_data)["allow_intern"] is True


def test_reject_edit_never_applies_preference_change_in_mixed_requests(isolated_data: pathlib.Path) -> None:
    """'거절로 바꿔서 계속' must record the posting as rejected and must NOT apply a pending preference change."""
    model = DeterministicToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tool_apply_user_decision",
                        "args": {"posting_id": "JOB-204", "decision": "APPROVE", "user_note": "등록"},
                        "id": "call_mixed_ledger",
                    },
                    {
                        "name": "tool_update_preference",
                        "args": {"key": "allow_intern", "value_json": "true"},
                        "id": "call_mixed_pref",
                    },
                ],
            ),
            AIMessage(content="처리했습니다."),
        ]
    )
    deep_agent = ag_agent.build_deep_agent(model_name=model, data_dir=isolated_data)
    paused = ag_agent.invoke_deep_agent(deep_agent, "등록하고 인턴도 허용해줘", thread_id="hitl-mixed")
    requests = [req for item in ag_agent.extract_pending_interrupts(paused) for req in item["action_requests"]]
    assert {r["name"] for r in requests} == {"tool_apply_user_decision", "tool_update_preference"}
    pref_desc = next(r["description"] for r in requests if r["name"] == "tool_update_preference")
    assert "인턴 공고 보기" in pref_desc and "켜기" in pref_desc and "true" not in pref_desc

    decisions = ag_agent.build_reject_edit_decisions(requests, "연봉 미기재로 거절")
    assert [d["type"] for d in decisions] == ["edit" if r["name"] == "tool_apply_user_decision" else "reject" for r in requests]
    resumed = ag_agent.resume_deep_agent(deep_agent, decisions, thread_id="hitl-mixed")
    assert ag_agent.extract_pending_interrupts(resumed) == []

    entry = next(e for e in core_tools.load_ledger(isolated_data)["entries"] if e["posting_id"] == "JOB-204")
    assert entry["status"] == "USER_REJECTED" and entry["note"] == "연봉 미기재로 거절"
    assert core_tools.load_preferences(isolated_data)["allow_intern"] is False


def test_build_hitl_decision_validation() -> None:
    assert ag_agent.build_hitl_decision("approve") == {"type": "approve"}
    assert ag_agent.build_hitl_decision("reject", reason="사유") == {"type": "reject", "message": "사유"}
    with pytest.raises(ValueError):
        ag_agent.build_hitl_decision("edit")
    with pytest.raises(ValueError):
        ag_agent.build_hitl_decision("invalid_kind")


def test_subagents_follow_least_privilege_read_only_isolation(isolated_data: pathlib.Path) -> None:
    tools = ag_agent.make_applyguard_tools(data_dir=isolated_data)
    subagents = ag_agent.build_applyguard_subagents(tools)
    names = {sa["name"] for sa in subagents}
    assert names == {"posting-screener", "draft-auditor"}
    for sa in subagents:
        tool_names = {t.name for t in sa["tools"]}
        assert "tool_apply_user_decision" not in tool_names
        assert "tool_update_preference" not in tool_names


def test_offline_hitl_demo_agent_full_pause_and_resume(isolated_data: pathlib.Path) -> None:
    demo_agent = ag_agent.build_offline_hitl_demo_agent("JOB-201", data_dir=isolated_data)
    paused = ag_agent.invoke_deep_agent(demo_agent, "전체 트리아지 후 JOB-201 진행해줘", thread_id="offline-hitl-1")
    pending = ag_agent.extract_pending_interrupts(paused)
    assert len(pending) == 1
    desc = pending[0]["action_requests"][0]["description"]
    assert "공고 특이조건 최우선 확인" in desc
    assert "적합도" in desc

    # Rejecting must keep ledger untouched
    resumed_reject = ag_agent.resume_deep_agent(
        demo_agent,
        [ag_agent.build_hitl_decision("reject", reason="오프라인 거절 테스트")],
        thread_id="offline-hitl-1",
    )
    assert ag_agent.extract_pending_interrupts(resumed_reject) == []
    assert all(e["posting_id"] != "JOB-201" for e in core_tools.load_ledger(isolated_data)["entries"])

    # Approving on a fresh thread commits PREPARED
    demo_agent_2 = ag_agent.build_offline_hitl_demo_agent("JOB-201", data_dir=isolated_data)
    paused_2 = ag_agent.invoke_deep_agent(demo_agent_2, "JOB-201 진행해줘", thread_id="offline-hitl-2")
    assert len(ag_agent.extract_pending_interrupts(paused_2)) == 1
    resumed_approve = ag_agent.resume_deep_agent(
        demo_agent_2,
        [ag_agent.build_hitl_decision("approve")],
        thread_id="offline-hitl-2",
    )
    assert ag_agent.extract_pending_interrupts(resumed_approve) == []
    assert any(
        e["posting_id"] == "JOB-201" and e["status"] == "PREPARED"
        for e in core_tools.load_ledger(isolated_data)["entries"]
    )


    # Already approved: a third run must not ask for approval again or touch the ledger
    before = core_tools.load_ledger(isolated_data)
    demo_agent_3 = ag_agent.build_offline_hitl_demo_agent("JOB-201", data_dir=isolated_data)
    rerun = ag_agent.invoke_deep_agent(demo_agent_3, "JOB-201 진행해줘", thread_id="offline-hitl-3")
    assert ag_agent.extract_pending_interrupts(rerun) == []
    assert "승인 요청 생략" in rerun["messages"][-1].content
    assert core_tools.load_ledger(isolated_data) == before


def test_offline_demo_never_requests_approval_for_draft_that_fails_verification(isolated_data: pathlib.Path) -> None:
    # A user preference that the generated draft violates ("직접 만든") must stop the flow before approval
    assert core_tools.update_preference("forbidden_phrases", ["직접 만든"], isolated_data)["ok"] is True
    before = core_tools.load_ledger(isolated_data)
    demo_agent = ag_agent.build_offline_hitl_demo_agent("JOB-201", data_dir=isolated_data)
    result = ag_agent.invoke_deep_agent(demo_agent, "JOB-201 진행해줘", thread_id="offline-verify-fail")
    assert ag_agent.extract_pending_interrupts(result) == []
    assert "검수 실패" in result["messages"][-1].content
    # Even a direct approve is refused while the draft fails
    res = core_tools.apply_user_decision("JOB-201", "APPROVE", "", isolated_data)
    assert res["ok"] is False and res["issues"]
    assert core_tools.load_ledger(isolated_data) == before


@pytest.mark.parametrize("model_name", ["openai:gpt-4o-mini", "anthropic:claude-sonnet-5-5"])
def test_live_mode_builds_real_provider_agent_without_network(
    isolated_data: pathlib.Path, monkeypatch: pytest.MonkeyPatch, model_name: str
) -> None:
    # Construction must work with a real provider string; only invoking it needs a valid key + network.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy")
    agent = ag_agent.build_deep_agent(model_name=model_name, data_dir=isolated_data)
    assert hasattr(agent, "invoke")


def test_live_cli_loop_pauses_and_applies_typed_decision(
    isolated_data: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sys.path.insert(0, str(ROOT))
    import run_demo_scenarios

    # Same CLI loop as `--live`, with the deterministic model standing in for the paid LLM.
    offline_agent = ag_agent.build_offline_hitl_demo_agent("JOB-201", data_dir=isolated_data)
    monkeypatch.setattr(ag_agent, "has_llm_api_key", lambda: True)
    monkeypatch.setattr(ag_agent, "build_deep_agent", lambda: offline_agent)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "approve")
    run_demo_scenarios.run_live()
    out = capsys.readouterr().out
    assert "Deep Agents HITL 승인 인터럽트" in out and "승인 완료" in out
    assert any(
        e["posting_id"] == "JOB-201" and e["status"] == "PREPARED" for e in core_tools.load_ledger(isolated_data)["entries"]
    )
