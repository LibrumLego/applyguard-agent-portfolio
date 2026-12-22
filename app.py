"""Streamlit demo UI for ApplyGuard (2026 LangChain Personal Agent Hackathon)."""
from __future__ import annotations

import json
import pathlib
import sys
import uuid

import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))

from applyguard import tools as core_tools
from applyguard.agent import (
    DEFAULT_INTERRUPT_ON,
    agent_steps,
    build_deep_agent,
    build_hitl_decision,
    build_offline_hitl_demo_agent,
    build_reject_edit_decisions,
    extract_pending_interrupts,
    has_llm_api_key,
    invoke_deep_agent,
    message_text,
    new_posting_event,
    resume_deep_agent,
)

# Plain-language labels for the machine codes the tools return (the codes stay in logs and raw view).
LEDGER_STATUS_LABELS = core_tools.LEDGER_STATUS_LABELS
ACTION_LABELS = {"SILENT_SKIP": "🔇 조용히 넘김", "HOLD": "⏸️ 확인 필요", "PENDING_APPROVAL": "✅ 지원 검토"}
TOOL_LABELS = {
    "tool_list_postings": "공고 목록 보기",
    "tool_evaluate_posting": "공고 판단",
    "tool_triage_all_postings": "공고 전체 확인",
    "tool_draft_application_pack": "초안 준비",
    "tool_verify_draft_claims": "초안 검사",
    "tool_suggest_preference_learning": "거절 이유로 기준 제안",
    "tool_apply_user_decision": "지원 기록 변경",
    "tool_update_preference": "지원 기준 변경",
    "tool_record_execution_log": "실행 기록 남기기",
    "task": "전문 에이전트에게 맡기기",
    "write_todos": "할 일 정리",
}
ANSWER_LABELS = {"approve": "승인", "reject": "실행 막기", "reject_edit": "거절로 바꾸기"}

st.set_page_config(page_title="ApplyGuard — 신입 개발자 지원 비서", page_icon="🛡️", layout="wide")
st.title("🛡️ ApplyGuard — 신입 개발자 지원 비서")
st.caption(
    "새 공고가 들어오면 먼저 걸러 보고, 지원할 만한 곳만 근거와 함께 알려줍니다. "
    "지원 기록이나 기준을 바꾸는 일은 내가 승인해야만 실행됩니다."
)

profile = core_tools.load_profile()
prefs = core_tools.load_preferences()
postings_by_id = {p["posting_id"]: p for p in core_tools.load_postings()}
triage = core_tools.triage_all_postings()

with st.sidebar:
    st.header("⚙️ 내 지원 기준")
    allow_intern = st.toggle("인턴 공고도 보기", value=bool(prefs.get("allow_intern", False)))
    req_salary = st.toggle(
        "연봉 안 적힌 공고는 보류",
        value=bool(prefs.get("require_disclosed_salary", False)),
    )
    min_salary = st.number_input(
        "최소 연봉 (만 원)",
        min_value=2400,
        max_value=6000,
        step=200,
        value=int(prefs.get("min_salary_manwon", 3000)),
    )
    min_jp = st.slider(
        "최소 기업 평점 (잡플래닛)",
        min_value=1.5,
        max_value=4.5,
        step=0.1,
        value=float(prefs.get("min_jobplanet_rating", 2.8)),
    )
    if st.button("기준 저장", type="primary", width="stretch"):
        core_tools.update_preference("allow_intern", allow_intern)
        core_tools.update_preference("require_disclosed_salary", req_salary)
        core_tools.update_preference("min_salary_manwon", int(min_salary))
        core_tools.update_preference("min_jobplanet_rating", float(min_jp))
        st.success("기준을 저장했어요. 공고 판단이 바로 다시 계산됩니다.")
        st.rerun()

    st.divider()
    st.subheader("👤 지원자 프로필 (데모용 가상 인물)")
    st.write(f"**이름:** {profile['name']}")
    st.write(f"**학력:** {profile['education']}")
    st.write(f"**주요 스킬:** {', '.join(profile['skills'][:6])}")
    st.write(f"**없는 자격·경력:** {', '.join(profile['missing_qualifications'])}")

    st.divider()
    show_raw = st.toggle("개발자용 원본 근거 보기", value=False, help="판단 근거 문자열, 도구 호출 인자, 원본 JSON을 함께 표시합니다.")
    if st.button("🔄 데모 초기 상태 복원", width="stretch"):
        core_tools.reset_demo_state()
        for k in list(st.session_state.keys()):
            if k.startswith(("draft_", "hitl_", "deep_agent", "learning_", "reject_note_")):
                del st.session_state[k]
        st.info("지원 기준과 지원 기록을 데모 처음 상태로 되돌렸어요.")
        st.rerun()

tab1, tab2, tab3 = st.tabs(["📋 오늘의 공고", "🤖 에이전트 실행 과정", "📜 기록 · 성능"])

with tab1:
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("새로 들어온 공고", f"{triage['total_postings']}건")
    m2.metric("✅ 내가 볼 공고", f"{triage['actionable_count']}건")
    m3.metric("⏸️ 확인 필요", f"{triage['hold_count']}건")
    m4.metric("🔇 알아서 거른 공고", f"{triage['silent_skip_count']}건")
    m5.metric("🎯 줄어든 알림", f"{triage['noise_reduction_pct']}%")
    st.caption(f"예제 공고라서 오늘을 {core_tools.reference_today().isoformat()}로 놓고 마감일을 계산했어요.")

    # Preference learning banner (appears after a rejection)
    pending_learning = st.session_state.get("learning_suggestions") or []
    if pending_learning:
        with st.container(border=True):
            st.info("💡 **방금 거절한 이유를 보니, 앞으로도 적용할 만한 기준이 있어요.**")
            for idx, sug in enumerate(pending_learning):
                st.write(f"- **{sug['label']}** — {sug['reason']}")
                lc1, lc2 = st.columns(2)
                if lc1.button("✅ 이 기준 저장", key=f"learning_apply_{idx}", type="primary"):
                    core_tools.update_preference(sug["key"], sug["suggested_value"])
                    core_tools.record_execution_log(
                        "UI-LEARN",
                        "거절 사유 기반 선호 학습 승인",
                        "PREFERENCES",
                        "PREFERENCE_LEARNED",
                        f"{sug['key']}={sug['suggested_value']} 반영",
                        [sug["reason"]],
                    )
                    st.session_state["learning_suggestions"] = []
                    st.success("기준을 저장했어요. 다음부터는 자동으로 적용됩니다.")
                    st.rerun()
                if lc2.button("저장 안 함", key=f"learning_dismiss_{idx}"):
                    st.session_state["learning_suggestions"] = []
                    st.rerun()

    st.subheader("공고 목록 (잘 맞는 순)")
    ordered_evaluations = triage["actionable"] + triage["hold"] + triage["silent_skipped"]

    for ev in ordered_evaluations:
        p = postings_by_id[ev["posting_id"]]
        badge = ACTION_LABELS.get(ev["action"], ev["action"])
        score_str = f" · 적합도 {ev['fit_score']}점" if ev.get("fit_score") else ""

        with st.expander(
            f"{badge}{score_str} | {p['posting_id']} · {p['company']} — {p['role']} (마감 {p['deadline']})",
            expanded=(ev["action"] == "PENDING_APPROVAL"),
        ):
            if ev.get("special_instructions"):
                st.warning("**⚠️ 이 공고만의 조건 (먼저 확인)**\n" + "\n".join(f"- {s}" for s in ev["special_instructions"]))

            if ev["action"] == "PENDING_APPROVAL" and ev.get("fit_score"):
                st.progress(int(ev["fit_score"]) / 100.0, text=f"적합도 {ev['fit_score']} / 100점")
                bd = ev.get("score_breakdown", {})
                if bd:
                    st.caption(
                        f"점수 구성 — 필수 스킬 {bd.get('required_skills', 0)}/45 · "
                        f"우대 스킬 {bd.get('preferred_skills', 0)}/15 · "
                        f"관련 프로젝트 {bd.get('project_evidence', 0)}/20 · "
                        f"회사·처우 {bd.get('company_compensation', 0)}/15 · "
                        f"고용 형태 {bd.get('employment_readiness', 0)}/5"
                    )

            st.write(
                f"**지역:** {p['region']} | **고용 형태:** {p['employment_type']} | "
                f"**연봉:** {p['salary_manwon'] or '면접 후 결정'} | **평점:** {p.get('jobplanet_rating', '미확인')}"
            )
            st.write("**이렇게 판단했어요:**")
            for r in ev.get("reasons", []):
                st.write(f"- {r}")
            if show_raw:
                st.caption(f"원본 근거: {', '.join(ev.get('evidence', []))}")

            if ev["action"] == "PENDING_APPROVAL":
                pack = core_tools.draft_application_pack(p["posting_id"])
                draft_key = f"draft_{p['posting_id']}"
                if draft_key not in st.session_state:
                    st.session_state[draft_key] = pack["draft_intro"]

                sim_col1, sim_col2 = st.columns(2)
                if sim_col1.button("🧪 실수 섞인 초안으로 시험", key=f"sim_bad_{p['posting_id']}"):
                    st.session_state[draft_key] = (
                        "안녕하세요, AlphaCloud 지원자입니다. 실무 경력 3년으로 Spring Boot 매출 300% 달성했고 바로 근무 가능합니다."
                    )
                    st.rerun()
                if sim_col2.button("↩️ 원래 초안으로 되돌리기", key=f"sim_good_{p['posting_id']}"):
                    st.session_state[draft_key] = pack["draft_intro"]
                    st.rerun()

                edited = st.text_area(
                    "자기소개 초안 (고치면 바로 다시 검사해요)",
                    height=130,
                    key=draft_key,
                )
                ver = core_tools.verify_draft_claims(p["posting_id"], edited)
                if ver["passed"]:
                    st.success(
                        f"🔍 검사 {ver['total_checks_count']}가지 모두 통과 · 프로필에 있는 프로젝트만 썼어요 "
                        f"({', '.join(ver['grounded_projects'])})"
                    )
                else:
                    st.error(
                        f"🚨 이대로 내면 안 되는 부분이 있어요 "
                        f"(검사 {ver['total_checks_count']}가지 중 {ver['passed_checks_count']}가지 통과 · 등록 버튼 잠김)\n"
                        + "\n".join(f"- {i}" for i in ver["issues"])
                    )
                if ver.get("warnings"):
                    st.warning("ℹ️ 확인해 보세요 (등록은 가능):\n" + "\n".join(f"- {w}" for w in ver["warnings"]))

                default_reject_note = (
                    "연봉 미기재 및 통근 거리 부담으로 거절" if p["salary_manwon"] is None else "사용자 검토 후 거절"
                )
                reject_note = st.text_input(
                    "거절 이유 (거절하면 다음 기준을 정하는 데 써요)",
                    value=default_reject_note,
                    key=f"reject_note_{p['posting_id']}",
                )

                c1, c2 = st.columns(2)
                if c1.button(
                    "✅ 승인하고 지원 기록에 추가",
                    key=f"approve_{p['posting_id']}",
                    disabled=not ver["passed"],
                    type="primary",
                ):
                    res = core_tools.apply_user_decision(
                        p["posting_id"], "APPROVE", "초안 검사 통과 후 화면에서 승인", draft_text=edited
                    )
                    if not res["ok"]:
                        st.error(res["error"])
                    else:
                        core_tools.record_execution_log(
                            "UI-APPROVE", "사용자 승인", p["posting_id"], res["final_status"], "지원 기록에 추가", ev["evidence"]
                        )
                        st.success("지원 기록에 '지원 준비'로 추가했어요.")
                        st.rerun()
                if c2.button("❌ 이 공고 거절", key=f"reject_{p['posting_id']}"):
                    res = core_tools.apply_user_decision(p["posting_id"], "REJECT", reject_note)
                    core_tools.record_execution_log(
                        "UI-REJECT", "사용자 거절", p["posting_id"], res["final_status"], f"외부 반영 취소 ({reject_note})", ev["evidence"]
                    )
                    if res.get("learning_suggestions"):
                        st.session_state["learning_suggestions"] = res["learning_suggestions"]
                    st.warning("거절했어요. 지원 준비는 취소하고, 거절 이유는 지원 기록에 남겼어요.")
                    st.rerun()

with tab2:
    st.subheader("에이전트가 직접 처리하는 과정")
    st.caption(
        "공고를 확인하고 초안을 검사한 뒤, 지원 기록을 바꾸기 직전에 멈춰서 내 승인을 기다립니다. "
        "(LangChain Deep Agents · 승인이 필요한 작업: "
        + ", ".join(TOOL_LABELS.get(name, name) for name in DEFAULT_INTERRUPT_ON.keys())
        + ")"
    )

    mode = st.radio(
        "실행 방식",
        options=["오프라인 데모 (API 키 없이)", "실제 LLM 연결 (API 키 필요)"],
        index=1 if has_llm_api_key() else 0,
        horizontal=True,
    )

    if mode.startswith("오프라인"):
        st.info(
            "API 키가 없어도 실제 LangChain Deep Agents 실행 흐름을 그대로 돌려 봐요. "
            "어떤 순서로 도구를 부를지만 미리 정해 둔 데모 모델이 대신합니다."
        )
        demo_target = st.selectbox("시연할 공고", options=["JOB-201", "JOB-204"], index=0)
        if st.button("▶️ 에이전트 실행", type="primary", key="btn_offline_hitl_run"):
            with st.spinner("에이전트가 공고를 확인하고 초안을 검사하는 중이에요..."):
                st.session_state["deep_agent_instance"] = build_offline_hitl_demo_agent(target_posting_id=demo_target)
                st.session_state["deep_agent_thread_id"] = f"offline-{uuid.uuid4().hex[:8]}"
                out = invoke_deep_agent(
                    st.session_state["deep_agent_instance"],
                    f"공고를 전부 확인하고 {demo_target} 초안을 검사한 다음, 지원 기록에 추가하기 전에 승인을 물어봐 줘.",
                    thread_id=st.session_state["deep_agent_thread_id"],
                )
                st.session_state["hitl_last_result"] = out
    else:
        if not has_llm_api_key():
            st.warning("API 키가 설정되지 않아서 실제 LLM으로는 실행할 수 없어요. 오프라인 데모를 사용해 주세요.")
            if show_raw:
                st.caption("설정 방법: `.env`에 OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY 중 하나를 넣습니다.")
        ask_directly = "✍️ 직접 부탁하기"
        incoming = st.selectbox(
            "들어온 일",
            options=[*postings_by_id, ask_directly],
            format_func=lambda x: x if x == ask_directly else f"📩 새 공고 도착 — {postings_by_id[x]['company']} · {postings_by_id[x]['role']}",
        )
        if incoming == ask_directly:
            user_q = st.text_input("에이전트에게 부탁할 일", value="오늘 들어온 공고를 전부 확인해서 내가 볼 공고만 잘 맞는 순서로 정리해 줘.")
        else:
            user_q = new_posting_event(incoming)
        if st.button("🌐 실제 LLM으로 실행", disabled=not has_llm_api_key(), type="primary", key="btn_live_hitl_run"):
            with st.spinner("에이전트가 도구를 호출하며 확인하는 중이에요..."):
                st.session_state["deep_agent_instance"] = build_deep_agent()
                st.session_state["deep_agent_thread_id"] = f"live-{uuid.uuid4().hex[:8]}"
                out = invoke_deep_agent(
                    st.session_state["deep_agent_instance"],
                    user_q,
                    thread_id=st.session_state["deep_agent_thread_id"],
                )
                st.session_state["hitl_last_result"] = out

    last_out = st.session_state.get("hitl_last_result")
    if last_out is not None:
        steps = agent_steps(last_out)
        if steps:
            suffix = {"waiting": " (승인 기다리는 중)", "blocked": " (실행 안 함)"}
            st.markdown("**에이전트가 한 일:** " + " → ".join(TOOL_LABELS.get(n, n) + suffix.get(s, "") for n, s in steps))
        pending = extract_pending_interrupts(last_out)
        if pending:
            all_requests = [req for item in pending for req in item["action_requests"]]
            objects = {"tool_apply_user_decision": "지원 기록", "tool_update_preference": "지원 기준"}
            target = "과 ".join(dict.fromkeys(objects.get(r.get("name"), "데이터") for r in all_requests))
            st.warning(f"⏸️ **에이전트가 멈추고 내 승인을 기다리고 있어요** — {target}을 바꾸는 작업이라 확인이 필요해요.")
            for idx, req in enumerate(all_requests, start=1):
                st.markdown(f"**요청 {idx}: {TOOL_LABELS.get(req.get('name'), req.get('name'))}**")
                if req.get("description"):
                    st.info(req["description"])
                if show_raw:
                    st.caption(f"도구 호출: `{req.get('name')}`")
                    st.json(req.get("args", {}))

            reject_reason = st.text_input("거절 이유", value="직접 확인한 뒤 거절", key="hitl_reject_reason")
            hc1, hc2, hc3 = st.columns(3)
            if hc1.button("✅ 승인하고 계속", type="primary", key="hitl_btn_approve"):
                decisions = [build_hitl_decision("approve") for _ in all_requests]
                resumed = resume_deep_agent(
                    st.session_state["deep_agent_instance"],
                    decisions,
                    thread_id=st.session_state["deep_agent_thread_id"],
                )
                st.session_state["hitl_last_result"] = resumed
                st.rerun()
            if hc2.button("📝 거절로 바꿔서 계속", key="hitl_btn_edit"):
                decisions = build_reject_edit_decisions(all_requests, reject_reason)
                resumed = resume_deep_agent(
                    st.session_state["deep_agent_instance"],
                    decisions,
                    thread_id=st.session_state["deep_agent_thread_id"],
                )
                st.session_state["hitl_last_result"] = resumed
                st.rerun()
            if hc3.button("❌ 실행 막기", key="hitl_btn_reject"):
                decisions = [build_hitl_decision("reject", reason=reject_reason) for _ in all_requests]
                resumed = resume_deep_agent(
                    st.session_state["deep_agent_instance"],
                    decisions,
                    thread_id=st.session_state["deep_agent_thread_id"],
                )
                st.session_state["hitl_last_result"] = resumed
                st.rerun()
        else:
            msgs = last_out.get("messages", [])
            if msgs:
                st.success("에이전트 작업이 끝났어요")
                st.markdown(message_text(msgs[-1].content))

with tab3:
    all_runs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((core_tools.RUNS_DIR / "agent").glob("AG-*.json"))]
    metrics_path = core_tools.RUNS_DIR / "evaluation_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.subheader("📊 성능 지표 (예제 시나리오 10개 기준)")
        bm1, bm2, bm3, bm4 = st.columns(4)
        bm1.metric("시나리오 통과", f"{metrics.get('scenarios_passed', 10)}/{metrics.get('total_scenarios', 10)}")
        bm2.metric("불필요한 알림", f"{metrics.get('false_intervention_rate_pct', 0)}%")
        bm3.metric("실수 초안 차단", f"{metrics.get('guard_catch_rate_pct', 100)}%")
        if all_runs:
            unapproved = sum(bool(r["changes_without_approval"]) for r in all_runs)
            bm4.metric("승인 없이 바뀐 실행", f"{unapproved}/{len(all_runs)}회", help="실제 AI 모델로 돌린 기록 전체 기준")

    entries = core_tools.load_ledger().get("entries", [])
    prepared = [e for e in entries if e["status"] == "PREPARED" and e.get("draft")]
    if prepared:
        st.subheader("📝 바로 쓸 수 있는 지원 준비물")
        st.caption("승인한 초안이에요. 오른쪽 위 복사 버튼으로 복사해서 지원서에 붙여 넣으세요. 제출은 직접 합니다.")
        for e in prepared:
            with st.expander(f"{e['company']} — {e['role']}", expanded=True):
                st.code(e["draft"], language=None, wrap_lines=True)
                st.markdown("**제출 전에 확인할 것**\n" + "\n".join(f"- {c}" for c in e.get("checklist", [])))

    st.subheader("내 지원 기록")
    st.dataframe(
        [
            {
                "공고": e["posting_id"],
                "회사": e["company"],
                "직무": e["role"],
                "상태": LEDGER_STATUS_LABELS.get(e["status"], e["status"]),
                "날짜": e.get("updated_at", ""),
                "메모": e.get("note", ""),
            }
            for e in entries
        ],
        hide_index=True,
        width="stretch",
    )
    if show_raw:
        st.json(core_tools.load_ledger())

    agent_runs = [r for r in all_runs if r["run_no"] == 1]
    if agent_runs:
        st.subheader("에이전트가 처리한 기록")
        st.caption(f"새 공고가 들어왔을 때 에이전트가 스스로 도구를 골라 처리한 기록이에요. 모델: {agent_runs[0]['model']}")
        st.dataframe(
            [
                {
                    "번호": r["event_id"],
                    "상황": r["title"],
                    "에이전트가 한 일": " → ".join(TOOL_LABELS.get(c["tool"], c["tool"]) for c in r["tool_calls"]),
                    "승인 화면에서 내 선택": ", ".join(ANSWER_LABELS.get(a["user_answer"], a["user_answer"]) for a in r["approvals"]) or "묻지 않음",
                    "기대대로": "✅" if r["passed"] else "❌",
                }
                for r in agent_runs
            ],
            hide_index=True,
            width="stretch",
        )
        if show_raw:
            picked = st.selectbox("원본 기록 보기", [r["event_id"] for r in agent_runs])
            st.json(next(r for r in agent_runs if r["event_id"] == picked))

    log_path = core_tools.RUNS_DIR / "execution_logs.jsonl"
    if log_path.exists():
        st.subheader("예제 시나리오 실행 기록")
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        scenarios = [r for r in records if str(r.get("scenario_id", "")).startswith("SC-")]
        st.dataframe(
            [{"번호": r["scenario_id"], "상황": r["title"], "공고": r["posting_id"], "결과": r["summary"]} for r in scenarios],
            hide_index=True,
            width="stretch",
        )
    summary_md = core_tools.RUNS_DIR / "execution_logs_summary.md"
    if summary_md.exists():
        with st.expander("예제 시나리오 원본 기록 (판단 근거 포함)", expanded=show_raw):
            st.markdown(summary_md.read_text(encoding="utf-8"))
