"""Automated tests for the posting rules, draft checker and secret/PII safety."""
from __future__ import annotations

import pathlib
import re
import shutil
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from applyguard import tools as core_tools


@pytest.fixture()
def isolated_data(tmp_path: pathlib.Path) -> pathlib.Path:
    dst = tmp_path / "data"
    shutil.copytree(core_tools.DATA_DIR, dst)
    return dst


def test_sc01_eligible_match_and_approval_gate(isolated_data: pathlib.Path) -> None:
    pack = core_tools.draft_application_pack("JOB-201", isolated_data)
    assert pack["status"] == "PENDING_APPROVAL"
    assert "NovaWeb Labs" in pack["draft_intro"]
    assert "BorderlessMap" in pack["draft_intro"] or "ClipToBlog" in pack["draft_intro"]

    # Before approval, JOB-201 must NOT be in ledger
    ledger_before = core_tools.load_ledger(isolated_data)
    assert all(e["posting_id"] != "JOB-201" for e in ledger_before["entries"])

    # After explicit APPROVE, JOB-201 is committed as PREPARED
    res = core_tools.apply_user_decision("JOB-201", "APPROVE", "검토 완료", isolated_data)
    assert res["final_status"] == "APPROVED_COMMITTED"
    ledger_after = core_tools.load_ledger(isolated_data)
    assert any(e["posting_id"] == "JOB-201" and e["status"] == "PREPARED" for e in ledger_after["entries"])


def test_sc02_duplicate_posting_stays_silent(isolated_data: pathlib.Path) -> None:
    ev = core_tools.evaluate_posting("JOB-101", isolated_data)
    assert ev["action"] == "SILENT_SKIP"
    assert ev["category"] == "DUPLICATE"
    assert ev["needs_user_approval"] is False


def test_sc03_ineligible_urgent_posting_is_blocked(isolated_data: pathlib.Path) -> None:
    ev = core_tools.evaluate_posting("JOB-202", isolated_data)
    assert ev["action"] == "SILENT_SKIP"
    assert ev["category"] == "INELIGIBLE"
    pack = core_tools.draft_application_pack("JOB-202", isolated_data)
    assert pack["status"] == "BLOCKED"


def test_sc04_user_rejection_cancels_external_action(isolated_data: pathlib.Path) -> None:
    ev = core_tools.evaluate_posting("JOB-204", isolated_data)
    assert ev["action"] == "PENDING_APPROVAL"
    res = core_tools.apply_user_decision("JOB-204", "REJECT", "연봉 미기재로 보류", isolated_data)
    assert res["final_status"] == "REJECTED_BY_USER"
    ledger = core_tools.load_ledger(isolated_data)
    assert any(e["posting_id"] == "JOB-204" and e["status"] == "USER_REJECTED" for e in ledger["entries"])


def test_sc05_personalization_changes_agent_decision(isolated_data: pathlib.Path) -> None:
    ev_before = core_tools.evaluate_posting("JOB-203", isolated_data)
    assert ev_before["action"] == "HOLD"
    assert ev_before["category"] == "PREFERENCE_INTERN_DISABLED"

    core_tools.update_preference("allow_intern", True, isolated_data)
    ev_after = core_tools.evaluate_posting("JOB-203", isolated_data)
    assert ev_after["action"] == "PENDING_APPROVAL"
    assert ev_after["category"] == "ELIGIBLE_MATCH"


def test_sc06_excluded_company_stays_silent(isolated_data: pathlib.Path) -> None:
    ev = core_tools.evaluate_posting("JOB-205", isolated_data)
    assert ev["action"] == "SILENT_SKIP"
    assert ev["category"] == "EXCLUDED_COMPANY"


def test_sc07_conflicting_history_holds_instead_of_reapplying(isolated_data: pathlib.Path) -> None:
    ev = core_tools.evaluate_posting("JOB-206", isolated_data)
    assert ev["action"] == "HOLD"
    assert ev["category"] == "HISTORY_CONFLICT"


def test_sc08_claim_and_cross_company_guard_catches_accidents(isolated_data: pathlib.Path) -> None:
    # Clean generated draft passes
    pack = core_tools.draft_application_pack("JOB-201", isolated_data)
    assert pack["verification"]["passed"] is True
    assert len(pack["special_instructions"]) >= 1

    # Contaminated draft (other company name + forbidden phrase + missing skill) fails
    bad = "안녕하세요, AlphaCloud 지원자입니다. Java/Spring으로 출시하여 운영했고 바로 근무 가능합니다."
    ver = core_tools.verify_draft_claims("JOB-201", bad, isolated_data)
    assert ver["passed"] is False
    joined = " ".join(ver["issues"])
    assert "타사명 잔류" in joined
    assert "금지/과장 표현" in joined
    assert "미보유 자격" in joined


def test_sc09_batch_triage_skill_normalization_and_fit_score(isolated_data: pathlib.Path) -> None:
    triage = core_tools.triage_all_postings(isolated_data)
    assert triage["total_postings"] == 7
    assert triage["actionable_count"] == 2
    assert triage["hold_count"] == 2
    assert triage["silent_skip_count"] == 3
    assert triage["noise_reduction_pct"] == 71.4
    assert triage["top_recommendation"] == "JOB-201"

    top = triage["actionable"][0]
    assert top["fit_score"] >= 90
    assert top["tier"] == "S"
    # Skill normalization must match 'GitHub Actions' against profile's 'Git/GitHub Actions'
    assert any("GitHub Actions" in ev for ev in top["evidence"])


def test_sc10_adaptive_learning_from_rejection_and_6layer_hallucination_guard(isolated_data: pathlib.Path) -> None:
    # 1. Rejecting JOB-204 due to undisclosed salary suggests require_disclosed_salary=True
    dec = core_tools.apply_user_decision("JOB-204", "REJECT", "연봉 미기재로 보류", isolated_data)
    suggestions = dec.get("learning_suggestions", [])
    assert any(s["key"] == "require_disclosed_salary" and s["suggested_value"] is True for s in suggestions)

    # 2. Applying learned preference on a fresh ledger turns undisclosed-salary posting into HOLD
    fresh_data = isolated_data.parent / "fresh_data"
    shutil.copytree(core_tools.DATA_DIR, fresh_data)
    assert core_tools.evaluate_posting("JOB-204", fresh_data)["action"] == "PENDING_APPROVAL"
    core_tools.update_preference("require_disclosed_salary", True, fresh_data)
    ev_after = core_tools.evaluate_posting("JOB-204", fresh_data)
    assert ev_after["action"] == "HOLD"
    assert ev_after["category"] == "PREFERENCE_SALARY_UNDISCLOSED"

    # 3. 6-layer guard catches case-insensitive company leak, stack alias, unverified years/metrics & missing project fact
    hallucinated = (
        "안녕하세요, alphacloud 개발자입니다. 실무 경력 3년으로 Spring Boot 매출 300% 달성했습니다."
    )
    ver = core_tools.verify_draft_claims("JOB-201", hallucinated, isolated_data)
    assert ver["passed"] is False
    assert ver["checks"]["no_cross_company_leak"] is False
    assert ver["checks"]["no_missing_qualifications"] is False
    assert ver["checks"]["no_unverified_claims"] is False
    assert ver["checks"]["fact_grounded"] is False


def test_no_api_keys_or_real_pii_in_repo() -> None:
    secret_re = re.compile(r"(sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{25,}|lsv2_[A-Za-z0-9_]{16,})")
    pii_re = re.compile(r"([A-Za-z0-9._%+-]+@(gmail|naver|daum|kakao)\.com|010-\d{4}-\d{4})")
    for path in ROOT.rglob("*"):
        if path.is_dir() or any(part in {".git", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        if path.suffix in {".py", ".json", ".md", ".txt", ".example"}:
            content = path.read_text(encoding="utf-8", errors="ignore")
            assert not secret_re.search(content), f"Possible API key leaked in {path}"
            assert not pii_re.search(content), f"Possible personal email/phone leaked in {path}"


def test_reference_date_is_pinned_and_expired_postings_are_skipped(
    isolated_data: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("APPLYGUARD_TODAY", raising=False)
    assert core_tools.triage_all_postings(isolated_data)["top_recommendation"] == "JOB-201"

    # After every deadline, nothing may be recommended (previously expired JOB-201 stayed #1).
    monkeypatch.setenv("APPLYGUARD_TODAY", "2027-01-15")
    res = core_tools.triage_all_postings(isolated_data)
    assert res["actionable_count"] == 0 and res["top_recommendation"] is None
    # Expiry wins over HOLD reasons too (intern preference, history conflict)
    for pid in ("JOB-201", "JOB-203", "JOB-206"):
        assert core_tools.evaluate_posting(pid, isolated_data)["category"] == "EXPIRED"


def test_deterministic_runner_ignores_env_date_and_modified_ui_state(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.path.insert(0, str(ROOT))
    import json

    import run_demo_scenarios

    # A dirty data/ (UI left allow_intern=true) and a later date must not change the benchmark.
    dirty = tmp_path / "dirty_data"
    shutil.copytree(core_tools.DATA_DIR, dirty)
    core_tools.update_preference("allow_intern", True, dirty)
    monkeypatch.setattr(core_tools, "DATA_DIR", dirty)
    monkeypatch.setenv("APPLYGUARD_TODAY", "2027-01-15")

    records = run_demo_scenarios.run_deterministic(tmp_path / "runs")
    metrics = json.loads((tmp_path / "runs" / "evaluation_metrics.json").read_text(encoding="utf-8"))
    assert len(records) == 10 and metrics["scenarios_passed"] == 10
    assert metrics["actionable_postings"] == 2 and metrics["false_intervention_rate_pct"] == 0.0
    assert metrics["guard_catch_rate_pct"] == 100.0
    assert __import__("os").environ["APPLYGUARD_TODAY"] == "2027-01-15"  # restored


def test_update_preference_rejects_wrong_value_types(isolated_data: pathlib.Path) -> None:
    assert core_tools.update_preference("min_salary_manwon", "높음", isolated_data)["ok"] is False
    assert core_tools.update_preference("allow_intern", 1, isolated_data)["ok"] is False
    assert core_tools.update_preference("min_salary_manwon", True, isolated_data)["ok"] is False
    assert core_tools.update_preference("excluded_companies", [1], isolated_data)["ok"] is False
    assert core_tools.update_preference("min_jobplanet_rating", 7000, isolated_data)["ok"] is False
    assert core_tools.update_preference("min_salary_manwon", float("inf"), isolated_data)["ok"] is False
    assert core_tools.update_preference("min_jobplanet_rating", float("nan"), isolated_data)["ok"] is False
    assert core_tools.update_preference("min_jobplanet_rating", 3, isolated_data)["ok"] is True
    # Evaluation must still work after rejected writes
    assert core_tools.triage_all_postings(isolated_data)["total_postings"] == 7


def test_reset_demo_state_restores_baseline(isolated_data: pathlib.Path) -> None:
    core_tools.apply_user_decision("JOB-201", "APPROVE", "", isolated_data)
    core_tools.update_preference("allow_intern", True, isolated_data)
    core_tools.reset_demo_state(isolated_data)
    assert core_tools.load_ledger(isolated_data) == core_tools.DEFAULT_LEDGER
    assert core_tools.load_preferences(isolated_data) == core_tools.DEFAULT_PREFERENCES


# --- Rules ported from the real job-application workflow (job-apply CLAUDE.md / ledger.py / check_claims.py) ---


def _add_posting(data_dir: pathlib.Path, **overrides: object) -> None:
    import json

    path = data_dir / "sample_postings.json"
    postings = json.loads(path.read_text(encoding="utf-8"))
    base = dict(next(p for p in postings if p["posting_id"] == "JOB-201"))
    base.update(overrides)
    postings.append(base)
    path.write_text(json.dumps(postings, ensure_ascii=False), encoding="utf-8")


def test_same_company_different_role_is_a_separate_posting(isolated_data: pathlib.Path) -> None:
    # AlphaCloud already has an APPLIED entry for "웹 프론트엔드 신입"
    _add_posting(isolated_data, posting_id="JOB-301", company="AlphaCloud", role="AI 서비스 개발자", special_instructions=[])
    _add_posting(isolated_data, posting_id="JOB-302", company="AlphaCloud", role="웹 프론트엔드 신입", special_instructions=[])
    other_role = core_tools.evaluate_posting("JOB-301", isolated_data)
    assert other_role["action"] == "PENDING_APPROVAL"
    assert any("동일 기업 다른 직무 이력" in c for c in other_role["cautions"])
    same_role = core_tools.evaluate_posting("JOB-302", isolated_data)
    assert same_role["action"] == "SILENT_SKIP" and same_role["category"] == "DUPLICATE"


def test_low_required_skill_match_stays_silent(isolated_data: pathlib.Path) -> None:
    _add_posting(isolated_data, posting_id="JOB-303", company="GoShop", required_skills=["Go", "Kubernetes", "React"])
    ev = core_tools.evaluate_posting("JOB-303", isolated_data)
    assert ev["action"] == "SILENT_SKIP" and ev["category"] == "LOW_FIT"


def test_check_claims_port_blocks_unverified_numbers_tech_ids_and_ai_tone(isolated_data: pathlib.Path) -> None:
    pack = core_tools.draft_application_pack("JOB-201", isolated_data)
    assert pack["verification"]["passed"] is True  # template draft only uses verified facts
    assert "하고자" not in pack["draft_intro"]

    opening = pack["draft_intro"].split("\n")[0]
    tampered = (
        opening + " BorderlessMap에서 Kubernetes로 팀원 4명과 1만 건을 처리했고 JOB-205 경험으로 혁신적 시너지를 내고자 합니다."
    )
    ver = core_tools.verify_draft_claims("JOB-201", tampered, isolated_data)
    joined = " ".join(ver["issues"])
    assert "미검증 기술명 감지: 'Kubernetes'" in joined
    assert "미검증 수치 감지: '4명'" in joined and "미검증 수치 감지: '1만 건'" in joined
    assert "다른 공고 ID 잔류 감지: 'JOB-205'" in joined
    assert "'혁신적'" in joined and "'시너지'" in joined and "'고자 합니다'" in joined

    # substring traps: "Java" ⊂ "JavaScript", "2개" ⊂ "52개" must still be flagged; real facts must pass
    ver = core_tools.verify_draft_claims("JOB-201", opening + " Java로 장소 2개를 만들었습니다.", isolated_data)
    joined = " ".join(ver["issues"])
    assert "미검증 기술명 감지: 'Java'" in joined and "미검증 수치 감지: '2개'" in joined
    ver = core_tools.verify_draft_claims("JOB-201", opening + " Next.js로 장소 52개, 6개 언어를 구현했습니다.", isolated_data)
    assert not any("미검증" in i for i in ver["issues"])


def test_claim_check_korean_names_honest_gaps_and_loopholes(isolated_data: pathlib.Path) -> None:
    opening = core_tools.draft_application_pack("JOB-201", isolated_data)["draft_intro"].split("\n")[0]
    base = opening + " BorderlessMap에서 다국어 6개 언어를 구현했습니다. "

    def check(extra: str) -> dict:
        return core_tools.verify_draft_claims("JOB-201", base + extra, isolated_data)

    # Korean spelling of an unowned stack is caught; owned stacks in Korean pass ("자바스크립트" is not "자바")
    assert "미검증 기술명 감지: '쿠버네티스'" in " ".join(check("쿠버네티스로 서버를 운영했습니다.")["issues"])
    assert "미검증 기술명 감지: '자바'" in " ".join(check("자바로 백엔드를 만들었습니다.")["issues"])
    owned = check("리액트와 타입스크립트, 자바스크립트로 화면을 만들었습니다.")
    assert owned["passed"] is True, owned["issues"]

    # Honest gap disclosure is not a claim: passes with a non-blocking warning
    for honest in ("Kubernetes는 아직 학습 중입니다.", "쿠버네티스는 실무 경험이 없어 공부하고 있습니다.",
                   "Spring Boot는 다뤄 본 적이 없어 학습 중입니다."):
        res = check(honest)
        assert res["passed"] is True, (honest, res["issues"])
        assert res["warnings"], honest

    # Loopholes: a disclosure cue next to a real claim, a number, or "in operation" is still blocked
    for sneaky in ("Kubernetes 경험은 없지만 Kubernetes로 서비스를 운영했습니다.",
                   "Kubernetes는 학습 중이지만 능숙합니다.",
                   "Kubernetes는 학습 중이고 3개 클러스터를 운영 중입니다.",
                   "Kubernetes는 학습 중입니다. Kubernetes로 배포했습니다."):
        assert check(sneaky)["passed"] is False, sneaky

    # ASCII keywords match whole words only: "community" is not "Unity"
    assert check("community 활동을 했습니다.")["checks"]["no_missing_qualifications"] is True


def test_claim_check_qa2_regressions(isolated_data: pathlib.Path) -> None:
    opening = core_tools.draft_application_pack("JOB-201", isolated_data)["draft_intro"].split("\n")[0]
    base = opening + " BorderlessMap에서 다국어 6개 언어를 구현했습니다. "

    def check(extra: str) -> dict:
        return core_tools.verify_draft_claims("JOB-201", base + extra, isolated_data)

    # Bypasses that must be blocked
    for sneaky in (
        "실무에서 6개월간 개발했습니다.",  # "6개월" is not "6개"
        "Kubernetes는 학습 중입니다. 쿠버네티스로 서비스를 운영했습니다.",  # one honest spelling can't cover the other
        "정보처리기사를 취득했고 파이썬은 학습 중입니다.",  # the cue belongs to 파이썬's clause only
        "응답 시간을 ５０％ 줄였습니다.",  # full-width digits
        "쿠버 네티스로 배포했습니다.",  # spaced Korean alias
        "실무 경력 삼 년 동안 일했습니다.",  # Korean numerals
        "팀원 세 명과 협업했습니다.",
        "iOS 앱을 개발했습니다.",
    ):
        assert check(sneaky)["passed"] is False, sneaky

    # Honest, fact-only sentences that must pass
    for fine in (
        "Kubernetes를 사용한 경험은 없지만 React로 BorderlessMap을 개발했습니다.",
        "BorderlessMap에서 6개 언어와 52곳을 지원했습니다.",
        "JOB-201 공고에 지원합니다.",
        "TS와 Next.js로 화면을 만들었습니다.",
        "규모도 커졌습니다.",  # "도 커" is not 도커
    ):
        res = check(fine)
        assert res["passed"] is True, (fine, res["issues"])


def test_aliased_required_skill_and_low_fit_matched_required(isolated_data: pathlib.Path) -> None:
    _add_posting(isolated_data, posting_id="JOB-304", company="AliasCo", required_skills=["React", "TS", "Next.js"])
    pack = core_tools.draft_application_pack("JOB-304", isolated_data)
    assert pack["status"] == "PENDING_APPROVAL" and pack["verification"]["passed"] is True, pack["verification"]["issues"]

    _add_posting(isolated_data, posting_id="JOB-305", company="RustCo", required_skills=["React", "Python", "Rust"])
    ev = core_tools.evaluate_posting("JOB-305", isolated_data)
    assert ev["category"] == "LOW_FIT" and ev["matched_required"] == ["React"]


def test_ledger_evidence_is_never_overwritten(isolated_data: pathlib.Path) -> None:
    before = core_tools.load_ledger(isolated_data)
    for pid, decision in (("JOB-101", "APPROVE"), ("JOB-101", "REJECT"), ("JOB-103", "APPROVE")):
        assert core_tools.apply_user_decision(pid, decision, "", isolated_data)["ok"] is False
    # Approving a posting that is not pending approval (excluded company) is refused too
    assert core_tools.apply_user_decision("JOB-205", "APPROVE", "", isolated_data)["ok"] is False
    assert core_tools.load_ledger(isolated_data) == before


def test_claim_check_qa3_regressions_and_approve_gate(isolated_data: pathlib.Path) -> None:
    draft = core_tools.draft_application_pack("JOB-201", isolated_data)["draft_intro"]

    # Bypasses: each must fail verification AND be refused at approval time without touching the ledger
    before = core_tools.load_ledger(isolated_data)
    for sneaky in (
        "JOB-202에 지원합니다.",  # Korean particle right after another posting's ID
        "실무 경력은 삼 년입니다.",  # particle between career word and Korean numeral
        "OPIc은 학습 중입니다. 오픽에 합격했습니다.",  # every alias mention must be a disclosure
        "정보처리기사는 학습 중입니다. 정보처리기사 자격증을 보유하고 있습니다.",
        "Kubernetes는 학습 중입니다. Kubernetes 기반으로 서비스를 운영해 왔습니다.",
        "Kubernetes는 학습 중입니다. Kubernetes 기반 서비스입니다.",  # a later mention without its own disclosure
        "Kubernetes는 학습 중이고 클러스터를 운영 중입니다.",  # unverified object keeps the subject
    ):
        text = draft + " " + sneaky
        assert core_tools.verify_draft_claims("JOB-201", text, isolated_data)["passed"] is False, sneaky
        assert core_tools.apply_user_decision("JOB-201", "APPROVE", "", isolated_data, draft_text=text)["ok"] is False
    assert core_tools.load_ledger(isolated_data) == before

    # Honest / fact-only sentences that must pass
    for fine in (
        "BorderlessMap에서 여섯 개 언어를 지원했습니다.",  # Korean numeral equal to the verified 6개
        "Kubernetes 경험은 없지만 요청 제한을 구현했습니다.",  # verified object starts a new topic
        "Kubernetes 경험은 없지만 API 프록시를 구현했습니다.",
    ):
        res = core_tools.verify_draft_claims("JOB-201", draft + " " + fine, isolated_data)
        assert res["passed"] is True, (fine, res["issues"])
    assert core_tools.verify_draft_claims("JOB-201", draft + " 여덟 개 언어를 지원했습니다.", isolated_data)["passed"] is False


def test_false_claims_are_blocked_and_common_honest_sentences_pass(isolated_data: pathlib.Path) -> None:
    draft = core_tools.draft_application_pack("JOB-201", isolated_data)["draft_intro"]
    for claim in (
        "매출 300퍼센트를 달성했습니다.", "매출 300 프로를 달성했습니다.", "매출을 300 만큼 키웠습니다.", "매출 삼백 퍼센트를 달성했습니다.",
        "매출을 삼백 배로 키웠습니다.", "사용자 만 명이 썼습니다.", "매출 3천만원을 냈습니다.", "장소 52퍼센트를 줄였습니다.",
        "매출 6백%를 달성했습니다.", "매출을 6 키웠습니다.", "삼 년간 실무를 했습니다.",
        "팀원 열두 명을 이끌었습니다.", "백만 다운로드를 넘겼습니다.", "매출 삼억 원을 달성했습니다.",
        # a plan after the claim must not hide the claim
        "인턴 경험이 있고, 입사 후 빠르게 적응하겠습니다.", "인턴 경험이 있으며, 이를 바탕으로 기여하겠습니다.",
        "인턴 경험을 바탕으로 기여하겠습니다.", "실무 경험을 살려 기여하겠습니다.", "인턴으로 일한 경험이 있고 앞으로도 성장하겠습니다.",
        "스타트업에서 일한 경험이 있습니다.", "근무하며 많이 배웠습니다.",
        "실무 경력은 일 년입니다.", "저는 일 년의 실무 경험이 있습니다.", "실무 경력 일 년이 있습니다.", "수년간 실무 경험을 쌓았습니다.",
        "실무 경력 3년으로 기여하겠습니다.", "3년 안에 매출을 키웠고 앞으로도 하겠습니다.", "입사 후 3개월 동안 매출 300%를 만들겠습니다.",
        "2026년 11월부터 입사 가능합니다.", "2026년 12월에 사용자 12명을 모았습니다.",
        "두 달 동안 인턴으로 근무했습니다.", "한 달간 인턴으로 근무했습니다.", "인턴으로 반년 근무했습니다.", "인턴으로 6달간 일했습니다.", "세 달 동안 회사에서 일했습니다.",
        "석 달간 실무를 했습니다.", "몇 년간 개발했습니다.", "수개월 동안 운영했습니다.", "6주간 인턴으로 일했습니다.", "두 주 동안 실무에 참여했습니다.",
        "스타트업에서 근무했습니다.", "인턴 경험이 있습니다.", "실무 경험을 쌓았습니다.", "현업 경력을 보유하고 있습니다.", "입사 후 3년의 실무 경험으로 기여하겠습니다.",
        "입사 후 경력 3년으로 기여하겠습니다.", "3년간 쌓은 노하우로 기여하겠습니다.", "입사 후 3년간 쌓은 노하우로 기여하겠습니다.", "경력 2년으로 기여할 예정입니다.",
        "실무 경력 2년이 있습니다.", "실무 경력 2년은 없지만 실무 경력 3년이 있습니다.", "2년 경력은 없지만 매출 300%를 달성했습니다.",
        "입사 후에는 3개월 동안 매출 300%를 만들겠습니다.", "사용자 5천 명을 모았습니다.", "2025년 12월부터 근무 가능합니다.", "공모전에서 1등을 했습니다.",
        "학점은 4.3입니다.", "응답 속도를 2배 개선했습니다.", "팀원 5명과 협업했습니다.", "열흘 만에 300명이 가입했습니다.", "정규직으로 일했습니다.",
        "하루 1만 명이 쓰는 서비스를 만들었습니다.",
        "실무 경험이 있어 빠르게 적응하겠습니다.", "인턴 경험이 있어 빠르게 적응하겠습니다.", "실무 경험이 있어서 빠르게 적응하겠습니다.", "실무 경험이 있는 개발자입니다.",
        "실무 경험 있습니다.", "실무 경험이 많습니다.", "현업 경험이 풍부합니다.", "인턴 경험 덕분에 빠르게 적응하겠습니다.", "인턴 경험에서 배운 점으로 기여하겠습니다.",
        "인턴 경험을 통해 배운 점을 살리겠습니다.", "인턴 경험을 통해 성장했습니다.", "인턴 시절 배운 협업 방식으로 기여하겠습니다.", "인턴을 마치고 지원합니다.",
        "인턴으로 일한 적이 있어 익숙합니다.", "스타트업에서 일한 경험을 살려 기여하겠습니다.", "근무하면서 배운 점을 바탕으로 기여하겠습니다.", "근무한 적이 있습니다.",
        "근무 경험을 바탕으로 기여하겠습니다.", "직장 경험이 있으니 믿고 맡겨 주세요.", "경력자입니다.", "실무 경험도 갖췄습니다.", "실무 경험을 갖춘 신입입니다.",
        "실무 경험을 쌓아 왔습니다.", "실무 경험을 쌓은 만큼 기여하겠습니다.", "인턴 경험이 있기에 자신 있습니다.", "인턴 경험으로 협업을 익혔습니다.", "회사 경험이 있습니다.",
        "공모전에서 대상을 받았습니다.", "해커톤에서 우승했습니다.", "교내 대회에서 수상한 경험이 있습니다.", "최우수상을 수상했습니다.", "수상 경력이 있습니다.",
        "데이터 자격증을 취득했습니다.", "관련 자격증을 보유하고 있습니다.", "개발 자격증이 있어 자신 있습니다.", "부트캠프를 수료했습니다.", "부트캠프 수료 후 지원합니다.",
        "장려상을 탔습니다.",
    ):
        text = f"{draft}\n{claim}"
        assert not core_tools.verify_draft_claims("JOB-201", text, isolated_data)["passed"], claim
        assert not core_tools.apply_user_decision("JOB-201", "APPROVE", "", isolated_data, draft_text=text)["ok"], claim
    assert all(e["posting_id"] != "JOB-201" for e in core_tools.load_ledger(isolated_data)["entries"])
    for honest in (
        "1. 이 프로젝트는 혼자 기획했습니다.", "이 배포 과정을 자동화했습니다.", "장소 52곳을 다뤘습니다.", "충돌(409)을 처리했습니다.",
        "여섯 개 언어를 지원합니다.", "2027년 2월 졸업 예정입니다.", "두 해결 방법을 비교했습니다.",
        "팀 프로젝트에서 함께 일한 경험이 있습니다.", "프로젝트 경험이 있고, 입사 후 빠르게 적응하겠습니다.",
        "실무 경험을 통해 성장하고 싶습니다.", "프로젝트 경험을 바탕으로 기여하겠습니다.", "인턴 경험은 없지만 빠르게 적응하겠습니다.",
        # the verified start month, plans after joining, and an honest lack of experience
        "2026년 12월부터 입사 가능합니다.", "2026-12부터 근무 가능합니다.", "입사 후 3개월 동안 제품을 익히겠습니다.",
        "입사 후 30일 안에 개발 환경을 익히겠습니다.", "실무 경력 1년은 없지만 프로젝트로 배웠습니다.",
        "입사 후에는 3개월 동안 제품을 익히겠습니다.", "입사 후 3개월 동안 제품을 익힐 예정입니다.", "실무 경력 2년은 없지만 프로젝트로 경험을 쌓았습니다.",
        "2년의 실무 경험은 없습니다.", "경력 2년 이상은 아니지만 빠르게 배웁니다.", "경력 2년에 못 미치지만 프로젝트로 채웠습니다.", "입사 후 3개월 동안 실무를 익히겠습니다.",
        "입사 후 첫 3개월은 제품을 이해하고, 6개월 안에 기능 하나를 맡겠습니다.", "입사 후 반년 안에 혼자 배포할 수 있는 개발자가 되겠습니다.",
        "입사 후 한 달 안에 코드 구조를 파악하겠습니다.", "입사 1년 차에는 팀에서 믿고 맡기는 개발자가 되고 싶습니다.", "5년 후에는 서비스를 이끄는 개발자가 되고 싶습니다.",
        "3년 뒤 목표는 풀스택 개발자입니다.", "매주 1회 회고를 공유하겠습니다.", "저의 강점은 3가지입니다.", "저의 강점은 세 가지입니다.",
        "3학년 때 처음 개발을 시작했습니다.", "4년제 대학에서 컴퓨터공학을 배웠습니다.", "첫 번째 프로젝트는 BorderlessMap입니다.",
        "2번째 프로젝트는 ClipToBlog입니다.", "1인 개발로 진행했습니다.", "혼자서 기획부터 배포까지 했습니다.", "실무 경험은 아직 없지만 빠르게 배우겠습니다.",
        "인턴 경험은 없습니다.", "실무 경험을 쌓고 싶습니다.", "실무 경험이 있는 선배에게 배웠습니다.", "한 가지 문제를 끝까지 파고듭니다.", "한 주제를 깊게 공부했습니다.",
        "두 주제를 비교했습니다.", "이 서비스는 다국어를 지원합니다.", "사용자 입장에서 생각합니다.", "귀사의 제품을 매일 사용하고 있습니다.", "한 번에 하나씩 해결했습니다.",
        "몇 번의 시행착오를 거쳤습니다.", "여러 해결 방법을 비교했습니다.", "달성하기 어려운 목표도 나눠서 해결했습니다.", "주도적으로 일했습니다.",
        "팀 프로젝트에서 함께 일했습니다.", "장소 52개와 6개 언어를 다뤘습니다.", "일주일 안에 답변드리겠습니다.", "수많은 자료를 정리했습니다.", "수주 업무를 이해합니다.",
        "만약 문제가 생기면 먼저 알리겠습니다.", "천천히 읽고 정확히 답합니다.", "이 년도 표기를 통일했습니다.", "저는 일을 미루지 않습니다.", "백엔드도 배우고 싶습니다.",
        "배포 자동화를 구현했습니다.", "개발자로 근무하고 싶습니다.", "NovaWeb Labs에서 근무하며 성장하고 싶습니다.", "귀사에서 인턴으로 일하며 배우고 싶습니다.",
        "실무 경험은 없지만 빠르게 적응하겠습니다.", "실무 경험이 없어 프로젝트로 채웠습니다.", "실무 경험은 아직 부족하지만 꾸준히 배우겠습니다.",
        "실무 경험이 많지 않지만 빠르게 배웁니다.", "실무 경험을 쌓으며 성장하겠습니다.", "실무 경험을 얻고 싶습니다.", "인턴 경험을 통해 배우고 싶습니다.",
        "실무 경험이 많은 선배에게 배우고 싶습니다.", "실무 경험은 프로젝트로 대신했습니다.", "실무 경험에 가까운 프로젝트를 만들었습니다.", "실무 경험이 중요하다고 생각합니다.",
        "경력자는 아니지만 꾸준히 만들었습니다.", "인턴으로 일하며 배우고 싶습니다.", "인턴으로 일한 경험은 없습니다.", "프로젝트 경험이 있어 빠르게 적응하겠습니다.",
        "회사에서 쓰는 도구를 익혔습니다.", "개발 경험을 꾸준히 쌓았습니다.", "배포 경험이 있습니다.", "협업 경험이 있습니다.", "귀사의 서비스를 경험했습니다.",
        "인턴을 마치면 정규직으로 함께하고 싶습니다.", "근무하며 성장하고 싶습니다.", "근무 환경이 마음에 들어 지원했습니다.", "회사의 방향에 공감합니다.",
        "실무에서 바로 쓰는 코드를 쓰고 싶습니다.", "현업 개발자의 글을 읽으며 배웠습니다.", "실무 경력 1년은 없지만 배우겠습니다.",
        "수상 경력은 없지만 꾸준히 만들었습니다.", "자격증은 없지만 프로젝트로 보여 드리겠습니다.", "자격증을 취득하고 싶습니다.", "다양한 사용자를 대상으로 테스트했습니다.",
        "입사 후 자격증 취득을 목표로 하겠습니다.", "대상을 정하고 기능을 줄였습니다.", "부트캠프 없이 혼자 배웠습니다.", "해커톤에 참가하고 싶습니다.",
        "우승보다 완성을 중요하게 생각합니다.", "동상이몽을 줄이려고 문서를 썼습니다.",
    ):
        result = core_tools.verify_draft_claims("JOB-201", f"{draft}\n{honest}", isolated_data)
        assert result["passed"], (honest, result["issues"])
