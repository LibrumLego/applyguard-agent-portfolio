"""Deterministic, auditable tools used by the ApplyGuard Deep Agent.

Incorporates real-world job-hunting guardrails and adaptive personalization:
- Duplicate & conflicting-history protection (APPLIED / REJECTED_BY_COMPANY / CONFLICT_UNVERIFIED)
- Skill alias normalization + explainable 0~100 Fit Score & batch priority triage
- Personalization filters (min salary, undisclosed-salary hold, min Jobplanet rating, allow_intern, excluded companies)
- Special posting instructions surfaced at the top of approval requests & HITL interrupts
- Fact-grounded draft generation + 6-layer automated claim/hallucination/cross-company verification
- Adaptive preference learning suggestions extracted from user rejections
- Explicit human approval/rejection gate before any ledger or preference write
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
import pathlib
import re
import unicodedata
from typing import Any

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"

# Sample postings are dated around this day; pinning it keeps demo results identical whenever reviewers run it.
# Set APPLYGUARD_TODAY=today for the real calendar date, or YYYY-MM-DD for any other reference day.
DEMO_REFERENCE_DATE = "2026-12-17"

# Baseline demo snapshots: used by the UI reset button and checked by the submission packager.
DEFAULT_PREFERENCES: dict[str, Any] = {
    "preferred_regions": ["서울", "경기"],
    "min_salary_manwon": 3000,
    "require_disclosed_salary": False,
    "min_jobplanet_rating": 2.8,
    "allow_intern": False,
    "max_required_experience_years": 1,
    "excluded_companies": ["ExclusionCorp"],
    "target_roles": ["프론트엔드", "풀스택", "AI 서비스", "AI 제품", "AI FDE", "업무 자동화"],
    "forbidden_phrases": [
        "바로 근무 가능합니다", "최고의", "완벽한", "압도적인", "출시하여 운영",
        # AI-tone / abstract phrases from the real application guideline (문안_가이드라인 · check_claims)
        "시너지", "혁신적", "획기적", "탁월", "일원화", "고자 합니다", "열정을 바탕으로",
        "최선을 다하겠습니다", "열심히 하겠습니다", "귀사의 비전",
    ],
    "require_approval_for_external_actions": True,
    "min_required_match_ratio": 0.5,
}

# Plain-language names for ledger statuses (codes stay in data and logs).
LEDGER_STATUS_LABELS = {
    "APPLIED": "지원 완료",
    "REJECTED_BY_COMPANY": "불합격",
    "CONFLICT_UNVERIFIED": "기록 충돌 (확인 필요)",
    "PREPARED": "지원 준비",
    "USER_REJECTED": "내가 거절",
}

DEFAULT_LEDGER: dict[str, Any] = {
    "entries": [
        {
            "posting_id": "JOB-101",
            "company": "AlphaCloud",
            "role": "웹 프론트엔드 신입",
            "status": "APPLIED",
            "updated_at": "2026-12-01",
            "note": "이미 지원 완료 및 서류 결과 대기 중",
        },
        {
            "posting_id": "JOB-102",
            "company": "BetaWorks",
            "role": "AI 서비스 주니어 개발자",
            "status": "REJECTED_BY_COMPANY",
            "updated_at": "2026-11-25",
            "note": "동일 직무 서류 불합격 이력 있음",
        },
        {
            "posting_id": "JOB-103",
            "company": "HealthWalk Labs",
            "role": "프론트엔드 전환형 인턴",
            "status": "CONFLICT_UNVERIFIED",
            "updated_at": "2026-11-18",
            "note": "플랫폼 기록은 미제출, 메일 기록은 제출 성공",
        },
    ]
}


# Numeric preference ranges (match the UI controls so a stored value can never break the app).
PREFERENCE_BOUNDS: dict[str, tuple[float, float]] = {
    "min_salary_manwon": (2400, 6000),
    "min_jobplanet_rating": (1.5, 4.5),
    "max_required_experience_years": (0, 30),
    "min_required_match_ratio": (0, 1),
}


def reference_today() -> dt.date:
    """Return the evaluation reference date (pinned demo date unless APPLYGUARD_TODAY overrides it)."""
    raw = os.getenv("APPLYGUARD_TODAY", DEMO_REFERENCE_DATE).strip()
    return dt.date.today() if raw.lower() == "today" else dt.date.fromisoformat(raw)


def reset_demo_state(data_dir: pathlib.Path | None = None) -> None:
    """Restore preferences.json and ledger.json to the baseline demo snapshot."""
    _write_json(get_data_dir(data_dir) / "preferences.json", copy.deepcopy(DEFAULT_PREFERENCES))
    _write_json(get_data_dir(data_dir) / "ledger.json", copy.deepcopy(DEFAULT_LEDGER))

SKILL_ALIASES: dict[str, str] = {
    "reactjs": "react",
    "react.js": "react",
    "nextjs": "next.js",
    "next": "next.js",
    "ts": "typescript",
    "js": "javascript",
    "nodejs": "node.js",
    "node": "node.js",
    "tailwind": "tailwind css",
    "tailwindcss": "tailwind css",
    "openai": "openai api",
    "github action": "github actions",
    "spring": "java/spring",
    "spring boot": "java/spring",
    "springboot": "java/spring",
    "java": "java/spring",
    "unity": "unity/c#",
    "c#": "unity/c#",
    "opic": "영어회화 성적(opic/토익스피킹)",
    "토익스피킹": "영어회화 성적(opic/토익스피킹)",
}

# Missing-qualification keyword expansions for alias-aware hallucination detection
MISSING_QUAL_KEYWORDS: dict[str, list[str]] = {
    "Java/Spring": ["java/spring", "spring boot", "springboot", "스프링 부트", "스프링부트"],
    "Unity/C#": ["unity/c#", "unity", "유니티", "c#"],
    "영어회화 성적(OPIc/토익스피킹)": ["opic", "오픽", "토익스피킹", "toeic speaking"],
    "정보처리기사": ["정보처리기사"],
    "실무 경력 2년 이상": ["실무 경력 2년", "실무 2년", "경력 2년"],
}

# Ported from the real job-apply check_claims.py: every number+unit and English tech name in a draft
# must already exist in the verified profile (or be the target company/role itself).
# Longer units first: "6개월" must not be read as "6개".
CLAIM_NUMBER_RE = re.compile(r"\d[\d,.]*\s?[십백천만억]*\s?(?:개월|시간|단계|개|곳|인|명|건|%|년|회|분|배|점|종|달(?!러|성|리|라)|주(?=간|차|동안|일|만|의|[\s.,]|$)|일(?=간|차|\s?동안|\s?만에))")
# Numbers written as Korean words ("세 명", "일 년의 실무 경험", "경력은 삼 년").
KOREAN_NUMBER_CLAIM_RE = re.compile(
    r"(?<![가-힣])(?P<native>한(?=\s?(?:해|달|주))|두|세|네|석|넉|다섯|여섯|일곱|여덟|아홉|열(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉)?|스무|서른|마흔|쉰|수십|수백|수천|수만)\s?(?P<nunit>개월|개|곳|명|건|배|팀|해(?!결|석|당|외|커|보|설|법|답|야|도)|달(?!러|성|리|라)|주(?=간|차|동안|일|만|의|[\s.,]|$))|"
    r"(?:(?<![가-힣])|(?:경력|실무|근무|개발)(?:은|는|이|가|을|도|만|으로)?\s*)(?P<sino>[일이삼사오육칠팔구십]+|두|세|네|다섯)\s?(?P<sunit>년(?!도|생)|개월)"
)
# Compared as digits so "여섯 개 언어" matches the verified "6개 언어"; 수십/수백 have no exact value and stay unverified.
KOREAN_NUMERAL_DIGITS = {
    "두": "2", "세": "3", "네": "4", "석": "3", "넉": "4", "다섯": "5", "여섯": "6", "일곱": "7", "여덟": "8", "아홉": "9", "열": "10", "스무": "20",
    "한": "1", "일": "1", "이": "2", "삼": "3", "사": "4", "오": "5", "육": "6", "칠": "7", "팔": "8", "구": "9", "십": "10",
}
# "300퍼센트" / "300 프로" are "300%"; "3 프로젝트" is not a percentage.
PERCENT_WORD_RE = re.compile(r"(?<=\d)\s?(?:퍼센트|프로(?!젝|그|덕|필|세|토|모|파))")
# "삼백 퍼센트", "삼백 배", "만 명": spelled-out results have no digit form in the profile, so they always need checking.
KOREAN_RESULT_RE = re.compile(
    r"[일이삼사오육칠팔구십백천만]+\s?퍼센트|(?<![가-힣])반\s?년|(?<![가-힣])다년간|(?<![가-힣])(?:수|몇|여러)\s?(?:년|개월|달(?!러|성|리|라)|해(?!결|석|당|외|커|보|설|법|답|야|도))|"
    r"(?<![가-힣])[일이삼사오육칠팔구]*[십백천]만|(?<![가-힣])[수일이삼사오육칠팔구십백천만]+억|"
    r"(?<![가-힣])[일이삼사오육칠팔구]*[십백천만][일이삼사오육칠팔구십백천만]*\s?(?:%|프로(?!젝|그|덕|필|세|토|모|파)|배(?!포|우|치|달|열|경|송)|명|건)"
)
# Any other digits, whatever the unit ("매출 300 달성", "3천만원"); list ordinals ("1. ") are not claims.
BARE_NUMBER_RE = re.compile(r"\d[\d,.]*[십백천만억]*")
LIST_ORDINAL_RE = re.compile(r"(?m)^\s*\d{1,2}[.)]\s")
NUMBER_UNIT_SYNONYMS = {"곳": "개", "해": "년", "달": "개월"}  # "장소 52곳" is the same fact as "장소 52개"
# Periods that are not claims about the past: plans after joining and an admitted lack of experience.
_PERIOD = r"(?:(?:\d+|[일이삼사오육칠팔구십]+|한|두|세|네|석|넉|다섯|여섯|몇)\s?(?:개월|년|달|주|일)|반\s?년)"
# ...but "경력 3년", "3년의 실무 경험" and "3년간 쌓은" stay claims even inside a plan.
_PLAN_PERIOD = (
    r"(?<!경력)(?<!실무)(?<!근무)(?<!인턴)(?<!경력 )(?<!실무 )(?<!근무 )(?<!인턴 )(?<!경력[은이을] )(?<!경험[은이을] )(?<![가-힣\d])"
    + _PERIOD
    + r"(?!\d|(?:간|동안)?의\s?(?:실무|경력|경험|인턴)|\s?(?:경력|경험|인턴|실무\s?경)|(?:간|\s?동안)?\s?(?:쌓은|해\s?온|다진|일한|근무한|배운|익힌))"
)
JOIN_CUE_RE = re.compile(rf"입사\s?(?:이?후|하면|한\s?(?:후|뒤)|뒤)|입사(?=\s?{_PERIOD})")
PLAN_AFTER_JOIN_RE = re.compile(_PLAN_PERIOD)
PLAN_LATER_RE = re.compile(_PLAN_PERIOD + r"\s?(?:후|뒤|안에|이내)|(?:매일|매주|매달|매월|하루에?|일주일에|한 달에)\s?\d+\s?(?:시간|분|번|회|개|권)")
PLAN_CUE_RE = re.compile(r"겠습|겠어|겠다|계획|목표|싶|예정|려고|고자|것입니다|할게요")
LACK_PERIOD_RE = re.compile(
    rf"(?:(?:경력|실무|근무|경험)[은는이가]?\s?{_PERIOD}|{_PERIOD}(?:\s?이상)?의?\s?(?:실무|경력|근무|인턴))"
    r"(?:\s?이상)?의?(?:\s?(?:경력자?|경험|조건))?(?:"
    r"[은는이가을를도]?\s?(?:아직\s?)?(?:없(?!지|이)|없지만|부족|채우지\s?못|충족하지\s?못|아니(?:지만|나|고|어도|라))|에\s?(?:못\s?미치|미치지\s?못|모자라))"
)
# "강점 3가지", "3학년", "4년제", "3D": counting words, not results.
COUNTING_RE = re.compile(r"\d+\s?(?:가지|번째|학년|학기|순위)|4\s?년제|(?<![\dA-Za-z])[23]D(?![A-Za-z])|코로나\s?19")
# "인턴으로 일했습니다", "근무했습니다": a job the profile does not mention.
_GAINED = r"(?:배운|얻은|익힌|쌓은|느낀|다진|맡은|깨달은|해\s?온)"
# "실무 경험", "인턴 경력" count as a claim by default, like numbers and tech names do. Not a claim: lacking it, wanting it,
# someone else having it, or a period right after it (the number checks judge that).
_NOT_OWNED = (
    r"(?:\s?" + _PERIOD + r"|(?:은|는|이|가|을|를|도)?\s?(?:아직\s?|전혀\s?|별로\s?|많이\s?|거의\s?)?(?:"
    r"없|부족|적|짧|(?:있|많|풍부하|충분하)지[는은]?\s|있진|있으면|있는\s?(?:선배|분|동료|멘토|사람|팀)|많은\s?(?:선배|분|동료|멘토)|"
    r"(?:쌓|얻|넓히|늘리|키우)(?!았|은|었|아\s?[왔온])|할\s?수|하고\s?싶|하(?:며|면서)[^.!?\n]{0,20}[싶겠]|"
    r"통해\s?(?:(?!" + _GAINED + r")[^.!?\n]){0,25}[싶겠]|중요|필요|[^.!?\n]{0,12}(?:대신|채우|채웠|보완))|에\s?(?:가까|준하|못지)|처럼|만큼)"
)
WORK_CLAIM_RE = re.compile(
    r"(?:인턴|계약직|정규직)(?:십|생|사원)?(?:으로서|으로|로|에서|을|를)\s?[^.!?\n]{0,15}?(?:일|활동|경험|수료)(?:했|하였)|"
    r"(?:회사|스타트업|기업)에서\s?[^.!?\n]{0,10}?일(?:했|하였)|"
    r"(?:인턴|계약직|정규직|회사|스타트업|기업)(?:십|생|사원)?(?:으로서|으로|로|에서)\s?[^.!?\n]{0,10}?일한\s?(?:경험|경력|적)(?![은이도]?\s?(?:아직\s?|전혀\s?)?없)|"
    r"(?:근무|재직)(?:했|하였|한\s?[적바][이가]?\s?있)|(?:(?:인턴|계약직|정규직)(?:생|사원)?(?:으로서|으로|로)\s?일|근무|재직)하(?:며|면서)\s?" + _GAINED + r"|"
    r"인턴(?:십|\s?생활)?[을를]\s?(?:마치(?!면)|마쳤|수료|끝냈|거쳐|거쳤)|인턴(?:십)?\s?(?:시절|때|당시)|경력[자직](?:입니다|으로|로서|이며|이고)|"
    r"(?:인턴십?|실무|현업|직장|회사|근무한?|재직한?)\s?(?:경험|경력)(?!" + _NOT_OWNED + r")"
)
# Awards, certificates and courses the profile does not mention ("인상을 받았습니다" is not an award).
CREDENTIAL_CLAIM_RE = re.compile(
    r"(?:수상|입상|우승)(?:했|하였|하며|한\s?(?:경험|경력|이력|적)|\s?(?:경험|경력|이력|실적))(?![은는이가도]?\s?(?:아직\s?|전혀\s?)?없)|"
    r"(?:대상|최우수상|우수상|장려상|금상|은상|동상|특별상|(?<![가-힣])상)[을를]\s?(?:받았|받은|받아|탔|탄\s|수상)|"
    r"자격증[을를이가도]?\s?(?:취득(?:했|한|하였|해)|보유(?!하고\s?싶)|땄|딴|갖|있(?!지|으면))|"
    r"(?:부트캠프|교육\s?과정|국비\s?교육|아카데미)[을를]?\s?(?:수료|이수|마치(?!면)|마쳤|거쳐|거쳤)"
)
VERIFIABLE_WORDS = ("인턴", "근무", "재직", "계약직", "정규직", "수상", "입상", "우승", "자격증", "부트캠프", "교육", "아카데미")
# "근무하며" is a claim in "근무하며 배웠습니다" but a wish in "근무하며 배우고 싶습니다".
WORK_ONGOING_RE = re.compile(r"(?:(?:인턴|계약직|정규직)(?:십|생|사원)?(?:으로서|으로|로)\s?(?:일|활동)|근무|재직)(?:하며|하면서)")
START_CUE_RE = re.compile(r"(?:입사|근무|출근|합류)(?:가|는|은)?\s?(?:가능|할\s?수\s?있)")
TECH_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9.+#-]*")
GENERIC_TECH_WORDS = {"ai", "api", "ci", "ui", "app", "web", "git", "rest", "url"}
# ASCII-only edges: Korean particles are \w in Python, so "JOB-202에" has no \b after the digits.
POSTING_ID_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,}-\d+(?![0-9])")

# Korean spellings of tech names → canonical English token. Matched longest-first so "자바스크립트" is consumed before "자바".
KOREAN_TECH_ALIASES = {
    "자바스크립트": "javascript", "타입스크립트": "typescript", "리액트": "react", "넥스트": "next.js",
    "노드제이에스": "node.js", "테일윈드": "tailwind", "수파베이스": "supabase", "코틀린": "kotlin",
    "깃허브": "github", "주스탠드": "zustand", "오픈ai": "openai", "자바": "java", "스프링": "spring",
    "파이썬": "python", "장고": "django", "플라스크": "flask", "쿠버네티스": "kubernetes", "도커": "docker",
    "레디스": "redis", "카프카": "kafka", "테라폼": "terraform", "플러터": "flutter", "스위프트": "swift",
    "앵귤러": "angular", "뷰제이에스": "vue.js", "텐서플로": "tensorflow", "파이토치": "pytorch",
    "몽고디비": "mongodb", "포스트그레스": "postgresql", "유니티": "unity", "언리얼": "unreal",
    "그래프큐엘": "graphql", "파이어베이스": "firebase", "엘라스틱서치": "elasticsearch", "쿠버": "kubernetes",
}
# Long aliases are also matched with spaces removed ("쿠버 네티스"); short ones are not ("규모도 커졌다" ≠ "도커").
KOREAN_ALIAS_SPACELESS_MIN_LEN = 4
# A clause that admits a gap ("Kubernetes는 아직 학습 중입니다") is a disclosure, not a claim —
# unless a clause about the same term asserts use/achievement or carries a number.
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
CLAUSE_SPLIT_RE = re.compile(r",\s*|(?:(?<=지만)|(?<=는데)|(?<=고)|(?<=며)|(?<=면서))\s+(?!있)")
GAP_CUE_RE = re.compile(
    r"(학습|공부|배우는|익히는)\s?중|(학습|공부)하고\s?있|(배우|익히)고\s?있|경험[은이]\s?없|"
    r"(경험해|다뤄|써|사용해)\s?본\s?적[이은]?\s?없|보유하지\s?않|충족하지\s?못"
)
CLAIM_VERB_RE = re.compile(
    r"(운영|구축|개발|구현|적용|도입|담당|사용|활용|배포|설계|개선|달성|처리|수행|리드|취득|합격|보유|이수|수료)(했|하였)|"
    r"(운영|개발|구축|사용|활용|담당|보유)\s?(중|하고\s?있)|(운영|개발|구축|사용|활용|담당)해\s?(왔|오고)|(다뤄|써)\s?(왔|오고)|"
    r"만들었|맡았|이끌었|능숙|숙련|전문|경험[이을]\s?(있|쌓|했)"
)
# "요청 제한을 구현했습니다": an object taken from the verified profile starts a new topic, so the claim is not
# inherited by an earlier gap-disclosed tech. Bare predicates ("능숙합니다") still inherit it.
OBJECT_NOUN_RE = re.compile(r"([가-힣]{2,})[을를](?![가-힣])")

UNVERIFIED_EXPERIENCE_RE = re.compile(
    r"(?:(?:실무|개발|현업)?\s*경력\s*[2-9]\d*\s*년|실무\s*[2-9]\d*\s*년|[2-9]\d*\s*년\s*(?:이상|차)\s*(?:경력|실무|개발))"
)
UNVERIFIED_METRIC_RE = re.compile(
    r"(?:매출액?[을를이가은는]?\s*\d+\s*%?|(?:MAU|DAU)\s*\d+\s*[만천kKmM]?|사용자\s*\d+\s*만|트래픽\s*\d+\s*배)",
    re.IGNORECASE,
)


def _has_past_tense(sentence: str) -> bool:
    """Korean past tense ends a syllable in ㅆ (했, 키웠, 왔); 겠 and 있 are the only other common ones."""
    return any("가" <= c <= "힣" and (ord(c) - ord("가")) % 28 == 20 and c not in "겠있" for c in sentence)


def _read_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: pathlib.Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def get_data_dir(custom_dir: pathlib.Path | None = None) -> pathlib.Path:
    return custom_dir if custom_dir is not None else DATA_DIR


def normalize_skill(skill: str) -> str:
    """Normalize skill strings into canonical lowercase tokens."""
    cleaned = re.sub(r"\s+", " ", skill.strip().lower())
    return SKILL_ALIASES.get(cleaned, cleaned)


def expand_skill_tokens(skills: list[str]) -> set[str]:
    """Expand compound skills (e.g. 'Git/GitHub Actions') and aliases into canonical tokens."""
    tokens: set[str] = set()
    for raw in skills:
        norm = normalize_skill(raw)
        tokens.add(norm)
        if "/" in raw:
            for part in raw.split("/"):
                if part.strip():
                    tokens.add(normalize_skill(part))
    return tokens


def load_profile(data_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Load the anonymized candidate profile and verified project facts."""
    return _read_json(get_data_dir(data_dir) / "profile.json")


def load_preferences(data_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Load the user's current personalization preferences."""
    return _read_json(get_data_dir(data_dir) / "preferences.json")


def load_ledger(data_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Load the existing application and exclusion history ledger."""
    return _read_json(get_data_dir(data_dir) / "ledger.json")


def load_postings(data_dir: pathlib.Path | None = None) -> list[dict[str, Any]]:
    """Load sample job postings."""
    return _read_json(get_data_dir(data_dir) / "sample_postings.json")


def find_posting(posting_id: str, data_dir: pathlib.Path | None = None) -> dict[str, Any] | None:
    for p in load_postings(data_dir):
        if p["posting_id"] == posting_id:
            return p
    return None


def _same_role(a: str, b: str) -> bool:
    return re.sub(r"\s+", "", a).lower() == re.sub(r"\s+", "", b).lower()


def check_duplicate(
    posting_id: str, company: str = "", data_dir: pathlib.Path | None = None, role: str = ""
) -> dict[str, Any]:
    """Check posting-ID and company history.

    Real-world rule: the same company with a different role is a separate posting, so company history only
    counts as a duplicate when the role also matches (or no role is given). Conflicting records always hold.
    """
    ledger = load_ledger(data_dir)
    entries = ledger.get("entries", [])
    related: list[dict[str, Any]] = []
    for entry in entries:
        if entry["posting_id"] == posting_id:
            return {
                "is_duplicate": True,
                "is_conflict": entry["status"] == "CONFLICT_UNVERIFIED",
                "match_type": "posting_id",
                "existing_entry": entry,
                "reason": f"이미 지원 기록에 있는 공고입니다 ({entry['posting_id']}, {LEDGER_STATUS_LABELS.get(entry['status'], entry['status'])}).",
            }
        if company and entry["company"].lower() == company.lower():
            if entry["status"] == "CONFLICT_UNVERIFIED":
                return {
                    "is_duplicate": True,
                    "is_conflict": True,
                    "match_type": "company_conflict",
                    "existing_entry": entry,
                    "reason": f"같은 회사({entry['company']})에 낸 지난 지원 기록이 서로 맞지 않아요 ({entry['note']}). 직접 확인하기 전까지 다시 지원하지 않고 보류합니다.",
                }
            if entry["status"] in {"APPLIED", "REJECTED_BY_COMPANY", "PREPARED"}:
                if role and not _same_role(entry.get("role", ""), role):
                    related.append(entry)
                    continue
                return {
                    "is_duplicate": True,
                    "is_conflict": False,
                    "match_type": "company_history",
                    "existing_entry": entry,
                    "reason": f"동일 기업·동일 직무({entry['company']} {entry.get('role', '')})에 기존 지원/탈락 이력({entry['status']})이 있습니다.",
                }
    # "No result" only means "not found in this scope", so the scope is always reported.
    return {
        "is_duplicate": False,
        "is_conflict": False,
        "match_type": None,
        "existing_entry": None,
        "related_entries": related,
        "reason": f"중복 이력 없음 (조회 범위: ledger.json {len(entries)}건)",
    }


def _days_until_deadline(deadline_str: str, reference_date: dt.date | None = None) -> int | None:
    try:
        dl = dt.date.fromisoformat(deadline_str)
    except (TypeError, ValueError):
        return None
    ref = reference_date or reference_today()
    return (dl - ref).days


def _compute_fit_score(
    posting: dict[str, Any],
    matched_req: list[str],
    matched_pref: list[str],
    matched_projects: list[dict[str, Any]],
) -> tuple[int, dict[str, int]]:
    """Compute an explainable 0~100 fit score across 5 dimensions."""
    req_skills = posting.get("required_skills", [])
    pref_skills = posting.get("preferred_skills", [])

    req_ratio = (len(matched_req) / len(req_skills)) if req_skills else 1.0
    req_pts = round(45 * req_ratio)

    pref_ratio = (len(matched_pref) / len(pref_skills)) if pref_skills else 1.0
    pref_pts = round(15 * pref_ratio)

    # Verified project evidence depth (up to 20 pts)
    proj_pts = min(20, len(matched_projects) * 7 + (2 if any(len(p["overlap"]) >= 2 for p in matched_projects) else 0))

    # Company rating & compensation quality (up to 15 pts)
    jp = posting.get("jobplanet_rating")
    sal = posting.get("salary_manwon")
    rating_pts = 0
    if jp is not None:
        if jp >= 4.0:
            rating_pts = 9
        elif jp >= 3.5:
            rating_pts = 7
        elif jp >= 3.0:
            rating_pts = 5
        else:
            rating_pts = 2
    else:
        rating_pts = 4
    sal_pts = 6 if (sal is not None and sal >= 3600) else (4 if sal is not None else 2)
    comp_pts = min(15, rating_pts + sal_pts)

    # Role/employment readiness (up to 5 pts)
    readiness_pts = 5 if posting.get("employment_type") == "정규직" else 3

    breakdown = {
        "required_skills": req_pts,
        "preferred_skills": pref_pts,
        "project_evidence": proj_pts,
        "company_compensation": comp_pts,
        "employment_readiness": readiness_pts,
    }
    total = min(100, sum(breakdown.values()))
    return total, breakdown


def evaluate_posting(posting_id: str, data_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Evaluate a job posting against profile facts, preferences, and ledger history."""
    posting = find_posting(posting_id, data_dir)
    if not posting:
        return {"posting_id": posting_id, "action": "SILENT_SKIP", "tier": "B", "fit_score": 0, "reasons": ["공고를 찾을 수 없습니다."]}

    profile = load_profile(data_dir)
    prefs = load_preferences(data_dir)
    dup = check_duplicate(posting_id, posting["company"], data_dir, role=posting.get("role", ""))
    days_left = _days_until_deadline(posting.get("deadline", ""))

    # 0. Expired deadline first: an expired posting needs no hold or review
    if days_left is not None and days_left < 0:
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "SILENT_SKIP",
            "category": "EXPIRED",
            "tier": "B",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": [],
            "reasons": [f"공고 마감일({posting.get('deadline')})이 지나 개입하지 않습니다."],
            "evidence": [f"deadline={posting.get('deadline')} < reference_date={reference_today().isoformat()}"],
            "needs_user_approval": False,
        }

    # 1. Conflict or Duplicate history check
    if dup["is_conflict"]:
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "HOLD",
            "category": "HISTORY_CONFLICT",
            "tier": "B-",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": posting.get("special_instructions", []),
            "reasons": [dup["reason"]],
            "evidence": [f"ledger:{dup['existing_entry']['posting_id']}=CONFLICT_UNVERIFIED"],
            "needs_user_approval": False,
        }
    if dup["is_duplicate"]:
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "SILENT_SKIP",
            "category": "DUPLICATE",
            "tier": "B",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": [],
            "reasons": [dup["reason"]],
            "evidence": [f"ledger:{dup['existing_entry']['posting_id']}={dup['existing_entry']['status']}"],
            "needs_user_approval": False,
        }

    # 1. Excluded company check
    excluded = {c.lower() for c in prefs.get("excluded_companies", [])}
    if posting["company"].lower() in excluded:
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "SILENT_SKIP",
            "category": "EXCLUDED_COMPANY",
            "tier": "B",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": [],
            "reasons": [f"제외하기로 한 회사({posting['company']})라서 알리지 않았습니다."],
            "evidence": [f"preferences.excluded_companies contains {posting['company']}"],
            "needs_user_approval": False,
        }

    # 2. Hard experience / qualification mismatch
    max_exp = prefs.get("max_required_experience_years", 1)
    req_exp = posting.get("required_experience_years", 0)
    missing_norm = {normalize_skill(m) for m in profile.get("missing_qualifications", [])}
    hard_misses = [req for req in posting.get("hard_requirements", []) if normalize_skill(req) in missing_norm]

    if req_exp > max_exp or hard_misses:
        reasons = []
        evidence = []
        if req_exp > max_exp:
            reasons.append(f"요구 경력({req_exp}년)이 내 기준(최대 {max_exp}년)보다 높습니다.")
            evidence.append(f"required_experience_years={req_exp} > max={max_exp}")
        if hard_misses:
            reasons.append(f"갖추지 못한 필수 요건({', '.join(hard_misses)})이 포함되어 있습니다.")
            evidence.append(f"missing_qualifications={hard_misses}")
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "SILENT_SKIP",
            "category": "INELIGIBLE",
            "tier": "B",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": [],
            "reasons": reasons,
            "evidence": evidence,
            "needs_user_approval": False,
        }

    # 3. Salary hard floor, undisclosed salary preference & Jobplanet rating floor
    min_sal = prefs.get("min_salary_manwon", 3000)
    sal = posting.get("salary_manwon")
    if sal is not None and sal < min_sal:
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "SILENT_SKIP",
            "category": "BELOW_MIN_SALARY",
            "tier": "B",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": [],
            "reasons": [f"명시 연봉({sal}만 원)이 최소 기준({min_sal}만 원) 미만입니다."],
            "evidence": [f"salary={sal} < min_salary={min_sal}"],
            "needs_user_approval": False,
        }

    if sal is None and prefs.get("require_disclosed_salary", False):
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "HOLD",
            "category": "PREFERENCE_SALARY_UNDISCLOSED",
            "tier": "B+",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": posting.get("special_instructions", []),
            "reasons": [
                "연봉 미기재(면접 후 결정) 공고이며, 사용자 선호 설정(require_disclosed_salary=true)에 따라 보류했습니다.",
                "선호 설정에서 require_disclosed_salary를 false로 변경하면 승인 대기 단계로 전환됩니다.",
            ],
            "evidence": ["preferences.require_disclosed_salary=true", "salary_manwon=null"],
            "needs_user_approval": False,
        }

    min_jp = prefs.get("min_jobplanet_rating", 2.8)
    jp = posting.get("jobplanet_rating")
    if jp is not None and jp < min_jp:
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "SILENT_SKIP",
            "category": "LOW_RATING",
            "tier": "B-",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": [],
            "reasons": [f"기업 평점({jp})이 사용자 최소 기준({min_jp}) 미만이라 제외했습니다."],
            "evidence": [f"jobplanet_rating={jp} < min={min_jp}"],
            "needs_user_approval": False,
        }

    # 4. Region check
    pref_regions = prefs.get("preferred_regions", [])
    if pref_regions and not any(r in posting.get("region", "") for r in pref_regions):
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "HOLD",
            "category": "REGION_MISMATCH",
            "tier": "B+",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": posting.get("special_instructions", []),
            "reasons": [f"근무지({posting.get('region')})가 희망 지역({', '.join(pref_regions)})과 다릅니다."],
            "evidence": [f"region={posting.get('region')}"],
            "needs_user_approval": False,
        }

    # 5. Personalization: intern preference check
    if posting.get("employment_type") == "인턴" and not prefs.get("allow_intern", False):
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "HOLD",
            "category": "PREFERENCE_INTERN_DISABLED",
            "tier": "A-",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": posting.get("special_instructions", []),
            "reasons": [
                "기술은 잘 맞지만 인턴 공고라서 보류했습니다 (지금 기준: 인턴 제외).",
                "지원 기준에서 인턴 공고를 허용하면 바로 지원 검토로 바뀝니다.",
            ],
            "evidence": ["preferences.allow_intern=false", f"employment_type={posting.get('employment_type')}"],
            "needs_user_approval": False,
        }

    # 6. Normalized skill match, grounded project selection, explainable Fit Score & Tier
    user_skill_tokens = expand_skill_tokens(profile.get("skills", []))
    req_skills = posting.get("required_skills", [])
    pref_skills = posting.get("preferred_skills", [])
    matched_req = [s for s in req_skills if normalize_skill(s) in user_skill_tokens]
    matched_pref = [s for s in pref_skills if normalize_skill(s) in user_skill_tokens]

    matched_projects = []
    for proj in profile.get("projects", []):
        proj_tokens = expand_skill_tokens(proj.get("stack", []))
        # Also include verified fact keywords for tool matching (e.g., GitHub Actions mentioned in facts)
        facts_lower = " ".join(proj.get("facts", [])).lower()
        overlap = [
            s
            for s in (req_skills + pref_skills)
            if normalize_skill(s) in proj_tokens or normalize_skill(s) in facts_lower
        ]
        if overlap:
            matched_projects.append({"name": proj["name"], "overlap": overlap, "facts": proj["facts"]})

    # Apply where you fit, not everywhere.
    # If most required skills are missing, stay silent instead of recommending.
    min_ratio = prefs.get("min_required_match_ratio", 0.5)
    req_ratio = len(matched_req) / len(req_skills) if req_skills else 1.0
    if req_ratio < min_ratio:
        return {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "action": "SILENT_SKIP",
            "category": "LOW_FIT",
            "tier": "B",
            "fit_score": 0,
            "days_until_deadline": days_left,
            "special_instructions": [],
            "reasons": [f"필수 스킬 대부분이 없습니다 ({len(matched_req)}/{len(req_skills)} 일치, 기준 {min_ratio:.0%} 이상)."],
            "evidence": [f"required_match_ratio={req_ratio:.2f} < min_required_match_ratio={min_ratio}"],
            "needs_user_approval": False,
            "matched_required": matched_req,
        }

    fit_score, score_breakdown = _compute_fit_score(posting, matched_req, matched_pref, matched_projects)

    cautions = []
    for rel in dup.get("related_entries", []):
        cautions.append(
            f"동일 기업 다른 직무 이력({rel['posting_id']} {rel.get('role', '')}: {rel['status']}) — 별개 공고로 판단, 승인 전 확인 권장"
        )
    if sal is None:
        cautions.append("연봉 미기재(면접 후 결정) — 승인 전 처우·통근 조건 확인 권장")
    if days_left is not None and 0 <= days_left <= 5:
        cautions.append(f"마감 임박(D-{days_left}) — 특이조건 및 필수 첨부 우선 확인 권장")

    if posting.get("employment_type") == "정규직" and fit_score >= 90 and (jp or 0) >= 3.5:
        tier = "S"
    elif posting.get("employment_type") == "정규직" and (jp or 0) >= 3.5 and len(matched_req) == len(req_skills):
        tier = "A"
    elif (jp or 0) >= 3.0 and matched_req:
        tier = "A-"
    else:
        tier = "B+"

    return {
        "posting_id": posting_id,
        "company": posting["company"],
        "role": posting["role"],
        "action": "PENDING_APPROVAL",
        "category": "ELIGIBLE_MATCH",
        "tier": tier,
        "fit_score": fit_score,
        "score_breakdown": score_breakdown,
        "days_until_deadline": days_left,
        "is_urgent": days_left is not None and 0 <= days_left <= 5,
        "special_instructions": posting.get("special_instructions", []),
        "reasons": [
            f"적합도 {fit_score}점 · {tier}등급 (기업 평점 {jp if jp is not None else '미확인'})",
            f"필수 스킬 일치 ({len(matched_req)}/{len(req_skills)}): {', '.join(matched_req) or '기본 요건 충족'}",
            f"우대 스킬 일치 ({len(matched_pref)}/{len(pref_skills)}): {', '.join(matched_pref) or '없음'}",
            *cautions,
        ],
        "evidence": [
            f"fit_score={fit_score}",
            f"tier={tier}",
            f"matched_required={matched_req}",
            f"matched_preferred={matched_pref}",
            f"matched_projects={[p['name'] for p in matched_projects]}",
        ],
        "matched_required": matched_req,
        "matched_projects": matched_projects,
        "cautions": cautions,
        "needs_user_approval": bool(prefs.get("require_approval_for_external_actions", True)),
    }


def triage_all_postings(data_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Batch-evaluate and rank all incoming postings to maximize focus & noise reduction."""
    postings = load_postings(data_dir)
    evaluated = [evaluate_posting(p["posting_id"], data_dir) for p in postings]

    actionable = [e for e in evaluated if e["action"] == "PENDING_APPROVAL"]
    actionable.sort(
        key=lambda e: (
            -int(e.get("fit_score", 0)),
            e["days_until_deadline"] if e.get("days_until_deadline") is not None else 9999,
        )
    )
    hold = [e for e in evaluated if e["action"] == "HOLD"]
    silent_skipped = [e for e in evaluated if e["action"] == "SILENT_SKIP"]

    total = len(evaluated)
    non_actionable = len(hold) + len(silent_skipped)
    noise_reduction_pct = round((non_actionable / total) * 100, 1) if total else 0.0
    avg_fit = round(sum(e.get("fit_score", 0) for e in actionable) / len(actionable), 1) if actionable else 0.0
    urgent_actionable_ids = [e["posting_id"] for e in actionable if e.get("is_urgent")]

    return {
        "total_postings": total,
        "actionable_count": len(actionable),
        "hold_count": len(hold),
        "silent_skip_count": len(silent_skipped),
        "noise_reduction_pct": noise_reduction_pct,
        "avg_actionable_fit_score": avg_fit,
        "urgent_actionable_ids": urgent_actionable_ids,
        "top_recommendation": actionable[0]["posting_id"] if actionable else None,
        "actionable": actionable,
        "hold": hold,
        "silent_skipped": silent_skipped,
    }


def verify_draft_claims(posting_id: str, draft_text: str, data_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """6-layer automated verification against real job-hunting failure modes:
    1) Fixed opening sentence rule
    2) Forbidden / exaggerated phrases
    3) Cross-company name contamination (case-insensitive copy-paste accident guard)
    4) Unverified / missing qualifications & stack aliases accidentally claimed
    5) Unverified career-year / vanity-metric hallucination guard
    6) Verified project fact-grounding coverage & special-instruction readiness
    """
    posting = find_posting(posting_id, data_dir)
    if not posting:
        return {"passed": False, "issues": [f"공고({posting_id})를 찾을 수 없습니다."], "checks": {}}

    draft_text = unicodedata.normalize("NFKC", draft_text)  # full-width "５０％" → "50%"
    draft_text = PERCENT_WORD_RE.sub("%", draft_text)
    profile = load_profile(data_dir)
    prefs = load_preferences(data_dir)
    issues: list[str] = []
    lower_text = draft_text.lower()

    # 1. Fixed opening sentence
    expected_prefix = f"안녕하세요, {posting['company']} {posting['role']} 직무에 지원하게 된 {profile['name']}입니다."
    opening_ok = draft_text.strip().startswith(expected_prefix)
    if not opening_ok:
        issues.append(f"첫 문장 규칙 불일치: '{expected_prefix}'로 시작해야 합니다.")

    # 2. Forbidden / exaggerated phrases
    forbidden_hits: list[str] = []
    for phrase in prefs.get("forbidden_phrases", []):
        if phrase.lower() in lower_text:
            forbidden_hits.append(phrase)
            issues.append(f"금지/과장 표현 감지: '{phrase}'")

    # 3. Cross-company contamination (case-insensitive)
    other_companies = {
        p["company"] for p in load_postings(data_dir) if p["company"].lower() != posting["company"].lower()
    } | {
        e["company"] for e in load_ledger(data_dir).get("entries", []) if e["company"].lower() != posting["company"].lower()
    }
    company_hits: list[str] = []
    for other in sorted(other_companies):
        if other.lower() in lower_text:
            company_hits.append(other)
            issues.append(f"타사명 잔류 감지: '{other}' (제출 사고 위험)")
    for other_id in sorted({m.group(0) for m in POSTING_ID_RE.finditer(draft_text)} - {posting_id}):
        company_hits.append(other_id)
        issues.append(f"다른 공고 ID 잔류 감지: '{other_id}' (복사·붙여넣기 사고 위험)")

    profile_corpus = " ".join(
        [*profile.get("skills", []), profile.get("education", ""), posting["company"], posting["role"]]
        + [
            " ".join([proj.get("name", ""), proj.get("role", ""), *proj.get("stack", []), *proj.get("facts", [])])
            for proj in profile.get("projects", [])
        ]
    ).lower()
    warnings: list[str] = []
    sentence_clauses = [
        [c.lower() for c in CLAUSE_SPLIT_RE.split(s) if c.strip()] for s in SENTENCE_SPLIT_RE.split(draft_text) if s.strip()
    ]

    def _term_re(term: str) -> re.Pattern[str]:
        term = term.lower()
        if not term.isascii() and len(term) >= KOREAN_ALIAS_SPACELESS_MIN_LEN:
            return re.compile(r"\s*".join(map(re.escape, term)))  # "쿠버 네티스" is still 쿠버네티스
        # ASCII edges need a word boundary ("unity" must not match inside "community"); Korean has none
        left = r"(?<![a-z0-9])" if term[:1].isascii() and term[:1].isalnum() else ""
        right = r"(?![a-z0-9])" if term[-1:].isascii() and term[-1:].isalnum() else ""
        return re.compile(left + re.escape(term) + right)

    korean_terms = [*KOREAN_TECH_ALIASES, *(kw for kws in MISSING_QUAL_KEYWORDS.values() for kw in kws if not kw.isascii())]
    any_term_re = re.compile(
        TECH_TOKEN_RE.pattern + "|" + "|".join(map(re.escape, sorted(korean_terms, key=len, reverse=True)))
    )

    def _new_topic(clause: str) -> bool:
        return bool(any_term_re.search(clause)) or any(n in profile_corpus for n in OBJECT_NOUN_RE.findall(clause))

    def _disclosed_gap(terms: list[str]) -> bool:
        # Every mention of every spelling must itself be a disclosure. A mention's run is its clause plus the
        # following clauses without a new topic: "Kubernetes는 학습 중이지만 능숙합니다" → "능숙" is about Kubernetes.
        pats = [_term_re(t) for t in terms]
        runs: list[list[str]] = []
        for clauses in sentence_clauses:
            run: list[str] | None = None
            for clause in clauses:
                if any(p.search(clause) for p in pats):
                    run = []
                    runs.append(run)
                elif _new_topic(clause):
                    run = None
                if run is not None:
                    for p in pats:
                        clause = p.sub(" ", clause)
                    run.append(clause)
        return bool(runs) and all(
            any(GAP_CUE_RE.search(c) for c in run)
            and not any(
                CLAIM_VERB_RE.search(c) or CLAIM_NUMBER_RE.search(c) or KOREAN_NUMBER_CLAIM_RE.search(c) for c in run
            )
            for run in runs
        )

    # Numbers are checked on this copy, without the periods that are true (start month) or not a claim (plan, admitted lack).
    start = re.fullmatch(r"(\d{4})-(\d{1,2})(?:-\d{1,2})?", str(profile.get("available_from", "")))
    start_re = start and re.compile(
        rf"(?:{start[1]}\s?년\s?)?(?<!\d)0?{int(start[2])}\s?월|(?<!\d){start[1]}\s?[-./]\s?0?{int(start[2])}(?!\d)"
    )
    checked_sentences, work_claims = [], []
    for sentence in SENTENCE_SPLIT_RE.split(draft_text):
        if start_re and START_CUE_RE.search(sentence):
            sentence = start_re.sub(" ", sentence)
        sentence = COUNTING_RE.sub(" ", sentence)
        spans = [m.group(0) for m in LACK_PERIOD_RE.finditer(sentence)]
        sentence = LACK_PERIOD_RE.sub(" ", sentence)
        work_claims += [m.group(0) for claim_re in (WORK_CLAIM_RE, CREDENTIAL_CLAIM_RE) for m in claim_re.finditer(sentence)]
        is_plan = bool(PLAN_CUE_RE.search(sentence)) and not _has_past_tense(sentence)
        if not is_plan:
            work_claims += [m.group(0) for m in WORK_ONGOING_RE.finditer(sentence)]
        else:
            joined = JOIN_CUE_RE.search(sentence)
            cut = joined.end() if joined else len(sentence)
            head, tail = sentence[:cut], sentence[cut:]
            spans += [m.group(0) for m in (*PLAN_LATER_RE.finditer(head), *PLAN_AFTER_JOIN_RE.finditer(tail))]
            sentence = PLAN_LATER_RE.sub(" ", head) + PLAN_AFTER_JOIN_RE.sub(" ", tail)
        warnings += [f"경력 주장이 아닌 기간: '{s.strip()}' — 차단 안 함, 제출 전 확인 권장" for s in spans]
        checked_sentences.append(sentence)
    claim_text = "\n".join(checked_sentences)

    # 4. Missing qualifications & alias check (case-insensitive)
    missing_hits: list[str] = []
    matched_missing_kws: list[str] = []
    for missing in profile.get("missing_qualifications", []):
        keywords = MISSING_QUAL_KEYWORDS.get(missing, [missing.lower()])
        matched_kws = [kw for kw in keywords if _term_re(kw).search(claim_text.lower())]
        if not matched_kws:
            continue
        matched_kw = matched_kws[0]
        matched_missing_kws.extend(matched_kws)
        if _disclosed_gap(matched_kws):
            warnings.append(f"미보유 역량 솔직 언급: '{missing}' — 보유 주장 아님(차단 안 함), 제출 전 확인 권장")
        else:
            missing_hits.append(missing)
            issues.append(f"미보유 자격/스택 언급 감지: '{missing}' (감지어: '{matched_kw}')")

    # 5. Unverified experience years / vanity metric hallucination guard
    verified_corpus = " ".join(
        fact for proj in profile.get("projects", []) for fact in proj.get("facts", [])
    ).lower()
    hallucination_hits: list[str] = []
    for pattern, label in (
        (UNVERIFIED_EXPERIENCE_RE, "미검증 경력 연차 과장"),
        (UNVERIFIED_METRIC_RE, "미검증 성과 수치 환각"),
    ):
        for m in pattern.finditer(claim_text):
            token = m.group(0).strip()
            if token.lower() not in verified_corpus:
                hallucination_hits.append(token)
                issues.append(f"{label} 감지: '{token}' (프로필에 없는 내용)")

    for claim in work_claims:
        if not any(w in claim and w in verified_corpus for w in VERIFIABLE_WORDS):
            hallucination_hits.append(claim)
            issues.append(f"미검증 이력 감지: '{claim}' (프로필에 없는 내용)")

    # 5-b. Any other number or English tech name must come from the verified profile (check_claims.py port)
    def _unit_norm(text: str) -> str:
        text = re.sub(r"\s+", "", text)
        for unit, canon_unit in NUMBER_UNIT_SYNONYMS.items():
            text = text.replace(unit, canon_unit)
        return text

    # A project done alone ("개인 기획·개발") is the same fact as "1인 개발".
    compact_corpus = _unit_norm(profile_corpus) + (" 1인" if "개인" in profile_corpus else "")
    already_flagged = " ".join([*company_hits, *missing_hits, *matched_missing_kws, *hallucination_hits]).lower()
    compact_flagged = _unit_norm(already_flagged)

    def _has_number(compact_token: str, corpus: str) -> bool:
        # digit boundary: "2개" must not match inside "52개"
        return re.search(r"(?<![\d.,])" + re.escape(compact_token), corpus) is not None

    def _canon(token: str) -> str:
        return SKILL_ALIASES.get(token, token)

    def _tech_tokens(text: str) -> set[str]:
        # whole-token match: "java" must not match inside "javascript"
        return {_canon(t.rstrip(".").lower()) for t in TECH_TOKEN_RE.findall(text)}

    owned_skills = [*profile.get("skills", []), *(s for proj in profile.get("projects", []) for s in proj.get("stack", []))]
    profile_tokens = _tech_tokens(profile_corpus) | {s.lower() for s in owned_skills}
    flagged_tokens = _tech_tokens(already_flagged)
    for pattern in (CLAIM_NUMBER_RE, KOREAN_NUMBER_CLAIM_RE):
        for m in pattern.finditer(claim_text):
            token = m.group(0).strip()
            groups = m.groupdict()
            numeral, unit = groups.get("native") or groups.get("sino"), groups.get("nunit") or groups.get("sunit")
            compact = _unit_norm(KOREAN_NUMERAL_DIGITS[numeral] + unit) if numeral in KOREAN_NUMERAL_DIGITS else _unit_norm(token)
            if not _has_number(compact, compact_corpus) and not _has_number(compact, compact_flagged):
                hallucination_hits.append(token)
                issues.append(f"미검증 수치 감지: '{token}' (프로필에 없는 내용)")
    for m in KOREAN_RESULT_RE.finditer(claim_text):
        hallucination_hits.append(m.group(0))
        issues.append(f"미검증 수치 감지: '{m.group(0)}' (프로필에 없는 내용)")
    # Digits inside tech names and posting IDs, or already checked with their unit, are handled above.
    plain_text = claim_text
    for handled in (POSTING_ID_RE, TECH_TOKEN_RE, LIST_ORDINAL_RE, CLAIM_NUMBER_RE):
        plain_text = handled.sub(" ", plain_text)
    for number in dict.fromkeys(n.rstrip(".,") for n in BARE_NUMBER_RE.findall(plain_text)):
        whole = re.compile(r"(?<![\d.,])" + re.escape(number) + r"(?![\d])")
        if not whole.search(profile_corpus) and not any(whole.search(h) for h in hallucination_hits):
            hallucination_hits.append(number)
            issues.append(f"미검증 수치 감지: '{number}' (프로필에 없는 내용)")

    # Group every spelling of one tech (Kubernetes / 쿠버네티스) so one honest mention can't cover another's claim.
    spellings: dict[str, list[str]] = {}
    for t in dict.fromkeys(t.rstrip(".") for t in TECH_TOKEN_RE.findall(draft_text)):
        if t != posting_id:  # the current posting's own ID is fine; other IDs are check 3's job
            spellings.setdefault(_canon(t.lower()), []).append(t)
    korean_rest = lower_text
    for ko, canon in sorted(KOREAN_TECH_ALIASES.items(), key=lambda kv: -len(kv[0])):
        pat = _term_re(ko)
        if pat.search(korean_rest):
            korean_rest = pat.sub(" ", korean_rest)
            if ko not in already_flagged:
                spellings.setdefault(_canon(canon), []).append(ko)
    for canon, written_forms in spellings.items():
        if len(canon) <= 1 or canon in GENERIC_TECH_WORDS or canon in profile_tokens or canon in flagged_tokens:
            continue
        if _disclosed_gap(written_forms):
            warnings.append(f"미보유 기술 솔직 언급: '{written_forms[0]}' — 보유 주장 아님(차단 안 함), 제출 전 확인 권장")
        else:
            hallucination_hits.append(written_forms[0])
            issues.append(f"미검증 기술명 감지: '{written_forms[0]}' (프로필에 없는 기술)")

    # 6. Fact-grounding coverage check
    grounded_projects: list[str] = []
    grounded_facts: list[str] = []
    for proj in profile.get("projects", []):
        if proj["name"].lower() in lower_text:
            grounded_projects.append(proj["name"])
        for fact in proj.get("facts", []):
            if fact.lower() in lower_text:
                grounded_facts.append(fact)

    grounding_ok = len(grounded_projects) >= 1
    if not grounding_ok:
        issues.append("사실 근거 누락: 프로필에 있는 프로젝트를 1개 이상 적어야 합니다.")

    grounding_score = min(100, len(grounded_projects) * 35 + len(grounded_facts) * 20)

    special_reminders = [
        inst for inst in posting.get("special_instructions", []) if any(k in inst for k in ("URL", "GitHub", "스크린샷", "첨부", "기본 이력서"))
    ]

    checks = {
        "opening_sentence": opening_ok,
        "no_forbidden_phrases": len(forbidden_hits) == 0,
        "no_cross_company_leak": len(company_hits) == 0,
        "no_missing_qualifications": len(missing_hits) == 0,
        "no_unverified_claims": len(hallucination_hits) == 0,
        "fact_grounded": grounding_ok,
    }

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "checks": checks,
        "passed_checks_count": sum(1 for v in checks.values() if v),
        "total_checks_count": len(checks),
        "grounded_projects": grounded_projects,
        "grounded_facts_count": len(grounded_facts),
        "grounding_score": grounding_score,
        "special_instruction_reminders": special_reminders,
    }


def draft_application_pack(posting_id: str, data_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Generate a fact-grounded preparation checklist, special-instruction banner, and 6-layer verified intro draft."""
    eval_res = evaluate_posting(posting_id, data_dir)
    if eval_res["action"] != "PENDING_APPROVAL":
        return {
            "posting_id": posting_id,
            "status": "BLOCKED",
            "action": eval_res["action"],
            "reason": "적합·승인대기 상태가 아닌 공고에는 지원 초안을 생성하지 않습니다.",
            "evaluation": eval_res,
        }

    profile = load_profile(data_dir)
    posting = find_posting(posting_id, data_dir)
    assert posting is not None

    proj_lines = []
    for p in eval_res.get("matched_projects", [])[:2]:
        fact = p["facts"][0] if p["facts"] else ""
        proj_lines.append(f"- {p['name']} ({', '.join(p['overlap'])}): {fact}")

    draft_intro = (
        f"안녕하세요, {posting['company']} {posting['role']} 직무에 지원하게 된 {profile['name']}입니다. "
        # Only skills the candidate actually has; listing every required skill would claim missing ones.
        + (f"{', '.join(eval_res['matched_required'])}로 " if eval_res.get("matched_required") else "")
        + "직접 만든 프로젝트를 아래에 적었습니다.\n"
        + "\n".join(proj_lines)
    )

    verification = verify_draft_claims(posting_id, draft_intro, data_dir)

    checklist = [
        *[f"[특이조건 최우선 확인] {s}" for s in posting.get("special_instructions", [])],
        f"공고 마감일({posting['deadline']}) · 근무지({posting['region']}) · 첨부파일 체크박스 확인",
        (
            f"6중 자동 검수({verification['passed_checks_count']}/{verification['total_checks_count']}) · "
            f"사실 근거 점수({verification['grounding_score']}점): "
            + ("통과" if verification["passed"] else "경고 확인 필요")
        ),
        *(eval_res.get("cautions", [])),
        "사용자 최종 승인 후에만 대장 등록 및 제출 진행",
    ]

    return {
        "posting_id": posting_id,
        "company": posting["company"],
        "role": posting["role"],
        "tier": eval_res["tier"],
        "fit_score": eval_res.get("fit_score", 0),
        # A draft that fails its own check must not reach the approval step.
        "status": "PENDING_APPROVAL" if verification["passed"] else "VERIFY_FAILED",
        "special_instructions": posting.get("special_instructions", []),
        "draft_intro": draft_intro,
        "verification": verification,
        "checklist": checklist,
        "evaluation": eval_res,
    }


def suggest_preference_from_rejection(
    posting_id: str,
    user_note: str,
    data_dir: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    """Infer safe, HITL-confirmable personalization rule suggestions from a user's rejection note."""
    posting = find_posting(posting_id, data_dir)
    if not posting or not user_note.strip():
        return []

    prefs = load_preferences(data_dir)
    note = user_note.strip()
    suggestions: list[dict[str, Any]] = []

    if (
        posting.get("salary_manwon") is None
        and any(k in note for k in ("연봉", "급여", "미기재", "처우"))
        and not prefs.get("require_disclosed_salary", False)
    ):
        suggestions.append(
            {
                "key": "require_disclosed_salary",
                "suggested_value": True,
                "label": "연봉 안 적힌 공고는 앞으로 보류",
                "reason": f"{posting['company']} 공고를 거절한 이유('{note}')를 보면, 연봉이 안 적힌 공고는 먼저 보류해 두는 게 좋겠어요.",
            }
        )

    if any(k in note for k in ("제외", "블랙리스트", "다시는", "지원 안")):
        excluded = list(prefs.get("excluded_companies", []))
        if posting["company"] not in excluded:
            suggestions.append(
                {
                    "key": "excluded_companies",
                    "suggested_value": excluded + [posting["company"]],
                    "label": f"'{posting['company']}'은(는) 앞으로 제외",
                    "reason": f"거절한 이유('{note}')를 보면, 앞으로 {posting['company']} 공고는 알리지 않는 게 좋겠어요.",
                }
            )

    if (
        posting.get("employment_type") == "인턴"
        and "인턴" in note
        and prefs.get("allow_intern", False)
    ):
        suggestions.append(
            {
                "key": "allow_intern",
                "suggested_value": False,
                "label": "인턴 공고는 다시 제외",
                "reason": f"거절한 이유('{note}')를 보면, 인턴 공고는 다시 보류해 두는 게 좋겠어요.",
            }
        )

    jp = posting.get("jobplanet_rating")
    if jp is not None and any(k in note for k in ("평점", "잡플래닛")) and jp >= prefs.get("min_jobplanet_rating", 2.8):
        target_rating = round(min(4.5, jp + 0.2), 1)
        suggestions.append(
            {
                "key": "min_jobplanet_rating",
                "suggested_value": target_rating,
                "label": f"최소 기업 평점을 {target_rating}점으로",
                "reason": f"평점 {jp}인 회사를 거절한 이유('{note}')를 보면, 평점 기준을 {target_rating}점으로 올리는 게 좋겠어요.",
            }
        )

    return suggestions


def apply_user_decision(
    posting_id: str,
    decision: str,
    user_note: str = "",
    data_dir: pathlib.Path | None = None,
    draft_text: str | None = None,
) -> dict[str, Any]:
    """Apply explicit user control (APPROVE / REJECT / REVISE) to a pending action."""
    decision_norm = decision.strip().upper()
    if decision_norm not in {"APPROVE", "REJECT", "REVISE"}:
        return {"ok": False, "error": "decision은 APPROVE, REJECT, REVISE 중 하나여야 합니다."}

    posting = find_posting(posting_id, data_dir)
    if not posting:
        return {"ok": False, "error": f"공고({posting_id})를 찾을 수 없습니다."}

    ledger_path = get_data_dir(data_dir) / "ledger.json"
    ledger = _read_json(ledger_path)
    today = reference_today().isoformat()

    # Ported from the real ledger.py transition rules: a recorded application, company result or
    # conflicting record is evidence and must never be overwritten by a later approve/reject.
    existing = next((e for e in ledger["entries"] if e["posting_id"] == posting_id), None)
    if existing and existing["status"] in {"APPLIED", "REJECTED_BY_COMPANY", "CONFLICT_UNVERIFIED"}:
        return {
            "ok": False,
            "error": f"대장의 확정 기록({existing['status']})은 덮어쓸 수 없습니다. 사용자가 원천 기록을 직접 확인해야 합니다.",
            "existing_entry": existing,
        }
    if decision_norm == "APPROVE":
        ev = evaluate_posting(posting_id, data_dir)
        if ev["action"] != "PENDING_APPROVAL":
            return {
                "ok": False,
                "error": f"승인 대기 상태가 아닌 공고({ev['action']}/{ev.get('category')})는 승인할 수 없습니다.",
                "reasons": ev.get("reasons", []),
            }
        # The draft being approved (user-edited text, or the generated one) must pass verification right now.
        if draft_text is None:
            draft_text = draft_application_pack(posting_id, data_dir).get("draft_intro", "")
        ver = verify_draft_claims(posting_id, draft_text, data_dir)
        if not ver["passed"]:
            return {
                "ok": False,
                "error": "초안 6중 검수를 통과하지 못해 승인할 수 없습니다. 초안을 수정한 뒤 다시 승인하세요.",
                "issues": ver["issues"],
            }

    if decision_norm == "APPROVE":
        new_entry = {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "status": "PREPARED",
            "updated_at": today,
            "note": user_note or "사용자 승인으로 지원 준비 대장 등록 완료",
            # Keep the exact approved text: it is what the user pastes into the real application form.
            "draft": draft_text,
            "checklist": [*posting.get("special_instructions", []), f"마감 {posting['deadline']} · 근무지 {posting['region']}"],
        }
        ledger["entries"] = [e for e in ledger["entries"] if e["posting_id"] != posting_id] + [new_entry]
        _write_json(ledger_path, ledger)
        return {"ok": True, "posting_id": posting_id, "final_status": "APPROVED_COMMITTED", "entry": new_entry}

    if decision_norm == "REJECT":
        new_entry = {
            "posting_id": posting_id,
            "company": posting["company"],
            "role": posting["role"],
            "status": "USER_REJECTED",
            "updated_at": today,
            "note": user_note or "사용자 거절로 외부 반영 취소",
        }
        ledger["entries"] = [e for e in ledger["entries"] if e["posting_id"] != posting_id] + [new_entry]
        _write_json(ledger_path, ledger)
        suggestions = suggest_preference_from_rejection(posting_id, user_note, data_dir)
        return {
            "ok": True,
            "posting_id": posting_id,
            "final_status": "REJECTED_BY_USER",
            "entry": new_entry,
            "learning_suggestions": suggestions,
        }

    return {
        "ok": True,
        "posting_id": posting_id,
        "final_status": "PENDING_APPROVAL_REVISED",
        "note": user_note or "사용자 정정 요청 반영 대기",
    }


def update_preference(key: str, value: Any, data_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Update a single user preference key to demonstrate personalization."""
    pref_path = get_data_dir(data_dir) / "preferences.json"
    prefs = _read_json(pref_path)
    if key not in prefs:
        return {"ok": False, "error": f"알 수 없는 선호 키: {key}", "allowed_keys": list(prefs.keys())}
    old_value = prefs[key]
    # Reject type changes (e.g. min_salary_manwon="높음") that would crash every later evaluation.
    numeric = isinstance(old_value, (int, float)) and not isinstance(old_value, bool)
    expected: Any = (int, float) if numeric else type(old_value)
    type_ok = isinstance(value, expected) and (numeric is False or not isinstance(value, bool))
    if type_ok and isinstance(value, list):
        type_ok = all(isinstance(v, str) for v in value)
    if not type_ok:
        return {
            "ok": False,
            "error": f"선호 키 '{key}'의 값 형식이 올바르지 않습니다 (기존: {type(old_value).__name__}, 입력: {type(value).__name__}).",
        }
    lo, hi = PREFERENCE_BOUNDS.get(key, (float("-inf"), float("inf")))
    if numeric and not lo <= value <= hi:  # also rejects nan/inf
        return {"ok": False, "error": f"선호 키 '{key}'의 값은 {lo}~{hi} 범위여야 합니다 (입력: {value})."}
    prefs[key] = value
    _write_json(pref_path, prefs)
    return {"ok": True, "key": key, "old_value": old_value, "new_value": value}


def record_execution_log(
    scenario_id: str,
    title: str,
    posting_id: str,
    action: str,
    summary: str,
    evidence: list[str],
    runs_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Append an auditable execution record to runs/execution_logs.jsonl."""
    out_dir = runs_dir if runs_dir is not None else RUNS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scenario_id": scenario_id,
        "title": title,
        "posting_id": posting_id,
        "action": action,
        "summary": summary,
        "evidence": evidence,
    }
    log_path = out_dir / "execution_logs.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
