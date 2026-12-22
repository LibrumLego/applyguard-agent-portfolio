# ApplyGuard 핵심 실행 기록 (10건)

## 정량 성능 벤치마크 요약
| 지표 | 측정값 | 비고 |
|---|---|---|
| 핵심 시나리오 통과율 | **100.0%** (10/10) | 오프라인 격리 환경 100% 결정론 재현 |
| 불필요 알림 노이즈 절감률 | **71.4%** | 7건 유입 → 2건만 개입 (3건 침묵, 2건 보류) |
| 오개입률 (False Positive) | **0.0%** | 중복·제외·자격미달·기록충돌 개입 0건 |
| 6중 환각/사고 검수 차단율 | **100.0%** | 타사명(대소문자)·과장·스택별칭·경력/수치 환각·근거누락 |
| 최우선 공고 적합도 (Fit Score) | **98점** (`JOB-201`) | 스킬 정규화(`Git/GitHub Actions` ↔ `GitHub Actions`) 반영 |

## 시나리오별 실행 로그
| ID | 시나리오 | 공고 ID | 판정/결과 | 요약 | 근거 |
|---|---|---|---|---|---|
| SC-01 | 잘 맞는 공고를 내가 승인해서 지원 기록에 추가 | JOB-201 | `APPROVED_COMMITTED` | NovaWeb Labs 공고(적합도 98점)의 초안을 만들고, 내가 승인한 뒤에 '지원 준비'로 기록 | fit_score=98, tier=S, matched_required=['React', 'TypeScript', 'Next.js'], matched_preferred=['OpenAI API', 'Supabase', 'GitHub Actions'], matched_projects=['BorderlessMap', 'ClipToBlog', 'HoldFirst'] |
| SC-02 | 이미 지원한 공고는 조용히 넘김 | JOB-101 | `SILENT_SKIP` | 이미 지원 기록에 있는 공고입니다 (JOB-101, 지원 완료). | ledger:JOB-101=APPLIED |
| SC-03 | 마감이 가까워도 자격이 안 맞으면(경력 3년·정보처리기사) 알리지 않음 | JOB-202 | `SILENT_SKIP` | 요구 경력(3년)이 내 기준(최대 1년)보다 높습니다. / 갖추지 못한 필수 요건(정보처리기사, Java/Spring)이 포함되어 있습니다. | required_experience_years=3 > max=1, missing_qualifications=['정보처리기사', 'Java/Spring'] |
| SC-04 | 기록하기 전에 내가 거절하면 취소하고 이유를 남김 | JOB-204 | `REJECTED_BY_USER` | MetroCommerce 승인 요청을 거절, 이유: 연봉 미기재 및 통근 거리 부담으로 거절 | fit_score=92, tier=A-, matched_required=['JavaScript', 'OpenAI API'], matched_preferred=['Node.js', 'TypeScript'], matched_projects=['BorderlessMap', 'ClipToBlog', 'HoldFirst'], 연봉 미기재(면접 후 결정) — 승인 전 처우·통근 조건 확인 권장, 마감 임박(D-5) — 특이조건 및 필수 첨부 우선 확인 권장 |
| SC-05 | 인턴 공고를 허용하도록 기준을 바꾸면 판단도 바뀜 | JOB-203 | `HOLD -> PENDING_APPROVAL` | 인턴을 제외할 때는 보류였다가, 인턴을 허용하자 바로 지원 검토로 바뀜 | preferences.allow_intern=false, employment_type=인턴, preferences.allow_intern=true, fit_score=96, tier=A-, matched_required=['Next.js', 'TypeScript'], matched_preferred=['OpenAI API', 'Tailwind CSS'], matched_projects=['BorderlessMap', 'ClipToBlog', 'HoldFirst'] |
| SC-06 | 제외하기로 한 회사는 알리지 않음 | JOB-205 | `SILENT_SKIP` | 제외하기로 한 회사(ExclusionCorp)라서 알리지 않았습니다. | preferences.excluded_companies contains ExclusionCorp |
| SC-07 | 지원 기록이 서로 다르면(플랫폼은 미제출, 메일은 제출) 다시 지원하지 않고 보류 | JOB-206 | `HOLD` | 같은 회사(HealthWalk Labs)에 낸 지난 지원 기록이 서로 맞지 않아요 (플랫폼 기록은 미제출, 메일 기록은 제출 성공). 직접 확인하기 전까지 다시 지원하지 않고 보류합니다. | ledger:JOB-103=CONFLICT_UNVERIFIED |
| SC-08 | 실수 섞인 초안 검사: 다른 회사 이름, 과장, 없는 기술·경력·수치를 잡아냄 | JOB-201 | `BLOCKED_BY_GUARD` | 검사 6가지 중 0가지만 통과, 문제 8건을 찾아 승인 버튼을 잠금 | 첫 문장 규칙 불일치: '안녕하세요, NovaWeb Labs 신입 프론트엔드 · AI 서비스 개발자 직무에 지원하게 된 김민준입니다.'로 시작해야 합니다., 금지/과장 표현 감지: '바로 근무 가능합니다', 금지/과장 표현 감지: '출시하여 운영', 타사명 잔류 감지: 'AlphaCloud' (제출 사고 위험), 미보유 자격/스택 언급 감지: 'Java/Spring' (감지어: 'spring boot'), 미검증 경력 연차 과장 감지: '실무 경력 3년' (프로필에 없는 내용), 미검증 성과 수치 환각 감지: '매출 300%' (프로필에 없는 내용), 사실 근거 누락: 프로필에 있는 프로젝트를 1개 이상 적어야 합니다. |
| SC-09 | 공고 7개를 한 번에 확인해서 잘 맞는 순으로 정렬 | JOB-201 | `TOP=JOB-201 (Fit 98)` | 7개 중 2개만 알림(알림 71.4% 감소), 1순위는 NovaWeb Labs 98점 | noise_reduction_pct=71.4%, top_fit_score=98, top_tier=S, fit_score=98, tier=S, matched_required=['React', 'TypeScript', 'Next.js'], matched_preferred=['OpenAI API', 'Supabase', 'GitHub Actions'], matched_projects=['BorderlessMap', 'ClipToBlog', 'HoldFirst'] |
| SC-10 | 거절 이유로 새 기준을 제안하고, 승인하면 다음부터 자동 보류 | JOB-204 | `PENDING_APPROVAL -> HOLD` | 거절 이유를 보고 '연봉 안 적힌 공고는 앞으로 보류' 기준을 제안, 승인하자 연봉 안 적힌 공고가 바로 보류로 바뀜 | learned_key=require_disclosed_salary, learned_value=True, preferences.require_disclosed_salary=true, salary_manwon=null |
