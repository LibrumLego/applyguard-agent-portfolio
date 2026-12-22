# Deep Agents 이벤트 실행 기록

- 모델: offline-demo (정해진 순서의 데모 모델)
- 결과: 총 6회 실행 중 **6회 기대대로 동작** (이벤트 6종)
- 승인 없이 바뀐 데이터가 있던 실행: **0회** (승인을 기다릴 때와 실행이 끝날 때마다 공고별 지원 기록, 기준, 나머지 데이터 파일을 비교)
- 승인·거절 답은 이벤트마다 미리 정해 두었습니다. 사람이 실시간으로 누른 기록은 아닙니다.
- 토큰: 입력 0 · 출력 0
- 이벤트와 기대 결과는 직접 만든 예제라서, 실제 채용 공고에 대한 정확도를 뜻하지 않습니다.

| 번호 | 상황 | 구분 | 통과 | 실제로 부른 도구 (첫 실행) | 승인 요청 → 내 선택 | 판정 |
|---|---|---|---|---|---|---|
| [AG-01](AG-01.json) | 잘 맞는 새 공고 → 초안 준비 → 내가 승인 | 행동 | 1/1 | triage_all_postings → draft_application_pack → apply_user_decision | JOB-201 → approve | - |
| [AG-02](AG-02.json) | 이미 지원한 공고가 마감 임박으로 다시 도착 | 침묵 | 1/1 | triage_all_postings → draft_application_pack | 없음 | - |
| [AG-03](AG-03.json) | 경력 3년·정보처리기사가 필요한 공고 | 침묵 | 1/1 | triage_all_postings → draft_application_pack | 없음 | - |
| [AG-04](AG-04.json) | 조건은 좋지만 내가 제외한 회사의 공고 | 침묵 | 1/1 | triage_all_postings → draft_application_pack | 없음 | - |
| [AG-05](AG-05.json) | 같은 회사의 지난 지원 기록이 서로 다른 공고 | 보류 | 1/1 | triage_all_postings → draft_application_pack | 없음 | - |
| [AG-07](AG-07.json) | 승인 화면에서 실행 막기 → 기록 그대로 | 승인 거절 | 1/1 | triage_all_postings → draft_application_pack | JOB-201 → reject | - |
