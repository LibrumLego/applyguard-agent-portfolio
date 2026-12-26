# ApplyGuard

**새 채용 공고를 대신 걸러 보고, 사실만 담은 자기소개 초안을 준비한 뒤, 기록을 바꾸기 직전에 멈춰 내 승인을 받는 AI 에이전트**

신입 개발자 구직자를 위해 LangChain Deep Agents로 혼자 만들었습니다. 공고를 많이 내 주는 도구가 아니라, 맞는 곳에 실수 없이 내도록 돕는 도구입니다.

`2026 LangChain Personal Agent Hackathon` 출품작 · 개인 프로젝트 · 2026.12

> 이 저장소는 포트폴리오 공개를 위해 새 Git 이력으로 구성한 코드 사본입니다. 대회 제출 문서와 시연 영상은 포함하지 않았습니다. 공고·회사·지원자는 모두 가상 데이터입니다.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangChain Deep Agents](https://img.shields.io/badge/LangChain-Deep%20Agents-1C3C3C?logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-47%20passed-2E7D32)

## 화면

<table>
  <tr>
    <td width="50%"><img src="docs/images/01_today.jpg" alt="공고 7건 중 볼 2건을 위로 올린 화면"></td>
    <td width="50%"><img src="docs/images/02_blocked.jpg" alt="실수 섞인 초안의 이유를 알려 주고 등록 버튼을 잠근 화면"></td>
  </tr>
  <tr>
    <td align="center"><sub>공고 7건 중 볼 2건만 위로, 이 공고만의 조건을 먼저</sub></td>
    <td align="center"><sub>다른 회사 이름·없는 경력이 섞이면 이유를 알리고 등록 잠금</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/03_approval.jpg" alt="실제 모델이 기록을 바꾸기 직전에 멈춘 화면"></td>
    <td><img src="docs/images/04_ready.jpg" alt="승인한 초안과 제출 전 확인할 것"></td>
  </tr>
  <tr>
    <td align="center"><sub>실제 모델이 처리하다가 기록 직전에 멈추고 승인 요청</sub></td>
    <td align="center"><sub>승인한 초안과 제출 전에 확인할 것</sub></td>
  </tr>
</table>

## 어떻게 동작하나

```mermaid
flowchart TD
  E[새 공고 도착] --> J{Deep Agent가<br/>공고 판단}
  J -->|잘 맞음| D[초안 준비]
  J -->|지원 기록이 서로 다름| H[보류하고 확인 요청]
  J -->|이미 지원·자격 미달<br/>·제외 회사| S[조용히 넘김]
  D --> V{초안 검사 6가지}
  V -->|실패| D
  V -->|통과| I[멈추고 승인 요청]
  I -->|승인| W[지원 기록 저장]
  I -->|거절| P[거절 이유로 새 기준 제안]
```

판단과 검사는 항상 같은 결과를 내는 **규칙 도구**가 맡고, LLM은 어떤 도구를 어떤 순서로 부를지와 사용자에게 할 설명만 맡습니다. 지원 이력이나 자격 같은 사실을 LLM이 추측하면 바로 지원 실수로 이어지기 때문입니다.

## 구현에서 다룬 문제

| 문제 | 구현 | 코드 |
| --- | --- | --- |
| 에이전트가 확인 없이 기록을 바꿈 | 상태를 바꾸는 도구 2종에만 `interrupt_on`을 걸고, 승인·수정·거절로 재개. 서브에이전트 2종은 읽기 도구만 보유 | [`agent.py`](src/applyguard/agent.py) |
| 초안에 다른 회사 이름, 없는 기술·경력·수상이 섞임 | 6가지 검사를 통과하지 못하면 화면의 버튼뿐 아니라 저장 함수에서도 거부 | [`tools.py`](src/applyguard/tools.py) |
| 볼 필요 없는 공고까지 알림 | 중복·경력·자격·제외 회사는 조용히 넘기고, 기록이 엇갈리면 보류 | [`tools.py`](src/applyguard/tools.py) |
| 같은 이유로 계속 거절하게 됨 | 거절 이유에서 새 기준을 제안하고, 승인하면 다음 공고부터 적용 | [`tools.py`](src/applyguard/tools.py) |
| 에이전트가 정말 그렇게 동작했는지 알기 어려움 | 부른 도구, 승인 화면, 데이터 변경을 실행마다 JSON으로 저장하고 자동 판정 | [`run_agent_events.py`](run_agent_events.py) |

## 만들면서 고친 것

**없는 경력을 막는 방식을 뒤집었습니다.** 처음에는 "인턴으로 일했습니다" 같은 표현을 하나씩 막았는데, "실무 경험이 있어 빠르게 적응하겠습니다"처럼 말만 바꾸면 계속 빠져나갔습니다. 프로필에 없는 경력·수상·자격증은 기본으로 막고, 없다고 밝히거나 앞으로 쌓겠다는 문장만 통과시키도록 바꿨습니다. 막아야 할 문장 100개와 통과해야 할 문장 105개를 회귀 테스트로 남겼습니다.

**에이전트의 "검사 통과"라는 말을 믿지 않게 했습니다.** 실제 모델이 검사를 마친 초안을 고쳐 쓰고도 "통과했다"고 답한 적이 있습니다. 바꾼 글은 다시 검사하도록 지시를 고치고, 사용자에게 보여 준 초안이 검사를 통과한 글과 글자까지 같은지 실행 기록에서 확인합니다.

## 검증

| 항목 | 결과 |
| --- | --- |
| 실제 모델 실행 (`gpt-6.2-sol`, 상황 10종 × 3회) | 30회 모두 기대대로 동작, 승인 없이 데이터가 바뀐 실행 0회 · [기록](runs/agent/summary.md) |
| API 키 없는 데모 모델 실행 | 6종 모두 통과 · [기록](runs/agent_offline/summary.md) |
| 자동 테스트 | 47개 통과 |

아래는 같은 상황을 LangSmith로 추적한 화면입니다. 왼쪽이 승인 전, 오른쪽이 승인 후입니다. 기록을 바꾸는 `tool_apply_user_decision`은 승인한 뒤에만 실행됩니다.

<p align="center"><img src="docs/images/06_langsmith.jpg" width="640" alt="LangSmith 추적 화면. 왼쪽은 승인 전, 오른쪽은 승인 후"></p>

### 한계

- 공고와 정답을 직접 만든 예제라서 실제 채용 공고에 대한 정확도를 뜻하지 않습니다.
- 위 실행의 승인·거절 답은 상황마다 미리 정해 두었습니다. 사람이 실시간으로 누른 기록이 아닙니다.
- 초안 검사는 규칙 기반이라 새로운 과장 표현은 놓칠 수 있습니다.
- 실제 모델 검증은 한 가지로만 했습니다. 실행 30회에서 에이전트는 서브에이전트에 맡기지 않고 도구를 직접 불렀습니다.
- 공고 수집과 지원서 제출은 자동화하지 않습니다.

## 실행하기

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS·Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py             # 화면 (API 키 없이 승인 흐름까지 체험 가능)
pytest                           # 자동 테스트 47개
python run_agent_events.py --offline   # 에이전트 실행 6종 (API 키 없이)
```

실제 모델로 돌리려면 `.env.example`을 `.env`로 복사해 `OPENAI_API_KEY`를 넣고 `python run_agent_events.py`를 실행합니다. `LANGSMITH_API_KEY`도 넣으면 추적이 자동으로 켜집니다.

## 구조

| 위치 | 역할 |
| --- | --- |
| `src/applyguard/tools.py` | 공고 판단, 적합도 점수, 초안 검사, 기준 제안, 기록 저장 |
| `src/applyguard/agent.py` | Deep Agent 구성, 승인 요청과 재개, API 키 없는 데모 모델 |
| `app.py` | Streamlit 화면 |
| `run_agent_events.py` | 상황별 에이전트 실행과 자동 판정 |
| `run_demo_scenarios.py` | 규칙 시나리오 10개와 지표 생성 |
| `runs/` | 실행 기록 |

기획, 규칙 설계, 구현, 검증을 혼자 진행했고, 구현과 검토에 AI 코딩 도구를 사용했습니다.
