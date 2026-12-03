# 조현병 가상 환자 생성기

실제 환자 데이터 없이, PSYCHE의 환자 설정(MFC)과 TLC(Andreasen의 사고·언어·의사소통 척도) 기반 말투 지시를 합쳐 조현병 가상 환자 면담을 만든다.

- 입력: 진단, 나이, 성별, 환자 프로필 + TLC 말투 설정(예: 탈선 2단계) + 면담 질문
- 출력: 영어 면담(한국어 번역 가능)
- 모델을 학습시키지 않는다. PSYCHE처럼 지시문을 설계하는 방식이다.

## 비교 조건

| 조건 | MFC | 환자 지시문 |
|:--|:--|:--|
| A 원본 PSYCHE | 진단, 나이, 성별만으로 생성 | PSYCHE 원본 |
| B PSYCHE와 프로필 | 프로필을 더해 생성 | PSYCHE 원본 |
| C 우리 모델 | B와 같음 | `patient_model.system_prompt` (TLC 말투 지시를 맨 앞에) |

A 대 B는 프로필 효과, B 대 C는 말투 지시 효과다. 최근 결과: [reports/05_compare_arms.md](reports/05_compare_arms.md).

## 파일

| 경로 | 내용 |
| --- | --- |
| `src/psyche.py`, `psyche/` | PSYCHE 원본 구조: MFC 스키마, PatientHub 프롬프트, MFC 생성, 원본 환자 지시문 |
| `src/patient_model.py` | 우리 모델(조건 C)의 지시문 |
| `src/tlc.py` | TLC 정의와 단계 문구, 답변 단위 채점표, OpenAI 클라이언트, 비용 상한 |
| `src/compare_arms.py` | 3조건 비교: 생성, 번역, 블라인드 채점 파일, 채점 계산 |
| `src/main_study.py` | 본 생성과 평가: 프로필(사람 3명 × 4유형), MFC, 면담 생성(GPT, Claude), 번역, 오류 변형, 배치 채점, 사람 평가표, 판정. 계획은 `reports/07_main_plan.md`, 결과는 `reports/09_main_results.md` |
| `src/text_metrics.py` | 기술 지표(탈선 지수, 반복 구절 비율). 검증은 `reports/08_text_metrics.md` |
| `src/length_cutoff.py`, `src/der_levels.py` | 답 길이와 탈선 실험, 탈선 단계 문구를 원본 TLC 빈도에 맞춘 확인 실험. 결과는 `reports/06_length_cutoff.md` |
| `results/05_compare/` | 3조건 비교 최종 생성 결과(합성 자료): 면담 36개 영어, 한국어 번역, MFC 24개 |
| `reports/` | 개발 기록: v1(00, 01), PSYCHE + TLC(02), PSYCHE 규칙 빼기(03), 우리 모델 개발(04), 3조건 비교(05), 답 길이와 탈선 단계(06), TLC 원본 기준(tlc_original) |
| `data/` (git 제외) | `utterances/` 필요한 생성 면담 정리본, `compare/` 05의 원본과 채점 기록, `archive/` 그 밖의 실험 기록 |

01~04 실험 코드(v1 페르소나, 지표 세트, 지시문 변형 실험)는 `archive/persona-experiments` 브랜치에 있다. 그 이전 작업은 [`pre-persona` 브랜치](https://github.com/yyeonseoo/Tobedoc/tree/pre-persona/schizophrenia/before_persona).

## 실행

`schizophrenia/persona`에서 실행한다. 저장소 루트 `.env`에 `OPENAI_API_KEY`가 필요하다(절대 커밋 금지).

```
python src/compare_arms.py gen gpt-6.1-terra        # 면담 생성 -> data/compare/gpt-6.1-terra/
python src/compare_arms.py translate gpt-6.1-terra  # 한국어 번역 (GPT-4.1)
python src/compare_arms.py blind gpt-6.1-terra      # 블라인드 채점 파일
python src/compare_arms.py eval gpt-6.1-terra       # 채점 결과 계산
```

증상 코드: DER 탈선, TAN 주제 이탈, INC 지리멸렬, PER 보속, CLANG 음향 연상, POV 말의 빈곤. 단계 1~3.
