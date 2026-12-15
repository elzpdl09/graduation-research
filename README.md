# 캐릭터 능력 분석 및 CPI 연구

Python 3.12 프로젝트입니다. CPI 공식과 6개 평가 기준 및 승인 라벨을 유지합니다. 원본 `C:/Users/dkbae/Downloads/character_ability_dataset.csv`는 읽기 전용입니다.

## 데이터 및 분할

- 정제 데이터: `artifacts/data_preparation/cleaned_dataset.csv`
- 승인 원장: `artifacts/data_preparation/label_approvals.csv`
- 안정 ID: `row_0002` 형태로 CSV, JSONL, split manifest에 공통 적용
- Train 80 / Validation 20 / Test 20, seed 42
- 작품 및 캐릭터 그룹 누수를 막으며 모든 평가 결과는 ID로 대조
- CPI 공식: `(S1+S2+S3+S4+S6) × M5 × (1+0.1×S6)`

데이터 준비/점검:

```powershell
.venv\Scripts\python.exe -m cpi_ai.preparation
.venv\Scripts\python.exe -m cpi_ai report
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 하이브리드 추론

기본 임베딩 실험 코드와 하이브리드 추론 경로를 구분합니다. 하이브리드는 Sentence Transformers 형식의 BGE-M3 모델을 `models/bge-m3-finetuned`에서 읽고 canonical manifest의 승인된 Train 80개만 인덱싱합니다. 모델이 없으면 다른 모델로 대체하거나 자동 다운로드하지 않고 오류를 냅니다. Validation/Test는 질의만 가능하고, 검색에서 자기 ID와 중복 설명은 제외됩니다. 기본 Top 3, 참고 최저 유사도는 config의 `hybrid.min_similarity`로 조절합니다.

전달받은 `hybrid_handoff.zip`에는 `bge-m3-finetuned` 가중치가 없습니다. BGE pair CSV는 제공된 기존 자료로 보존했으며 이 단계에서 Pair/Triplet 생성이나 모델 학습에 사용하지 않았습니다. 모델 가중치를 받은 뒤 프로젝트의 `models/bge-m3-finetuned`에 배치해야 검색을 실행할 수 있습니다.

Qwen3.5-2B는 `Qwen/Qwen3.5-2B` 체크포인트를 `models/qwen3.5-2b`에서 로컬 로드합니다. 이 체크포인트는 conditional multimodal generation 구조이므로 Transformers의 `AutoProcessor`와 `AutoModelForMultimodalLM`을 사용하며, 현재 입력은 텍스트만 전달합니다. `prompts/qwen_final_prompt.txt`를 system prompt로 보내고 target에는 이름과 능력 설명만 들어갑니다. 검색 사례는 승인된 Train 행에서만 추려 참고로 전달합니다. 모델은 `score_1`~`score_6`과 `uncertainty_note`를 반환하고, `score_5`를 내부의 `score_5_multiplier`로 정규화합니다. CPI는 기존 Python 함수가 계산합니다. Qwen 파인튜닝은 없습니다.

```powershell
# BGE-M3 Train-only 검색 인덱스
.venv\Scripts\python.exe -m cpi_ai hybrid-build-index

# 캐릭터 한 건 평가
.venv\Scripts\python.exe -m cpi_ai hybrid-score --name "캐릭터명" --description "능력 설명"

# Validation으로 확인한 뒤 Test는 설정을 고정하고 최종 평가
.venv\Scripts\python.exe -m cpi_ai hybrid-evaluate --split validation
.venv\Scripts\python.exe -m cpi_ai hybrid-evaluate --split test
.venv\Scripts\python.exe -m cpi_ai hybrid-report
```

모델 추론 패키지는 `requirements-hybrid.txt` 또는 `requirements-colab.txt`를 사용합니다. PyTorch는 실제 런타임에 맞게 별도로 설치합니다. 이 PC는 CPU 전용 PyTorch를 사용하고 Intel Arc를 CUDA 장치로 가정하지 않습니다. Qwen processor는 torchvision도 필요하며, Colab에서는 현재 PyTorch 빌드에 맞는 torchvision을 사용해야 합니다. config는 `local_files_only=true`라서 로컬 모델 파일만 사용합니다.

## 기준선 및 산출물

Qwen 단독 결과와 실패 사례, BGE 학습용 pair 원본은 `artifacts/hybrid_evaluation/reference`에 보존됩니다. Test Qwen 결과는 성공 18/20, 실패 2/20입니다. 제공 CSV 기준 성공 사례 CPI MAE는 11.5722, 예측-정답 평균 오차는 -7.8167입니다. 실패 사례를 삭제하지 않습니다.

`hybrid-report`는 Validation/Test 비교 CSV와 요약을 만듭니다. 두 split의 Qwen 및 하이브리드 예측이 확보된 뒤 승인 CPI 분포, 캐릭터별 비교, 오차 분포, paired MAE, 과대·과소평가 비율의 6개 그래프를 생성합니다. paired MAE는 두 모델이 모두 성공한 동일 캐릭터 집합으로 계산하며 실패 수·비율은 별도로 기록합니다. Test 결과로 설정을 조정하지 않습니다.

현재 로컬 모델 파일은 준비되어 있고 BGE-M3 Train-only 인덱스는 생성되었습니다. Qwen 체크포인트도 로드 단계까지 확인했지만, Intel Arc가 PyTorch XPU로 노출되지 않는 CPU 전용 환경에서 단일 생성 요청이 장시간 완료되지 않아 Validation/Test 하이브리드 평가는 아직 수행하지 않았습니다. 따라서 하이브리드 성능 그래프는 생성된 것으로 간주하지 않습니다. CUDA 또는 지원되는 Intel XPU 환경에서 Validation을 먼저 실행한 뒤 설정을 고정하고 Test를 실행해야 합니다.
