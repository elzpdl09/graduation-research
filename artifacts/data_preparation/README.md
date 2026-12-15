# 데이터 준비 결과

- 원본: `C:\Users\dkbae\Downloads\character_ability_dataset.csv` (cp949)
- 정제본: `C:\Users\dkbae\졸심연\artifacts\data_preparation\cleaned_dataset.csv` (UTF-8-SIG; 원본 보존)
- 전체 120행; 승인 120; 미승인 0; 검토 필요 0
- CPI 재계산: 120행; CPI 변경: 1행; 점수 셀 정규화: 1개
- 분할: train 80, validation 20, test 20; seed=42
- 작품/캐릭터 누수 검사: {"work_overlap": false, "character_overlap": false}
- human_labels_finalized=true
- Pair/Triplet은 의미 유사성의 사람 검토가 없어 만들지 않았습니다.
- Qwen few-shot 후보는 train에 한정하며 Validation/Test 정답을 프롬프트에 넣지 마세요.

## 검토 필요
- 없음

## 분할/모델 입력 파일
- canonical manifest: `C:\Users\dkbae\졸심연\artifacts\data_preparation\split_manifest.json`
- train: `C:\Users\dkbae\졸심연\artifacts\data_preparation\splits\train.csv`
- validation: `C:\Users\dkbae\졸심연\artifacts\data_preparation\splits\validation.csv`
- test: `C:\Users\dkbae\졸심연\artifacts\data_preparation\splits\test.csv`
- embedding_train: `C:\Users\dkbae\졸심연\artifacts\data_preparation\embedding\train.jsonl`
- embedding_validation: `C:\Users\dkbae\졸심연\artifacts\data_preparation\embedding\validation.jsonl`
- embedding_test: `C:\Users\dkbae\졸심연\artifacts\data_preparation\embedding\test.jsonl`
- qwen_train: `C:\Users\dkbae\졸심연\artifacts\data_preparation\qwen\train.jsonl`
- qwen_validation: `C:\Users\dkbae\졸심연\artifacts\data_preparation\qwen\validation.jsonl`
- qwen_test: `C:\Users\dkbae\졸심연\artifacts\data_preparation\qwen\test.jsonl`
