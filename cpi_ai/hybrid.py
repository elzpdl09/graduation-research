from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import load_config, resolve_path
from .data import CharacterRecord, calculate_cpi, character_id_for_row, read_dataset
from .embedding import load_embedding_model, search_similar, select_training_records
from .evaluation import evaluate_predictions
from .qwen import QwenScorer


def _manifest(config: dict[str, Any]) -> dict[str, Any]:
    path=resolve_path(config["paths"]["split_manifest"])
    if not path.is_file(): raise FileNotFoundError(f"canonical split manifest를 찾을 수 없습니다: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _record_id(row: CharacterRecord) -> str:
    return row.character_id or character_id_for_row(row.row_number)


class HybridScorer:
    """Train-only BGE-M3 retrieval + approved examples + Qwen3.5 scoring."""
    def __init__(self, config: dict[str, Any] | None = None, *, index_path: str | Path | None = None,
                 embedding_model=None, qwen_scorer: QwenScorer | None = None):
        self.config=config or load_config()
        self.records,_=read_dataset(resolve_path(self.config["paths"]["dataset"]))
        self.train_records,self.manifest=select_training_records(self.records,self.config)
        self.records_by_id={_record_id(r):r for r in self.records}
        self.train_by_id={_record_id(r):r for r in self.train_records}
        self.index_path=Path(index_path) if index_path else resolve_path(self.config["paths"]["artifact_dir"])/"embeddings"/"characters_train.npz"
        if not self.index_path.is_file():
            raise FileNotFoundError(f"BGE-M3 Train-only 인덱스를 먼저 생성하세요: python -m cpi_ai hybrid-build-index ({self.index_path})")
        self.embedding_model=embedding_model or load_embedding_model(config=self.config)
        self.qwen=qwen_scorer or QwenScorer(self.config)
        self.top_k=int(self.config.get("hybrid",{}).get("top_k",3))
        self.min_similarity=float(self.config.get("hybrid",{}).get("min_similarity",0.35))

    def score(self, name: str, description: str, *, character_id: str | None = None) -> dict[str, Any]:
        query=f"{name}\n{description}".strip()
        neighbors=search_similar(query,self.index_path,top_k=self.top_k,config=self.config,
                                 exclude_character_id=character_id,model=self.embedding_model)
        examples=[]
        for hit in neighbors:
            row=self.train_by_id.get(hit["character_id"])
            if row is None or not row.label_approved or row.label_status!="complete":
                raise ValueError(f"검색 결과가 승인된 Train 행이 아닙니다: {hit['character_id']}")
            if hit["similarity"] < self.min_similarity: continue
            examples.append({"split":"train","use_as_few_shot":True,"label_approved":True,
                "label_review_status":"approved","character_name":row.character_name,
                "ability_description":row.ability_description,
                "scores":{key:int(value) for key,value in row.scores.items() if value is not None},
                "similarity":hit["similarity"]})
        result=self.qwen.score(name,description,character_id=character_id,few_shot_examples=examples)
        result["retrieved_examples"]=[{"character_id":h["character_id"],"character_name":h["character_name"],
            "similarity":h["similarity"],"used_as_reference":any(e["character_name"]==h["character_name"] for e in examples)} for h in neighbors]
        result["reference_count"]=len(examples)
        result["retrieval_model_id"]=self.config["embedding"]["model_id"]
        result["retrieval_index_record_count"]=len(self.manifest["character_ids"]["train"])
        return result


def evaluate_hybrid_split(split: str, *, config: dict[str, Any] | None = None,
                          output_dir: str | Path | None = None, scorer: HybridScorer | None = None) -> dict[str, Any]:
    if split not in {"validation","test"}: raise ValueError("split은 validation 또는 test여야 합니다.")
    cfg=config or load_config(); manifest=_manifest(cfg); expected=set(manifest["character_ids"][split])
    records,_=read_dataset(resolve_path(cfg["paths"]["dataset"])); by_id={_record_id(r):r for r in records}
    if not expected or not expected.issubset(by_id): raise ValueError(f"{split} ID가 데이터셋과 일치하지 않습니다.")
    targets=[by_id[cid] for cid in manifest["character_ids"][split]]
    if any(not row.label_approved or row.label_status!="complete" for row in targets):
        raise ValueError(f"{split}에 승인되지 않았거나 불완전한 정답 라벨이 포함되어 있습니다.")
    engine=scorer or HybridScorer(cfg)
    engine.qwen.load()
    predictions=[]; failures=[]
    for row in targets:
        cid=_record_id(row)
        try:
            # Only name/description/ID cross the inference boundary; truth scores stay in this scope.
            result=engine.score(row.character_name,row.ability_description,character_id=cid)
            if result.get("character_id")!=cid:
                raise ValueError("예측 character_id가 질의 캐릭터 ID와 다릅니다.")
            predictions.append(result)
        except Exception as exc:
            failures.append({"character_id":cid,"character_name":row.character_name,"error":f"{type(exc).__name__}: {exc}"})
    success_ids={r["character_id"] for r in predictions}; failure_ids={r["character_id"] for r in failures}
    if success_ids&failure_ids or success_ids|failure_ids!=expected:
        raise ValueError("평가 성공/실패 ID가 canonical split ID를 정확히 덮지 않습니다.")
    metrics=evaluate_predictions(records,predictions,success_ids,
        labels_confirmed=bool(cfg.get("dataset",{}).get("human_labels_finalized",False)),
        expected_test_ids=success_ids) if predictions else {"n":0,"metrics":{}}
    result={"split":split,"target_count":len(targets),"success_count":len(predictions),
        "failure_count":len(failures),"success_rate":len(predictions)/len(targets),
        "predictions":predictions,"failures":failures,"metrics_on_successes":metrics}
    target=Path(output_dir) if output_dir else resolve_path(cfg["paths"]["hybrid_output_dir"])
    target.mkdir(parents=True,exist_ok=True)
    (target/f"hybrid_{split}_predictions.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in predictions),encoding="utf-8")
    (target/f"hybrid_{split}_failures.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in failures),encoding="utf-8")
    (target/f"hybrid_{split}_report.json").write_text(json.dumps({k:v for k,v in result.items() if k not in {"predictions","failures"}},ensure_ascii=False,indent=2),encoding="utf-8")
    return {k:v for k,v in result.items() if k not in {"predictions","failures"}} | {"output_dir":str(target)}

