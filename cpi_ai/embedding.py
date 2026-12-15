from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
from .config import load_config, resolve_path
from .data import CharacterRecord, character_id_for_row


def _prefix(model_id: str, text: str, *, query: bool = False) -> str:
    if "multilingual-e5" in model_id.lower() or "e5-" in model_id.lower():
        return ("query: " if query else "passage: ") + text
    return text


def load_embedding_model(model_id: str | None = None, config: dict[str, Any] | None = None):
    """Load SentenceTransformer lazily, respecting local_files_only."""
    cfg=config or load_config();settings=cfg["embedding"];model_id=model_id or settings["model_id"]
    try:
        from sentence_transformers import SentenceTransformer
        import torch
    except ImportError as exc:
        raise RuntimeError("임베딩 의존성이 없습니다. Colab requirements-colab.txt 또는 로컬 모델 환경 설정을 확인하세요.") from exc
    device=settings.get("device","auto")
    if device=="auto":
        if torch.cuda.is_available(): device="cuda"
        elif hasattr(torch,"xpu") and torch.xpu.is_available(): device="xpu"
        else: device="cpu"
    resolved_model=resolve_path(model_id)
    load_target=str(resolved_model) if resolved_model.exists() else model_id
    try:
        model=SentenceTransformer(load_target,device=device,local_files_only=settings.get("local_files_only",True))
    except Exception as exc:
        if settings.get("local_files_only",True):
            raise RuntimeError(f"모델 {model_id!r}이 로컬 캐시에 없습니다. 명시적으로 모델 다운로드를 허용하세요.") from exc
        raise
    model.max_seq_length=int(settings.get("max_sequence_length",512))
    return model


def _manifest_path(config: dict[str, Any]) -> Path:
    configured=config.get("paths",{}).get("split_manifest")
    return resolve_path(configured) if configured else resolve_path(config["paths"]["artifact_dir"])/"data_preparation"/"split_manifest.json"


def select_training_records(records: list[CharacterRecord], config: dict[str, Any] | None = None) -> tuple[list[CharacterRecord], dict[str, Any]]:
    """Select only approved Train IDs from the canonical preparation manifest."""
    cfg=config or load_config();path=_manifest_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"공식 split manifest를 찾지 못했습니다: {path}. preparation을 먼저 실행하세요.")
    manifest=json.loads(path.read_text(encoding="utf-8"))
    expected=manifest.get("character_ids",{}).get("train")
    if not isinstance(expected,list) or not expected or len(expected)!=len(set(expected)):
        raise ValueError("manifest의 train character_ids가 비었거나 중복되었습니다.")
    by_id={r.character_id or character_id_for_row(r.row_number):r for r in records}
    if len(by_id)!=len(records):
        raise ValueError("dataset에 중복 character_id가 있습니다.")
    missing=set(expected)-set(by_id)
    if missing:
        raise ValueError(f"manifest Train ID가 dataset에서 누락되었습니다: {sorted(missing)[:5]}")
    selected=[by_id[cid] for cid in expected]
    if any(not r.label_approved or r.label_status!="complete" for r in selected):
        raise ValueError("Train index 대상에 승인되지 않았거나 불완전한 라벨이 있습니다.")
    return selected,manifest


def encode_descriptions(records: list[CharacterRecord], model_id: str | None = None, config: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    cfg=config or load_config();model_id=model_id or cfg["embedding"]["model_id"]
    model=load_embedding_model(model_id,cfg)
    usable=[r for r in records if r.ability_description.strip()]
    texts=[_prefix(model_id,r.ability_description,query=False) for r in usable]
    vectors=model.encode(texts,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False)
    vectors=np.asarray(vectors,dtype=np.float32)
    ids=[r.character_id or character_id_for_row(r.row_number) for r in usable]
    metadata={"model_id":model_id,"dimension":int(vectors.shape[1]) if vectors.ndim==2 else 0,"record_count":len(usable),"split":"train","character_ids":ids,"row_numbers":[r.row_number for r in usable],"character_names":[r.character_name for r in usable],"texts":[r.ability_description for r in usable]}
    return vectors,metadata


def save_embedding_index(vectors: np.ndarray, metadata: dict[str, Any], output_path: str | Path) -> tuple[Path, Path]:
    path=Path(output_path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,embeddings=np.asarray(vectors,dtype=np.float32))
    meta_path=path.with_suffix(path.suffix+".json")
    meta_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    return path,meta_path


def build_embedding_index(records: list[CharacterRecord], model_id: str | None = None, output_path: str | Path | None = None, config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg=config or load_config()
    train_records,manifest=select_training_records(records,cfg)
    vectors,metadata=encode_descriptions(train_records,model_id,cfg)
    expected=set(manifest["character_ids"]["train"])
    if set(metadata["character_ids"])!=expected or len(metadata["character_ids"])!=len(expected):
        raise ValueError("생성 인덱스 ID가 공식 Train ID와 일치하지 않습니다.")
    target=Path(output_path) if output_path else resolve_path(cfg["paths"]["artifact_dir"])/"embeddings"/"characters_train.npz"
    data_file,metadata_file=save_embedding_index(vectors,metadata,target)
    return {"data_path":str(data_file),"metadata_path":str(metadata_file),"split":"train","indexed_character_ids":metadata["character_ids"],"model_id":metadata["model_id"],"dimension":metadata["dimension"],"record_count":metadata["record_count"]}


def search_similar(query: str, index_path: str | Path, top_k: int = 5, model_id: str | None = None, config: dict[str, Any] | None = None, *, exclude_character_id: str | None = None, model=None) -> list[dict[str, Any]]:
    cfg=config or load_config();index=Path(index_path);meta_path=index.with_suffix(index.suffix+".json")
    if not index.is_file() or not meta_path.is_file():raise FileNotFoundError(f"임베딩 인덱스 또는 메타데이터를 찾을 수 없습니다: {index}")
    metadata=json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("split")!="train":raise ValueError("검색 인덱스는 Train 데이터로만 생성해야 합니다.")
    if len(metadata.get("character_ids",[]))!=int(metadata.get("record_count",-1)):raise ValueError("인덱스 ID 수와 record_count가 일치하지 않습니다.")
    manifest_path=_manifest_path(cfg)
    if not manifest_path.is_file():raise FileNotFoundError(f"canonical split manifest를 찾지 못했습니다: {manifest_path}")
    canonical=json.loads(manifest_path.read_text(encoding="utf-8"))
    if set(metadata["character_ids"])!=set(canonical.get("character_ids",{}).get("train",[])):
        raise ValueError("검색 인덱스 ID가 canonical Train ID와 다릅니다.")
    model_id=model_id or metadata["model_id"]
    if model_id!=metadata["model_id"]:raise ValueError(f"인덱스 모델({metadata['model_id']})과 검색 모델({model_id})이 다릅니다.")
    model=model or load_embedding_model(model_id,cfg)
    query_vector=model.encode([_prefix(model_id,query,query=True)],convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False)[0]
    vectors=np.load(index)["embeddings"]
    if vectors.shape[0]!=len(metadata["character_ids"]):raise ValueError("인덱스 벡터 수와 character_id 수가 일치하지 않습니다.")
    similarities=vectors@np.asarray(query_vector,dtype=np.float32)
    excluded_ids={exclude_character_id} if exclude_character_id else set()
    exact_query=query.strip()
    excluded_ids.update(cid for cid,text in zip(metadata["character_ids"],metadata["texts"]) if text.strip()==exact_query)
    candidates=[i for i,cid in enumerate(metadata["character_ids"]) if cid not in excluded_ids]
    candidates.sort(key=lambda i:(-float(similarities[i]),metadata["character_ids"][i]))
    if top_k <= 0: return []
    order=[]; seen_ids=set(); seen_texts=set()
    for i in candidates:
        cid=metadata["character_ids"][i]
        normalized=" ".join(metadata["texts"][i].casefold().split())
        if cid in seen_ids or not normalized or normalized in seen_texts: continue
        seen_ids.add(cid); seen_texts.add(normalized); order.append(i)
        if len(order)>=max(0,top_k): break
    return [{"rank":rank+1,"character_id":metadata["character_ids"][j],"row_number":metadata["row_numbers"][j],"character_name":metadata["character_names"][j],"similarity":float(similarities[j]),"ability_description":metadata["texts"][j]} for rank,j in enumerate(order)]
