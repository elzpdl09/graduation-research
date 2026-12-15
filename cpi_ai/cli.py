from __future__ import annotations
import argparse,json
from pathlib import Path
from .config import load_config,resolve_path
from .data import read_dataset,summarize,labeled_examples

def _ensure_not_source(target, source):
    if Path(target).resolve()==Path(source).resolve():
        raise ValueError("출력 경로가 원본 데이터 CSV와 같습니다. artifacts 등 별도 경로를 지정하세요.")

def main():
    p=argparse.ArgumentParser(prog="cpi-ai",description="캐릭터 능력 평가 연구 도구"); p.add_argument("--config")
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("report")
    e=sub.add_parser("embed"); e.add_argument("--model")
    s=sub.add_parser("search"); s.add_argument("query"); s.add_argument("--top-k",type=int,default=5); s.add_argument("--index"); s.add_argument("--character-id",help="검색 대상 캐릭터 ID를 결과에서 제외")
    q=sub.add_parser("qwen-score"); q.add_argument("description"); q.add_argument("--name",default="사용자 입력"); q.add_argument("--character-id"); q.add_argument("--few-shot",action="store_true",help="승인된 Train JSONL 예시만 few-shot으로 사용"); q.add_argument("--output")
    m=sub.add_parser("make-split"); m.add_argument("--output")
    v=sub.add_parser("evaluate"); v.add_argument("--predictions",required=True); v.add_argument("--split",required=True)
    hb=sub.add_parser("hybrid-build-index",help="BGE-M3 Train-only 인덱스 생성"); hb.add_argument("--model")
    hs=sub.add_parser("hybrid-score",help="BGE 검색 사례를 참조해 단일 캐릭터 평가"); hs.add_argument("--name",required=True); hs.add_argument("--description",required=True); hs.add_argument("--character-id"); hs.add_argument("--output")
    he=sub.add_parser("hybrid-evaluate",help="Validation 또는 최종 Test 하이브리드 평가"); he.add_argument("--split",choices=("validation","test"),required=True); he.add_argument("--output-dir")
    hr=sub.add_parser("hybrid-report",help="Qwen-only/Hybrid 비교 CSV 및 그래프 생성"); hr.add_argument("--output-dir")
    a=p.parse_args(); cfg=load_config(a.config); dataset=resolve_path(cfg["paths"]["dataset"]); records,headers=read_dataset(dataset)
    confirmed=bool(cfg.get("dataset",{}).get("human_labels_finalized",False))
    if a.cmd=="report": out={"dataset_path":str(dataset),"human_labels_finalized":confirmed,"training_examples_eligible":len(labeled_examples(records,allow_unconfirmed=confirmed)),**summarize(records,headers)}
    elif a.cmd=="embed":
        from .embedding import build_embedding_index
        out=build_embedding_index(records,a.model,config=cfg)
    elif a.cmd=="search":
        from .embedding import search_similar
        idx=Path(a.index) if a.index else resolve_path(cfg["paths"]["artifact_dir"])/"embeddings"/"characters_train.npz"
        out=search_similar(a.query,idx,a.top_k,config=cfg,exclude_character_id=a.character_id)
    elif a.cmd=="qwen-score":
        from .qwen import QwenScorer,save_prediction,select_qwen_few_shot_examples
        examples=[]
        if a.few_shot:
            from .evaluation import read_jsonl
            train_path=resolve_path(cfg["paths"]["artifact_dir"])/"data_preparation"/"qwen"/"train.jsonl"
            examples=select_qwen_few_shot_examples(read_jsonl(train_path),max_examples=3)
        out=QwenScorer(cfg).score(a.name,a.description,character_id=a.character_id,few_shot_examples=examples)
        if a.output:
            _ensure_not_source(a.output,dataset)
            save_prediction(out,a.output)
    elif a.cmd=="hybrid-build-index":
        from .embedding import build_embedding_index
        out=build_embedding_index(records,a.model,config=cfg)
    elif a.cmd=="hybrid-score":
        from .hybrid import HybridScorer
        from .qwen import save_prediction
        _ensure_not_source(a.output,dataset) if a.output else None
        out=HybridScorer(cfg).score(a.name,a.description,character_id=a.character_id)
        if a.output: save_prediction(out,a.output)
    elif a.cmd=="hybrid-evaluate":
        from .hybrid import evaluate_hybrid_split
        out=evaluate_hybrid_split(a.split,config=cfg,output_dir=a.output_dir)
    elif a.cmd=="hybrid-report":
        from .hybrid_reporting import audit_bge_pair_reference,build_comparison,generate_comparison_graphs
        out_dir=Path(a.output_dir) if a.output_dir else resolve_path(cfg["paths"]["hybrid_output_dir"])
        summaries=[build_comparison(split,config=cfg,output_dir=out_dir) for split in ("validation","test")]
        if all(s["hybrid_predictions_present"] for s in summaries):
            out={"bge_pair_reference":audit_bge_pair_reference(config=cfg),"bge_model_available":resolve_path(cfg["embedding"]["model_id"]).is_dir(),"summaries":summaries,"graphs":generate_comparison_graphs(out_dir),"output_dir":str(out_dir)}
        else:
            out={"bge_pair_reference":audit_bge_pair_reference(config=cfg),"bge_model_available":resolve_path(cfg["embedding"]["model_id"]).is_dir(),"summaries":summaries,"graphs":[],"graph_status":"하이브리드 Validation/Test 예측이 준비된 뒤 생성할 수 있습니다.","output_dir":str(out_dir)}
    elif a.cmd=="make-split":
        from .splits import make_split_manifest
        s=cfg["split"]; out=make_split_manifest(records,s["test_fraction"],s["validation_fraction"],s["seed"],labels_confirmed=confirmed)
        target=Path(a.output) if a.output else resolve_path(cfg["paths"]["artifact_dir"])/"split_manifest.json"
        _ensure_not_source(target,dataset)
        target.parent.mkdir(parents=True,exist_ok=True); target.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8"); out={"path":str(target),**out}
    else:
        from .evaluation import evaluate_predictions,read_jsonl
        manifest=json.loads(Path(a.split).read_text(encoding="utf-8"))
        canonical_path=resolve_path(cfg["paths"].get("split_manifest",str(resolve_path(cfg["paths"]["artifact_dir"])/"data_preparation"/"split_manifest.json")))
        if not canonical_path.is_file(): raise FileNotFoundError(f"준비된 split manifest를 찾지 못했습니다: {canonical_path}")
        canonical=json.loads(canonical_path.read_text(encoding="utf-8"))
        if manifest.get("character_ids")!=canonical.get("character_ids"): raise ValueError("평가 manifest의 split ID가 준비 산출물과 일치하지 않습니다.")
        test_csv=resolve_path(cfg["paths"].get("test_dataset",str(resolve_path(cfg["paths"]["artifact_dir"])/"data_preparation"/"splits"/"test.csv")))
        import csv
        with test_csv.open("r",encoding="utf-8-sig",newline="") as f: test_ids={r["character_id"] for r in csv.DictReader(f)}
        manifest_test=set(manifest.get("character_ids",{}).get("test",[]))
        if test_ids!=manifest_test: raise ValueError("manifest Test ID가 test.csv 행과 일치하지 않습니다.")
        out=evaluate_predictions(records,read_jsonl(a.predictions),test_ids,labels_confirmed=confirmed,expected_test_ids=manifest_test)
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
