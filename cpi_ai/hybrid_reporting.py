from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .config import load_config, resolve_path
from .data import CharacterRecord, calculate_cpi, character_id_for_row, read_dataset
from .evaluation import read_jsonl

SCORE_MAP={"score_1":"predicted_1","score_2":"predicted_2","score_3":"predicted_3","score_4":"predicted_4","score_5_multiplier":"predicted_5","score_6":"predicted_6"}


def _id(row: CharacterRecord) -> str:
    return row.character_id or character_id_for_row(row.row_number)


def _reference_rows(path: Path) -> list[dict[str,str]]:
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def _prediction(row: dict[str,str], cid: str) -> dict[str,Any]:
    scores={key:int(row[field]) for key,field in SCORE_MAP.items()}
    cpi=calculate_cpi(scores)
    if abs(cpi-float(row["predicted_cpi"]))>1e-5: raise ValueError(f"Qwen 기준 CPI가 점수 공식과 다릅니다: {cid}")
    return {"character_id":cid,"character_name":row["character_name"],**scores,"CPI":cpi}


def _load_hybrid_results(directory: Path, split: str):
    pred_path=directory/f"hybrid_{split}_predictions.jsonl"; fail_path=directory/f"hybrid_{split}_failures.jsonl"
    predictions=read_jsonl(pred_path) if pred_path.exists() else []
    failures=read_jsonl(fail_path) if fail_path.exists() else []
    return {r["character_id"]:r for r in predictions},{r["character_id"]:r for r in failures}


def _metrics(actual: list[float], predicted: list[float], total: int) -> dict[str,Any]:
    errors=[p-a for a,p in zip(actual,predicted)]
    n=len(errors)
    return {"total":total,"success_count":n,"failure_count":total-n,"success_rate":n/total if total else 0.0,
        "mae":sum(abs(e) for e in errors)/n if n else None,"bias_pred_minus_actual":sum(errors)/n if n else None,
        "overestimate_rate":sum(e>0 for e in errors)/n if n else None,
        "underestimate_rate":sum(e<0 for e in errors)/n if n else None,
        "tie_rate":sum(e==0 for e in errors)/n if n else None}


def audit_bge_pair_reference(*, config: dict[str,Any] | None=None) -> dict[str,Any]:
    """Audit the supplied pair file; these in-Train pairs are not a held-out model evaluation."""
    cfg=config or load_config(); path=resolve_path(cfg["paths"]["hybrid_reference_dir"])/"bge_training_pairs.csv"
    manifest=json.loads(resolve_path(cfg["paths"]["split_manifest"]).read_text(encoding="utf-8"))
    train=set(manifest["character_ids"]["train"])
    rows=_reference_rows(path)
    records,_=read_dataset(resolve_path(cfg["paths"]["dataset"])); by_id={_id(r):r for r in records}
    if any(r.get("query_id") not in train or r.get("candidate_id") not in train for r in rows):
        raise ValueError("BGE pair reference contains non-Train IDs.")
    if any(r.get("query_id")==r.get("candidate_id") for r in rows):raise ValueError("BGE pair reference contains self-pairs.")
    labels={r["label"] for r in rows}
    if not labels<={"0","1"}:raise ValueError("BGE pair labels must be binary 0/1.")
    for row in rows:
        query=by_id[row["query_id"]]; candidate=by_id[row["candidate_id"]]
        if row["query_name"]!=query.character_name or row["query_description"]!=query.ability_description:
            raise ValueError(f"BGE pair query data differs from canonical CSV: {row['query_id']}")
        if row["candidate_name"]!=candidate.character_name or row["candidate_description"]!=candidate.ability_description:
            raise ValueError(f"BGE pair candidate data differs from canonical CSV: {row['candidate_id']}")
    return {"path":str(path),"pair_count":len(rows),"query_count":len({r["query_id"] for r in rows}),
        "candidate_count":len({r["candidate_id"] for r in rows}),"positive_count":sum(r["label"]=="1" for r in rows),
        "negative_count":sum(r["label"]=="0" for r in rows),"all_endpoints_train":True,
        "held_out_evaluation":False,"status":"provided Train pair diagnostic only; not a held-out BGE model score"}


def build_comparison(split: str, *, config: dict[str,Any] | None=None, output_dir: str|Path|None=None) -> dict[str,Any]:
    if split not in {"validation","test"}:raise ValueError("split은 validation 또는 test여야 합니다.")
    cfg=config or load_config(); root=resolve_path(cfg["paths"]["artifact_dir"])/"data_preparation"
    manifest=json.loads(resolve_path(cfg["paths"]["split_manifest"]).read_text(encoding="utf-8")); expected=set(manifest["character_ids"][split])
    records,_=read_dataset(resolve_path(cfg["paths"]["dataset"])); by_id={_id(r):r for r in records}
    if not expected or not expected.issubset(by_id):raise ValueError("기준 split ID가 정제 데이터와 다릅니다.")
    reference_dir=resolve_path(cfg["paths"]["hybrid_reference_dir"])
    qwen_success_rows=_reference_rows(reference_dir/f"qwen_{split}_final.csv")
    qwen={row["id"]:_prediction(row,row["id"]) for row in qwen_success_rows}
    if split=="test": qwen_fail={row["id"]:row for row in _reference_rows(reference_dir/"qwen_test_failures.csv")}
    else:qwen_fail={}
    if set(qwen)&set(qwen_fail) or set(qwen)|set(qwen_fail)!=expected:raise ValueError(f"제공된 Qwen {split} 결과/실패 ID가 split 전체와 다릅니다.")
    for cid,failure in qwen_fail.items():
        if failure.get("character_name")!=by_id[cid].character_name:raise ValueError(f"Qwen 실패 기록의 캐릭터명이 데이터와 다릅니다: {cid}")
    for result_row in qwen_success_rows:
        cid=result_row["id"]
        if result_row["character_name"]!=by_id[cid].character_name:
            raise ValueError(f"Qwen 기준 결과 캐릭터명이 데이터와 다릅니다: {cid}")
        for key in SCORE_MAP:
            approved_field="approved_"+key.removeprefix("score_").removesuffix("_multiplier")
            if int(result_row[approved_field])!=int(by_id[cid].scores[key]):
                raise ValueError(f"Qwen 기준 결과 승인 점수가 데이터와 다릅니다: {cid} {key}")
    out=Path(output_dir) if output_dir else resolve_path(cfg["paths"]["hybrid_output_dir"])
    hybrid,hybrid_fail=_load_hybrid_results(out,split)
    hybrid_ran=(out/f"hybrid_{split}_report.json").is_file()
    if (set(hybrid)&set(hybrid_fail)) or (hybrid_ran and set(hybrid)|set(hybrid_fail)!=expected):
        raise ValueError(f"하이브리드 {split} 성공/실패 ID가 canonical split과 다릅니다.")
    rows=[]
    for cid in manifest["character_ids"][split]:
        truth=by_id[cid]
        actual=calculate_cpi({k:int(v) for k,v in truth.scores.items() if v is not None})
        if not truth.label_approved or truth.label_status!="complete":raise ValueError(f"미승인 정답이 비교 대상에 포함됨: {cid}")
        if cid in qwen and abs(float(next(r["approved_cpi"] for r in qwen_success_rows if r["id"]==cid))-actual)>1e-5:raise ValueError(f"Qwen CSV 승인 CPI와 현재 정답이 다릅니다: {cid}")
        q=qwen.get(cid); h=hybrid.get(cid)
        rows.append({"split":split,"character_id":cid,"character_name":truth.character_name,"approved_cpi":actual,
            "qwen_status":"success" if q else "failure","qwen_cpi":q.get("CPI") if q else "",
            "qwen_error_pred_minus_actual":q.get("CPI")-actual if q else "",
            "hybrid_status":"success" if h else ("failure" if hybrid_fail else "not_run"),
            "hybrid_cpi":h.get("CPI","") if h else "",
            "hybrid_error_pred_minus_actual":float(h["CPI"])-actual if h else "",
            "qwen_failure_reason":qwen_fail.get(cid,{}).get("error",""),
            "hybrid_failure_reason":hybrid_fail.get(cid,{}).get("error","")})
    out.mkdir(parents=True,exist_ok=True); target=out/f"comparison_{split}.csv"
    fields=list(rows[0]) if rows else []
    with target.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    qvals=[r for r in rows if r["qwen_status"]=="success"]
    hvals=[r for r in rows if r["hybrid_status"]=="success"]
    paired=[r for r in rows if r["qwen_status"]=="success" and r["hybrid_status"]=="success"]
    hybrid_ran=hybrid_ran or bool(hybrid or hybrid_fail)
    hybrid_metrics=_metrics([r["approved_cpi"] for r in hvals],[float(r["hybrid_cpi"]) for r in hvals],len(rows)) if hybrid_ran else {
        "total":len(rows),"success_count":0,"failure_count":0,"not_run_count":len(rows),"success_rate":None,
        "mae":None,"bias_pred_minus_actual":None,"overestimate_rate":None,"underestimate_rate":None,"tie_rate":None}
    qwen_metrics=_metrics([r["approved_cpi"] for r in qvals],[float(r["qwen_cpi"]) for r in qvals],len(rows))
    qwen_metrics["mean_inference_seconds"]=sum(float(r["inference_time"]) for r in qwen_success_rows)/len(qwen_success_rows) if qwen_success_rows else None
    hybrid_metrics["mean_inference_seconds"]=sum(float(r.get("inference_seconds",0)) for r in hvals)/len(hvals) if hvals and all(r.get("inference_seconds") is not None for r in hvals) else None
    summary={"split":split,"count":len(rows),"qwen":qwen_metrics,
        "hybrid":hybrid_metrics,
        "paired_success_count":len(paired),"paired_shared_success_rate":len(paired)/len(rows),
        "paired_qwen_mae":_metrics([r["approved_cpi"] for r in paired],[float(r["qwen_cpi"]) for r in paired],len(paired))["mae"] if paired else None,
        "paired_hybrid_mae":_metrics([r["approved_cpi"] for r in paired],[float(r["hybrid_cpi"]) for r in paired],len(paired))["mae"] if paired else None,
        "qwen_failure_ids":[r["character_id"] for r in rows if r["qwen_status"]=="failure"],
        "hybrid_failure_ids":[r["character_id"] for r in rows if r["hybrid_status"]=="failure"],"hybrid_predictions_present":bool(hybrid),"hybrid_evaluation_ran":hybrid_ran}
    (out/f"comparison_{split}_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    return summary|{"csv_path":str(target),"summary_path":str(out/f"comparison_{split}_summary.json")}


def generate_comparison_graphs(output_dir: str|Path) -> list[str]:
    """Create six comparison plots after both Qwen and hybrid CSVs exist for both splits."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    out=Path(output_dir); frames=[pd.read_csv(out/f"comparison_{s}.csv",encoding="utf-8-sig") for s in ("validation","test")]
    if any(not f["hybrid_status"].eq("success").any() for f in frames):
        raise ValueError("Validation/Test 하이브리드 예측이 모두 준비되어야 최종 비교 그래프를 생성할 수 있습니다.")
    paths=[]
    # 1-2: actual vs each system's successful CPI distribution, split-separated.
    for model,col,status in (("qwen","qwen_cpi","qwen_status"),("hybrid","hybrid_cpi","hybrid_status")):
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for ax,frame,split in zip(axes,frames,("validation","test")):
            ok=frame[frame[status]=="success"]
            ax.hist(frame.approved_cpi,bins=10,alpha=.5,label="Approved",density=True)
            ax.hist(ok[col].astype(float),bins=10,alpha=.5,label=f"{model.upper()} predicted",density=True)
            ax.set_title(split.capitalize());ax.set_xlabel("CPI");ax.set_ylabel("Density");ax.legend()
        fig.tight_layout();p=out/f"cpi_distribution_{model}.png";fig.savefig(p,dpi=160);plt.close(fig);paths.append(str(p))
    # 3: per-character paired predictions, one panel per split.
    fig,axes=plt.subplots(2,1,figsize=(15,10))
    for ax,frame,split in zip(axes,frames,("validation","test")):
        positions=np.arange(len(frame));ax.plot(positions,frame.approved_cpi,marker="o",label="Approved")
        q=frame.qwen_cpi.replace("",np.nan).astype(float);h=frame.hybrid_cpi.replace("",np.nan).astype(float)
        ax.plot(positions,q,marker=".",label="Qwen only");ax.plot(positions,h,marker=".",label="Hybrid")
        ax.set_title(split.capitalize());ax.set_ylabel("CPI");ax.set_xticks(positions);ax.set_xticklabels(frame.character_name,rotation=75,ha="right",fontsize=7);ax.legend()
    fig.tight_layout();p=out/"cpi_character_comparison.png";fig.savefig(p,dpi=160);plt.close(fig);paths.append(str(p))
    # 4: error distribution for successful predictions.
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,frame,split in zip(axes,frames,("validation","test")):
        for model in ("qwen","hybrid"):
            vals=frame.loc[frame[f"{model}_status"]=="success",f"{model}_error_pred_minus_actual"].astype(float)
            ax.hist(vals,bins=10,alpha=.5,label=model.upper())
        ax.axvline(0,color="black",linewidth=1);ax.set_title(split.capitalize());ax.set_xlabel("Predicted CPI − Approved CPI");ax.legend()
    fig.tight_layout();p=out/"cpi_error_distribution.png";fig.savefig(p,dpi=160);plt.close(fig);paths.append(str(p))
    # 5: paired-sample MAE; failures remain separately reported.
    summaries=[json.loads((out/f"comparison_{s}_summary.json").read_text(encoding="utf-8")) for s in ("validation","test")]
    fig,ax=plt.subplots(figsize=(7,4));x=np.arange(2);width=.34
    ax.bar(x-width/2,[s["paired_qwen_mae"] or 0 for s in summaries],width,label="Qwen only")
    ax.bar(x+width/2,[s["paired_hybrid_mae"] or 0 for s in summaries],width,label="Hybrid")
    ax.set_xticks(x,["Validation","Test"]);ax.set_ylabel("MAE");ax.legend();ax.set_title("Paired successful cases only")
    fig.tight_layout();p=out/"model_mae_comparison.png";fig.savefig(p,dpi=160);plt.close(fig);paths.append(str(p))
    # 6: over/under rates; ties and failures are reported separately.
    fig,axes=plt.subplots(1,2,figsize=(12,4));x=np.arange(2);width=.34
    for i,model in enumerate(("qwen","hybrid")):
        for ax,metric,title in ((axes[0],"overestimate_rate","Overestimation"),(axes[1],"underestimate_rate","Underestimation")):
            ax.bar(x+(i-.5)*width,[100*(s[model][metric] or 0) for s in summaries],width,label=model.upper())
            ax.set_xticks(x,["Validation","Test"]);ax.set_ylabel("Successful cases (%)");ax.set_title(title)
    axes[0].legend();axes[1].legend();fig.tight_layout();p=out/"over_under_rate_comparison.png";fig.savefig(p,dpi=160);plt.close(fig);paths.append(str(p))
    return paths

