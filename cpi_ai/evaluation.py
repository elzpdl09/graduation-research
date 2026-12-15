from __future__ import annotations
import json, math
from pathlib import Path
from typing import Any
from .data import CharacterRecord, SCORE_COLUMNS, calculate_cpi, character_id_for_row

def _average_ranks(values: list[float]) -> list[float]:
    ordered=sorted(enumerate(values),key=lambda x:x[1]); ranks=[0.0]*len(values); pos=0
    while pos<len(ordered):
        end=pos+1
        while end<len(ordered) and ordered[end][1]==ordered[pos][1]: end+=1
        rank=(pos+1+end)/2
        for i in range(pos,end): ranks[ordered[i][0]]=rank
        pos=end
    return ranks

def _pearson(x: list[float], y: list[float]) -> float|None:
    if len(x)<2:return None
    mx=sum(x)/len(x); my=sum(y)/len(y); dx=[v-mx for v in x]; dy=[v-my for v in y]
    den=math.sqrt(sum(v*v for v in dx)*sum(v*v for v in dy))
    return sum(a*b for a,b in zip(dx,dy))/den if den else None

def spearman(x: list[float], y: list[float]) -> float|None:
    if len(x)!=len(y): raise ValueError("입력 배열 길이가 다릅니다.")
    if len(x)<2:return None
    return _pearson(_average_ranks(x),_average_ranks(y))

def evaluate_predictions(records: list[CharacterRecord], predictions: list[dict[str,Any]], test_character_ids: set[str], *, labels_confirmed: bool=False, expected_test_ids: set[str] | None=None) -> dict[str,Any]:
    """Evaluate exactly the approved targets identified by the canonical Test IDs."""
    if not labels_confirmed:
        raise ValueError("최종 승인된 라벨만 평가할 수 있습니다.")
    expected=set(test_character_ids)
    if not expected:
        raise ValueError("Test character_id 집합이 비어 있습니다.")
    if expected_test_ids is not None and expected != set(expected_test_ids):
        raise ValueError("평가 manifest의 Test ID가 준비된 test.csv와 다릅니다.")
    truth={}
    for r in records:
        cid=r.character_id or character_id_for_row(r.row_number)
        if cid in expected and r.label_status=="complete" and r.label_approved:
            truth[cid]=r
    if set(truth)!=expected:
        missing=sorted(expected-set(truth))
        raise ValueError(f"승인된 Test 정답이 누락/미승인입니다: {missing[:10]}")
    pred={}
    required=set(SCORE_COLUMNS)
    for item in predictions:
        cid=item.get("character_id")
        if not isinstance(cid,str) or not cid:
            raise ValueError("예측 JSONL 항목에 character_id가 필요합니다.")
        if cid not in expected:
            raise ValueError(f"Test 외 ID가 예측 파일에 포함되었습니다: {cid}")
        if cid in pred:
            raise ValueError(f"예측 파일에 중복 character_id가 있습니다: {cid}")
        missing=required-set(item)
        if missing:
            raise ValueError(f"{cid} 예측 점수 누락: {sorted(missing)}")
        values={}
        for key in SCORE_COLUMNS:
            value=item[key]
            if isinstance(value,bool) or not isinstance(value,int):
                raise ValueError(f"{cid}의 {key}는 정수여야 합니다.")
            values[key]=value
        if any(not 0<=values[k]<=10 for k in ("score_1","score_2","score_3","score_4")):
            raise ValueError(f"{cid}의 S1~S4 점수가 허용 범위를 벗어났습니다.")
        if values["score_5_multiplier"] not in (1,2,4) or not 1<=values["score_6"]<=5:
            raise ValueError(f"{cid}의 M5 또는 S6가 허용 범위를 벗어났습니다.")
        pred[cid]={**item,"_validated_scores":values}
    if set(pred)!=expected:
        raise ValueError(f"예측 ID와 Test ID가 일치하지 않습니다. 누락={sorted(expected-set(pred))[:10]}")
    result={}
    for key in (*SCORE_COLUMNS,"CPI"):
        actual=[];guess=[]
        for cid in sorted(expected):
            r=truth[cid];p=pred[cid];scores=p["_validated_scores"]
            if key=="CPI":
                actual.append(calculate_cpi({k:int(v) for k,v in r.scores.items() if v is not None}))
                guess.append(calculate_cpi(scores))
            else:
                actual.append(float(r.scores[key]));guess.append(float(scores[key]))
        err=[a-b for a,b in zip(actual,guess)]
        result[key]={"n":len(actual),"mae":sum(abs(x) for x in err)/len(err),"rmse":math.sqrt(sum(x*x for x in err)/len(err)),"spearman":spearman(actual,guess)}
    return {"evaluated_character_ids":sorted(expected),"n":len(expected),"metrics":result}


def read_jsonl(path: str|Path) -> list[dict[str,Any]]:
    with Path(path).open(encoding="utf-8") as f:return [json.loads(line) for line in f if line.strip()]
