from __future__ import annotations
import random
from typing import Any
from .data import CharacterRecord, labeled_examples, character_id_for_row
from .preparation import _allocate, _groups


def make_split_manifest(records: list[CharacterRecord], test_fraction: float=1/6, validation_fraction: float=1/6, seed: int=42, *, labels_confirmed: bool=False) -> dict[str,Any]:
    """Build a manifest with the same group allocator used by preparation.py."""
    if test_fraction<=0 or validation_fraction<0 or test_fraction+validation_fraction>=1:
        raise ValueError("분할 비율은 test>0, validation>=0, 합계<1 이어야 합니다.")
    if not labels_confirmed:
        raise ValueError("사람의 최종 라벨 확정 전에는 분할을 만들 수 없습니다. config.toml의 dataset.human_labels_finalized를 확인하세요.")
    examples=labeled_examples(records,allow_unconfirmed=True)
    if not examples:
        raise ValueError("분할 가능한 승인 완료 라벨 데이터가 없습니다.")
    items=[]
    for item in examples:
        row_number=int(item["row_number"])
        items.append({"row_number":row_number,"row":{"character_name":item["character_name"],"character_id":item.get("character_id") or character_id_for_row(row_number)},"scores":item["scores"],"valid":True,"approved":True})
    groups=_groups(items)
    if len(groups)<3:
        raise ValueError("작품/캐릭터 연결 그룹이 3개보다 적어 분할할 수 없습니다.")
    assignments=_allocate(groups,seed,test_fraction,validation_fraction)
    placed={split:[] for split in ("train","validation","test")}
    for group_key,group_items in groups.items():
        placed[assignments[group_key]].extend(group_items)
    result={
        "schema_version":1,
        "seed":seed,
        "fractions":{"train":1-test_fraction-validation_fraction,"validation":validation_fraction,"test":test_fraction},
        "counts":{},
        "character_ids":{},
        "row_numbers":{},
        "train_row_numbers":[],"validation_row_numbers":[],"test_row_numbers":[],
        "character_names":{},
        "grouping":"연결 성분: 같은 작품 또는 동일 캐릭터 이름이 연결되면 한 split에 유지",
        "labels_confirmed":True,
    }
    for split,split_items in placed.items():
        split_items.sort(key=lambda x:x["row_number"])
        ids=[item["row"]["character_id"] for item in split_items]
        rows=[int(item["row_number"]) for item in split_items]
        result["counts"][split]=len(ids)
        result["character_ids"][split]=ids
        result["row_numbers"][split]=rows
        result[split+"_row_numbers"]=rows
        result["character_names"][split]=[item["row"]["character_name"] for item in split_items]
    result["excluded_incomplete_rows"]=len(records)-len(examples)
    return result
