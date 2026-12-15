from __future__ import annotations
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from cpi_ai.data import calculate_cpi, read_dataset, labeled_examples, CharacterRecord
from cpi_ai.evaluation import spearman
from cpi_ai.qwen import parse_and_validate_json
from cpi_ai.splits import make_split_manifest
from cpi_ai.preparation import _score, _cpi_text, prepare_dataset
from cpi_ai.data import SCORE_COLUMNS
from cpi_ai.embedding import select_training_records, search_similar
from cpi_ai.qwen import build_prompt, select_qwen_few_shot_examples
from cpi_ai.evaluation import evaluate_predictions

class CoreTests(unittest.TestCase):
    def test_escaped_numeric_score_is_normalized(self):
        self.assertEqual(_score(r"\6", "score_4"), (6, None))

    def test_cpi_formula(self):
        scores={"score_1":3,"score_2":4,"score_3":4,"score_4":3,"score_5_multiplier":1,"score_6":2}
        self.assertAlmostEqual(calculate_cpi(scores),19.2)
    def test_complete_and_unlabeled_rows(self):
        headers=["character_name","ability_description","score_1","score_2","score_3","score_4","score_5_multiplier","score_6","CPI","label_review_status","label_approved","label_approval_source",*[f"score_{i}_approved" for i in range(1,7)]]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"sample.csv"
            rows=[{"character_name":"A","ability_description":"description","score_1":"1","score_2":"2","score_3":"3","score_4":"4","score_5_multiplier":"2","score_6":"3","CPI":"","label_review_status":"approved","label_approved":"true","label_approval_source":"test",**{f"score_{i}_approved":"true" for i in range(1,7)}},{"character_name":"B","ability_description":"text","score_1":"","score_2":"","score_3":"","score_4":"","score_5_multiplier":"","score_6":"","CPI":"","label_review_status":"pending_approval","label_approved":"false","label_approval_source":"",**{f"score_{i}_approved":"false" for i in range(1,7)}},{"character_name":"C","ability_description":"description","score_1":"1","score_2":"2","score_3":"3","score_4":"4","score_5_multiplier":"2","score_6":"3","CPI":"","label_review_status":"pending_approval","label_approved":"false","label_approval_source":"",**{f"score_{i}_approved":"false" for i in range(1,7)}}]
            with path.open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.DictWriter(f,fieldnames=headers); w.writeheader(); w.writerows(rows)
            records,_=read_dataset(path)
            self.assertEqual([r.label_status for r in records],["complete","unlabeled","complete"])
            self.assertEqual(labeled_examples(records),[])
            self.assertEqual([x["character_name"] for x in labeled_examples(records,allow_unconfirmed=True)],["A"])
    def test_reject_invalid_output(self):
        value='{"score_1":11,"score_2":0,"score_3":0,"score_4":0,"score_5_multiplier":1,"score_6":1}'
        with self.assertRaises(ValueError): parse_and_validate_json(value)
    def test_json_scores_and_cpi(self):
        value='prefix {"score_1":1,"score_2":2,"score_3":3,"score_4":4,"score_5_multiplier":2,"score_6":3,"uncertainty_note":""} suffix'
        result=parse_and_validate_json(value)
        self.assertAlmostEqual(result["CPI"],33.8)
    def test_spearman(self):
        self.assertAlmostEqual(spearman([1,2,3],[2,4,6]),1.0)
        self.assertAlmostEqual(spearman([1,2,3],[6,4,2]),-1.0)
    def test_split_no_overlap(self):
        records=[]
        for i in range(2,22):
            scores={"score_1":1,"score_2":1,"score_3":1,"score_4":1,"score_5_multiplier":1,"score_6":1}
            records.append(CharacterRecord(i,f"row-{i}","text",scores,None,"missing",{},"","complete",label_review_status="approved",label_approved=True,label_approval_source="test"))
        split=make_split_manifest(records,0.2,0.1,7,labels_confirmed=True)
        groups=[set(split[key+"_row_numbers"]) for key in ("train","validation","test")]
        self.assertFalse(groups[0]&groups[1]); self.assertFalse(groups[0]&groups[2]); self.assertFalse(groups[1]&groups[2])
        self.assertEqual(sum(map(len,groups)),20)
    def test_split_groups_same_character_versions(self):
        scores={"score_1":1,"score_2":1,"score_3":1,"score_4":1,"score_5_multiplier":1,"score_6":1}
        names=["same (work, form-a)","same (work, form-b)","a","b","c","d","e","f","g","h"]
        records=[CharacterRecord(i+2,name,"text",scores,None,"missing",{},"","complete",label_review_status="approved",label_approved=True,label_approval_source="test") for i,name in enumerate(names)]
        split=make_split_manifest(records,0.3,0.2,11,labels_confirmed=True)
        places={rid:part for part in ("train","validation","test") for rid in split[part+"_row_numbers"]}
        self.assertEqual(places[2],places[3])
    def test_split_blocked_until_human_confirmation(self):
        scores={"score_1":1,"score_2":1,"score_3":1,"score_4":1,"score_5_multiplier":1,"score_6":1}
        records=[CharacterRecord(i,f"row-{i}","text",scores,None,"missing",{},"","complete",label_review_status="approved",label_approved=True,label_approval_source="test") for i in range(3)]
        with self.assertRaises(ValueError): make_split_manifest(records,0.2,0.1,7)

    def test_preparation_csv_jsonl_manifest_and_cli_split_ids_match(self):
        headers=["character_name","ability_description","score_1","score_2","score_3","score_4","score_5_multiplier","score_6","CPI"]
        score={"score_1":1,"score_2":2,"score_3":3,"score_4":4,"score_5_multiplier":1,"score_6":2}
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); source=base/"source.csv"; output=base/"artifacts"; ledger=output/"label_approvals.csv"
            records=[]
            for i in range(12):
                work=i//2; name=f"Char{i:02d} (Work{work})"; values={k:str(v) for k,v in score.items()}
                records.append({"character_name":name,"ability_description":f"Description {i}",**values,"CPI":_cpi_text(score)})
            with source.open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(records)
            ledger_fields=["row_number","character_id","character_name",*SCORE_COLUMNS,*(f"score_{i}_approved" for i in range(1,7)),"label_review_status","label_approved","label_approval_source"]
            output.mkdir(parents=True)
            with ledger.open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.DictWriter(f,fieldnames=ledger_fields);w.writeheader()
                for offset,row in enumerate(records,start=2):
                    w.writerow({"row_number":offset,"character_id":f"row_{offset:04d}","character_name":row["character_name"],**{k:row[k] for k in SCORE_COLUMNS},**{f"score_{i}_approved":"true" for i in range(1,7)},"label_review_status":"approved","label_approved":"true","label_approval_source":"test"})
            report=prepare_dataset(source,output,seed=42,approvals_path=ledger)
            self.assertEqual(report["split_counts"],{"train":8,"validation":2,"test":2})
            manifest=json.loads((output/"split_manifest.json").read_text(encoding="utf-8"))
            from cpi_ai.data import read_dataset
            from cpi_ai.splits import make_split_manifest
            parsed,_=read_dataset(output/"cleaned_dataset.csv")
            cli_manifest=make_split_manifest(parsed,1/6,1/6,42,labels_confirmed=True)
            self.assertEqual(manifest["character_ids"],cli_manifest["character_ids"])
            split_ids={}
            for split in ("train","validation","test"):
                with (output/"splits"/f"{split}.csv").open(encoding="utf-8-sig",newline="") as f: csv_ids={r["character_id"] for r in csv.DictReader(f)}
                for model in ("embedding","qwen"):
                    json_ids={json.loads(line)["character_id"] for line in (output/model/f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line}
                    self.assertEqual(csv_ids,json_ids)
                self.assertEqual(csv_ids,set(manifest["character_ids"][split]))
                split_ids[split]=csv_ids
            self.assertFalse(split_ids["train"]&split_ids["validation"])
            self.assertFalse(split_ids["train"]&split_ids["test"])
            self.assertFalse(split_ids["validation"]&split_ids["test"])

    def test_training_index_selector_uses_only_canonical_train_ids(self):
        scores={k:1 for k in SCORE_COLUMNS}
        rows=[CharacterRecord(2+i,f"C{i} (W{i})","text",scores,1.0,"numeric",{},"","complete",label_review_status="approved",label_approved=True,character_id=f"id{i}") for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"manifest.json";p.write_text(json.dumps({"character_ids":{"train":["id0"],"validation":["id1"],"test":["id2"]}}),encoding="utf-8")
            selected,manifest=select_training_records(rows,{"paths":{"split_manifest":str(p)},"embedding":{"model_id":"test"}})
        self.assertEqual([r.character_id for r in selected],["id0"])
        self.assertNotIn("id1",{r.character_id for r in selected})
        self.assertNotIn("id2",{r.character_id for r in selected})

    def test_search_excludes_self_and_requires_train_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"index.npz"
            manifest=Path(tmp)/"manifest.json"
            manifest.write_text(json.dumps({"character_ids":{"train":["train-a","train-b"]}}),encoding="utf-8")
            np.savez_compressed(p,embeddings=np.array([[1,0],[0.9,0.1]],dtype=np.float32))
            metadata={"model_id":"test","split":"train","record_count":2,"character_ids":["train-a","train-b"],"row_numbers":[2,3],"character_names":["A","B"],"texts":["same text","other text"]}
            p.with_suffix('.npz.json').write_text(json.dumps(metadata),encoding="utf-8")
            class FakeModel:
                def encode(self,*args,**kwargs): return np.array([[1,0]],dtype=np.float32)
            with patch("cpi_ai.embedding.load_embedding_model",return_value=FakeModel()):
                results=search_similar("same text",p,top_k=2,config={"embedding":{},"paths":{"split_manifest":str(manifest)}},exclude_character_id="train-a")
            self.assertEqual([r["character_id"] for r in results],["train-b"])
            metadata["split"]="all"
            p.with_suffix('.npz.json').write_text(json.dumps(metadata),encoding="utf-8")
            with patch("cpi_ai.embedding.load_embedding_model",return_value=FakeModel()):
                with self.assertRaises(ValueError): search_similar("query",p,config={"embedding":{},"paths":{"split_manifest":str(manifest)}})

    def test_evaluation_requires_exact_approved_character_ids(self):
        scores={"score_1":1,"score_2":2,"score_3":3,"score_4":4,"score_5_multiplier":1,"score_6":2}
        row=CharacterRecord(2,"A (W)","text",scores,None,"missing",{},"","complete",label_review_status="approved",label_approved=True,character_id="id-a")
        prediction={"character_id":"id-a",**scores}
        result=evaluate_predictions([row],[prediction],{"id-a"},labels_confirmed=True,expected_test_ids={"id-a"})
        self.assertEqual(result["evaluated_character_ids"],["id-a"])
        self.assertEqual(result["n"],1)
        with self.assertRaises(ValueError): evaluate_predictions([row],[prediction],{"id-a"},labels_confirmed=True,expected_test_ids={"different"})
        unapproved=CharacterRecord(2,"A (W)","text",scores,None,"missing",{},"","complete",label_review_status="pending_approval",label_approved=False,character_id="id-a")
        with self.assertRaises(ValueError): evaluate_predictions([unapproved],[prediction],{"id-a"},labels_confirmed=True)

    def test_qwen_few_shots_are_approved_train_only_and_reason_keys_are_absent(self):
        scores={k:1 for k in SCORE_COLUMNS}
        rows=[{"split":"train","use_as_few_shot":True,"label_approved":True,"label_review_status":"approved","character_name":"Train","ability_description":"train text","scores":scores,"CPI":1.0},{"split":"validation","use_as_few_shot":True,"label_approved":True,"label_review_status":"approved","character_name":"Validation","ability_description":"val secret","scores":scores,"CPI":1.0},{"split":"test","use_as_few_shot":True,"label_approved":True,"label_review_status":"approved","character_name":"Test","ability_description":"test secret","scores":scores,"CPI":1.0}]
        selected=select_qwen_few_shot_examples(rows)
        self.assertEqual([r["character_name"] for r in selected],["Train"])
        cfg={"qwen":{"prompt_path":str(Path(__file__).resolve().parents[1]/"prompts"/"qwen_scoring_ko.txt")}}
        prompt=build_prompt("Target","target description",cfg,few_shot_examples=selected)
        self.assertIn("target description",prompt);self.assertNotIn("val secret",prompt);self.assertNotIn("test secret",prompt)
        self.assertNotIn("score_1_reason",prompt)
        with self.assertRaises(ValueError): build_prompt("Target","text",cfg,few_shot_examples=[rows[1]])

if __name__=="__main__": unittest.main()
