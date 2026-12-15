from __future__ import annotations

import tempfile
import unittest
import csv
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cpi_ai.data import CharacterRecord, SCORE_COLUMNS
from cpi_ai.embedding import search_similar
from cpi_ai.hybrid import HybridScorer
from cpi_ai.hybrid_reporting import _metrics, generate_comparison_graphs
from cpi_ai.qwen import build_messages, parse_and_validate_json


class HybridIntegrationTests(unittest.TestCase):
    def test_qwen35_score_5_alias_is_normalized_and_cpi_calculated(self):
        result=parse_and_validate_json('{"score_1":1,"score_2":2,"score_3":3,"score_4":4,"score_5":2,"score_6":3,"uncertainty_note":""}')
        self.assertEqual(result["score_5_multiplier"],2)
        self.assertAlmostEqual(result["CPI"],33.8)
        with self.assertRaises(ValueError):
            parse_and_validate_json('{"score_1":1,"score_2":2,"score_3":3,"score_4":4,"score_5":2,"score_5_multiplier":4,"score_6":3}')

    def test_official_prompt_is_system_and_references_are_train_only(self):
        prompt=Path(__file__).resolve().parents[1]/"prompts"/"qwen_final_prompt.txt"
        scores={key:1 for key in SCORE_COLUMNS}
        examples=[{"split":"train","use_as_few_shot":True,"label_approved":True,"label_review_status":"approved",
            "character_name":"Train","ability_description":"train description","scores":scores}]
        messages=build_messages("Target","target description",{"qwen":{"prompt_path":str(prompt)}},few_shot_examples=examples)
        self.assertEqual(messages[0]["role"],"system")
        self.assertIn("[S1]",messages[0]["content"])
        self.assertIn("train description",messages[1]["content"])
        self.assertIn("target description",messages[1]["content"])
        self.assertNotIn("approved_cpi",messages[1]["content"])
        self.assertNotIn("Validation secret",messages[1]["content"])

    def test_hybrid_passes_only_approved_train_references_and_filters_low_similarity(self):
        scores={key:1 for key in SCORE_COLUMNS}
        train=CharacterRecord(2,"Train (Work)","train ability",scores,1.0,"numeric",{},"","complete",
            label_review_status="approved",label_approved=True,character_id="train-id")
        low=CharacterRecord(3,"Low (Work)","low ability",scores,1.0,"numeric",{},"","complete",
            label_review_status="approved",label_approved=True,character_id="low-id")
        class FakeQwen:
            def __init__(self): self.received=None
            def score(self,name,description,**kwargs):
                self.received=(name,description,kwargs["few_shot_examples"])
                return {"character_id":kwargs["character_id"],"CPI":12.0}
        engine=object.__new__(HybridScorer)
        engine.config={"embedding":{"model_id":"local-bge"}}
        engine.index_path=Path("unused.npz");engine.embedding_model=object();engine.top_k=3;engine.min_similarity=.5
        engine.train_by_id={"train-id":train,"low-id":low};engine.manifest={"character_ids":{"train":["train-id","low-id"]}};engine.qwen=FakeQwen()
        hits=[{"character_id":"train-id","character_name":"Train (Work)","similarity":.8},
              {"character_id":"low-id","character_name":"Low (Work)","similarity":.2}]
        with patch("cpi_ai.hybrid.search_similar",return_value=hits):
            result=engine.score("Target","target description",character_id="validation-id")
        name,description,examples=engine.qwen.received
        self.assertEqual((name,description),("Target","target description"))
        self.assertEqual([x["character_name"] for x in examples],["Train (Work)"])
        self.assertEqual(result["reference_count"],1)
        self.assertEqual(result["retrieval_index_record_count"],2)

    def test_metrics_preserve_failure_denominator(self):
        result=_metrics([10.0,20.0],[12.0,18.0],4)
        self.assertEqual(result["success_count"],2)
        self.assertEqual(result["failure_count"],2)
        self.assertEqual(result["success_rate"],.5)
        self.assertEqual(result["mae"],2.0)

    def test_comparison_graph_generator_writes_six_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["MPLCONFIGDIR"]=str(Path(tmp)/"mplconfig")
            Path(os.environ["MPLCONFIGDIR"]).mkdir()
            import matplotlib
            matplotlib.use("Agg")
            out=Path(tmp)
            fields=["split","character_id","character_name","approved_cpi","qwen_status","qwen_cpi",
                "qwen_error_pred_minus_actual","hybrid_status","hybrid_cpi","hybrid_error_pred_minus_actual"]
            for split in ("validation","test"):
                rows=[]
                for i,(actual,qwen,hybrid) in enumerate(((10.0,12.0,11.0),(20.0,18.0,22.0))):
                    rows.append({"split":split,"character_id":f"{split}-{i}","character_name":f"C{i}","approved_cpi":actual,
                        "qwen_status":"success","qwen_cpi":qwen,"qwen_error_pred_minus_actual":qwen-actual,
                        "hybrid_status":"success","hybrid_cpi":hybrid,"hybrid_error_pred_minus_actual":hybrid-actual})
                with (out/f"comparison_{split}.csv").open("w",encoding="utf-8-sig",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
                summary={"qwen":{"mae":2,"overestimate_rate":.5,"underestimate_rate":.5},
                    "hybrid":{"mae":1.5,"overestimate_rate":.5,"underestimate_rate":.5},
                    "paired_qwen_mae":2,"paired_hybrid_mae":1.5}
                (out/f"comparison_{split}_summary.json").write_text(json.dumps(summary),encoding="utf-8")
            paths=generate_comparison_graphs(out)
            self.assertEqual(len(paths),6)
            self.assertTrue(all(Path(p).is_file() for p in paths))

    def test_search_deduplicates_matching_descriptions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"index.npz";manifest=Path(tmp)/"manifest.json"
            manifest.write_text('{"character_ids":{"train":["a","b","c"]}}',encoding="utf-8")
            np.savez_compressed(path,embeddings=np.array([[1,0],[.99,.01],[.8,.2]],dtype=np.float32))
            meta={"model_id":"test","split":"train","record_count":3,"character_ids":["a","b","c"],
                "row_numbers":[2,3,4],"character_names":["A","B","C"],"texts":["duplicate","duplicate","other"]}
            path.with_suffix(".npz.json").write_text(__import__("json").dumps(meta),encoding="utf-8")
            class FakeModel:
                def encode(self,*args,**kwargs): return np.array([[1,0]],dtype=np.float32)
            cfg={"paths":{"split_manifest":str(manifest)},"embedding":{}}
            with patch("cpi_ai.embedding.load_embedding_model",return_value=FakeModel()):
                hits=search_similar("query",path,top_k=3,config=cfg)
            self.assertEqual([x["character_id"] for x in hits],["a","c"])


if __name__=="__main__":
    unittest.main()
