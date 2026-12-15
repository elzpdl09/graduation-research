from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .config import load_config, resolve_path
from .data import calculate_cpi

SCORE_KEYS = ("score_1", "score_2", "score_3", "score_4", "score_5_multiplier", "score_6")


def select_qwen_few_shot_examples(records: list[dict[str, Any]], max_examples: int | None = None) -> list[dict[str, Any]]:
    """Return only approved training rows explicitly marked for few-shot use."""
    selected=[]
    if max_examples is not None and max_examples <= 0:
        return selected
    required=("score_1","score_2","score_3","score_4","score_5_multiplier","score_6")
    for row in records:
        if row.get("split")!="train" or row.get("use_as_few_shot") is not True or row.get("label_approved") is not True or row.get("label_review_status")!="approved":
            continue
        scores=row.get("scores")
        if not isinstance(scores,dict) or any(type(scores.get(key)) is not int for key in required):
            continue
        selected.append({"split":"train","use_as_few_shot":True,"label_approved":True,"label_review_status":"approved","character_name":str(row.get("character_name", "")),"ability_description":str(row.get("ability_description", "")),"scores":{key:scores[key] for key in required}})
        if max_examples is not None and len(selected)>=max_examples:
            break
    return selected


def build_prompt(name: str, description: str, config: dict[str, Any] | None = None, *, few_shot_examples: list[dict[str, Any]] | None = None) -> str:
    cfg=config or load_config()
    prompt_path=resolve_path(cfg["qwen"]["prompt_path"])
    template=prompt_path.read_text(encoding="utf-8")
    examples=few_shot_examples or []
    rendered=[]
    for example in examples:
        if example.get("split")!="train" or example.get("use_as_few_shot") is not True or example.get("label_approved") is not True or example.get("label_review_status")!="approved":
            raise ValueError("Qwen few-shot examples must be approved Train rows explicitly marked for few-shot use.")
        scores=example.get("scores")
        required=("score_1","score_2","score_3","score_4","score_5_multiplier","score_6")
        if not isinstance(scores,dict) or any(type(scores.get(key)) is not int for key in required):
            raise ValueError("few-shot example must contain all six integer scores.")
        if any(not 0<=scores[key]<=10 for key in ("score_1","score_2","score_3","score_4")) or scores["score_5_multiplier"] not in (1,2,4) or not 1<=scores["score_6"]<=5:
            raise ValueError("few-shot example has an out-of-range score.")
        prompt_scores={**scores,"score_5":scores.get("score_5_multiplier",scores.get("score_5"))}
        prompt_scores.pop("score_5_multiplier",None)
        rendered.append(json.dumps({"character_name":example.get("character_name",""),"ability_description":example.get("ability_description",""),"scores":prompt_scores},ensure_ascii=False))
    example_block=("Approved Train examples only (Validation/Test are excluded):\n"+"\n".join(rendered)) if rendered else ""
    if "{{CHARACTER_NAME}}" in template or "{{ABILITY_DESCRIPTION}}" in template:
        return template.replace("{{TRAIN_FEW_SHOT_EXAMPLES}}",example_block).replace("{{CHARACTER_NAME}}",name).replace("{{ABILITY_DESCRIPTION}}",description)
    target=f"\n\n[현재 평가 대상]\n캐릭터: {name}\n능력 설명: {description}\n\n출력 JSON 스키마: {{\"score_1\": 0, \"score_2\": 0, \"score_3\": 0, \"score_4\": 0, \"score_5\": 1, \"score_6\": 1, \"uncertainty_note\": \"\"}}"
    refs=("\n\n[승인된 Train 참고 사례 — 점수를 복사하지 말고 독립 평가]\n"+"\n".join(rendered)) if rendered else "\n\n[참고 사례 없음: 아래 입력만으로 독립 평가]"
    return template+refs+target


def build_messages(name: str, description: str, config: dict[str, Any] | None = None, *, few_shot_examples: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
    cfg=config or load_config(); path=resolve_path(cfg["qwen"]["prompt_path"]); template=path.read_text(encoding="utf-8")
    if "{{CHARACTER_NAME}}" in template or "{{ABILITY_DESCRIPTION}}" in template:
        return [{"role":"user","content":build_prompt(name,description,cfg,few_shot_examples=few_shot_examples)}]
    rendered=[]
    for example in few_shot_examples or []:
        if example.get("split")!="train" or example.get("use_as_few_shot") is not True or example.get("label_approved") is not True or example.get("label_review_status")!="approved":
            raise ValueError("Qwen 참고 사례는 승인된 Train 데이터여야 합니다.")
        scores=example.get("scores",{})
        required=("score_1","score_2","score_3","score_4","score_5_multiplier","score_6")
        if not isinstance(scores,dict) or any(type(scores.get(k)) is not int for k in required): raise ValueError("참고 사례 점수 구조가 잘못되었습니다.")
        if any(not 0<=scores[k]<=10 for k in required[:4]) or scores["score_5_multiplier"] not in (1,2,4) or not 1<=scores["score_6"]<=5:
            raise ValueError("참고 사례의 승인 점수 범위가 잘못되었습니다.")
        rendered.append(json.dumps({"character_name":example.get("character_name",""),"ability_description":example.get("ability_description",""),"scores":{"score_1":scores["score_1"],"score_2":scores["score_2"],"score_3":scores["score_3"],"score_4":scores["score_4"],"score_5":scores["score_5_multiplier"],"score_6":scores["score_6"]}},ensure_ascii=False))
    user=""
    if rendered: user+="[승인된 Train 참고 사례 — 점수를 복사하지 말고 입력 대상을 독립 평가]\n"+"\n".join(rendered)+"\n\n"
    else: user+="[참고 사례 없음: 입력 대상만으로 독립 평가]\n\n"
    user+=f"[현재 평가 대상]\n캐릭터: {name}\n능력 설명: {description}"
    return [{"role":"system","content":template},{"role":"user","content":user}]


def parse_and_validate_json(output: str) -> dict[str, Any]:
    """모델 출력에서 JSON 객체를 찾고 점수 범위와 타입을 검증한다."""
    decoder = json.JSONDecoder()
    parsed = None
    for start, char in enumerate(output):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(output[start:])
            if isinstance(parsed, dict):
                break
        except json.JSONDecodeError:
            continue
    if not isinstance(parsed, dict):
        raise ValueError("모델 응답에서 유효한 JSON 객체를 찾지 못했습니다.")
    scores: dict[str, int] = {}
    if "score_5" in parsed and "score_5_multiplier" in parsed and parsed["score_5"] != parsed["score_5_multiplier"]:
        raise ValueError("score_5와 score_5_multiplier 값이 서로 다릅니다.")
    for key in SCORE_KEYS:
        source_key="score_5" if key=="score_5_multiplier" and "score_5_multiplier" not in parsed else key
        value = parsed.get(source_key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{source_key}는 정수여야 합니다.")
        scores[key] = value
    for key in ("score_1", "score_2", "score_3", "score_4"):
        if not 0 <= scores[key] <= 10:
            raise ValueError(f"{key} 허용 범위(0~10)를 벗어났습니다: {scores[key]}")
    if scores["score_5_multiplier"] not in (1, 2, 4):
        raise ValueError("score_5_multiplier는 1, 2, 4 중 하나여야 합니다.")
    if not 1 <= scores["score_6"] <= 5:
        raise ValueError("score_6 허용 범위(1~5)를 벗어났습니다.")
    uncertainty = str(parsed.get("uncertainty_note", "")).strip()
    return {**scores, "uncertainty_note": uncertainty, "CPI": calculate_cpi(scores)}


class QwenScorer:
    """사전학습 Qwen을 프롬프트 추론에만 사용한다. 학습/파인튜닝 코드는 포함하지 않는다."""
    def __init__(self, config: dict[str, Any] | None = None, model_id: str | None = None):
        self.config = config or load_config()
        self.settings = self.config["qwen"]
        self.model_id = model_id or self.settings["model_id"]
        self.tokenizer = None
        self.model = None

    def load(self) -> None:
        try:
            import torch
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Qwen3.5 실행에는 AutoProcessor, AutoModelForMultimodalLM을 지원하는 Transformers와 PyTorch가 필요합니다. requirements-hybrid.txt를 확인하세요.") from exc
        device = self.settings.get("device", "auto")
        if device == "auto":
            if torch.cuda.is_available() or (hasattr(torch,"xpu") and torch.xpu.is_available()): device="auto"
            else: device="cpu"
        local_only = bool(self.settings.get("local_files_only", True))
        model_path=self.settings.get("model_path")
        model_source=resolve_path(model_path) if model_path else Path(self.model_id)
        if not model_source.is_dir(): model_source=self.model_id
        try:
            # Qwen3.5-2B is a conditional multimodal-generation checkpoint even
            # when this research sends text-only inputs. Load its matching
            # processor/model classes so the checkpoint architecture is intact.
            self.tokenizer = AutoProcessor.from_pretrained(str(model_source), local_files_only=local_only)
            kwargs={"dtype":self.settings.get("dtype","auto"),"local_files_only":local_only,"low_cpu_mem_usage":True}
            if device=="auto": kwargs["device_map"]="auto"
            self.model = AutoModelForMultimodalLM.from_pretrained(str(model_source), **kwargs)
            if device!="auto": self.model.to(device)
            self.model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"Qwen 모델/processor 로딩 실패 (source={model_source}, "
                f"local_files_only={local_only}): {type(exc).__name__}: {exc}"
            ) from exc

    def score(self, name: str, description: str, *, character_id: str | None = None, few_shot_examples: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if self.model is None or self.tokenizer is None:
            self.load()
        # Target input contains only its name and ability description. Optional examples are validated Train rows.
        messages=build_messages(name,description,self.config,few_shot_examples=few_shot_examples)
        # The processor returns all model inputs required by the checkpoint;
        # for text-only requests this is normally just input_ids and mask.
        processor_messages = [
            {"role": message["role"], "content": [{"type": "text", "text": message["content"]}]}
            for message in messages
        ]
        inputs = self.tokenizer.apply_chat_template(
            processor_messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True, return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)
        input_ids = inputs["input_ids"]
        started=time.perf_counter()
        output = self.model.generate(**inputs, max_new_tokens=int(self.settings.get("max_new_tokens", 900)), do_sample=False, pad_token_id=self.tokenizer.tokenizer.eos_token_id)
        inference_seconds=time.perf_counter()-started
        generated = self.tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True)
        result = parse_and_validate_json(generated)
        result.update({"character_id": character_id, "character_name": name, "ability_description": description, "model_id": self.model_id, "inference_seconds":inference_seconds, "raw_output": generated})
        return result


def save_prediction(result: dict[str, Any], path: str | Path) -> Path:
    output = Path(path); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output
