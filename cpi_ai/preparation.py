from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .config import load_config, resolve_path
from .data import SCORE_COLUMNS, character_id_for_row


def _read_rows(path: Path):
    last_error = None
    for encoding in ("utf-8-sig", "cp949"):
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames or []
                if not headers:
                    raise ValueError("CSV 헤더가 비어 있습니다.")
                rows = list(reader)
            return headers, rows, encoding
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"CSV 인코딩을 확인할 수 없습니다: {path}") from last_error


def _score(value: str | None, column: str) -> tuple[int | None, str | None]:
    raw = (value or "").strip()
    # Some spreadsheet exports store an escaped numeric cell (for example \\6).
    # Accept exactly one leading slash before an otherwise numeric score, then emit a canonical integer.
    if re.fullmatch(r"\\\d+(?:\.0+)?", raw):
        raw = raw[1:]
    if not raw:
        return None, f"{column}: 결측"
    try:
        number = Decimal(raw)
    except InvalidOperation:
        return None, f"{column}: 숫자가 아닌 값 {raw!r}"
    if number != number.to_integral_value():
        return None, f"{column}: 정수 점수가 아님 {raw!r}"
    score = int(number)
    limits = {"score_1": (0, 10), "score_2": (0, 10), "score_3": (0, 10), "score_4": (0, 10), "score_6": (1, 5)}
    if column in limits and not limits[column][0] <= score <= limits[column][1]:
        return None, f"{column}: 허용 범위 초과 {score}"
    if column == "score_5_multiplier" and score not in (1, 2, 4):
        return None, f"{column}: 허용값(1, 2, 4) 밖의 값 {score}"
    return score, None


def _cpi_text(scores: dict[str, int]) -> str:
    value = Decimal(sum(scores[f"score_{i}"] for i in (1, 2, 3, 4, 6))) * Decimal(scores["score_5_multiplier"]) * (Decimal(1) + Decimal("0.1") * Decimal(scores["score_6"]))
    return format(value.quantize(Decimal("0.1")), "f").rstrip("0").rstrip(".")


def _identity(name: str) -> tuple[str, str]:
    name = name.strip()
    match = re.fullmatch(r"(.*?)\s*\((.*)\)\s*", name)
    if not match:
        return name.casefold(), "[작품 표기 없음:" + name.casefold() + "]"
    character = match.group(1).strip()
    metadata = match.group(2).strip()
    work = metadata.split(",", 1)[0].strip() or "[작품 표기 없음]"
    return character.casefold(), work.casefold()


class _UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}
    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _groups(valid: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    uf = _UnionFind()
    for item in valid:
        character, work = _identity(item["row"]["character_name"])
        uf.union("character:" + character, "work:" + work)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in valid:
        character, work = _identity(item["row"]["character_name"])
        groups[uf.find("work:" + work)].append(item)
    return groups


def _allocate(groups: dict[str, list[dict[str, Any]]], seed: int, test_fraction: float = 1/6, validation_fraction: float = 1/6) -> dict[str, str]:
    """Allocate whole work/character components using the same seeded DP for every artifact."""
    sizes = {key: len(rows) for key, rows in groups.items()}
    total = sum(sizes.values())
    target_val = round(total * validation_fraction)
    target_test = round(total * test_fraction)
    keys = list(sizes)
    random.Random(seed).shuffle(keys)
    states: dict[tuple[int, int], dict[str, str]] = {(0, 0): {}}
    for key in keys:
        n = sizes[key]
        updated = dict(states)
        for (val_n, test_n), chosen in states.items():
            if val_n + n <= target_val and (val_n + n, test_n) not in updated:
                updated[(val_n + n, test_n)] = {**chosen, key: "validation"}
            if test_n + n <= target_test and (val_n, test_n + n) not in updated:
                updated[(val_n, test_n + n)] = {**chosen, key: "test"}
        states = updated
    if (target_val, target_test) in states:
        chosen = states[(target_val, target_test)]
        return {key: chosen.get(key, "train") for key in groups}
    target_train = total - target_val - target_test
    candidates = []
    for (val_n, test_n), chosen in states.items():
        train_n = total - val_n - test_n
        loss = abs(train_n - target_train) + abs(val_n - target_val) + abs(test_n - target_test)
        candidates.append((loss, abs(val_n-target_val)+abs(test_n-target_test), val_n, test_n, chosen))
    _, _, _, _, best = min(candidates, key=lambda x: x[:4])
    return {key: best.get(key, "train") for key in groups}


def _write_csv(path: Path, headers: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


APPROVAL_COLUMNS = ["label_review_status", "label_approved", "label_approval_source", *(f"score_{i}_approved" for i in range(1, 7))]


def _read_approvals(path: Path | None) -> dict[int, dict[str, str]]:
    if path is None or not path.is_file():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"row_number", "character_id", "character_name", *SCORE_COLUMNS, "label_review_status", "label_approved", "label_approval_source", *(f"score_{i}_approved" for i in range(1, 7))}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"승인 기록에 필수 열이 없습니다: {sorted(missing)}")
        result = {}
        for row in reader:
            result[int(row["row_number"])] = {str(k): (v or "") for k, v in row.items()}
        return result


def _truth(value: str | None) -> bool:
    return (value or "").strip().casefold() in {"true", "1", "yes", "y"}


def _sync_finalized_config(config_path: Path | None, finalized: bool) -> None:
    if config_path is None or not config_path.is_file():
        return
    text = config_path.read_text(encoding="utf-8-sig")
    pattern = re.compile(r"(?m)^(\s*human_labels_finalized\s*=\s*)(true|false)(.*)$", re.IGNORECASE)
    updated, count = pattern.subn(lambda m: f"{m.group(1)}{'true' if finalized else 'false'}{m.group(3)}", text, count=1)
    if count != 1:
        raise ValueError(f"config 파일에서 human_labels_finalized 항목을 찾지 못했습니다: {config_path}")
    config_path.write_text(updated, encoding="utf-8")


def prepare_dataset(source: str | Path, output_dir: str | Path, *, seed: int = 42, test_fraction: float = 1/6, validation_fraction: float = 1/6, approvals_path: str | Path | None = None, config_path: str | Path | None = None) -> dict[str, Any]:
    source = Path(source).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if source == output or source in output.parents:
        raise ValueError("출력 위치는 원본 CSV 파일과 겹치면 안 됩니다.")
    approval_file = Path(approvals_path).expanduser().resolve() if approvals_path else output / "label_approvals.csv"
    cfg_file = Path(config_path).expanduser().resolve() if config_path else None
    approvals = _read_approvals(approval_file)
    headers, source_rows, encoding = _read_rows(source)
    required = ["character_name", "ability_description", *SCORE_COLUMNS, "CPI"]
    missing = [col for col in required if col not in headers]
    if missing:
        raise ValueError(f"필수 열 누락: {missing}; 실제 열: {headers}")
    headers = list(dict.fromkeys([*headers, "character_id", *APPROVAL_COLUMNS]))

    seen_names: dict[str, list[int]] = defaultdict(list)
    prepared: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    cpi_changes: list[dict[str, Any]] = []
    normalized_values: list[dict[str, Any]] = []
    for row_number, source_row in enumerate(source_rows, start=2):
        row = {str(k): (v or "") for k, v in source_row.items() if k is not None}
        row["character_id"] = character_id_for_row(row_number)
        name = row.get("character_name", "").strip()
        description = row.get("ability_description", "").strip()
        if name:
            seen_names[name.casefold()].append(row_number)
        row_issues: list[str] = []
        if not name:
            row_issues.append("character_name 결측")
        if not description:
            row_issues.append("ability_description 결측")
        elif "\ufffd" in description:
            row_issues.append("ability_description에 인코딩 대체문자 포함")
        scores: dict[str, int] = {}
        for col in SCORE_COLUMNS:
            raw_value = row.get(col, "")
            value, error = _score(raw_value, col)
            if error:
                row_issues.append(error)
            else:
                scores[col] = int(value)
                canonical = str(int(value))
                if raw_value.strip() != canonical:
                    normalized_values.append({"row_number": row_number, "character_name": name, "column": col, "old_value": raw_value, "new_value": canonical})
                row[col] = canonical
        valid = not row_issues and len(scores) == len(SCORE_COLUMNS)
        old_cpi = row.get("CPI", "").strip()
        if valid:
            new_cpi = _cpi_text(scores)
            try:
                old_numeric = Decimal(old_cpi) if old_cpi else None
            except InvalidOperation:
                old_numeric = None
            if old_numeric is None or old_numeric != Decimal(new_cpi):
                cpi_changes.append({"row_number": row_number, "character_name": name, "old_CPI": old_cpi, "new_CPI": new_cpi})
            row["CPI"] = new_cpi
        else:
            row["CPI"] = ""

        approval = approvals.get(row_number, {})
        snapshot_matches = bool(approval) and approval.get("character_id", "").strip() == row["character_id"] and approval.get("character_name", "").strip().casefold() == name.casefold() and all(approval.get(k, "").strip() == str(scores.get(k, "")) for k in SCORE_COLUMNS)
        per_score_approved = {f"score_{i}_approved": _truth(approval.get(f"score_{i}_approved")) for i in range(1, 7)}
        approved = valid and snapshot_matches and _truth(approval.get("label_approved")) and all(per_score_approved.values()) and approval.get("label_review_status", "").casefold() == "approved"
        status = "approved" if approved else ("review_required" if row_issues else "pending_approval")
        source_note = approval.get("label_approval_source", "") if approved else ""
        row.update({"label_review_status": status, "label_approved": str(approved).lower(), "label_approval_source": source_note, **{k: str(v).lower() for k, v in per_score_approved.items()}})
        if valid and not approved:
            issues.append({"row_number": row_number, "character_name": name, "issue": "현재 점수와 일치하는 전 항목 사람 승인 기록이 없음", "action": "행별 승인 기록을 확인하고 재실행"})
        if row_issues:
            issues.append({"row_number": row_number, "character_name": name, "issue": " | ".join(row_issues), "action": "점수 오류를 사용자 근거로 확인; CPI 재계산 및 split에서 제외"})
        prepared.append({"row_number": row_number, "row": row, "scores": scores if valid else None, "valid": valid, "approved": approved})

    duplicates = []
    for name, row_numbers in seen_names.items():
        if len(row_numbers) > 1:
            duplicates.append({"normalized_character_name": name, "row_numbers": row_numbers})
            issues.append({"row_number": ";".join(map(str, row_numbers)), "character_name": name, "issue": "중복 캐릭터 이름", "action": "자동 제거하지 않고 모두 보존; 검토 필요"})
    descriptions: dict[str, list[int]] = defaultdict(list)
    for item in prepared:
        desc = item["row"].get("ability_description", "").strip()
        if desc:
            descriptions[desc].append(item["row_number"])
    duplicate_descriptions = [{"row_numbers": ns, "description": d} for d, ns in descriptions.items() if len(ns) > 1]

    valid_rows = [item for item in prepared if item["valid"]]
    approved_rows = [item for item in valid_rows if item["approved"]]
    groups = _groups(approved_rows)
    assignments = _allocate(groups, seed, test_fraction, validation_fraction) if groups else {}
    split_items: dict[str, list[dict[str, Any]]] = {key: [] for key in ("train", "validation", "test")}
    for group_key, group_items in groups.items():
        split_items[assignments[group_key]].extend(group_items)
    for split_name in split_items:
        split_items[split_name].sort(key=lambda x: x["row_number"])

    output.mkdir(parents=True, exist_ok=True)
    cleaned_path = output / "cleaned_dataset.csv"
    _write_csv(cleaned_path, headers, [x["row"] for x in prepared])
    split_paths = {}
    for split_name, items in split_items.items():
        path = output / "splits" / f"{split_name}.csv"
        _write_csv(path, headers, [x["row"] for x in items])
        split_paths[split_name] = str(path)

    manifest_path = output / "split_manifest.json"
    manifest = {
        "schema_version": 1,
        "source_dataset": str(source),
        "seed": seed,
        "fractions": {"train": 1 - test_fraction - validation_fraction, "validation": validation_fraction, "test": test_fraction},
        "counts": {split: len(items) for split, items in split_items.items()},
        "character_ids": {split: [item["row"]["character_id"] for item in items] for split, items in split_items.items()},
        "row_numbers": {split: [item["row_number"] for item in items] for split, items in split_items.items()},
        "character_names": {split: [item["row"]["character_name"] for item in items] for split, items in split_items.items()},
        "grouping": "connected components of same work or character name",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    embedding_paths, qwen_paths = {}, {}
    for split_name, items in split_items.items():
        emb_path = output / "embedding" / f"{split_name}.jsonl"
        qwen_path = output / "qwen" / f"{split_name}.jsonl"
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        qwen_path.parent.mkdir(parents=True, exist_ok=True)
        with emb_path.open("w", encoding="utf-8") as f_emb, qwen_path.open("w", encoding="utf-8") as f_qwen:
            for item in items:
                row = item["row"]
                scores = item["scores"]
                approval_data = {"label_review_status": row["label_review_status"], "label_approved": row["label_approved"] == "true", "label_approval_source": row["label_approval_source"], "score_approval": {f"score_{i}": row[f"score_{i}_approved"] == "true" for i in range(1, 7)}}
                base = {"id": row["character_id"], "character_id": row["character_id"], "source_row_number": item["row_number"], "split": split_name, "character_name": row["character_name"], "ability_description": row["ability_description"], "scores": scores, "CPI": float(row["CPI"]), **approval_data}
                f_emb.write(json.dumps({**base, "text": row["ability_description"], "semantic_pairs": "not_assigned; require human review"}, ensure_ascii=False) + "\n")
                f_qwen.write(json.dumps({**base, "use_as_few_shot": split_name == "train"}, ensure_ascii=False) + "\n")
        embedding_paths[split_name] = str(emb_path)
        qwen_paths[split_name] = str(qwen_path)

    issues_path = output / "review_required.csv"
    issue_headers = ["row_number", "character_name", "issue", "action"]
    _write_csv(issues_path, issue_headers, issues)
    counts = {split: len(items) for split, items in split_items.items()}
    work_sets = {split: set() for split in counts}
    character_sets = {split: set() for split in counts}
    for split, items in split_items.items():
        for item in items:
            character, work = _identity(item["row"]["character_name"])
            work_sets[split].add(work)
            character_sets[split].add(character)
    leakage = {"work_overlap": any(work_sets[a] & work_sets[b] for a,b in (("train","validation"),("train","test"),("validation","test"))), "character_overlap": any(character_sets[a] & character_sets[b] for a,b in (("train","validation"),("train","test"),("validation","test")))}
    finalized = bool(prepared) and len(valid_rows) == len(prepared) and len(approved_rows) == len(valid_rows) and not issues and not duplicates
    _sync_finalized_config(cfg_file, finalized)
    approval_summary = {"approved": sum(x["approved"] for x in prepared), "unapproved": sum(x["valid"] and not x["approved"] for x in prepared), "review_required": sum(not x["valid"] for x in prepared), "per_score_approval_counts": {f"score_{i}": sum(x["approved"] and x["row"][f"score_{i}_approved"] == "true" for x in prepared) for i in range(1, 7)}, "all_valid_rows_approved": len(approved_rows) == len(valid_rows) and len(valid_rows) > 0}
    report = {
        "source_path": str(source), "source_encoding": encoding, "output_encoding": "utf-8-sig",
        "source_row_count": len(source_rows), "headers": headers,
        "valid_complete_rows": len(valid_rows), "approved_rows": len(approved_rows), "excluded_rows": len(source_rows)-len(approved_rows),
        "approval_summary": approval_summary, "human_labels_finalized": finalized,
        "duplicate_character_names": duplicates, "exact_duplicate_descriptions": duplicate_descriptions,
        "cpi_recalculated_rows": len(valid_rows), "cpi_changes": cpi_changes, "normalized_score_cells": normalized_values,
        "review_required": issues, "split_seed": seed,
        "split_targets": {"train": 80, "validation": 20, "test": 20},
        "split_counts": counts, "split_manifest": str(manifest_path), "split_grouping": "연결 성분 단위: 같은 작품 또는 동일 캐릭터 이름을 공유하면 한 split에 배정",
        "split_leakage_check": leakage,
        "labels_confirmed": finalized,
        "approval_ledger": str(approval_file),
        "embedding_data": embedding_paths, "qwen_data": qwen_paths, "split_csvs": split_paths,
        "cleaned_csv": str(cleaned_path), "review_csv": str(issues_path),
        "notes": ["원본 CSV는 덮어쓰지 않음", "승인 기록의 행 번호·이름·여섯 점수 snapshot이 원본 점수와 모두 일치해야 승인됨", "유효 점수 행 CPI는 공식으로 재계산", "정규화 가능한 역슬래시 숫자 셀은 정수로 정규화", "임베딩 의미 유사 Pair/Triplet은 자동 정답으로 생성하지 않음", "Train만 Qwen few-shot 후보; Validation/Test는 평가용으로 분리", "human_labels_finalized는 모든 행별 승인 및 점수 검증이 통과한 경우에만 true"]
    }
    (output / "preparation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = ["# 데이터 준비 결과", "", f"- 원본: `{source}` ({encoding})", f"- 정제본: `{cleaned_path}` (UTF-8-SIG; 원본 보존)", f"- 전체 {len(source_rows)}행; 승인 {approval_summary['approved']}; 미승인 {approval_summary['unapproved']}; 검토 필요 {approval_summary['review_required']}", f"- CPI 재계산: {len(valid_rows)}행; CPI 변경: {len(cpi_changes)}행; 점수 셀 정규화: {len(normalized_values)}개", f"- 분할: train {counts['train']}, validation {counts['validation']}, test {counts['test']}; seed={seed}", f"- 작품/캐릭터 누수 검사: {json.dumps(leakage, ensure_ascii=False)}", f"- human_labels_finalized={str(finalized).lower()}", "- Pair/Triplet은 의미 유사성의 사람 검토가 없어 만들지 않았습니다.", "- Qwen few-shot 후보는 train에 한정하며 Validation/Test 정답을 프롬프트에 넣지 마세요.", "", "## 검토 필요", *([f"- CSV 행 {x['row_number']}: {x['character_name']} — {x['issue']}" for x in issues] or ["- 없음"]), "", "## 분할/모델 입력 파일", f"- canonical manifest: `{manifest_path}`", *[f"- {k}: `{v}`" for k,v in {**split_paths, **{f'embedding_{k}':v for k,v in embedding_paths.items()}, **{f'qwen_{k}':v for k,v in qwen_paths.items()}}.items()]]
    (output / "README.md").write_text("\n".join(notes)+"\n", encoding="utf-8")
    return report


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="검증·CPI 재계산·그룹 분할 및 모델 입력 데이터 생성")
    parser.add_argument("--config")
    parser.add_argument("--source")
    parser.add_argument("--output-dir")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    source = args.source or resolve_path(cfg["paths"].get("source_dataset", cfg["paths"]["dataset"]))
    output = args.output_dir or (resolve_path(cfg["paths"]["artifact_dir"]) / "data_preparation")
    approvals = cfg["paths"].get("approvals", str(output / "label_approvals.csv"))
    report = prepare_dataset(source, output, seed=args.seed if args.seed is not None else int(cfg["split"]["seed"]), test_fraction=float(cfg["split"]["test_fraction"]), validation_fraction=float(cfg["split"]["validation_fraction"]), approvals_path=approvals, config_path=args.config or (Path(__file__).resolve().parents[1] / "config.toml"))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

