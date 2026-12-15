from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

REQUIRED_COLUMNS = ("character_name", "ability_description")
SCORE_COLUMNS = ("score_1", "score_2", "score_3", "score_4", "score_5_multiplier", "score_6")
REASON_COLUMNS = tuple(f"score_{i}_reason" for i in range(1, 7))


@dataclass(frozen=True)
class CharacterRecord:
    row_number: int
    character_name: str
    ability_description: str
    scores: dict[str, int | None]
    cpi_value: float | None
    cpi_source: str
    reasons: dict[str, str]
    uncertainty_note: str
    label_status: str
    errors: tuple[str, ...] = ()
    label_review_status: str = ""
    label_approved: bool = False
    label_approval_source: str = ""
    character_id: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def character_id_for_row(row_number: int) -> str:
    """Stable identifier for a row in the source dataset snapshot."""
    return f"row_{int(row_number):04d}"


def calculate_cpi(scores: dict[str, int]) -> float:
    """검증된 여섯 평가 점수로 연구의 CPI를 계산한다."""
    s1, s2, s3, s4 = (int(scores[f"score_{i}"]) for i in range(1, 5))
    m5, s6 = int(scores["score_5_multiplier"]), int(scores["score_6"])
    return (s1 + s2 + s3 + s4 + s6) * m5 * (1 + 0.1 * s6)


def _number(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        return float(value.strip())
    except ValueError:
        return None


def _parse_row(raw: dict[str, str | None], row_number: int) -> CharacterRecord:
    name = (raw.get("character_name") or "").strip()
    description = (raw.get("ability_description") or "").strip()
    scores: dict[str, int | None] = {}
    errors: list[str] = []
    for col in SCORE_COLUMNS:
        value = _number(raw.get(col))
        if value is None:
            scores[col] = None
            if (raw.get(col) or "").strip():
                errors.append(f"{col}: 숫자로 해석할 수 없음")
        elif not value.is_integer():
            scores[col] = None
            errors.append(f"{col}: 정수 점수가 아님")
        else:
            scores[col] = int(value)
    if not name:
        errors.append("character_name 누락")
    if not description:
        errors.append("ability_description 누락")
    limits = {"score_1": (0, 10), "score_2": (0, 10), "score_3": (0, 10), "score_4": (0, 10), "score_6": (1, 5)}
    for col, (lo, hi) in limits.items():
        value = scores[col]
        if value is not None and not lo <= value <= hi:
            errors.append(f"{col}: 허용 범위 {lo}~{hi} 초과")
    m5 = scores["score_5_multiplier"]
    if m5 is not None and m5 not in (1, 2, 4):
        errors.append("score_5_multiplier: 1, 2, 4 중 하나여야 함")
    filled = sum(scores[col] is not None for col in SCORE_COLUMNS)
    if errors:
        status = "invalid"
    elif filled == 0:
        status = "unlabeled"
    elif filled < len(SCORE_COLUMNS):
        status = "partial"
    else:
        status = "complete"
    cpi_raw = (raw.get("CPI") or "").strip()
    cpi_num = _number(cpi_raw)
    cpi_source = "numeric" if cpi_num is not None else ("formula_or_text" if cpi_raw else "missing")
    if status == "complete" and cpi_num is not None:
        expected = calculate_cpi({k: int(v) for k, v in scores.items() if v is not None})
        if abs(cpi_num - expected) > 1e-6:
            errors.append(f"CPI 값 불일치: 저장값 {cpi_num:g}, 재계산값 {expected:g}")
            status = "invalid"
    reasons = {col: (raw.get(col) or "").strip() for col in REASON_COLUMNS}
    approval_status = (raw.get("label_review_status") or "").strip()
    approval_source = (raw.get("label_approval_source") or "").strip()
    score_approval_present = all(f"score_{i}_approved" in raw for i in range(1, 7))
    score_approval_ok = score_approval_present and all((raw.get(f"score_{i}_approved") or "").strip().casefold() in {"true", "1", "yes"} for i in range(1, 7))
    label_approved = ((raw.get("label_approved") or "").strip().casefold() in {"true", "1", "yes"}) and approval_status.casefold() == "approved" and score_approval_ok
    return CharacterRecord(
        row_number=row_number, character_name=name, ability_description=description,
        scores=scores, cpi_value=cpi_num, cpi_source=cpi_source, reasons=reasons,
        uncertainty_note=(raw.get("uncertainty_note") or "").strip(),
        label_status=status, errors=tuple(errors), label_review_status=approval_status,
        label_approved=label_approved, label_approval_source=approval_source,
        character_id=(raw.get("character_id") or "").strip() or character_id_for_row(row_number),
    )


def read_dataset(path: str | Path) -> tuple[list[CharacterRecord], list[str]]:
    """CSV를 읽기 전용으로 불러온다. UTF-8 BOM과 기존 CP949 파일을 지원한다."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"데이터 CSV를 찾을 수 없습니다: {source}")
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8-sig", "cp949"):
        try:
            with source.open("r", encoding=encoding, newline="") as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames or []
                missing = [col for col in REQUIRED_COLUMNS if col not in headers]
                if missing:
                    raise ValueError(f"필수 열이 없습니다: {', '.join(missing)}; 실제 열: {headers}")
                records = [_parse_row(row, idx) for idx, row in enumerate(reader, start=2)]
            return records, headers
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"CSV 인코딩을 확인할 수 없습니다: {source}") from last_error


def summarize(records: Iterable[CharacterRecord], headers: list[str]) -> dict[str, Any]:
    rows = list(records)
    return {
        "row_count": len(rows), "headers": headers,
        "with_description": sum(bool(r.ability_description) for r in rows),
        "unlabeled": sum(r.label_status == "unlabeled" for r in rows),
        "partial": sum(r.label_status == "partial" for r in rows),
        "complete": sum(r.label_status == "complete" for r in rows),
        "invalid": sum(r.label_status == "invalid" for r in rows),
        "with_reasons": sum(any(r.reasons.values()) for r in rows),
        "with_uncertainty_note": sum(bool(r.uncertainty_note) for r in rows),
        "cpi_formula_or_text": sum(r.cpi_source == "formula_or_text" for r in rows),
        "cpi_numeric": sum(r.cpi_source == "numeric" for r in rows),
        "errors": [{"row_number": r.row_number, "character_name": r.character_name, "errors": list(r.errors)} for r in rows if r.errors],
    }


def labeled_examples(records: Iterable[CharacterRecord], *, allow_unconfirmed: bool = False) -> list[dict[str, Any]]:
    """완전하고 유효한 라벨 예시를 반환한다. 최종 승인 전에는 기본적으로 비운다."""
    if not allow_unconfirmed:
        return []
    examples=[]
    for r in records:
        if r.label_status != "complete" or not r.label_approved:
            continue
        values={k:int(v) for k,v in r.scores.items() if v is not None}
        examples.append({"row_number":r.row_number,"character_id":r.character_id or character_id_for_row(r.row_number),"character_name":r.character_name,"text":r.ability_description,"scores":values,"CPI":calculate_cpi(values)})
    return examples
