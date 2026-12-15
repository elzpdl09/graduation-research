from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """config.toml을 읽는다. CPI_AI_CONFIG 환경 변수로 설정 파일을 바꿀 수 있다."""
    config_path = Path(path or os.environ.get("CPI_AI_CONFIG", PROJECT_ROOT / "config.toml"))
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("rb") as f:
        return tomllib.load(f)


def resolve_path(value: str | Path, *, root: Path = PROJECT_ROOT) -> Path:
    """절대 경로는 그대로, 상대 경로는 프로젝트 루트 기준으로 해석한다."""
    path = Path(os.path.expandvars(str(value))).expanduser()
    return path if path.is_absolute() else root / path
