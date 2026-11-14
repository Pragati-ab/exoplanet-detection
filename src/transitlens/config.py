"""Project paths: the single source of truth for where data lives."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("TRANSITLENS_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
MANIFEST_PATH = RAW_DIR / "manifest.jsonl"


def ensure_dirs() -> None:
    for directory in (RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR):
        directory.mkdir(parents=True, exist_ok=True)