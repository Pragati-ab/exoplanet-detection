"""Download provenance: an append-only log with checksums for every raw file."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
from importlib.metadata import version
from pathlib import Path

from transitlens import config


class IntegrityError(RuntimeError):
    """A raw file on disk no longer matches the checksum recorded at download."""


# Batch downloads run in several threads; one lock keeps appends and reads from interleaving.
_MANIFEST_LOCK = threading.Lock()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(manifest_path: Path | None = None) -> list[dict]:
    path = manifest_path or config.MANIFEST_PATH
    if not path.exists():
        return []
    with _MANIFEST_LOCK, path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def record_download(
    tic_id: int, query: str, files: list[Path], manifest_path: Path | None = None
) -> dict:
    """Append one provenance record. Paths are stored relative to the manifest."""
    path = manifest_path or config.MANIFEST_PATH
    entry = {
        "tic_id": int(tic_id),
        "query": query,
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "lightkurve_version": version("lightkurve"),
        "files": [
            {
                "path": f.relative_to(path.parent).as_posix(),
                "bytes": f.stat().st_size,
                "sha256": sha256_file(f),
            }
            for f in sorted(files)
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with _MANIFEST_LOCK, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    return entry


def latest_entry(tic_id: int, manifest_path: Path | None = None) -> dict | None:
    entries = [e for e in read_manifest(manifest_path) if e["tic_id"] == int(tic_id)]
    return entries[-1] if entries else None


def cached_files(tic_id: int, manifest_path: Path | None = None) -> list[Path]:
    """Return verified cached files for a TIC, or [] if a (re)download is needed.

    Missing files mean we simply download again. A checksum mismatch raises, because
    silently re-recording a corrupted file would bless it as the reference copy.
    """
    path = manifest_path or config.MANIFEST_PATH
    entry = latest_entry(tic_id, path)
    if entry is None:
        return []
    base = path.parent
    paths = [base / f["path"] for f in entry["files"]]
    if not all(p.exists() for p in paths):
        return []
    for record, p in zip(entry["files"], paths, strict=True):
        if sha256_file(p) != record["sha256"]:
            raise IntegrityError(
                f"Checksum mismatch for {p.name}. Delete the file and re-run to re-download."
            )
    return paths