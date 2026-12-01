"""Lightweight file-backed store for compiled batches and execution jobs."""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ENGINE_ROOT = Path(__file__).resolve().parents[1]
BATCHES_DIR = ENGINE_ROOT / "data" / "batches"
JOBS_DIR = ENGINE_ROOT / "data" / "jobs"

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_LOCK = threading.RLock()


def is_safe_id(value: str) -> bool:
    """Validate batch/job identifiers against path traversal and special chars."""
    return (
        isinstance(value, str)
        and bool(value)
        and value not in (".", "..")
        and ".." not in value
        and "/" not in value
        and "\\" not in value
        and bool(SAFE_ID_RE.fullmatch(value))
    )


def _contained_json_path(base_dir: Path, item_id: str) -> Path | None:
    """Resolve `<base_dir>/<item_id>.json` and prove it stays directly inside `base_dir`."""
    if not is_safe_id(item_id):
        return None
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / f"{item_id}.json").resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError:
        return None
    if candidate.parent != base_resolved:
        return None
    return candidate


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def create_batch(compiled_batch: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_id = f"b_{ts}_{uuid.uuid4().hex[:6]}"
        path = _contained_json_path(BATCHES_DIR, batch_id)
        if path is None:
            raise ValueError(f"无效的 batch_id: {batch_id}")
        record = {
            "batch_id": batch_id,
            "project_id": compiled_batch["project_id"],
            "title": compiled_batch["title"],
            "status": "compiled",  # compiled -> approved | rejected
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "reviewer_note": "",
            "shot_count": compiled_batch["shot_count"],
            "shots": compiled_batch["shots"],
            "jobs": [],
        }
        _write_json(path, record)
        return record


def get_batch(batch_id: str) -> dict[str, Any] | None:
    with _LOCK:
        path = _contained_json_path(BATCHES_DIR, batch_id)
        if path is None:
            return None
        return _read_json(path)


def list_batches(limit: int = 50) -> list[dict[str, Any]]:
    with _LOCK:
        BATCHES_DIR.mkdir(parents=True, exist_ok=True)
        items = []
        for p in sorted(BATCHES_DIR.glob("b_*.json"), reverse=True)[:limit]:
            d = _read_json(p)
            if not d:
                continue
            items.append({
                "batch_id": d["batch_id"],
                "project_id": d["project_id"],
                "title": d["title"],
                "status": d["status"],
                "shot_count": d["shot_count"],
                "created_at": d["created_at"],
                "updated_at": d["updated_at"],
                "reviewer_note": d.get("reviewer_note", ""),
                "jobs": d.get("jobs", []),
            })
        return items


def set_batch_status(batch_id: str, status: str, note: str = "") -> dict[str, Any]:
    with _LOCK:
        path = _contained_json_path(BATCHES_DIR, batch_id)
        if path is None:
            raise ValueError(f"无效的 batch_id: {batch_id}")
        rec = _read_json(path)
        if not rec:
            raise KeyError(f"批次不存在: {batch_id}")
        rec["status"] = status
        rec["reviewer_note"] = note
        rec["updated_at"] = now_iso()
        _write_json(path, rec)
        return rec


def attach_job_to_batch(batch_id: str, job_id: str) -> None:
    with _LOCK:
        path = _contained_json_path(BATCHES_DIR, batch_id)
        if path is None or not is_safe_id(job_id):
            return
        rec = _read_json(path)
        if not rec:
            return
        jobs = list(rec.get("jobs") or [])
        if job_id not in jobs:
            jobs.append(job_id)
        rec["jobs"] = jobs
        rec["updated_at"] = now_iso()
        _write_json(path, rec)


def create_job(batch: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = f"j_{ts}_{uuid.uuid4().hex[:6]}"
        path = _contained_json_path(JOBS_DIR, job_id)
        if path is None:
            raise ValueError(f"无效的 job_id: {job_id}")
        record = {
            "job_id": job_id,
            "batch_id": batch["batch_id"],
            "project_id": batch["project_id"],
            "title": batch["title"],
            "status": "queued",  # queued -> running -> done | failed
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "current_shot": None,
            "completed_shots": 0,
            "total_shots": batch["shot_count"],
            "results": [],
            "error": None,
        }
        _write_json(path, record)
        attach_job_to_batch(batch["batch_id"], job_id)
        return record


def get_job(job_id: str) -> dict[str, Any] | None:
    with _LOCK:
        path = _contained_json_path(JOBS_DIR, job_id)
        if path is None:
            return None
        return _read_json(path)


def update_job(job_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        path = _contained_json_path(JOBS_DIR, job_id)
        if path is None:
            raise ValueError(f"无效的 job_id: {job_id}")
        rec = _read_json(path)
        if not rec:
            raise KeyError(f"任务不存在: {job_id}")
        rec.update(patch)
        rec["updated_at"] = now_iso()
        _write_json(path, rec)
        return rec


def list_jobs(limit: int = 50) -> list[dict[str, Any]]:
    with _LOCK:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        items = []
        for p in sorted(JOBS_DIR.glob("j_*.json"), reverse=True)[:limit]:
            d = _read_json(p)
            if d:
                items.append(d)
        return items


def is_registered_preview_path(target: Path) -> bool:
    """Only allow previewing files explicitly referenced by a compiled batch."""
    try:
        resolved_target = target.resolve(strict=True)
    except (OSError, ValueError):
        return False
    if not resolved_target.is_file():
        return False
    target_key = os.path.normcase(str(resolved_target))

    with _LOCK:
        if not BATCHES_DIR.exists():
            return False
        batches_root = BATCHES_DIR.resolve()
        for p in BATCHES_DIR.glob("b_*.json"):
            try:
                p_resolved = p.resolve(strict=True)
                p_resolved.relative_to(batches_root)
                d = _read_json(p_resolved)
            except (OSError, ValueError):
                continue
            if not d:
                continue
            for shot in d.get("shots", []):
                for f in shot.get("input_files", []):
                    raw_src = f.get("source_path")
                    if not raw_src:
                        continue
                    try:
                        src_resolved = Path(raw_src).resolve(strict=True)
                    except (OSError, ValueError):
                        continue
                    if os.path.normcase(str(src_resolved)) == target_key:
                        return True
    return False
