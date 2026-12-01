"""Lightweight file-backed store for compiled batches and execution jobs."""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ENGINE_ROOT = Path(__file__).resolve().parents[1]
BATCHES_DIR = ENGINE_ROOT / "data" / "batches"
JOBS_DIR = ENGINE_ROOT / "data" / "jobs"

_LOCK = threading.RLock()


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def create_batch(compiled_batch: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_id = f"b_{ts}_{uuid.uuid4().hex[:6]}"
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
        _write_json(BATCHES_DIR / f"{batch_id}.json", record)
        return record


def get_batch(batch_id: str) -> dict[str, Any] | None:
    with _LOCK:
        return _read_json(BATCHES_DIR / f"{batch_id}.json")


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
        rec = get_batch(batch_id)
        if not rec:
            raise KeyError(f"批次不存在: {batch_id}")
        rec["status"] = status
        rec["reviewer_note"] = note
        rec["updated_at"] = now_iso()
        _write_json(BATCHES_DIR / f"{batch_id}.json", rec)
        return rec


def attach_job_to_batch(batch_id: str, job_id: str) -> None:
    with _LOCK:
        rec = get_batch(batch_id)
        if not rec:
            return
        jobs = list(rec.get("jobs") or [])
        if job_id not in jobs:
            jobs.append(job_id)
        rec["jobs"] = jobs
        rec["updated_at"] = now_iso()
        _write_json(BATCHES_DIR / f"{batch_id}.json", rec)


def create_job(batch: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = f"j_{ts}_{uuid.uuid4().hex[:6]}"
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
        _write_json(JOBS_DIR / f"{job_id}.json", record)
        attach_job_to_batch(batch["batch_id"], job_id)
        return record


def get_job(job_id: str) -> dict[str, Any] | None:
    with _LOCK:
        return _read_json(JOBS_DIR / f"{job_id}.json")


def update_job(job_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        rec = get_job(job_id)
        if not rec:
            raise KeyError(f"任务不存在: {job_id}")
        rec.update(patch)
        rec["updated_at"] = now_iso()
        _write_json(JOBS_DIR / f"{job_id}.json", rec)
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
    """Only allow previewing images explicitly referenced by a compiled batch."""
    resolved = str(target.resolve()).lower()
    with _LOCK:
        if not BATCHES_DIR.exists():
            return False
        for p in BATCHES_DIR.glob("b_*.json"):
            d = _read_json(p)
            if not d:
                continue
            for shot in d.get("shots", []):
                for f in shot.get("input_files", []):
                    if str(Path(f["source_path"]).resolve()).lower() == resolved:
                        return True
    return False
