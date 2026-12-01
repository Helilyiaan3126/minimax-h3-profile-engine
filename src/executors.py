"""Unified local (ComfyUI 8188) and cloud (Colab A100/G4) execution engine."""
from __future__ import annotations

import json
import queue
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from compiler import ENGINE_ROOT, load_engine_config
from review_store import get_batch, get_job, now_iso, update_job

_JOB_QUEUE: queue.Queue[str] = queue.Queue()
_WORKER_STARTED = False
_WORKER_LOCK = threading.Lock()
_LAST_PROFILE_ID: str | None = None


def _safe_filename_stem(raw: Any, fallback: str = "shot") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", str(raw or "").strip())
    cleaned = cleaned.replace("..", "_").strip(".")
    return cleaned or fallback


def _ensure_contained(base_dir: Path, candidate: Path, label: str) -> Path:
    base_resolved = base_dir.resolve()
    cand_resolved = candidate.resolve()
    try:
        cand_resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"{label} 路径越界: {candidate}") from exc
    return cand_resolved


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stage_local_inputs(shot: dict[str, Any], comfy_input_dir: Path) -> None:
    """Copy referenced images/videos into ComfyUI input_dir/h3_stage/."""
    for item in shot.get("input_files", []):
        src = Path(item["source_path"])
        dst = _ensure_contained(comfy_input_dir, comfy_input_dir / Path(item["stage_name"]), "stage_name")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)


def _extract_saved_media(history_entry: dict[str, Any], image: bool) -> list[dict[str, str]]:
    keys = ("images",) if image else ("videos", "gifs", "images")
    extensions = (".png", ".jpg", ".jpeg", ".webp") if image else (".mp4", ".mov", ".mkv", ".webm")
    found: list[dict[str, str]] = []
    outputs = history_entry.get("outputs") or {}
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for key in keys:
            for item in node_out.get(key) or []:
                fname = item.get("filename", "")
                if fname.lower().endswith(extensions):
                    found.append({
                        "filename": fname,
                        "subfolder": item.get("subfolder", ""),
                        "type": item.get("type", "output"),
                    })
    if image:
        return [item for item in found if item["type"] == "output"] or found
    return found


def run_shot_local(shot: dict[str, Any], cfg: dict[str, Any], timeout_sec: int = 3600) -> dict[str, Any]:
    global _LAST_PROFILE_ID
    t0 = time.time()
    base_url = cfg["local_comfyui_url"].rstrip("/")
    comfy_input_dir = Path(cfg["comfyui_input_dir"])
    comfy_output_dir = Path(cfg["comfyui_output_dir"])
    out_dir = Path(shot["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Probe ComfyUI health
    try:
        _http_json(f"{base_url}/system_stats", timeout=8)
    except Exception as exc:
        raise RuntimeError(f"本机 ComfyUI ({base_url}) 未启动或无法访问: {exc}") from exc

    # 2. Stage inputs cleanly into ComfyUI input root
    _stage_local_inputs(shot, comfy_input_dir)

    profile_id = shot["profile"]
    if _LAST_PROFILE_ID is not None and _LAST_PROFILE_ID != profile_id:
        try:
            _http_json(f"{base_url}/free", {"unload_models": True, "free_memory": True})
        except (OSError, ValueError):
            # ComfyUI may return an empty body, and older servers may lack /free.
            pass

    # 3. Submit compiled graph
    resp = _http_json(f"{base_url}/prompt", {"prompt": shot["graph"]}, timeout=30)
    prompt_id = resp.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI 拒绝提交: {resp}")
    _LAST_PROFILE_ID = profile_id

    # 4. Poll history until completion
    deadline = t0 + timeout_sec
    entry = None
    while time.time() < deadline:
        hist = _http_json(f"{base_url}/history/{prompt_id}", timeout=15)
        if prompt_id in hist:
            candidate = hist[prompt_id]
            status = candidate.get("status") or {}
            if status.get("completed") or status.get("status_str") in ("success", "error"):
                entry = candidate
                break
        time.sleep(3)

    if not entry:
        raise TimeoutError(f"本机任务超时 ({timeout_sec}s), prompt_id={prompt_id}")

    status = entry.get("status") or {}
    if status.get("status_str") == "error":
        raise RuntimeError(f"ComfyUI 执行报错: {status.get('messages')}")

    image = shot.get("media_type") == "image"
    media = _extract_saved_media(entry, image)
    if not media:
        label = "图片" if image else "视频"
        raise RuntimeError(f"ComfyUI 执行完成但未产出{label}文件 (prompt_id={prompt_id})")

    image_dirs = {
        "temp": Path(cfg.get("comfyui_temp_dir") or comfy_output_dir.parent / "temp"),
        "input": comfy_input_dir,
    }
    safe_shot_id = _safe_filename_stem(shot["shot_id"])
    saved_paths: list[str] = []
    for idx, item in enumerate(media):
        source_dir = image_dirs.get(item["type"], comfy_output_dir) if image else comfy_output_dir
        source = _ensure_contained(source_dir, source_dir / item["subfolder"] / item["filename"], "ComfyUI output")
        if not source.is_file():
            raise FileNotFoundError(f"ComfyUI 输出文件不存在: {source}")
        suffix = "" if idx == 0 else f"_{idx}"
        extension = ".png" if image else source.suffix
        destination = _ensure_contained(out_dir, out_dir / f"{safe_shot_id}{suffix}{extension}", "destination")
        if image and source.suffix.lower() != ".png":
            from PIL import Image

            with Image.open(source) as decoded:
                if decoded.mode == "CMYK":
                    decoded = decoded.convert("RGB")
                decoded.save(destination, format="PNG")
        else:
            shutil.copy2(source, destination)
        saved_paths.append(str(destination))

    elapsed = round(time.time() - t0, 1)
    receipt = {
        "shot_id": shot["shot_id"],
        "project_id": shot["project_id"],
        "profile": shot["profile"],
        "backend": "local",
        "prompt_id": prompt_id,
        "compile_hash": shot["compile_hash"],
        "resolution": f"{shot['width']}x{shot['height']}",
        "frames": shot["frames"],
        "fps": shot["fps"],
        "seed": shot["seed"],
        "elapsed_sec": elapsed,
        "finished_at": now_iso(),
        "input_files": shot["input_files"],
        "prompt_zh": shot["prompt_zh"],
    }
    if image:
        receipt.update(media_type="image", image_path=saved_paths[0], all_images=saved_paths)
    else:
        receipt.update(video_path=saved_paths[0], all_videos=saved_paths)
    receipt_path = _ensure_contained(out_dir, out_dir / f"{safe_shot_id}_receipt.json", "receipt_path")
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    receipt["receipt_path"] = str(receipt_path)
    return receipt


_AUTODL_GPU_SPECS = {"pro6000-p", "v-48g", "h800", "v-32g-p", "5090-p"}
_AUTODL_PROFILE_MAP = {
    "cloud_u32_1080p": "u32-1080p-2k",
    "local_u32_1080p": "u32-1080p-2k",
    "fl2va_8step": "fl2va-8step",
    "local_cobijada_768p": "cobijada-ref2va",
}


def build_cloud_command(shot: dict[str, Any], cfg: dict[str, Any], wf_path: Path, out_dir: Path) -> tuple[str, list[str]]:
    """Build exact subprocess command for cloud execution (autodl or colab)."""
    cloud_py = Path(cfg.get("cloud_python_exe") or cfg["python_exe"])
    if not cloud_py.is_file():
        cloud_py = Path(cfg["python_exe"])

    provider = str(shot.get("cloud_provider") or cfg.get("cloud_default_provider") or "colab").strip().lower()
    if provider == "autodl":
        pool_py = ENGINE_ROOT / "src" / "vendor" / "autodl_pool.py"
        baseline_profile = _AUTODL_PROFILE_MAP.get(str(shot.get("profile") or ""), "u32-1080p-2k")
        session_name = str(cfg.get("autodl_default_session") or "autodl-h3")
        cmd = [
            str(cloud_py),
            str(pool_py),
            "shoot",
            "--workflow", str(wf_path),
            "--out", str(out_dir),
            "--profile", baseline_profile,
            "--session", session_name,
        ]
        gpu = str(shot.get("cloud_gpu") or "").strip()
        if gpu in _AUTODL_GPU_SPECS:
            cmd.extend(["--gpu", gpu])
        if shot.get("cloud_instance"):
            cmd.extend(["--instance", str(shot["cloud_instance"])])
        cmd.append("--upscale-2k" if shot.get("upscale_2k") else "--no-upscale-2k")
        if "cloud_release_after" in shot and shot["cloud_release_after"] is not None:
            cmd.append("--release-after" if shot["cloud_release_after"] else "--no-release-after")
        return provider, cmd

    runner_py = ENGINE_ROOT / "src" / "vendor" / "cloud_runner.py"
    cmd = [
        str(cloud_py),
        str(runner_py),
        "run",
        str(wf_path),
        "--backend", str(cfg.get("cloud_tunnel_url") or "http://127.0.0.1:8201"),
        "--account", str(shot.get("cloud_account") or cfg.get("cloud_default_account", "head1")),
        "--session", str(cfg.get("cloud_default_session", "obj004-h3")),
        "--out", str(out_dir),
        "--upscale-2k" if shot.get("upscale_2k") else "--no-upscale-2k",
    ]
    return provider, cmd


def run_shot_cloud(shot: dict[str, Any], cfg: dict[str, Any], timeout_sec: int = 7200) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(shot["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    comfy_input_dir = Path(cfg["comfyui_input_dir"])
    _stage_local_inputs(shot, comfy_input_dir)

    safe_shot_id = _safe_filename_stem(shot["shot_id"])
    safe_hash = _safe_filename_stem(shot["compile_hash"], fallback="hash")
    wf_path = _ensure_contained(out_dir, out_dir / f".compiled_{safe_shot_id}_{safe_hash}.api.json", "wf_path")
    wf_path.write_text(json.dumps(shot["graph"], ensure_ascii=False, indent=2), encoding="utf-8")

    provider, cmd = build_cloud_command(shot, cfg, wf_path, out_dir)

    proc = subprocess.run(
        cmd,
        cwd=str(ENGINE_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-1200:]
        raise RuntimeError(f"云端执行失败 ({provider}, exit={proc.returncode}): {tail}")

    mp4s = sorted(out_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    video_path = str(mp4s[0]) if mp4s else None
    elapsed = round(time.time() - t0, 1)
    receipt = {
        "shot_id": shot["shot_id"],
        "project_id": shot["project_id"],
        "profile": shot["profile"],
        "backend": "cloud",
        "cloud_provider": provider,
        "compile_hash": shot["compile_hash"],
        "resolution": f"{shot['width']}x{shot['height']}",
        "frames": shot["frames"],
        "fps": shot["fps"],
        "seed": shot["seed"],
        "upscale_2k": shot.get("upscale_2k", False),
        "elapsed_sec": elapsed,
        "finished_at": now_iso(),
        "video_path": video_path,
        "stdout_tail": (proc.stdout or "")[-1500:],
    }
    receipt_path = _ensure_contained(out_dir, out_dir / f"{safe_shot_id}_receipt.json", "receipt_path")
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    receipt["receipt_path"] = str(receipt_path)
    return receipt


def _worker_loop() -> None:
    while True:
        job_id = _JOB_QUEUE.get()
        try:
            job = get_job(job_id)
            if not job:
                continue
            batch = get_batch(job["batch_id"])
            if not batch:
                update_job(job_id, {"status": "failed", "error": "关联批次不存在"})
                continue
            if batch.get("status") != "approved":
                update_job(
                    job_id,
                    {"status": "failed", "error": f"开拍审核硬门禁拦截：批次状态为 '{batch.get('status')}'"},
                )
                continue
            cfg = load_engine_config()
            update_job(job_id, {"status": "running"})
            results: list[dict[str, Any]] = []
            for idx, shot in enumerate(batch["shots"]):
                update_job(job_id, {"current_shot": shot["shot_id"], "completed_shots": idx})
                if shot["backend"] == "cloud":
                    res = run_shot_cloud(shot, cfg)
                else:
                    res = run_shot_local(shot, cfg)
                results.append(res)
                update_job(job_id, {"completed_shots": idx + 1, "results": results})
            update_job(job_id, {"status": "done", "current_shot": None, "results": results})
        except Exception as exc:
            try:
                update_job(job_id, {"status": "failed", "error": str(exc)})
            except Exception:
                pass
        finally:
            _JOB_QUEUE.task_done()


def ensure_worker() -> None:
    global _WORKER_STARTED
    with _WORKER_LOCK:
        if not _WORKER_STARTED:
            t = threading.Thread(target=_worker_loop, name="h3-engine-worker", daemon=True)
            t.start()
            _WORKER_STARTED = True


def enqueue_job(job_id: str) -> None:
    ensure_worker()
    _JOB_QUEUE.put(job_id)
