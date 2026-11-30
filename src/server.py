"""Unified HTTP API & minimal pre-shoot review workbench for H3 Engine (port 8199)."""
from __future__ import annotations

import json
import mimetypes
import sys
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compiler import (
    ENGINE_ROOT,
    CompileError,
    compile_batch,
    list_profiles,
    load_engine_config,
)
from executors import enqueue_job, ensure_worker
from review_store import (
    create_batch,
    create_job,
    get_batch,
    get_job,
    is_registered_preview_path,
    list_batches,
    list_jobs,
    set_batch_status,
)

WEB_INDEX = ENGINE_ROOT / "web" / "index.html"


class H3Handler(BaseHTTPRequestHandler):
    server_version = "H3Engine/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[h3-engine] {self.address_string()} - {fmt % args}\n")

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/":
            html = WEB_INDEX.read_bytes()
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/health":
            cfg = load_engine_config()
            self._send_json({
                "ok": True,
                "engine": "h3-engine",
                "port": cfg["port"],
                "local_comfyui_url": cfg["local_comfyui_url"],
            })
            return

        if path == "/api/profiles":
            self._send_json({"profiles": list_profiles()})
            return

        if path == "/api/batches":
            self._send_json({"batches": list_batches()})
            return

        if path.startswith("/api/batches/"):
            batch_id = path.split("/")[3]
            rec = get_batch(batch_id)
            if not rec:
                self._send_json({"error": f"批次不存在: {batch_id}"}, status=404)
                return
            # Strip heavy ComfyUI graph unless explicitly requested (?include_graph=1)
            include_graph = query.get("include_graph", ["0"])[0] == "1"
            out = dict(rec)
            if not include_graph:
                out["shots"] = [{k: v for k, v in s.items() if k != "graph"} for s in rec["shots"]]
            self._send_json(out)
            return

        if path == "/api/jobs":
            self._send_json({"jobs": list_jobs()})
            return

        if path.startswith("/api/jobs/"):
            job_id = path.split("/")[3]
            rec = get_job(job_id)
            if not rec:
                self._send_json({"error": f"任务不存在: {job_id}"}, status=404)
                return
            self._send_json(rec)
            return

        if path == "/api/image":
            raw_path = (query.get("path") or [""])[0]
            if not raw_path:
                self._send_json({"error": "missing path"}, status=400)
                return
            target = Path(raw_path)
            if not target.is_file() or not is_registered_preview_path(target):
                self._send_json({"error": "forbidden or missing preview asset"}, status=403)
                return
            mime, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json({"error": f"Not found: {path}"}, status=404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"JSON 解析失败: {exc}"}, status=400)
            return

        if path == "/api/profiles/reload":
            self._send_json({"ok": True, "profiles": list_profiles()})
            return

        if path == "/api/compile":
            try:
                compiled = compile_batch(body)
            except CompileError as exc:
                self._send_json({"ok": False, "errors": exc.errors}, status=422)
                return
            batch = create_batch(compiled)
            cfg = load_engine_config()
            review_url = f"http://{cfg['host']}:{cfg['port']}/?batch={batch['batch_id']}"
            summary_shots = [
                {
                    "shot_id": s["shot_id"],
                    "profile": s["profile"],
                    "backend": s["backend"],
                    "resolution": f"{s['width']}x{s['height']}",
                    "frames": s["frames"],
                    "actual_duration_sec": s["actual_duration_sec"],
                    "seed": s["seed"],
                    "compile_hash": s["compile_hash"],
                    "refs_count": len(s["input_files"]),
                    "warnings": s["warnings"],
                }
                for s in batch["shots"]
            ]
            self._send_json({
                "ok": True,
                "batch_id": batch["batch_id"],
                "status": batch["status"],
                "review_url": review_url,
                "shots": summary_shots,
            }, status=201)
            return

        if path == "/api/upscale":
            spec = {
                "project_id": body.get("project_id") or "upscale",
                "shot_id": body.get("shot_id") or f"{Path(str(body.get('input_video', 'clip'))).stem}_2k",
                "profile": "relayvsr_2k",
                "aspect": body.get("aspect") or "16:9",
                "input_video": body.get("input_video"),
                "output_dir": body.get("output_dir") or str(Path(str(body.get("input_video", "."))).parent),
                "backend": body.get("backend") or "local",
            }
            try:
                compiled = compile_batch(spec)
            except CompileError as exc:
                self._send_json({"ok": False, "errors": exc.errors}, status=422)
                return
            batch = create_batch(compiled)
            if body.get("auto_approve"):
                batch = set_batch_status(batch["batch_id"], "approved", "upscale auto_approve")
                job = create_job(batch)
                enqueue_job(job["job_id"])
                self._send_json({"ok": True, "batch_id": batch["batch_id"], "job_id": job["job_id"], "status": "queued"}, status=202)
                return
            cfg = load_engine_config()
            self._send_json({
                "ok": True,
                "batch_id": batch["batch_id"],
                "status": "compiled",
                "review_url": f"http://{cfg['host']}:{cfg['port']}/?batch={batch['batch_id']}",
            }, status=201)
            return

        parts = path.split("/")
        # /api/batches/<id>/<action>
        if len(parts) == 5 and parts[1] == "api" and parts[2] == "batches":
            batch_id, action = parts[3], parts[4]
            rec = get_batch(batch_id)
            if not rec:
                self._send_json({"error": f"批次不存在: {batch_id}"}, status=404)
                return
            if action == "approve":
                updated = set_batch_status(batch_id, "approved", str(body.get("note") or ""))
                self._send_json({"ok": True, "batch_id": batch_id, "status": updated["status"]})
                return
            if action == "reject":
                updated = set_batch_status(batch_id, "rejected", str(body.get("note") or ""))
                self._send_json({"ok": True, "batch_id": batch_id, "status": updated["status"]})
                return
            if action == "run":
                if rec["status"] != "approved":
                    self._send_json({
                        "ok": False,
                        "error": f"开拍审核硬门禁拦截：批次 '{batch_id}' 当前状态为 '{rec['status']}'，必须在审核台批准(approved)后才允许执行。",
                    }, status=HTTPStatus.CONFLICT)
                    return
                job = create_job(rec)
                enqueue_job(job["job_id"])
                self._send_json({
                    "ok": True,
                    "job_id": job["job_id"],
                    "batch_id": batch_id,
                    "status": job["status"],
                }, status=202)
                return

        self._send_json({"error": f"Not found: {path}"}, status=404)


def run_server(host: str | None = None, port: int | None = None) -> None:
    cfg = load_engine_config()
    bind_host = host or cfg.get("host", "127.0.0.1")
    bind_port = int(port or cfg.get("port", 8199))
    ensure_worker()
    srv = ThreadingHTTPServer((bind_host, bind_port), H3Handler)
    print(f"[h3-engine] listening on http://{bind_host}:{bind_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    run_server()
