"""Unified HTTP API & minimal pre-shoot review workbench for H3 Engine (port 8199)."""
from __future__ import annotations

import json
import mimetypes
import re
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
    is_safe_id,
    list_batches,
    list_jobs,
    set_batch_status,
)

WEB_INDEX = ENGINE_ROOT / "web" / "index.html"
LOCALHOST_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$")
MAX_JSON_BODY_BYTES = 2 * 1024 * 1024


class _RequestBodyError(Exception):
    """Structured HTTP error raised while parsing a JSON request body."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = int(status)
        self.message = message


class H3Handler(BaseHTTPRequestHandler):
    server_version = "H3Engine/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[h3-engine] {self.address_string()} - {fmt % args}\n")

    def _raw_origin(self) -> str:
        return (self.headers.get("Origin") or "").strip()

    def _allowed_origin(self) -> str | None:
        origin = self._raw_origin()
        if origin and LOCALHOST_ORIGIN_RE.fullmatch(origin):
            return origin
        return None

    def _is_disallowed_origin(self) -> bool:
        origin = self._raw_origin()
        return bool(origin) and self._allowed_origin() is None

    def _send_cors_headers(self) -> None:
        self.send_header("Vary", "Origin")
        allowed = self._allowed_origin()
        if allowed is not None:
            self.send_header("Access-Control-Allow-Origin", allowed)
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
        if self._is_disallowed_origin():
            self._send_json({"error": "CORS origin not allowed"}, status=HTTPStatus.FORBIDDEN)
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _read_json_body(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            if self.headers.get("Transfer-Encoding"):
                raise _RequestBodyError(
                    HTTPStatus.LENGTH_REQUIRED,
                    "缺少有效的 Content-Length 请求头",
                )
            return {}
        length_str = raw_length.strip()
        if not re.fullmatch(r"[0-9]+", length_str):
            raise _RequestBodyError(
                HTTPStatus.BAD_REQUEST,
                f"无效的 Content-Length: {raw_length!r}",
            )
        normalized_digits = length_str.lstrip("0") or "0"
        if len(normalized_digits) > len(str(MAX_JSON_BODY_BYTES)):
            self.close_connection = True
            raise _RequestBodyError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"请求体过大，最大允许 {MAX_JSON_BODY_BYTES} 字节",
            )
        length = int(normalized_digits)
        if length > MAX_JSON_BODY_BYTES:
            self.close_connection = True
            raise _RequestBodyError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"请求体过大 ({length} 字节)，最大允许 {MAX_JSON_BODY_BYTES} 字节",
            )
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _RequestBodyError(HTTPStatus.BAD_REQUEST, f"请求体 UTF-8 解码失败: {exc}") from exc
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise _RequestBodyError(HTTPStatus.BAD_REQUEST, f"JSON 解析失败: {exc}") from exc
        if not isinstance(parsed, dict):
            raise _RequestBodyError(HTTPStatus.BAD_REQUEST, "JSON 请求体必须为对象 (object)")
        return parsed

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(parsed.query)
        parts = path.split("/")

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
                "port": cfg.get("port", 8199),
                "local_comfyui_url": cfg.get("local_comfyui_url", ""),
            })
            return

        if path == "/api/profiles":
            self._send_json({"profiles": list_profiles()})
            return

        if path == "/api/batches":
            self._send_json({"batches": list_batches()})
            return

        if len(parts) == 4 and parts[1] == "api" and parts[2] == "batches":
            batch_id = urllib.parse.unquote(parts[3])
            if not is_safe_id(batch_id):
                self._send_json({"error": f"无效的 batch_id: {batch_id}"}, status=HTTPStatus.BAD_REQUEST)
                return
            rec = get_batch(batch_id)
            if not rec:
                self._send_json({"error": f"批次不存在: {batch_id}"}, status=HTTPStatus.NOT_FOUND)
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

        if len(parts) == 4 and parts[1] == "api" and parts[2] == "jobs":
            job_id = urllib.parse.unquote(parts[3])
            if not is_safe_id(job_id):
                self._send_json({"error": f"无效的 job_id: {job_id}"}, status=HTTPStatus.BAD_REQUEST)
                return
            rec = get_job(job_id)
            if not rec:
                self._send_json({"error": f"任务不存在: {job_id}"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(rec)
            return

        if path == "/api/image":
            raw_path = (query.get("path") or [""])[0]
            if not raw_path:
                self._send_json({"error": "missing path"}, status=HTTPStatus.BAD_REQUEST)
                return
            if "\x00" in raw_path or ".." in Path(raw_path).parts:
                self._send_json({"error": "forbidden or missing preview asset"}, status=HTTPStatus.FORBIDDEN)
                return
            try:
                target = Path(raw_path).resolve(strict=True)
            except (OSError, ValueError):
                self._send_json({"error": "forbidden or missing preview asset"}, status=HTTPStatus.FORBIDDEN)
                return
            if not target.is_file() or not is_registered_preview_path(target):
                self._send_json({"error": "forbidden or missing preview asset"}, status=HTTPStatus.FORBIDDEN)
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

        self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self._is_disallowed_origin():
            self._send_json({"error": "CORS origin not allowed"}, status=HTTPStatus.FORBIDDEN)
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")

        try:
            body = self._read_json_body()
        except _RequestBodyError as exc:
            self._send_json({"error": exc.message}, status=exc.status)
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
            review_url = f"http://{cfg.get('host', '127.0.0.1')}:{cfg.get('port', 8199)}/?batch={batch['batch_id']}"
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
            raw_video = str(body.get("input_video") or "").strip()
            spec = {
                "project_id": body.get("project_id") or "upscale",
                "shot_id": body.get("shot_id") or f"{Path(raw_video or 'clip').stem}_2k",
                "profile": "relayvsr_2k",
                "aspect": body.get("aspect") or "16:9",
                "input_video": raw_video or None,
                "output_dir": body.get("output_dir") or (str(Path(raw_video).parent) if raw_video else ""),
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
                "review_url": f"http://{cfg.get('host', '127.0.0.1')}:{cfg.get('port', 8199)}/?batch={batch['batch_id']}",
            }, status=201)
            return

        parts = path.split("/")
        # /api/batches/<id>/<action>
        if len(parts) == 5 and parts[1] == "api" and parts[2] == "batches":
            batch_id = urllib.parse.unquote(parts[3])
            action = parts[4]
            if not is_safe_id(batch_id):
                self._send_json({"error": f"无效的 batch_id: {batch_id}"}, status=HTTPStatus.BAD_REQUEST)
                return
            if action not in ("approve", "reject", "run"):
                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
                return
            rec = get_batch(batch_id)
            if not rec:
                self._send_json({"error": f"批次不存在: {batch_id}"}, status=HTTPStatus.NOT_FOUND)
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

        self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)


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
