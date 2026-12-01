"""Unified CLI (`h3`) for MiniMax H3 Engine.

Creative projects and agents interact exclusively with this CLI or HTTP API
(http://127.0.0.1:8199), never touching ComfyUI templates or node IDs.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compiler import CompileError, compile_batch, list_profiles, load_engine_config
from review_store import create_batch


def _api_base(explicit: str | None = None) -> str:
    if explicit:
        return explicit.rstrip("/")
    cfg = load_engine_config()
    return f"http://{cfg.get('host', '127.0.0.1')}:{cfg.get('port', 8199)}"


def _req(base: str, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, {"raw": raw}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"error": raw}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {"ok": False, "error": f"无法连接 H3 Engine ({base}): {exc}"}


def _print(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="h3", description="MiniMax H3 Engine CLI")
    parser.add_argument("--url", help="H3 Engine API URL (default from engine_config.json)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("profiles", help="列出所有可用生产管线 profile")

    p_compile = sub.add_parser("compile", help="校验并编译声明式 Shot Spec（支持离线干跑或登记到审核台）")
    p_compile.add_argument("spec", help="Shot Spec JSON 文件路径")
    p_compile.add_argument("--offline", action="store_true", help="离线直接写本地批次存储（无需8199在线）")

    p_batch = sub.add_parser("batch", help="查看批次详情")
    p_batch.add_argument("batch_id")

    p_approve = sub.add_parser("approve", help="标记批次审核通过")
    p_approve.add_argument("batch_id")
    p_approve.add_argument("--note", default="")

    p_reject = sub.add_parser("reject", help="打回批次")
    p_reject.add_argument("batch_id")
    p_reject.add_argument("--note", default="")

    p_run = sub.add_parser("run", help="提交已批准批次执行（未批准会被硬拦截）")
    p_run.add_argument("batch_id")

    p_status = sub.add_parser("status", help="查询任务状态与成品路径")
    p_status.add_argument("job_id")

    p_up = sub.add_parser("upscale", help="对成片执行 RelayVSR 2K 超分")
    p_up.add_argument("input_video")
    p_up.add_argument("--aspect", default="16:9", choices=["16:9", "9:16"])
    p_up.add_argument("--output-dir", default="")
    p_up.add_argument("--auto-approve", action="store_true")

    p_srv = sub.add_parser("serve", help="启动 8199 HTTP API 与审核台服务")
    p_srv.add_argument("--host", default=None)
    p_srv.add_argument("--port", type=int, default=None)

    args = parser.parse_args(argv)

    if args.cmd == "serve":
        from server import run_server
        run_server(host=args.host, port=args.port)
        return 0

    if args.cmd == "profiles":
        _print({"profiles": list_profiles()})
        return 0

    base = _api_base(args.url)

    if args.cmd == "compile":
        spec_path = Path(args.spec)
        if not spec_path.is_file():
            _print({"ok": False, "error": f"Spec 文件不存在: {spec_path}"})
            return 2
        try:
            payload = json.loads(spec_path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            _print({"ok": False, "error": f"Spec 文件读取或 JSON 解析失败: {exc}"})
            return 2
        if not isinstance(payload, dict):
            _print({"ok": False, "error": "Spec JSON 根节点必须是对象 (object)"})
            return 2
        if args.offline:
            try:
                compiled = compile_batch(payload)
            except CompileError as exc:
                _print({"ok": False, "errors": exc.errors})
                return 1
            batch = create_batch(compiled)
            _print({
                "ok": True,
                "batch_id": batch["batch_id"],
                "status": batch["status"],
                "review_url": f"{base}/?batch={batch['batch_id']}",
                "shot_count": batch["shot_count"],
            })
            return 0
        code, res = _req(base, "POST", "/api/compile", payload)
        _print(res)
        return 0 if 200 <= code < 300 else 1

    if args.cmd == "batch":
        quoted_id = urllib.parse.quote(args.batch_id, safe="")
        code, res = _req(base, "GET", f"/api/batches/{quoted_id}")
        _print(res)
        return 0 if code == 200 else 1

    if args.cmd in ("approve", "reject"):
        quoted_id = urllib.parse.quote(args.batch_id, safe="")
        code, res = _req(base, "POST", f"/api/batches/{quoted_id}/{args.cmd}", {"note": args.note})
        _print(res)
        return 0 if code == 200 else 1

    if args.cmd == "run":
        quoted_id = urllib.parse.quote(args.batch_id, safe="")
        code, res = _req(base, "POST", f"/api/batches/{quoted_id}/run", {})
        _print(res)
        return 0 if 200 <= code < 300 else 1

    if args.cmd == "status":
        quoted_id = urllib.parse.quote(args.job_id, safe="")
        code, res = _req(base, "GET", f"/api/jobs/{quoted_id}")
        _print(res)
        return 0 if code == 200 else 1

    if args.cmd == "upscale":
        body = {
            "input_video": str(Path(args.input_video).resolve()),
            "aspect": args.aspect,
            "output_dir": args.output_dir or str(Path(args.input_video).resolve().parent),
            "auto_approve": args.auto_approve,
        }
        code, res = _req(base, "POST", "/api/upscale", body)
        _print(res)
        return 0 if 200 <= code < 300 else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
