"""Behavioral security, routing, gate, store, CLI, and executor tests for H3 Engine."""
from __future__ import annotations

import http.client
import io
import json
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.parse
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

ENGINE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ENGINE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cli
import compiler
import executors
import review_store
import server

_MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
    b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
)


class ServerSecurityAndGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name).resolve()
        self.tmp_profiles = self.tmp_root / "profiles"
        self.tmp_batches = self.tmp_root / "batches"
        self.tmp_jobs = self.tmp_root / "jobs"
        self.tmp_out = self.tmp_root / "output"
        self.tmp_assets = self.tmp_root / "assets"
        for d in (self.tmp_profiles, self.tmp_batches, self.tmp_jobs, self.tmp_out, self.tmp_assets):
            d.mkdir(parents=True, exist_ok=True)

        self._orig_profiles_dir = compiler.PROFILES_DIR
        self._orig_batches_dir = review_store.BATCHES_DIR
        self._orig_jobs_dir = review_store.JOBS_DIR

        for p in self._orig_profiles_dir.glob("*.json"):
            shutil.copy2(p, self.tmp_profiles / p.name)

        compiler.PROFILES_DIR = self.tmp_profiles
        review_store.BATCHES_DIR = self.tmp_batches
        review_store.JOBS_DIR = self.tmp_jobs

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.H3Handler)
        self.host, self.port = self.srv.server_address
        self.base = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self._thread.start()

        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        compiler.PROFILES_DIR = self._orig_profiles_dir
        review_store.BATCHES_DIR = self._orig_batches_dir
        review_store.JOBS_DIR = self._orig_jobs_dir
        self._tmp.cleanup()

    def _make_png(self, name: str = "ref.png") -> Path:
        path = self.tmp_assets / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_MINIMAL_PNG)
        return path

    def _raw_http(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        finally:
            conn.close()

    def _json_http(
        self,
        method: str,
        path: str,
        payload: Any = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], Any]:
        req_headers = dict(headers or {})
        raw_body: bytes | None = None
        if payload is not None:
            raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json; charset=utf-8")
        status, resp_headers, raw = self._raw_http(method, path, body=raw_body, headers=req_headers)
        parsed = json.loads(raw.decode("utf-8")) if raw else None
        return status, resp_headers, parsed

    def _compile_sample_batch(self, ref_img: Path | None = None) -> tuple[str, Path]:
        img = ref_img or self._make_png("hero.png")
        status, _, data = self._json_http(
            "POST",
            "/api/compile",
            {
                "project_id": "gate_demo",
                "shot_id": "shot_01",
                "profile": "fl2va_8step",
                "aspect": "16:9",
                "duration_sec": 5,
                "refs": {"first_frame": str(img)},
                "prompt_zh": "晨光照进室内窗台，角色抬头微笑。",
                "output_dir": str(self.tmp_out),
            },
        )
        self.assertEqual(status, 201, data)
        return data["batch_id"], img

    def test_pre_shoot_hard_gate_compile_reject_approve_run(self) -> None:
        with mock.patch.object(server, "enqueue_job") as mock_enqueue:
            batch_id, _ = self._compile_sample_batch()

            # Compiled (unapproved) batch cannot run -> 409 Conflict
            status, _, err = self._json_http("POST", f"/api/batches/{batch_id}/run", {})
            self.assertEqual(status, 409)
            self.assertFalse(err["ok"])
            mock_enqueue.assert_not_called()

            # Reject batch -> run still blocked with 409 Conflict
            status, _, rej = self._json_http("POST", f"/api/batches/{batch_id}/reject", {"note": "needs tweaks"})
            self.assertEqual(status, 200)
            self.assertEqual(rej["status"], "rejected")

            status, _, err = self._json_http("POST", f"/api/batches/{batch_id}/run", {})
            self.assertEqual(status, 409)
            self.assertFalse(err["ok"])
            mock_enqueue.assert_not_called()

            # Approve batch -> run succeeds with 202 and enqueues job
            status, _, app = self._json_http("POST", f"/api/batches/{batch_id}/approve", {"note": "ready"})
            self.assertEqual(status, 200)
            self.assertEqual(app["status"], "approved")

            status, _, run_res = self._json_http("POST", f"/api/batches/{batch_id}/run", {})
            self.assertEqual(status, 202)
            self.assertTrue(run_res["ok"])
            self.assertEqual(run_res["status"], "queued")
            job_id = run_res["job_id"]
            mock_enqueue.assert_called_once_with(job_id)

            # Created job is readable via GET /api/jobs/<id>
            status, _, job = self._json_http("GET", f"/api/jobs/{job_id}")
            self.assertEqual(status, 200)
            self.assertEqual(job["job_id"], job_id)
            self.assertEqual(job["batch_id"], batch_id)

    def test_cors_blocks_external_origins_and_allows_localhost(self) -> None:
        batch_id, _ = self._compile_sample_batch()
        self._json_http("POST", f"/api/batches/{batch_id}/approve", {})
        video = self.tmp_assets / "clip.mp4"
        video.write_bytes(b"fake-video")

        # Allowed localhost origins echo Origin + Vary: Origin
        for origin in (
            "http://127.0.0.1:8199",
            "http://localhost:5173",
            "https://localhost",
            "https://127.0.0.1:8443",
        ):
            with self.subTest(allowed_origin=origin):
                status, headers, _ = self._raw_http("OPTIONS", "/api/profiles", headers={"Origin": origin})
                self.assertEqual(status, 204)
                self.assertEqual(headers.get("access-control-allow-origin"), origin)
                self.assertEqual(headers.get("vary"), "Origin")

                status, headers, _ = self._json_http("GET", "/api/profiles", headers={"Origin": origin})
                self.assertEqual(status, 200)
                self.assertEqual(headers.get("access-control-allow-origin"), origin)
                self.assertEqual(headers.get("vary"), "Origin")

        # External / spoofed / null origins must never receive Access-Control-Allow-Origin
        # and must be blocked on OPTIONS and state-changing POST endpoints
        with mock.patch.object(server, "enqueue_job") as mock_enqueue:
            for bad_origin in (
                "https://evil.example",
                "http://localhost.evil.example",
                "http://127.0.0.1.evil.example:8199",
                "null",
            ):
                with self.subTest(disallowed_origin=bad_origin):
                    status, headers, _ = self._raw_http("OPTIONS", "/api/profiles", headers={"Origin": bad_origin})
                    self.assertEqual(status, 403)
                    self.assertIsNone(headers.get("access-control-allow-origin"))
                    self.assertEqual(headers.get("vary"), "Origin")

                    status, headers, _ = self._json_http("GET", "/api/profiles", headers={"Origin": bad_origin})
                    self.assertEqual(status, 200)
                    self.assertIsNone(headers.get("access-control-allow-origin"))
                    self.assertEqual(headers.get("vary"), "Origin")

                    status, headers, _ = self._json_http(
                        "POST",
                        "/api/upscale",
                        {"input_video": str(video), "output_dir": str(self.tmp_out), "auto_approve": True},
                        headers={"Origin": bad_origin},
                    )
                    self.assertEqual(status, 403)
                    self.assertIsNone(headers.get("access-control-allow-origin"))
                    self.assertEqual(headers.get("vary"), "Origin")

                    status, headers, _ = self._json_http(
                        "POST",
                        f"/api/batches/{batch_id}/run",
                        {},
                        headers={"Origin": bad_origin},
                    )
                    self.assertEqual(status, 403)
                    self.assertIsNone(headers.get("access-control-allow-origin"))
            mock_enqueue.assert_not_called()

        # Requests without Origin omit Access-Control-Allow-Origin while sending Vary: Origin
        status, headers, _ = self._raw_http("OPTIONS", "/api/profiles")
        self.assertEqual(status, 204)
        self.assertIsNone(headers.get("access-control-allow-origin"))
        self.assertEqual(headers.get("vary"), "Origin")

    def test_api_image_blocks_unregistered_and_traversal_paths(self) -> None:
        _, registered = self._compile_sample_batch()
        unregistered = self._make_png("secret_unregistered.png")

        # Missing path -> 400
        status, _, _ = self._json_http("GET", "/api/image")
        self.assertEqual(status, 400)

        # Registered preview image -> 200 with exact bytes
        q_ok = urllib.parse.urlencode({"path": str(registered)})
        status, headers, raw = self._raw_http("GET", f"/api/image?{q_ok}")
        self.assertEqual(status, 200)
        self.assertEqual(raw, _MINIMAL_PNG)
        self.assertEqual(headers.get("content-type"), "image/png")

        # Unregistered and traversal paths -> 403
        traversal_to_registered = str(registered.parent / "sub" / ".." / registered.name)
        for bad_path in (
            str(unregistered),
            str(ENGINE_ROOT / "engine_config.example.json"),
            "../../engine_config.json",
            traversal_to_registered,
            str(self.tmp_assets / "does_not_exist.png"),
        ):
            with self.subTest(bad_path=bad_path):
                q = urllib.parse.urlencode({"path": bad_path})
                status, _, _ = self._json_http("GET", f"/api/image?{q}")
                self.assertEqual(status, 403)

    def test_json_body_validation_and_size_limit(self) -> None:
        # Malformed JSON -> 400
        status, _, _ = self._raw_http(
            "POST",
            "/api/compile",
            body=b"{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)

        # Non-dict JSON payloads -> 400
        for raw_payload in (b"[]", b'"hello"', b"123", b"true", b"null"):
            with self.subTest(payload=raw_payload):
                status, _, _ = self._raw_http(
                    "POST",
                    "/api/compile",
                    body=raw_payload,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(status, 400)

        # Invalid / negative Content-Length -> 400
        for bad_len in ("-1", "notanint", "12.5"):
            with self.subTest(content_length=bad_len):
                conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
                try:
                    conn.putrequest("POST", "/api/compile")
                    conn.putheader("Content-Type", "application/json")
                    conn.putheader("Content-Length", bad_len)
                    conn.endheaders()
                    resp = conn.getresponse()
                    resp.read()
                    self.assertEqual(resp.status, 400)
                finally:
                    conn.close()

        # Oversized body (> 2 MiB) -> 413 Payload Too Large (including huge digit lengths > 4300)
        for huge_len in (str(server.MAX_JSON_BODY_BYTES + 1), "9" * 5000):
            with self.subTest(huge_content_length=len(huge_len)):
                conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
                try:
                    conn.putrequest("POST", "/api/compile")
                    conn.putheader("Content-Type", "application/json")
                    conn.putheader("Content-Length", huge_len)
                    conn.endheaders()
                    resp = conn.getresponse()
                    resp.read()
                    self.assertEqual(resp.status, 413)
                finally:
                    conn.close()

    def test_route_strictness_and_id_path_traversal_defense(self) -> None:
        batch_id, _ = self._compile_sample_batch()
        with mock.patch.object(server, "enqueue_job"):
            self._json_http("POST", f"/api/batches/{batch_id}/approve", {})
            _, _, run_res = self._json_http("POST", f"/api/batches/{batch_id}/run", {})
            job_id = run_res["job_id"]

        # Trailing junk segments rejected with 404
        for junk_path in (
            f"/api/batches/{batch_id}/extra",
            f"/api/batches/{batch_id}/extra/deep",
            f"/api/jobs/{job_id}/extra",
        ):
            with self.subTest(junk_path=junk_path):
                status, _, _ = self._json_http("GET", junk_path)
                self.assertEqual(status, 404)

        status, _, _ = self._json_http("POST", f"/api/batches/{batch_id}/unknown_action", {})
        self.assertEqual(status, 404)

        # Path-traversal batch_id / job_id rejected with 400 or 404
        for method, bad_url in (
            ("GET", "/api/batches/..%2F..%2Fengine_config"),
            ("GET", "/api/batches/.."),
            ("GET", "/api/batches/../../engine_config"),
            ("GET", "/api/batches/a..b"),
            ("GET", "/api/jobs/..%2F..%2Fengine_config"),
            ("GET", "/api/jobs/.."),
            ("GET", "/api/jobs/../../engine_config"),
            ("POST", "/api/batches/..%2Fengine_config/approve"),
            ("POST", "/api/batches/..%2Fengine_config/run"),
            ("POST", "/api/batches/../run"),
        ):
            with self.subTest(method=method, bad_url=bad_url):
                status, _, _ = self._json_http(method, bad_url, {} if method == "POST" else None)
                self.assertIn(status, (400, 404))

        # Direct review_store containment and atomic-write checks
        self.assertIsNone(review_store.get_batch("../../engine_config"))
        self.assertIsNone(review_store.get_job("../../engine_config"))
        with self.assertRaises(ValueError):
            review_store.set_batch_status("../escape", "approved")
        with self.assertRaises(ValueError):
            review_store.update_job("../escape", {"status": "done"})
        self.assertEqual(list(self.tmp_batches.glob("*.tmp")), [])
        self.assertEqual(list(self.tmp_jobs.glob("*.tmp")), [])

    def test_compiler_cli_and_executor_edge_cases(self) -> None:
        img = self._make_png("edge.png")
        # Invalid seed / duration_sec / shots types return 422 CompileError, never 500
        for bad_spec in (
            {
                "project_id": "p", "shot_id": "s1", "profile": "fl2va_8step",
                "refs": {"first_frame": str(img)}, "prompt_zh": "测试",
                "output_dir": str(self.tmp_out), "seed": "not-an-int",
            },
            {
                "project_id": "p", "shot_id": "s2", "profile": "fl2va_8step",
                "refs": {"first_frame": str(img)}, "prompt_zh": "测试",
                "output_dir": str(self.tmp_out), "seed": -1,
            },
            {
                "project_id": "p", "shot_id": "s3", "profile": "fl2va_8step",
                "refs": {"first_frame": str(img)}, "prompt_zh": "测试",
                "output_dir": str(self.tmp_out), "duration_sec": "fast",
            },
            {
                "project_id": "p", "shot_id": "s4", "profile": "fl2va_8step",
                "refs": {"first_frame": str(img)}, "prompt_zh": "测试",
                "output_dir": str(self.tmp_out), "duration_sec": 1e308,
            },
            {
                "project_id": "p", "shot_id": "s5", "profile": "fl2va_8step",
                "refs": {"first_frame": str(img)}, "prompt_zh": "测试",
                "output_dir": "foo\x00bar",
            },
            {"shots": ["not-a-dict"]},
            {"shots": "not-a-list"},
        ):
            with self.subTest(bad_spec=bad_spec):
                status, _, res = self._json_http("POST", "/api/compile", bad_spec)
                self.assertEqual(status, 422)
                self.assertFalse(res["ok"])

        # Huge integer frames clamps cleanly without OverflowError
        status, _, res = self._json_http(
            "POST",
            "/api/compile",
            {
                "project_id": "p", "shot_id": "s_bigframes", "profile": "fl2va_8step",
                "refs": {"first_frame": str(img)}, "prompt_zh": "测试",
                "output_dir": str(self.tmp_out), "frames": 10**400,
            },
        )
        self.assertEqual(status, 201)
        self.assertEqual(res["shots"][0]["frames"], 362)

        # CLI handles malformed JSON and non-UTF8 spec files gracefully
        bad_json_file = self.tmp_root / "broken_spec.json"
        bad_json_file.write_text("{broken", encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["compile", str(bad_json_file)])
        self.assertEqual(rc, 2)
        self.assertFalse(json.loads(buf.getvalue())["ok"])

        bad_utf8_file = self.tmp_root / "bad_utf8.json"
        bad_utf8_file.write_bytes(b"\xff\xfe\xfa\xfb")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["compile", str(bad_utf8_file)])
        self.assertEqual(rc, 2)
        self.assertFalse(json.loads(buf.getvalue())["ok"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["--url", "http://127.0.0.1:1", "batch", "b_missing"])
        self.assertEqual(rc, 1)
        self.assertFalse(json.loads(buf.getvalue())["ok"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["--url", self.base, "batch", "../../engine_config"])
        self.assertEqual(rc, 1)
        self.assertIn("error", json.loads(buf.getvalue()))

        # Executor timeout fires even when history already has an incomplete entry
        shot = compiler.compile_shot({
            "project_id": "p", "shot_id": "s_timeout", "profile": "h3_image_t2i",
            "output_dir": str(self.tmp_out), "prompt_zh": "柔光",
        })
        cfg = {
            "local_comfyui_url": "http://comfy.invalid",
            "comfyui_input_dir": str(self.tmp_root / "comfy_in"),
            "comfyui_output_dir": str(self.tmp_root / "comfy_out"),
        }

        def fake_incomplete_http(url: str, payload: Any = None, timeout: int = 30) -> dict[str, Any]:
            if url.endswith("/system_stats"):
                return {}
            if url.endswith("/prompt"):
                return {"prompt_id": "p_incomplete"}
            return {"p_incomplete": {"status": {"completed": False, "status_str": "running"}, "outputs": {}}}

        with (
            mock.patch.object(executors, "_http_json", side_effect=fake_incomplete_http),
            mock.patch.object(executors.time, "sleep"),
            mock.patch.object(executors.time, "time", side_effect=[0.0, 0.5, 5.0]),
        ):
            with self.assertRaises(TimeoutError):
                executors.run_shot_local(shot, cfg, timeout_sec=1)

        # Executor blocks path traversal in ComfyUI history output filenames
        def fake_traversal_http(url: str, payload: Any = None, timeout: int = 30) -> dict[str, Any]:
            if url.endswith("/system_stats"):
                return {}
            if url.endswith("/prompt"):
                return {"prompt_id": "p_trav"}
            return {"p_trav": {
                "status": {"completed": True, "status_str": "success"},
                "outputs": {"1": {"images": [{"filename": "../escape.png", "subfolder": "", "type": "output"}]}},
            }}

        with mock.patch.object(executors, "_http_json", side_effect=fake_traversal_http):
            with self.assertRaises(ValueError):
                executors.run_shot_local(shot, cfg, timeout_sec=5)


if __name__ == "__main__":
    unittest.main()
