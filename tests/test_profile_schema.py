"""Unit and HTTP integration tests for declarative Profile Schemas."""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

ENGINE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ENGINE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import compiler
import executors
import review_store
import server
from vendor import cloud_runner


_MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
    b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _sample_t2v_template() -> dict[str, Any]:
    return {
        "20": {
            "class_type": "MiniMaxH3TextToVideo",
            "inputs": {
                "prompt": "__PROMPT__",
                "width": 1344,
                "height": 768,
                "length": 192,
            },
        },
        "24": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": 1},
        },
        "29": {
            "class_type": "SaveVideo",
            "inputs": {"filename_prefix": "__OUTPUT_PREFIX__"},
        },
    }


def _sample_t2v_manifest(pid: str = "custom_t2v", template: str = "custom_t2v.api.json") -> dict[str, Any]:
    return {
        "id": pid,
        "label": f"自定义文生视频 ({pid})",
        "backend": "local",
        "mode": "t2v",
        "template": template,
        "kind": "video",
        "steps": 8,
        "sampler": "euler",
        "scheduler": "simple",
        "fps": 24,
        "default_duration_sec": 5,
        "uses_speed_slider": False,
        "max_refs": 0,
        "presets": {"16:9": [1344, 768], "9:16": [768, 1344]},
        "summary": "Custom T2V test profile",
        "slots": [],
        "params": [
            {"key": "aspect", "label": "画幅比例", "type": "select", "options": ["16:9", "9:16"], "default": "16:9"},
            {"key": "duration_sec", "label": "时长（秒）", "type": "number", "min": 2, "max": 15, "step": 1, "default": 5},
            {"key": "seed", "label": "随机种子", "type": "number", "min": 0, "max": 2147483647, "step": 1, "default": 42},
        ],
        "hints": {
            "forbiddenPhrases": [],
            "frameGrid": "17k+5",
            "fps": 24,
            "minFrames": 39,
            "maxFrames": 362,
            "promptLanguage": "zh",
        },
    }


class ProfileSchemaTests(unittest.TestCase):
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

        compiler.PROFILES_DIR = self.tmp_profiles
        review_store.BATCHES_DIR = self.tmp_batches
        review_store.JOBS_DIR = self.tmp_jobs

        self.addCleanup(self._restore_globals)

    def _restore_globals(self) -> None:
        compiler.PROFILES_DIR = self._orig_profiles_dir
        review_store.BATCHES_DIR = self._orig_batches_dir
        review_store.JOBS_DIR = self._orig_jobs_dir
        self._tmp.cleanup()

    def _copy_builtin_profiles_to_tmp(self) -> None:
        for p in self._orig_profiles_dir.glob("*.json"):
            shutil.copy2(p, self.tmp_profiles / p.name)

    def _make_dummy_png(self, name: str) -> Path:
        p = self.tmp_assets / name
        p.write_bytes(_MINIMAL_PNG)
        return p

    def _start_test_server(self) -> tuple[ThreadingHTTPServer, str]:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), server.H3Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        host, port = srv.server_address
        return srv, f"http://{host}:{port}"

    def _http(
        self,
        base: str,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any] | None]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers: dict[str, str] = dict(extra_headers or {})
        if data is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read()
                parsed = json.loads(raw.decode("utf-8")) if raw else None
                return resp.status, dict(resp.headers.items()), parsed
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            parsed = json.loads(raw.decode("utf-8")) if raw else None
            return exc.code, dict(exc.headers.items()), parsed

    def test_builtin_profiles_schema_completeness_and_backward_compat(self) -> None:
        profiles = compiler.list_profiles(self._orig_profiles_dir)
        by_id = {p["id"]: p for p in profiles}

        expected_ids = {
            "local_cobijada_768p",
            "cloud_u32_1080p",
            "local_u32_1080p",
            "fl2va_8step",
            "relayvsr_2k",
            "local_h3_2d_combat_768p",
            "h3_image_edit",
            "h3_image_t2i",
            "krea2_relay_i2i",
            "krea2_styleref",
            "moss_image_t2i",
            "krea2_t2i",
            "krea2_character_fourview",
            "moss_image_anime_t2i",
            "fl2va_anime2d_768p",
        }
        self.assertTrue(expected_ids.issubset(by_id.keys()))

        backward_keys = {
            "id", "label", "backend", "mode", "steps", "sampler",
            "fps", "uses_speed_slider", "presets", "summary",
        }
        schema_keys = {
            "kind", "slots", "params", "hints", "max_refs",
            "default_duration_sec", "default_upscale_2k",
        }
        image = str(self._make_dummy_png("profile.png"))
        video = self.tmp_assets / "profile.mp4"
        video.write_bytes(b"dummy video")
        for pid in expected_ids:
            with self.subTest(profile=pid):
                p = by_id[pid]
                self.assertTrue(backward_keys.issubset(p.keys()), f"{pid} missing backward keys")
                self.assertTrue(schema_keys.issubset(p.keys()), f"{pid} missing schema keys")
                for k, v in p["presets"].items():
                    self.assertRegex(v, r"^\d+x\d+$", f"{pid} preset {k}={v}")
                required = {slot["key"] for slot in p["slots"] if slot["required"]}
                shot = compiler.compile_shot({
                    "project_id": "test", "shot_id": pid, "profile": pid,
                    "output_dir": str(self.tmp_out), "prompt_zh": "柔光",
                    "refs": {key: image for key in required - {"input_video"}},
                    "input_video": str(video),
                }, profiles_dir=self._orig_profiles_dir)
                self.assertEqual(shot["mode"], p["mode"])
                graph = shot["graph"]
                for node in graph.values():
                    for value in node["inputs"].values():
                        if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                            self.assertIn(value[0], graph)

        # Verify slot/param/hint specifics for each kind/mode
        cobi = by_id["local_cobijada_768p"]
        self.assertEqual(cobi["kind"], "video")
        self.assertEqual(len(cobi["slots"]), 4)
        self.assertTrue(cobi["slots"][0]["required"])
        self.assertEqual(cobi["slots"][0]["key"], "image1")
        self.assertFalse(cobi["slots"][1]["required"])
        self.assertIn("ref_image_size", {pm["key"] for pm in cobi["params"]})
        self.assertEqual(cobi["hints"]["frameGrid"], "17k+5")
        self.assertIn("慢动作", cobi["hints"]["forbiddenPhrases"])

        cloud = by_id["cloud_u32_1080p"]
        self.assertTrue(cloud["default_upscale_2k"])
        self.assertIn("upscale_2k", {pm["key"] for pm in cloud["params"]})

        fl2va = by_id["fl2va_8step"]
        self.assertEqual(len(fl2va["slots"]), 1)
        self.assertEqual(fl2va["slots"][0]["key"], "first_frame")
        self.assertTrue(fl2va["slots"][0]["required"])

        upscale = by_id["relayvsr_2k"]
        self.assertEqual(upscale["kind"], "upscale")
        self.assertEqual(len(upscale["slots"]), 1)
        self.assertEqual(upscale["slots"][0]["key"], "input_video")
        self.assertEqual(upscale["slots"][0]["mediaType"], "video")
        self.assertNotIn("duration_sec", {pm["key"] for pm in upscale["params"]})
        self.assertIsNone(upscale["hints"]["frameGrid"])

        combat = by_id["local_h3_2d_combat_768p"]
        self.assertFalse(combat["uses_speed_slider"])
        self.assertEqual(combat["hints"]["forbiddenPhrases"], [])
        self.assertEqual(len(combat["slots"]), 4)

    def test_build_profile_schema_derives_defaults(self) -> None:
        minimal_t2v = {
            "id": "min_t2v",
            "label": "Minimal T2V",
            "backend": "local",
            "mode": "t2v",
            "steps": 8,
            "sampler": "euler",
            "fps": 24,
            "uses_speed_slider": True,
            "presets": {"16:9": (1280, 720)},
            "summary": "minimal",
        }
        schema = compiler.build_profile_schema(minimal_t2v)
        self.assertEqual(schema["kind"], "video")
        self.assertEqual(schema["slots"], [])
        self.assertEqual(schema["presets"], {"16:9": "1280x720"})
        self.assertEqual(schema["hints"]["frameGrid"], "17k+5")
        self.assertIn("slow motion", schema["hints"]["forbiddenPhrases"])
        param_keys = {p["key"] for p in schema["params"]}
        self.assertTrue({"aspect", "duration_sec", "seed", "steps", "sampler"}.issubset(param_keys))

    def test_dynamic_profile_discovery_and_reload_http(self) -> None:
        # Orphaned profile without matching .api.json must be ignored
        (self.tmp_profiles / "broken.profile.json").write_text(
            json.dumps(_sample_t2v_manifest("broken", "missing.api.json")), encoding="utf-8"
        )
        # Valid custom_t2v pair
        (self.tmp_profiles / "custom_t2v.api.json").write_text(
            json.dumps(_sample_t2v_template()), encoding="utf-8"
        )
        (self.tmp_profiles / "custom_t2v.profile.json").write_text(
            json.dumps(_sample_t2v_manifest("custom_t2v", "custom_t2v.api.json")), encoding="utf-8"
        )

        _, base = self._start_test_server()

        # Verify OPTIONS CORS preflight for allowed localhost Origin
        local_origin = {"Origin": "http://127.0.0.1:8199"}
        code, headers, _ = self._http(base, "OPTIONS", "/api/profiles", extra_headers=local_origin)
        self.assertEqual(code, 204)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://127.0.0.1:8199")
        self.assertEqual(headers.get("Vary"), "Origin")
        self.assertIn("POST", headers.get("Access-Control-Allow-Methods", ""))

        # Verify GET /api/profiles discovers custom_t2v and skips broken
        code, headers, data = self._http(base, "GET", "/api/profiles", extra_headers=local_origin)
        self.assertEqual(code, 200)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://127.0.0.1:8199")
        self.assertEqual(headers.get("Vary"), "Origin")
        assert data is not None
        ids = {p["id"] for p in data["profiles"]}
        self.assertIn("custom_t2v", ids)
        self.assertNotIn("broken", ids)
        custom = next(p for p in data["profiles"] if p["id"] == "custom_t2v")
        self.assertEqual(custom["slots"], [])
        self.assertEqual(custom["mode"], "t2v")

        # Add a second profile dynamically and call POST /api/profiles/reload
        (self.tmp_profiles / "custom_t2v_2.api.json").write_text(
            json.dumps(_sample_t2v_template()), encoding="utf-8"
        )
        (self.tmp_profiles / "custom_t2v_2.profile.json").write_text(
            json.dumps(_sample_t2v_manifest("custom_t2v_2", "custom_t2v_2.api.json")), encoding="utf-8"
        )
        code, headers, reload_data = self._http(base, "POST", "/api/profiles/reload", {}, extra_headers=local_origin)
        self.assertEqual(code, 200)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://127.0.0.1:8199")
        self.assertEqual(headers.get("Vary"), "Origin")
        assert reload_data is not None
        self.assertTrue(reload_data["ok"])
        reload_ids = {p["id"] for p in reload_data["profiles"]}
        self.assertIn("custom_t2v_2", reload_ids)

    def test_compile_t2v_i2va_ref2va_and_speed_slider_guard(self) -> None:
        self._copy_builtin_profiles_to_tmp()
        (self.tmp_profiles / "custom_t2v.api.json").write_text(
            json.dumps(_sample_t2v_template()), encoding="utf-8"
        )
        (self.tmp_profiles / "custom_t2v.profile.json").write_text(
            json.dumps(_sample_t2v_manifest("custom_t2v", "custom_t2v.api.json")), encoding="utf-8"
        )

        # 1. 0-slot t2v compile
        t2v_res = compiler.compile_shot({
            "project_id": "proj1",
            "shot_id": "shot_t2v",
            "profile": "custom_t2v",
            "aspect": "9:16",
            "duration_sec": 5,
            "seed": 12345,
            "prompt_zh": "夜晚雨巷中霓虹灯闪烁，镜头平稳推进。",
            "output_dir": str(self.tmp_out),
        })
        self.assertEqual(t2v_res["mode"], "t2v")
        self.assertEqual(t2v_res["input_files"], [])
        self.assertEqual(t2v_res["width"], 768)
        self.assertEqual(t2v_res["height"], 1344)
        self.assertEqual(t2v_res["frames"], 124)
        self.assertEqual(t2v_res["graph"]["20"]["inputs"]["prompt"], "夜晚雨巷中霓虹灯闪烁，镜头平稳推进。")
        self.assertEqual(t2v_res["graph"]["20"]["inputs"]["width"], 768)
        self.assertEqual(t2v_res["graph"]["20"]["inputs"]["height"], 1344)
        self.assertEqual(t2v_res["graph"]["20"]["inputs"]["length"], 124)
        self.assertEqual(t2v_res["graph"]["24"]["inputs"]["noise_seed"], 12345)

        # 2. 1-slot i2va compile
        ff = self._make_dummy_png("ff.png")
        i2va_res = compiler.compile_shot({
            "project_id": "proj1",
            "shot_id": "shot_i2va",
            "profile": "fl2va_8step",
            "aspect": "16:9",
            "duration_sec": 5,
            "refs": {"first_frame": str(ff)},
            "prompt_zh": "角色缓缓抬头看向镜头，微风吹动发丝。",
            "output_dir": str(self.tmp_out),
        })
        self.assertEqual(i2va_res["mode"], "i2va")
        self.assertEqual(len(i2va_res["input_files"]), 1)
        self.assertEqual(i2va_res["graph"]["40"]["inputs"]["image"], i2va_res["input_files"][0]["stage_name"])

        # 3. 4-slot ref2va compile (with 2 refs and pruning unused slots 42, 43)
        r1 = self._make_dummy_png("r1.png")
        r2 = self._make_dummy_png("r2.png")
        r3 = self._make_dummy_png("r3.png")
        r4 = self._make_dummy_png("r4.png")
        ref_res = compiler.compile_shot({
            "project_id": "proj1",
            "shot_id": "shot_ref4",
            "profile": "local_cobijada_768p",
            "aspect": "1:1",
            "duration_sec": 5,
            "refs": {"image1": str(r1), "image2": str(r2), "image3": str(r3), "image4": str(r4)},
            "ref_image_size": "original",
            "prompt_zh": "两位角色在木屋庭院对视交谈，自然呼吸节奏。",
            "output_dir": str(self.tmp_out),
        })
        self.assertEqual(ref_res["mode"], "ref2va")
        self.assertEqual(len(ref_res["input_files"]), 4)
        self.assertEqual(ref_res["width"], 1024)
        self.assertEqual(ref_res["height"], 1024)
        self.assertEqual(ref_res["graph"]["20"]["inputs"]["ref_image_size"], "original")

        # 4. Forbidden slow-motion error when uses_speed_slider is true
        with self.assertRaises(compiler.CompileError) as ctx:
            compiler.compile_shot({
                "project_id": "proj1",
                "shot_id": "shot_bad_slowmo",
                "profile": "local_cobijada_768p",
                "refs": {"image1": str(r1)},
                "prompt_zh": "人物用慢动作挥手告别。",
                "output_dir": str(self.tmp_out),
            })
        self.assertTrue(any("慢动作" in e for e in ctx.exception.errors))

    def test_image_profiles_compile(self) -> None:
        self._copy_builtin_profiles_to_tmp()
        first = str(self._make_dummy_png("first.png"))
        second = str(self._make_dummy_png("second.png"))
        schema_by_id = {p["id"]: p for p in compiler.list_profiles()}
        cases = [
            ("h3_image_t2i", "t2i", {}, "9", "32", "prompt", "38", "seed", (2048, 2048)),
            ("h3_image_edit", "image_edit", {"refs": {"image1": first, "image2": second}},
             "9", "32", "prompt", "38", "seed", (0, 0)),
            ("moss_image_t2i", "t2i", {"steps": 4}, "11", "6", "text", "9", "seed", (896, 1344)),
            ("krea2_relay_i2i", "i2i", {"first_frame": first, "style_lora": "none", "denoise": 0.45},
             "11", "6", "text", "9", "seed", (0, 0)),
            ("krea2_styleref", "styleref", {"refs": {"image1": first}, "aspect": "4:3"},
             "17", "7", "prompt", "11", "noise_seed", (1280, 960)),
        ]
        for pid, mode, extra, save, prompt_node, prompt_key, seed_node, seed_key, size in cases:
            with self.subTest(profile=pid):
                schema = schema_by_id[pid]
                self.assertEqual(schema["kind"], "image")
                self.assertEqual(schema["mode"], mode)
                self.assertIsNone(schema["hints"]["frameGrid"])
                self.assertNotIn("duration_sec", {param["key"] for param in schema["params"]})
                shot = compiler.compile_shot({
                    "project_id": "proj", "shot_id": "image", "profile": pid,
                    "output_dir": str(self.tmp_out), "prompt_exec": "Soft light", "seed": 123,
                    **extra,
                })
                graph = shot["graph"]
                self.assertEqual(shot["media_type"], "image")
                self.assertEqual(shot["prompt_zh"], "Soft light")
                self.assertEqual((shot["width"], shot["height"]), size)
                self.assertEqual(graph[save]["inputs"]["filename_prefix"], "h3_engine/proj/image")
                self.assertEqual(graph[prompt_node]["inputs"][prompt_key], "Soft light")
                self.assertEqual(graph[seed_node]["inputs"][seed_key], 123)
                self.assertIsNone(shot["frames"])
                for item in shot["input_files"]:
                    self.assertEqual(graph[item["node_id"]]["inputs"]["image"], item["stage_name"])

                if mode == "image_edit":
                    self.assertEqual(len(shot["input_files"]), 2)
                    self.assertEqual(graph["32"]["inputs"]["images.image_2"], ["41", 0])
                    for i in range(3, 6):
                        self.assertNotIn(f"images.image_{i}", graph["32"]["inputs"])
                        self.assertNotIn(str(39 + i), graph)
                if mode == "i2i":
                    self.assertEqual(len(shot["input_files"]), 1)
                    self.assertEqual(graph["9"]["inputs"]["model"], ["1", 0])
                    self.assertEqual(graph["9"]["inputs"]["denoise"], 0.45)
                    self.assertNotIn("2", graph)
                if mode == "styleref":
                    self.assertEqual(len(shot["input_files"]), 1)
                    for node in ("3", "14"):
                        self.assertEqual((graph[node]["inputs"]["width"], graph[node]["inputs"]["height"]), size)
                if pid == "moss_image_t2i":
                    self.assertEqual(graph["9"]["inputs"]["steps"], 4)
                    self.assertEqual(shot["steps"], 4)
                    self.assertEqual(graph["8"]["inputs"]["height"], 1344)

    def test_image_compile_validates_required_inputs_and_parameters(self) -> None:
        self._copy_builtin_profiles_to_tmp()
        spec = {"project_id": "proj", "shot_id": "image", "output_dir": str(self.tmp_out), "prompt_zh": "柔光"}
        for pid in ("h3_image_edit", "krea2_relay_i2i", "krea2_styleref"):
            with self.subTest(profile=pid), self.assertRaisesRegex(compiler.CompileError, "必须提供"):
                compiler.compile_shot(dict(spec, profile=pid))
        for extra, error in [
            ({"prompt_zh": " ", "prompt_exec": " "}, "prompt_exec"),
            ({"steps": 4.5}, "steps"),
            ({"steps": 51}, "steps"),
            ({"width": 1032, "height": 768}, "16 的倍数"),
            ({"width": 1040}, "同时提供"),
        ]:
            with self.subTest(extra=extra), self.assertRaisesRegex(compiler.CompileError, error):
                compiler.compile_shot({**spec, "profile": "h3_image_t2i", **extra})
        shot = compiler.compile_shot(dict(spec, profile="h3_image_t2i", width=1040, height=784))
        self.assertEqual(shot["prompt_exec"], "柔光")
        self.assertEqual(shot["graph"]["32"]["inputs"]["width"], 1040)
        with self.assertRaisesRegex(compiler.CompileError, "32 的倍数"):
            compiler.resolve_dimensions(compiler.PROFILES["local_cobijada_768p"], width=1040, height=784)
        first = str(self._make_dummy_png("first.png"))
        relay = dict(spec, profile="krea2_relay_i2i", refs={"image1": first},
                     style_lora="krea2_retroanime.safetensors", lora_strength=0.55)
        self.assertEqual(compiler.compile_shot(relay)["graph"]["2"]["inputs"]["strength_model"], 0.55)
        with self.assertRaisesRegex(compiler.CompileError, "denoise"):
            compiler.compile_shot(dict(relay, denoise=0.01))
        edit = dict(spec, profile="h3_image_edit")
        with self.assertRaisesRegex(compiler.CompileError, "最多绑定 5"):
            compiler.compile_shot(dict(edit, refs=[first] * 6))
        with self.assertRaisesRegex(compiler.CompileError, "待编辑主图"):
            compiler.compile_shot(dict(edit, refs={"image2": first}))
        with self.assertRaisesRegex(compiler.CompileError, "不存在"):
            compiler.compile_shot(dict(edit, refs=[str(self.tmp_assets / "missing.png")]))

    def _compile_profile(self, profile: str, **overrides):
        spec = {
            "project_id": "test", "shot_id": "shot", "profile": profile,
            "output_dir": str(self.tmp_out), "prompt_zh": "柔光", **overrides,
        }
        return compiler.compile_shot(spec, profiles_dir=self._orig_profiles_dir)

    def test_cloud_style_wash_profile_assets(self) -> None:
        baseline = cloud_runner.load_baseline_config()
        assets = baseline["assets"]
        profile = baseline["profiles"]["style-wash-k2-h3"]
        self.assertEqual(len(profile["assets"]), 12)
        for key in profile["assets"]:
            with self.subTest(asset=key):
                asset = assets[key]
                self.assertGreater(asset["size_bytes"], 0)
                self.assertTrue(asset["repo_id"].strip())
                self.assertTrue(asset["repo_file"].strip())

    def test_cloud_h3_image_edit_remaps_local_model_filenames(self) -> None:
        ref = str(self._make_dummy_png("cloud-edit.png"))
        shot = self._compile_profile("h3_image_edit", refs={"image1": ref})
        graph = shot["graph"]
        original = copy.deepcopy(graph)

        unet_id, clip_id, vae_id = "29", "30", "31"
        cloud_unet = "minimax_h3_image_pruned_int8_convrot.safetensors"
        cloud_clip = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
        self.assertEqual(graph[unet_id]["inputs"]["unet_name"], "minimax_h3_image_pruned_w4a8.safetensors")
        self.assertEqual(graph[clip_id]["inputs"]["clip_name"], "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")

        adapted, meta = cloud_runner.adapt_graph_for_cloud(graph, sage_runtime_ok=False)
        self.assertEqual(adapted[unet_id]["inputs"]["unet_name"], cloud_unet)
        self.assertEqual(adapted[clip_id]["inputs"]["clip_name"], cloud_clip)
        self.assertEqual(meta["unet_remapped"], [unet_id])
        self.assertEqual(meta["clip_remapped"], [clip_id])
        self.assertEqual(graph, original)

        baseline = cloud_runner.load_baseline_config()
        manifest = {
            "profile": "style-wash-k2-h3",
            "assets": {
                key: dict(baseline["assets"][key], ok=True)
                for key in baseline["profiles"]["style-wash-k2-h3"]["assets"]
            },
        }
        object_info = {
            loader: {"input": {"required": {field: [[filename]]}}}
            for loader, field, filename in (
                ("UNETLoader", "unet_name", cloud_unet),
                ("CLIPLoader", "clip_name", cloud_clip),
                ("VAELoader", "vae_name", graph[vae_id]["inputs"]["vae_name"]),
            )
        }
        with mock.patch.object(
            cloud_runner, "load_workspace_config", return_value={"input_root": self.tmp_assets},
        ):
            result = cloud_runner.validate_workflow_against_baseline(
                graph,
                check_local_inputs=False,
                remote_manifest=manifest,
                remote_object_info=object_info,
                strict_baseline=False,
            )
        self.assertTrue(result["ok"], result["errors"])

    def test_krea2_t2i_style_lora(self) -> None:
        profile = "krea2_t2i"
        graph = self._compile_profile(profile, steps=6)["graph"]
        self.assertNotIn("12", graph)
        self.assertEqual(graph["3"]["inputs"]["model"], ["1", 0])
        self.assertEqual(graph["7"]["inputs"]["text"], "柔光")
        self.assertEqual(graph["13"]["inputs"]["steps"], 6)
        self.assertFalse(any(node["class_type"] == "LoadImage" for node in graph.values()))

        style = "krea2_retroanime.safetensors"
        graph = self._compile_profile(profile, style_lora=style, lora_strength=0.45)["graph"]
        self.assertEqual(graph["3"]["inputs"]["model"], ["12", 0])
        self.assertEqual(graph["12"]["inputs"], {
            "model": ["1", 0], "lora_name": style, "strength_model": 0.45,
        })
        with self.assertRaisesRegex(compiler.CompileError, "style_lora"):
            self._compile_profile(profile, style_lora="absent.safetensors")

    def test_krea2_fourview_lora_chain_and_size(self) -> None:
        profile = "krea2_character_fourview"
        graph = self._compile_profile(profile)["graph"]
        self.assertEqual(graph["2"]["inputs"]["strength_model"], 0.65)
        self.assertEqual(graph["3"]["inputs"]["width"], 1536)
        self.assertEqual(graph["3"]["inputs"]["height"], 2048)
        self.assertNotIn("12", graph)
        self.assertEqual(graph["3"]["inputs"]["model"], ["2", 0])

        style = "krea2_style_reference.safetensors"
        graph = self._compile_profile(
            profile, style_lora=style, lora_strength=0.4, fourview_strength=0.75,
            width=1280, height=960,
        )["graph"]
        self.assertEqual(graph["2"]["inputs"]["strength_model"], 0.75)
        self.assertEqual(graph["12"]["inputs"], {
            "model": ["2", 0], "lora_name": style, "strength_model": 0.4,
        })
        for node_id in ("3", "14"):
            self.assertEqual(graph[node_id]["inputs"]["width"], 1280)
            self.assertEqual(graph[node_id]["inputs"]["height"], 960)
        self.assertEqual(graph["3"]["inputs"]["model"], ["12", 0])

        graph = self._compile_profile(profile, style_lora=style, fourview_strength=0)["graph"]
        self.assertNotIn("2", graph)
        self.assertEqual(graph["12"]["inputs"]["model"], ["1", 0])
        graph = self._compile_profile(profile, style_lora=style, lora_strength=0)["graph"]
        self.assertNotIn("12", graph)
        self.assertEqual(graph["3"]["inputs"]["model"], ["2", 0])

    def test_moss_anime_lora_bypass(self) -> None:
        profile = "moss_image_anime_t2i"
        graph = self._compile_profile(profile)["graph"]
        self.assertEqual(graph["12"]["inputs"]["strength_model"], 0.85)
        self.assertEqual(graph["9"]["inputs"]["model"], ["12", 0])
        graph = self._compile_profile(profile, lora_strength=0)["graph"]
        self.assertNotIn("12", graph)
        self.assertEqual(graph["9"]["inputs"]["model"], ["3", 0])

    def test_krea2_styleref_reference_order_and_lora_bypass(self) -> None:
        profile = "krea2_styleref"
        first = str(self._make_dummy_png("style.png"))
        second = str(self._make_dummy_png("character.png"))
        graph = self._compile_profile(profile, refs={"first_frame": first})["graph"]
        self.assertNotIn("18", graph)
        self.assertNotIn("image2", graph["7"]["inputs"])
        self.assertEqual(graph["2"]["inputs"]["strength_model"], 1.0)

        shot = self._compile_profile(profile, refs={"image2": second, "image1": first}, lora_strength=0)
        graph = shot["graph"]
        self.assertEqual(graph["7"]["inputs"]["image1"], ["6", 0])
        self.assertEqual(graph["7"]["inputs"]["image2"], ["18", 0])
        self.assertEqual([f["source_path"] for f in shot["input_files"]], [first, second])
        self.assertEqual(graph["18"]["inputs"]["image"], shot["input_files"][1]["stage_name"])
        self.assertNotIn("2", graph)
        self.assertEqual(graph["3"]["inputs"]["model"], ["1", 0])

        for refs, error in (
            ({"image2": second}, "必须提供"),
            ({"image1": first, "image3": second}, "第二张参考图"),
            ({"first_frame": first, "image1": second}, "第二张参考图"),
            ([first, second, first], "最多绑定 2"),
        ):
            with self.subTest(refs=refs), self.assertRaisesRegex(compiler.CompileError, error):
                self._compile_profile(profile, refs=refs)

    def test_krea2_unet_overrides(self) -> None:
        first = str(self._make_dummy_png("ref.png"))
        for profile, refs in (
            ("krea2_t2i", {}),
            ("krea2_character_fourview", {}),
            ("krea2_styleref", {"image1": first}),
            ("krea2_relay_i2i", {"image1": first}),
        ):
            with self.subTest(profile=profile):
                graph = self._compile_profile(profile, refs=refs)["graph"]
                self.assertEqual(graph["1"]["inputs"]["unet_name"], "krea2_turbo_int8_convrot.safetensors")
                nvfp4 = "krea2_turbo_nvfp4.safetensors"
                graph = self._compile_profile(profile, refs=refs, unet_model=nvfp4)["graph"]
                self.assertEqual(graph["1"]["inputs"]["unet_name"], nvfp4)
                with self.assertRaisesRegex(compiler.CompileError, "unet_model.*absent"):
                    self._compile_profile(profile, refs=refs, unet_model="absent.safetensors")

    def test_fl2va_anime_first_frame_and_lora_chain(self) -> None:
        profile = "fl2va_anime2d_768p"
        first = str(self._make_dummy_png("first.png"))
        refs = {"first_frame": first}
        shot = self._compile_profile(profile, refs=refs, aspect="9:16", duration_sec=5, seed=123)
        graph = shot["graph"]
        self.assertEqual(graph["20"]["inputs"]["first_frame"], ["40", 0])
        self.assertEqual(graph["40"]["inputs"]["image"], shot["input_files"][0]["stage_name"])
        self.assertEqual(graph["20"]["inputs"]["length"], shot["frames"])
        self.assertEqual(graph["20"]["inputs"]["height"], 1344)
        self.assertEqual(graph["24"]["inputs"]["noise_seed"], 123)
        self.assertEqual(graph["12b"]["inputs"]["strength_model"], 0.55)
        self.assertEqual(graph["12c"]["inputs"]["strength_model"], 0.35)
        self.assertEqual(graph["16"]["inputs"]["model"], ["12c", 0])

        graph = self._compile_profile(profile, refs=refs, anime_strength=0.6, wushu_strength=0)["graph"]
        self.assertEqual(graph["12b"]["inputs"]["strength_model"], 0.6)
        self.assertNotIn("12c", graph)
        self.assertEqual(graph["16"]["inputs"]["model"], ["12b", 0])
        graph = self._compile_profile(profile, refs=refs, anime_strength=0, wushu_strength=0)["graph"]
        self.assertNotIn("12b", graph)
        self.assertEqual(graph["16"]["inputs"]["model"], ["12", 0])
        with self.assertRaisesRegex(compiler.CompileError, profile):
            self._compile_profile(profile)

    def test_local_image_receipt_and_profile_switch(self) -> None:
        from PIL import Image

        self._copy_builtin_profiles_to_tmp()
        base = "http://comfy.invalid"
        comfy_out = self.tmp_root / "comfy_output"
        (comfy_out / "generated").mkdir(parents=True)
        (comfy_out / "generated" / "still.png").write_bytes(_MINIMAL_PNG)
        Image.new("RGB", (2, 2), "red").save(comfy_out / "still.jpg")
        (comfy_out / "clip.mp4").write_bytes(b"video")
        cfg = {
            "local_comfyui_url": base,
            "comfyui_input_dir": str(self.tmp_root / "comfy_input"),
            "comfyui_output_dir": str(comfy_out),
        }

        def fake_http(url, payload=None, timeout=30):
            if url == f"{base}/system_stats":
                return {}
            if url == f"{base}/free":
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            if url == f"{base}/prompt":
                return {"prompt_id": "test"}
            self.assertEqual(url, f"{base}/history/test")
            return {"test": {
                "status": {"completed": True, "status_str": "success"},
                "outputs": {
                    "preview": {"images": [{"filename": "missing.png", "type": "temp"}]},
                    "saved": {"images": [
                        {"filename": "still.png", "subfolder": "generated", "type": "output"},
                        {"filename": "still.jpg", "type": "output"},
                    ], "videos": [{"filename": "clip.mp4", "type": "output"}]},
                },
            }}

        shot = compiler.compile_shot({
            "project_id": "proj", "shot_id": "image", "profile": "h3_image_t2i",
            "output_dir": str(self.tmp_out), "prompt_zh": "柔光",
        })
        with mock.patch.object(executors, "_LAST_PROFILE_ID", "old"), mock.patch.object(
            executors, "_http_json", side_effect=fake_http,
        ) as http:
            receipt = executors.run_shot_local(shot, cfg)
            executors.run_shot_local(shot, cfg)
            self.assertEqual(
                [call for call in http.call_args_list if call.args[0] == f"{base}/free"],
                [mock.call(f"{base}/free", {"unload_models": True, "free_memory": True})],
            )
            video = executors.run_shot_local(dict(shot, shot_id="video", media_type="video"), cfg)

        self.assertEqual(receipt["media_type"], "image")
        self.assertNotIn("video_path", receipt)
        self.assertEqual(receipt["image_path"], str(self.tmp_out / "image.png"))
        self.assertEqual(receipt["all_images"], [str(self.tmp_out / f) for f in ("image.png", "image_1.png")])
        self.assertEqual(Path(receipt["image_path"]).read_bytes(), _MINIMAL_PNG)
        with Image.open(receipt["all_images"][1]) as decoded:
            self.assertEqual(decoded.format, "PNG")
        persisted = json.loads(Path(receipt["receipt_path"]).read_text(encoding="utf-8"))
        self.assertEqual(persisted["all_images"], receipt["all_images"])
        self.assertEqual(video["video_path"], str(self.tmp_out / "video.mp4"))
        self.assertEqual(video["all_videos"], [video["video_path"]])
        self.assertNotIn("image_path", video)

    def test_batch_run_gate_409_before_approve_and_202_after(self) -> None:
        (self.tmp_profiles / "custom_t2v.api.json").write_text(
            json.dumps(_sample_t2v_template()), encoding="utf-8"
        )
        (self.tmp_profiles / "custom_t2v.profile.json").write_text(
            json.dumps(_sample_t2v_manifest("custom_t2v", "custom_t2v.api.json")), encoding="utf-8"
        )

        _, base = self._start_test_server()

        with mock.patch.object(server, "enqueue_job") as mock_enqueue:
            # 1. Compile batch
            code, _, comp_res = self._http(base, "POST", "/api/compile", {
                "project_id": "gate_proj",
                "shot_id": "s01",
                "profile": "custom_t2v",
                "prompt_zh": "清晨阳光照进教室窗台。",
                "output_dir": str(self.tmp_out),
            })
            self.assertEqual(code, 201)
            assert comp_res is not None
            batch_id = comp_res["batch_id"]
            self.assertEqual(comp_res["status"], "compiled")

            # 2. Run before approve -> 409 Conflict
            code, _, err_res = self._http(base, "POST", f"/api/batches/{batch_id}/run", {})
            self.assertEqual(code, 409)
            assert err_res is not None
            self.assertFalse(err_res["ok"])
            mock_enqueue.assert_not_called()

            # 3. Approve -> 200
            code, _, app_res = self._http(base, "POST", f"/api/batches/{batch_id}/approve", {"note": "ok"})
            self.assertEqual(code, 200)
            assert app_res is not None
            self.assertEqual(app_res["status"], "approved")

            # 4. Run after approve -> 202 Accepted (with mocked enqueue_job)
            code, _, run_res = self._http(base, "POST", f"/api/batches/{batch_id}/run", {})
            self.assertEqual(code, 202)
            assert run_res is not None
            self.assertTrue(run_res["ok"])
            self.assertEqual(run_res["batch_id"], batch_id)
            mock_enqueue.assert_called_once_with(run_res["job_id"])


if __name__ == "__main__":
    unittest.main()
