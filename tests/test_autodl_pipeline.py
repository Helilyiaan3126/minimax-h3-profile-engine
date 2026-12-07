"""Offline unit tests for AutoDL.Art elastic pool, zero-download symlinks, and h3-engine integration."""
from __future__ import annotations

import copy
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ENGINE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ENGINE_ROOT / "src"
PROFILES_DIR = ENGINE_ROOT / "profiles"
VENDOR_DIR = SRC_DIR / "vendor"
for p in (SRC_DIR, PROFILES_DIR, VENDOR_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import autodl_bootstrap_assets
import autodl_pool
import cloud_runner
import compiler
import executors

_MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
    b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _FakeAutodlClient:
    """In-memory mock of AutodlApiClient (0 network calls)."""

    def __init__(self, *, out_of_stock_specs: set[str] | None = None, fail_power_on: bool = False) -> None:
        self.out_of_stock_specs = set(out_of_stock_specs or set())
        self.fail_power_on = fail_power_on
        self.created_calls: list[dict[str, Any]] = []
        self.power_on_calls: list[str] = []
        self.power_off_calls: list[str] = []
        self.release_calls: list[str] = []
        self.statuses: dict[str, str] = {"pro-existing": "shutdown"}

    def get_status(self, instance_uuid: str) -> str:
        return self.statuses.get(instance_uuid, "shutdown")

    def get_snapshot(self, instance_uuid: str) -> dict[str, Any]:
        return {
            "region_sign": "west-E",
            "snapshot_gpu_alias_name": "NVIDIA RTX PRO 6000",
            "proxy_host": "connect.fake.autodl.com",
            "ssh_port": 31234,
            "root_password": "FAKE_SSH_PASSWORD_SECRET",
            "jupyter_token": "FAKE_JUPYTER_TOKEN_SECRET",
            "ssh_command": "ssh -p 31234 root@connect.fake.autodl.com",
            "service_6006_domain": "u1-fake.weste.seetacloud.com:8443",
            "service_6006_port_protocol": "http",
        }

    def create_instance(self, **kwargs: Any) -> dict[str, Any]:
        self.created_calls.append(kwargs)
        spec = kwargs["gpu_spec_uuid"]
        if spec in self.out_of_stock_specs:
            return {"code": "InternalError", "data": None, "msg": "当前算力规格暂无库存, 请修改配置或稍等再试"}
        inst_id = f"pro-mock-{spec}"
        self.statuses[inst_id] = "running"
        return {"code": "Success", "data": inst_id, "msg": ""}

    def power_on(self, instance_uuid: str) -> dict[str, Any]:
        self.power_on_calls.append(instance_uuid)
        if self.fail_power_on:
            return {"code": "InternalError", "data": None, "msg": "当前算力规格暂无库存, 请修改配置或稍等再试"}
        self.statuses[instance_uuid] = "running"
        return {"code": "Success", "data": None, "msg": ""}

    def power_off(self, instance_uuid: str) -> dict[str, Any]:
        self.power_off_calls.append(instance_uuid)
        self.statuses[instance_uuid] = "shutdown"
        return {"code": "Success", "data": None, "msg": ""}

    def release_instance(self, instance_uuid: str) -> dict[str, Any]:
        self.release_calls.append(instance_uuid)
        self.statuses.pop(instance_uuid, None)
        return {"code": "Success", "data": None, "msg": ""}


class AutodlPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.addCleanup(self._tmp.cleanup)

    def _make_dummy_png(self, name: str = "ref.png") -> Path:
        p = self.tmp / name
        p.write_bytes(_MINIMAL_PNG)
        return p

    def _make_fake_custom_nodes(self) -> Path:
        nodes_root = self.tmp / "custom_nodes"
        for name in ("comfyui-ki-nodes", "ComfyUI-YCNodes-MiniMax-H3"):
            nd = nodes_root / name
            nd.mkdir(parents=True, exist_ok=True)
            (nd / "__init__.py").write_text("NODE_CLASS_MAPPINGS = {}\n", encoding="utf-8")
            (nd / "presets").mkdir(exist_ok=True)
            (nd / "presets" / "skip.cube").write_text("LUT\n", encoding="utf-8")
            (nd / "__pycache__").mkdir(exist_ok=True)
            (nd / "__pycache__" / "skip.pyc").write_bytes(b"\x00")
        return nodes_root

    def test_models_map_covers_all_core_profiles(self) -> None:
        baseline = json.loads((PROFILES_DIR / "cloud_baseline.json").read_text(encoding="utf-8"))
        mmap = json.loads((PROFILES_DIR / "autodl_models_map.json").read_text(encoding="utf-8"))
        mapped = mmap["assets"]

        for prof_name in ("u32-1080p-2k", "cobijada-ref2va", "fl2va-8step", "cobijada-both"):
            assets = baseline["profiles"][prof_name]["assets"]
            for key in assets:
                self.assertIn(key, mapped, f"{prof_name} missing asset {key} in autodl_models_map.json")
                val = mapped[key]
                self.assertTrue(val.startswith("/.autodl/"), f"{key} path invalid: {val}")
                self.assertNotIn("TODO", val.upper())
                self.assertNotIn("XXX", val.upper())

    def test_symlink_staging_disk_guard_and_manifest_validation(self) -> None:
        baseline = copy.deepcopy(json.loads((PROFILES_DIR / "cloud_baseline.json").read_text(encoding="utf-8")))
        pool_dir = self.tmp / "autodl_pool"
        models_dir = self.tmp / "ComfyUI" / "models"
        extra_dir = self.tmp / "autodl_tmp_models"
        stage_dir = self.tmp / "stage"
        for d in (pool_dir, models_dir, extra_dir, stage_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Build small deterministic fake files for all u32-1080p-2k assets
        profile = "u32-1080p-2k"
        asset_keys = baseline["profiles"][profile]["assets"]
        fake_map: dict[str, str] = {}
        for idx, key in enumerate(asset_keys):
            payload = f"weight-{key}-{idx}".encode("utf-8")
            baseline["assets"][key]["size_bytes"] = len(payload)
            src = pool_dir / f"blob_{idx}_{baseline['assets'][key]['filename']}"
            src.write_bytes(payload)
            fake_map[key] = str(src)

        linked_pairs: list[tuple[str, str]] = []
        real_symlink = os.symlink

        def _fake_or_real_symlink(src: str, dst: str) -> None:
            linked_pairs.append((src, dst))
            try:
                real_symlink(src, dst)
            except OSError:
                # Windows non-developer accounts lack SeCreateSymbolicLinkPrivilege
                shutil.copy2(src, dst)

        with mock.patch.object(autodl_bootstrap_assets.os, "symlink", side_effect=_fake_or_real_symlink):
            verified = autodl_bootstrap_assets.resolve_and_stage_models(
                models_dir=models_dir,
                profile=profile,
                baseline_cfg=baseline,
                models_map={"assets": fake_map},
                stage_dir=stage_dir,
                extra_models_dirs=[extra_dir],
            )

        self.assertEqual(len(verified), len(asset_keys))
        self.assertTrue(all(v["source"].startswith("autodl_symlink:") for v in verified.values()))
        # Verify both ComfyUI/models and extra_models_dir received symlinks
        self.assertEqual(len(linked_pairs), len(asset_keys) * 2)

        # Verify byte-size mismatch refuses to symlink
        mismatch_key = asset_keys[0]
        Path(fake_map[mismatch_key]).write_bytes(b"corrupted-wrong-bytes")
        mismatch_target = models_dir / baseline["assets"][mismatch_key]["subdir"] / baseline["assets"][mismatch_key]["filename"]
        mismatch_target.unlink()
        with self.assertRaisesRegex(RuntimeError, "字节数不匹配"):
            autodl_bootstrap_assets.resolve_and_stage_models(
                models_dir=models_dir,
                profile=profile,
                baseline_cfg=baseline,
                models_map={"assets": fake_map},
                stage_dir=stage_dir,
            )

        # Verify 30GB disk guard blocks HF download when free space < expected + 3 GiB
        baseline["assets"][mismatch_key]["size_bytes"] = 20 * 1024**3
        FakeUsage = shutil._ntuple_diskusage(30 * 1024**3, 20 * 1024**3, 10 * 1024**3)
        with mock.patch.object(autodl_bootstrap_assets.shutil, "disk_usage", return_value=FakeUsage):
            with self.assertRaisesRegex(RuntimeError, "30GB 系统盘防爆门禁拦截"):
                autodl_bootstrap_assets.resolve_and_stage_models(
                    models_dir=models_dir,
                    profile=profile,
                    baseline_cfg=baseline,
                    models_map={"assets": {}},
                    stage_dir=stage_dir,
                )

        # Verify generated manifest satisfies cloud_runner baseline preflight for U32 & Cobijada & FL2VA
        all_assets = copy.deepcopy(verified)
        for extra_k in ("fl2va_unet", "fl2v_turbo_8step_v10"):
            spec = baseline["assets"][extra_k]
            all_assets[extra_k] = {
                "subdir": spec["subdir"], "filename": spec["filename"],
                "expected_bytes": 1, "actual_bytes": 1,
                "ok": True, "source": "autodl_symlink:/.autodl/mock",
            }
        manifest = autodl_bootstrap_assets.build_runtime_manifest(
            profile=profile,
            verified_assets=all_assets,
            sage_info={"policy": "probe-then-bypass", "runtime_ok": False, "reason": "test"},
            gpu_info={
                "gpu_name": "NVIDIA RTX PRO 6000", "vram_mib": 97887, "compute_cap": "12.0",
                "ram_gib": 90.0, "torch_version": "2.12.1+cu130", "cuda_version": "13.0", "sol_attn_available": True,
            },
            comfy_dir="/root/ComfyUI",
            comfy_port=6006,
        )
        self.assertEqual(manifest["provider"], "autodl")
        self.assertTrue(manifest["u32_1080p_ready"])
        self.assertTrue(manifest["relayvsr_2k_ready"])
        self.assertTrue(manifest["cobijada_ready"])
        self.assertTrue(manifest["fl2va_ready"])

        img = str(self._make_dummy_png())
        for pid, refs in (
            ("cloud_u32_1080p", {"image1": img}),
            ("local_cobijada_768p", {"image1": img}),
            ("fl2va_8step", {"first_frame": img}),
        ):
            shot = compiler.compile_shot({
                "project_id": "t", "shot_id": pid, "profile": pid,
                "output_dir": str(self.tmp / "out"), "prompt_zh": "微风吹动树叶",
                "refs": refs,
            })
            res = cloud_runner.validate_workflow_against_baseline(
                shot["graph"],
                check_local_inputs=False,
                remote_manifest=manifest,
            )
            self.assertTrue(res["ok"], f"{pid} failed preflight: {res['errors']}")

    def test_elastic_gpu_fallback_and_unconditional_cleanup(self) -> None:
        # 1. Elastic fallback: pro6000-p out of stock -> v-48g succeeds
        fake_client = _FakeAutodlClient(out_of_stock_specs={"pro6000-p"})
        inst_id, used_gpu, created_new, snap = autodl_pool.acquire_instance(
            fake_client,
            profile="u32-1080p-2k",
            app_uuid="ioBLIFWG1b",
            data_centers=["westDC3"],
        )
        self.assertTrue(created_new)
        self.assertEqual(used_gpu, "v-48g")
        self.assertEqual(inst_id, "pro-mock-v-48g")
        self.assertEqual([c["gpu_spec_uuid"] for c in fake_client.created_calls], ["pro6000-p", "v-48g"])
        self.assertNotIn("start_command", fake_client.created_calls[0])

        # 2. Mid-bootstrap failure in `shoot` MUST power_off AND release newly created elastic instance
        img = self._make_dummy_png("hero.png")
        shot = compiler.compile_shot({
            "project_id": "p", "shot_id": "s1", "profile": "cloud_u32_1080p",
            "output_dir": str(self.tmp / "out"), "prompt_zh": "阳光穿过窗帘",
            "refs": {"image1": str(img)},
        })
        wf_path = self.tmp / "shot.api.json"
        wf_path.write_text(json.dumps(shot["graph"], ensure_ascii=False), encoding="utf-8")
        for item in shot["input_files"]:
            staged = self.tmp / item["stage_name"]
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item["source_path"], staged)

        fake_nodes = self._make_fake_custom_nodes()
        fake_client2 = _FakeAutodlClient(out_of_stock_specs={"pro6000-p"})
        with (
            mock.patch.object(autodl_pool, "_local_custom_nodes_dir", return_value=fake_nodes),
            mock.patch.object(autodl_pool, "AutodlApiClient", return_value=fake_client2),
            mock.patch.object(autodl_pool, "deploy_via_ssh", side_effect=RuntimeError("simulated ssh boom")),
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated ssh boom"):
                autodl_pool.main([
                    "shoot",
                    "--workflow", str(wf_path),
                    "--out", str(self.tmp / "out"),
                    "--profile", "u32-1080p-2k",
                ])
        self.assertEqual(fake_client2.power_off_calls, ["pro-mock-v-48g"])
        self.assertEqual(fake_client2.release_calls, ["pro-mock-v-48g"])

        # 3. Existing instance reuse where power_on succeeds: power_off called, release NOT called
        fake_client3 = _FakeAutodlClient(fail_power_on=False)
        with (
            mock.patch.object(autodl_pool, "_local_custom_nodes_dir", return_value=fake_nodes),
            mock.patch.object(autodl_pool, "AutodlApiClient", return_value=fake_client3),
            mock.patch.object(autodl_pool, "deploy_via_ssh", side_effect=RuntimeError("boom after power_on")),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom after power_on"):
                autodl_pool.main([
                    "shoot",
                    "--workflow", str(wf_path),
                    "--out", str(self.tmp / "out"),
                    "--profile", "u32-1080p-2k",
                    "--instance", "pro-existing",
                ])
        self.assertEqual(fake_client3.power_on_calls, ["pro-existing"])
        self.assertEqual(fake_client3.power_off_calls, ["pro-existing"])
        self.assertEqual(fake_client3.release_calls, [])

    def test_build_deploy_tar_bundle_and_no_secret_leak(self) -> None:
        fake_jwt = "FAKE_TEST_JWT_MUST_NEVER_LEAK_IN_BUNDLE"
        fake_nodes = self._make_fake_custom_nodes()
        with mock.patch.dict(os.environ, {"AUTODL_TOKEN": fake_jwt, "HF_TOKEN": "FAKE_HF_SECRET"}):
            tar_bytes, summary = autodl_pool.build_deploy_tar_bytes("u32-1080p-2k", custom_nodes_root=fake_nodes)

        self.assertEqual(summary["total_assets"], 12)
        self.assertEqual(summary["autodl_symlink_hits"], 12)
        self.assertEqual(summary["missing_map_keys"], [])
        self.assertLess(summary["tar_mib"], 25.0)
        self.assertIn("comfyui-ki-nodes", summary["included_nodes"])
        self.assertIn("ComfyUI-YCNodes-MiniMax-H3", summary["included_nodes"])

        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            names = tf.getnames()
            self.assertIn("autodl_h3_bootstrap.sh", names)
            self.assertIn("autodl_bootstrap_assets.py", names)
            self.assertIn("cloud-baseline.json", names)
            self.assertIn("autodl-models-map.json", names)
            self.assertNotIn(".hf_token", names)
            self.assertFalse(any("/presets/" in n or n.endswith(".cube") for n in names))
            self.assertFalse(any("/.git/" in n or "__pycache__" in n for n in names))

            sh_bytes = tf.extractfile("autodl_h3_bootstrap.sh").read()
            self.assertNotIn(b"\r\n", sh_bytes)

            for m in tf.getmembers():
                if m.isfile():
                    raw = tf.extractfile(m).read()
                    self.assertNotIn(fake_jwt.encode("utf-8"), raw, f"Secret leaked in {m.name}")
                    self.assertNotIn(b"FAKE_HF_SECRET", raw, f"HF secret leaked in {m.name}")

    def test_sanitize_record_redacts_secrets(self) -> None:
        raw = {
            "instance_uuid": "pro-7951972f4ee0",
            "root_password": "SUPER_SECRET_PASSWORD",
            "jupyter_token": "SECRET_JUPYTER_TOKEN",
            "ssh_command": "ssh -p 18250 root@connect.secret.autodl.com",
            "proxy_host": "connect.secret.autodl.com",
            "nested": {"Authorization": "Bearer TOP_SECRET", "safe": "ok"},
        }
        cleaned = autodl_pool.sanitize_record(raw)
        self.assertEqual(cleaned["root_password"], "[REDACTED]")
        self.assertEqual(cleaned["jupyter_token"], "[REDACTED]")
        self.assertEqual(cleaned["ssh_command"], "[REDACTED]")
        self.assertEqual(cleaned["proxy_host"], "[REDACTED]")
        self.assertEqual(cleaned["nested"]["Authorization"], "[REDACTED]")
        self.assertEqual(cleaned["nested"]["safe"], "ok")

        cache_file = self.tmp / "sanitized.json"
        autodl_pool._save_json(cache_file, raw)
        txt = cache_file.read_text(encoding="utf-8")
        for secret in ("SUPER_SECRET_PASSWORD", "SECRET_JUPYTER_TOKEN", "connect.secret.autodl.com", "TOP_SECRET"):
            self.assertNotIn(secret, txt)

    def test_executors_and_compiler_cloud_contracts(self) -> None:
        img = self._make_dummy_png()
        cfg = compiler.load_engine_config()

        shot_auto = compiler.compile_shot({
            "project_id": "proj", "shot_id": "s_auto", "profile": "cloud_u32_1080p",
            "output_dir": str(self.tmp / "out"), "prompt_zh": "阳光照耀小屋",
            "refs": {"image1": str(img)},
        })
        self.assertEqual(shot_auto["cloud_provider"], "autodl")
        self.assertTrue(shot_auto["cloud_release_after"])

        wf_path = self.tmp / "wf.json"
        wf_path.write_text("{}", encoding="utf-8")
        out_dir = self.tmp / "out"

        prov1, cmd_auto = executors.build_cloud_command(shot_auto, cfg, wf_path, out_dir)
        self.assertEqual(prov1, "autodl")
        self.assertIn("autodl_pool.py", cmd_auto[1])
        self.assertEqual(cmd_auto[2], "shoot")
        self.assertIn("--workflow", cmd_auto)
        self.assertIn("--out", cmd_auto)
        self.assertNotIn("A100", cmd_auto)  # Colab GPU name must not be forwarded as AutoDL spec

        # Verify colab command no longer uses broken --workflow / --output-dir flags
        shot_colab = compiler.compile_shot({
            "project_id": "proj", "shot_id": "s_colab", "profile": "cloud_u32_1080p",
            "cloud_provider": "colab", "output_dir": str(self.tmp / "out"),
            "prompt_zh": "阳光照耀小屋", "refs": {"image1": str(img)},
        })
        prov2, cmd_colab = executors.build_cloud_command(shot_colab, cfg, wf_path, out_dir)
        self.assertEqual(prov2, "colab")
        self.assertIn("cloud_runner.py", cmd_colab[1])
        self.assertEqual(cmd_colab[2], "run")
        self.assertEqual(cmd_colab[3], str(wf_path))
        self.assertNotIn("--workflow", cmd_colab)
        self.assertNotIn("--output-dir", cmd_colab)
        self.assertIn("--out", cmd_colab)

        with self.assertRaises(compiler.CompileError):
            compiler.compile_shot({
                "project_id": "proj", "shot_id": "bad", "profile": "cloud_u32_1080p",
                "cloud_provider": "invalid_cloud", "output_dir": str(self.tmp / "out"),
                "prompt_zh": "test", "refs": {"image1": str(img)},
            })


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = dict(python_exe=sys.executable, comfyui_input_dir=str(self.out))
        self.shot = dict(shot_id="one", project_id="demo", profile="cloud_u32_1080p",
                        backend="cloud", cloud_provider="autodl", compile_hash="abc",
                        width=1920, height=1080, frames=39, fps=24, seed=1,
                        output_dir=str(self.out), graph={"1": {"class_type": "Test"}})

    def run_with_cloud_result(self, result, provider="autodl"):
        def run(cmd, **kwargs):
            if result is not None:
                Path(cmd[cmd.index("--result-json") + 1]).write_text(json.dumps(result))
            return mock.Mock(returncode=0, stdout="")

        with mock.patch.object(executors.subprocess, "run", run):
            return executors.run_shot_cloud(dict(self.shot, cloud_provider=provider), self.cfg)

    def test_exact_cloud_receipt(self):
        expected = self.out / "upscaled.mp4"
        base = self.out / "base.mp4"
        preview = self.out / "preview.png"
        for file in (expected, base, preview, self.out / "unrelated.mp4"):
            file.touch()
        result = dict(outputs=[str(base)], outputs_2k=[str(preview), str(expected)],
                      executed_graph_hash="abcdef0123456789", adapt_meta={"changed": True})

        receipt = self.run_with_cloud_result(result)
        saved = json.loads(Path(receipt["receipt_path"]).read_text("utf-8"))
        self.assertEqual(saved["video_path"], str(expected))
        for key, value in result.items():
            self.assertEqual(saved[key], value)
        self.assertFalse(list(self.out.glob(".cloud_result*")))

    def test_missing_cloud_result_does_not_claim_an_old_video(self):
        (self.out / "previous-shot.mp4").touch()
        for provider in ("autodl", "colab"):
            with self.subTest(provider=provider), self.assertRaisesRegex(RuntimeError, "one"):
                self.run_with_cloud_result(None, provider)
            self.assertFalse((self.out / "one_receipt.json").exists())

    def test_cloud_receipt_requires_a_downloaded_video(self):
        preview = self.out / "preview.png"
        preview.touch()
        for outputs in ([], [str(preview)], [str(self.out / "missing.mp4")]):
            with self.subTest(outputs=outputs), self.assertRaisesRegex(RuntimeError, "one"):
                self.run_with_cloud_result({"outputs": outputs})
            self.assertFalse((self.out / "one_receipt.json").exists())

    def test_cloud_receipt_uses_base_video_when_no_2k_video_exists(self):
        base = self.out / "base.WEBM"
        preview = self.out / "preview.png"
        base.touch()
        preview.touch()
        result = {"outputs_2k": [str(self.out / "missing-2k.mp4"), str(preview)],
                  "outputs": [str(preview), str(base)]}
        self.assertEqual(self.run_with_cloud_result(result)["video_path"], str(base))

    def test_partial_cloud_batch_keeps_only_the_completed_receipt(self):
        completed = self.out / "one.mp4"
        completed.touch()
        shots = [self.shot, dict(self.shot, shot_id="two")]

        def run(cmd, **kwargs):
            items = json.loads(Path(cmd[cmd.index("--batch-manifest") + 1]).read_text())
            Path(items[0]["result_json"]).write_text(json.dumps({"outputs": [str(completed)]}))
            return mock.Mock(returncode=1, stderr="second shot failed")

        with mock.patch.object(executors.subprocess, "run", run):
            receipts = executors._run_cloud_shots(shots, self.cfg)
            self.assertEqual(next(receipts)["video_path"], str(completed))
            with self.assertRaisesRegex(RuntimeError, "second shot failed"):
                next(receipts)
        self.assertTrue((self.out / "one_receipt.json").is_file())
        self.assertFalse((self.out / "two_receipt.json").exists())

    def test_input_drift(self):
        src = self.out / "input"
        src.write_bytes(b"old")
        entry = dict(source_path=str(src), stage_name="staged", sha256=compiler.file_sha256(src)[:12])
        src.write_bytes(b"new")
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            executors._stage_local_inputs({"input_files": [entry]}, self.out)
        self.assertFalse((self.out / "staged").exists())

    def test_invalid_graph_and_profile(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            compiler.verify_graph_integrity({"1": {"inputs": {"model": ["missing", 0]}}})
        broken = self.out / "broken.profile.json"
        broken.write_text("{")
        self.assertTrue(compiler.load_profiles(self.out))
        self.assertIn(str(broken), compiler.get_profile_load_errors())

    def test_worker_reuses_one_instance(self):
        def patch(module, name, **kwargs):
            return self.enterContext(mock.patch.object(module, name, **kwargs))

        shots = [self.shot, dict(self.shot, shot_id="two")]
        patch(executors, "get_batch", return_value={"shots": shots})
        patch(executors, "get_job", return_value={"batch_id": "batch"})
        patch(executors, "load_engine_config", return_value=self.cfg)
        update = patch(executors, "update_job")
        queue = patch(executors, "_JOB_QUEUE")
        queue.get.side_effect = ["job", StopIteration]
        def run(cmd, **kwargs):
            return mock.Mock(returncode=autodl_pool.main(cmd[2:]), stdout="")
        patch(executors.subprocess, "run", side_effect=run)
        patch(cloud_runner, "validate_workflow_against_baseline", return_value={"ok": True})
        patch(autodl_pool, "build_deploy_tar_bytes", return_value=(b"", {}))
        patch(autodl_pool, "AutodlApiClient")
        acquire = patch(autodl_pool, "acquire_instance", return_value=("instance", "gpu", True, {}))
        deploy = patch(autodl_pool, "deploy_via_ssh", return_value={})
        patch(autodl_pool, "probe_direct_6006", return_value=None)
        tunnel = patch(autodl_pool, "open_tunnel_6006", return_value=(None, "test", None))
        release = patch(autodl_pool, "stop_and_optionally_release", return_value={})
        results = []
        for shot in shots:
            video = self.out / (shot["shot_id"] + ".mp4")
            video.touch()
            results.append({"outputs": [str(video)]})
        patch(cloud_runner, "submit_and_run_workflow", side_effect=results)
        with self.assertRaises(StopIteration):
            executors._worker_loop()
        self.assertEqual(update.call_args.args[1]["status"], "done")
        for call in (acquire, deploy, tunnel, release):
            call.assert_called_once()
        for shot in shots:
            saved = json.loads((self.out / (shot["shot_id"] + "_receipt.json")).read_text("utf-8"))
            self.assertEqual(saved["video_path"], str(self.out / (shot["shot_id"] + ".mp4")))
            self.assertEqual(saved["autodl_instance_uuid"], "instance")


if __name__ == "__main__":
    unittest.main()
