"""Asset symlink resolution, 30GB disk guard, SageAttention probe, and manifest builder for AutoDL ComfyUI."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_DISK_MARGIN_BYTES = 3 * 1024**3


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def probe_sage_runtime(policy: str) -> dict[str, Any]:
    """Probe whether SageAttention 2 CUDA kernels are usable without triggering compilation."""
    if policy == "bypass":
        return {"policy": policy, "runtime_ok": False, "version": None, "reason": "policy=bypass"}
    try:
        for mod in list(sys.modules):
            if mod == "sageattention" or mod.startswith("sageattention."):
                del sys.modules[mod]
        importlib.invalidate_caches()
        sa = importlib.import_module("sageattention")
        core = importlib.import_module("sageattention.core")
        archs = core.get_cuda_arch_versions()
        if not archs:
            return {
                "policy": policy,
                "runtime_ok": False,
                "version": getattr(sa, "__version__", None),
                "reason": "sageattention imported but get_cuda_arch_versions() returned empty",
            }
        for attr in ("per_thread_int8_triton", "per_warp_int8_cuda", "per_block_int8_triton", "per_channel_fp8"):
            if not hasattr(core, attr):
                return {
                    "policy": policy,
                    "runtime_ok": False,
                    "version": getattr(sa, "__version__", None),
                    "reason": f"sageattention.core missing {attr}",
                }
        return {
            "policy": policy,
            "runtime_ok": True,
            "version": getattr(sa, "__version__", "installed"),
            "reason": f"ok archs={archs}",
        }
    except Exception as exc:
        return {
            "policy": policy,
            "runtime_ok": False,
            "version": None,
            "reason": f"{type(exc).__name__}: {exc}",
        }


def _safe_remove_stale(path: Path) -> None:
    if path.is_symlink() or path.exists():
        path.unlink()


def _mirror_symlink_to_extra(
    src: Path,
    subdir: str,
    filename: str,
    expected_size: int,
    extra_models_dirs: list[Path],
) -> None:
    for extra_root in extra_models_dirs:
        if not extra_root.is_dir():
            continue
        extra_dest = extra_root / subdir
        extra_dest.mkdir(parents=True, exist_ok=True)
        extra_target = extra_dest / filename
        if extra_target.exists() and extra_target.stat().st_size == expected_size:
            continue
        _safe_remove_stale(extra_target)
        os.symlink(str(src), str(extra_target))


def resolve_and_stage_models(
    *,
    models_dir: Path,
    profile: str,
    baseline_cfg: dict[str, Any],
    models_map: dict[str, Any],
    stage_dir: Path,
    hf_mirror: str = "https://hf-mirror.com",
    extra_models_dirs: list[Path] | None = None,
    disk_margin_bytes: int = DEFAULT_DISK_MARGIN_BYTES,
) -> dict[str, dict[str, Any]]:
    """Link AutoDL /.autodl shared models (0-byte disk), push local assets, or guard HF fallback."""
    profiles = baseline_cfg.get("profiles") or {}
    if profile not in profiles:
        raise SystemExit(f"Unsupported profile: {profile}. Available: {list(profiles)}")

    asset_keys: list[str] = list(profiles[profile]["assets"])
    assets_catalog: dict[str, dict[str, Any]] = baseline_cfg.get("assets") or {}
    autodl_map: dict[str, str] = (models_map.get("assets") or {}) if isinstance(models_map, dict) else {}
    extra_dirs = list(extra_models_dirs or [])
    verified: dict[str, dict[str, Any]] = {}
    total = len(asset_keys)

    for idx, key in enumerate(asset_keys, 1):
        spec = assets_catalog[key]
        subdir = spec["subdir"]
        filename = spec["filename"]
        expected_size = int(spec["size_bytes"])

        dest_dir = models_dir / subdir
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / filename

        # 1. Existing exact file/symlink
        if target.exists() and target.stat().st_size == expected_size:
            actual = target.stat().st_size
            print(f"[autodl-bootstrap] [{idx}/{total}] Existing verified: {subdir}/{filename} ({actual:,} B)", flush=True)
            verified[key] = {
                "subdir": subdir,
                "filename": filename,
                "expected_bytes": expected_size,
                "actual_bytes": actual,
                "ok": True,
                "source": "existing",
            }
            continue

        # 2. AutoDL /.autodl shared read-only pool symlink (0 disk usage, 0 download)
        mapped_raw = autodl_map.get(key)
        if mapped_raw:
            mapped_src = Path(mapped_raw)
            if mapped_src.exists():
                actual_size = mapped_src.stat().st_size
                if actual_size != expected_size:
                    raise RuntimeError(
                        f"AutoDL 公共模型字节数不匹配，拒绝静默软链 {key} ({mapped_src}): "
                        f"got {actual_size:,} B, expected {expected_size:,} B"
                    )
                _safe_remove_stale(target)
                os.symlink(str(mapped_src), str(target))
                _mirror_symlink_to_extra(mapped_src, subdir, filename, expected_size, extra_dirs)
                print(
                    f"[autodl-bootstrap] [{idx}/{total}] Symlinked AutoDL pool: {subdir}/{filename} -> {mapped_src} ({actual_size:,} B)",
                    flush=True,
                )
                verified[key] = {
                    "subdir": subdir,
                    "filename": filename,
                    "expected_bytes": expected_size,
                    "actual_bytes": actual_size,
                    "ok": True,
                    "source": f"autodl_symlink:{mapped_raw}",
                }
                continue

        # 3. Staged local_push inside deploy tar
        staged_file = stage_dir / "local_push" / subdir / filename
        if staged_file.is_file():
            actual_src_size = staged_file.stat().st_size
            if actual_src_size != expected_size:
                raise RuntimeError(
                    f"local_push 字节数不匹配 {staged_file}: got {actual_src_size:,} B, expected {expected_size:,} B"
                )
            _safe_remove_stale(target)
            shutil.copy2(staged_file, target)
            actual_size = target.stat().st_size
            print(f"[autodl-bootstrap] [{idx}/{total}] Installed local_push: {subdir}/{filename} ({actual_size:,} B)", flush=True)
            verified[key] = {
                "subdir": subdir,
                "filename": filename,
                "expected_bytes": expected_size,
                "actual_bytes": actual_size,
                "ok": True,
                "source": "local_push",
            }
            continue

        # 4. HF fallback guarded against blowing up the 30GB system disk
        repo_id = spec.get("repo_id")
        if not repo_id:
            raise RuntimeError(
                f"缺失权重 {key} ({subdir}/{filename}): AutoDL 公共软链与 local_push 均未命中且未配置 repo_id"
            )

        free_bytes = shutil.disk_usage(dest_dir).free
        required_bytes = expected_size + disk_margin_bytes
        if free_bytes <= required_bytes:
            raise RuntimeError(
                f"30GB 系统盘防爆门禁拦截: 权重 {key} ({filename}, 需 {expected_size / 1024**3:.2f} GiB) "
                f"未在 AutoDL 公共库命中；当前可用磁盘 {free_bytes / 1024**3:.2f} GiB，"
                f"低于所需安全阈值 {required_bytes / 1024**3:.2f} GiB（含 {disk_margin_bytes / 1024**3:.1f} GiB 余量），"
                f"已中止下载以防撑爆系统盘。"
            )

        os.environ.setdefault("HF_ENDPOINT", hf_mirror)
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        repo_file = spec["repo_file"]
        try:
            files = api.list_repo_files(repo_id)
            if repo_file not in files:
                for f in files:
                    if Path(f).name == filename:
                        repo_file = f
                        break
        except Exception:
            pass

        dl_root = models_dir if repo_file.startswith(subdir + "/") else dest_dir
        cached = Path(hf_hub_download(repo_id=repo_id, filename=repo_file, local_dir=str(dl_root)))
        if cached.resolve() != target.resolve():
            _safe_remove_stale(target)
            os.symlink(str(cached), str(target))
        actual_size = target.stat().st_size
        if actual_size != expected_size:
            _safe_remove_stale(target)
            raise RuntimeError(
                f"HF 下载校验失败 {filename}: got {actual_size:,} B, expected {expected_size:,} B"
            )
        print(f"[autodl-bootstrap] [{idx}/{total}] Downloaded HF mirror: {subdir}/{filename} ({actual_size:,} B)", flush=True)
        verified[key] = {
            "subdir": subdir,
            "filename": filename,
            "expected_bytes": expected_size,
            "actual_bytes": actual_size,
            "ok": True,
            "source": f"hf_mirror:{repo_id}/{repo_file}",
        }

    return verified


def build_runtime_manifest(
    *,
    profile: str,
    verified_assets: dict[str, dict[str, Any]],
    sage_info: dict[str, Any],
    gpu_info: dict[str, Any],
    comfy_dir: str,
    comfy_port: int,
    comfy_flags: str = "",
) -> dict[str, Any]:
    has = lambda *keys: all(verified_assets.get(k, {}).get("ok") for k in keys)
    return {
        "schema_version": 2,
        "provider": "autodl",
        "ready_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": profile,
        "gpu_name": gpu_info["gpu_name"],
        "vram_mib": int(gpu_info["vram_mib"]),
        "compute_cap": gpu_info["compute_cap"],
        "ram_gib": float(gpu_info["ram_gib"]),
        "torch_version": gpu_info["torch_version"],
        "cuda_version": gpu_info["cuda_version"],
        "sol_attn_available": bool(gpu_info.get("sol_attn_available", False)),
        "sage_attention": sage_info,
        "sage_runtime_ok": bool(sage_info.get("runtime_ok")),
        "u32_1080p_ready": has(
            "cobijada_unet", "qwen3vl_int8", "video_vae_fp16", "audio_vae_fp32",
            "turbo_v4_step600_ema", "motion_repair_v2", "latent_upscaler_3d_bf16",
        ),
        "relayvsr_2k_ready": has("relayvsr_x2_unet", "relayvsr_x2_vae"),
        "cobijada_ready": has(
            "cobijada_unet", "qwen3vl_int8", "video_vae_fp16", "audio_vae_fp32",
            "ref2v_turbo_8step_v10", "motion_repair_v2", "speed_slider_11",
        ),
        "fl2va_ready": has(
            "fl2va_unet", "qwen3vl_int8", "video_vae_fp16", "audio_vae_fp32",
            "fl2v_turbo_8step_v10",
        ),
        "comfy_dir": comfy_dir,
        "comfy_port": int(comfy_port),
        "comfy_flags": comfy_flags,
        "assets": verified_assets,
    }


def collect_linux_gpu_info() -> dict[str, Any]:
    gpu_csv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    gpu_name, vram_mib, compute_cap = [x.strip() for x in gpu_csv.split(",")]
    mem_kb = next(
        (int(line.split()[1]) for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines() if line.startswith("MemTotal:")),
        0,
    )
    import torch
    try:
        import comfy_kitchen as ck
        sol_attn_ok = bool(ck.sol_attn_is_available(torch.device("cuda:0")))
    except Exception:
        sol_attn_ok = False
    return {
        "gpu_name": gpu_name,
        "vram_mib": int(vram_mib),
        "compute_cap": compute_cap,
        "ram_gib": round(mem_kb / (1024 * 1024), 1),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "sol_attn_available": sol_attn_ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sage = sub.add_parser("probe-sage")
    p_sage.add_argument("--policy", default="probe-then-bypass")
    p_sage.add_argument("--out", type=Path, required=True)

    p_stage = sub.add_parser("stage-models")
    p_stage.add_argument("--models-dir", type=Path, required=True)
    p_stage.add_argument("--profile", required=True)
    p_stage.add_argument("--baseline", type=Path, required=True)
    p_stage.add_argument("--models-map", type=Path, required=True)
    p_stage.add_argument("--stage-dir", type=Path, required=True)
    p_stage.add_argument("--sage-json", type=Path, required=True)
    p_stage.add_argument("--comfy-dir", required=True)
    p_stage.add_argument("--port", type=int, default=6006)
    p_stage.add_argument("--manifest-out", type=Path, required=True)
    p_stage.add_argument("--extra-models-dir", action="append", default=[])

    p_patch = sub.add_parser("patch-manifest")
    p_patch.add_argument("--manifest", type=Path, required=True)
    p_patch.add_argument("--comfy-flags", default="")
    p_patch.add_argument("--port", type=int, required=True)

    args = parser.parse_args(argv)

    if args.cmd == "probe-sage":
        res = probe_sage_runtime(args.policy)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[autodl-bootstrap] SageAttention probe: {json.dumps(res, ensure_ascii=False)}", flush=True)
        if args.policy == "require" and not res["runtime_ok"]:
            raise SystemExit(f"FATAL: sage_policy=require but probe failed: {res['reason']}")
        return 0

    if args.cmd == "stage-models":
        baseline_cfg = _load_json(args.baseline)
        models_map = _load_json(args.models_map)
        sage_info = _load_json(args.sage_json)
        verified = resolve_and_stage_models(
            models_dir=args.models_dir,
            profile=args.profile,
            baseline_cfg=baseline_cfg,
            models_map=models_map,
            stage_dir=args.stage_dir,
            extra_models_dirs=[Path(p) for p in args.extra_models_dir],
        )
        gpu_info = collect_linux_gpu_info()
        manifest = build_runtime_manifest(
            profile=args.profile,
            verified_assets=verified,
            sage_info=sage_info,
            gpu_info=gpu_info,
            comfy_dir=args.comfy_dir,
            comfy_port=args.port,
        )
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[autodl-bootstrap] Wrote runtime manifest -> {args.manifest_out}", flush=True)
        return 0

    if args.cmd == "patch-manifest":
        if args.manifest.is_file():
            data = _load_json(args.manifest)
            data["comfy_flags"] = args.comfy_flags
            data["comfy_port"] = int(args.port)
            args.manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
