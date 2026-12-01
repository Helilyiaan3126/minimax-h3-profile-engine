"""Zero-mistake preflight validator, SageAttention adapter, and live-monitored cloud runner for Obj004 H3."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import mimetypes
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE_CONFIG_PATH = ROOT / "profiles" / "cloud_baseline.json"
WORKSPACE_CONFIG_PATH = ROOT / "engine_config.json"
COLAB_DATA_DIR = ROOT / "data" / "colab"
AUTODL_DATA_DIR = ROOT / "data" / "autodl"
MONITOR_STATE_PATH = COLAB_DATA_DIR / "monitor_state.json"
CLOUD_RUNS_PATH = COLAB_DATA_DIR / "cloud_runs.json"


LOCAL_TO_CLOUD_UNET = {
    "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8-local.safetensors": "Cobijada_H3_Hybrid_Uncensored_pruned_hybrid_int8_convrot_pruned.safetensors",
    "minimax_h3_image_pruned_w4a8.safetensors": "minimax_h3_image_pruned_int8_convrot.safetensors",
}
LOCAL_TO_CLOUD_CLIP = {
    "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
}


_STATE_LOCK = threading.Lock()


def _load_json(path: Path, default=None):
    if not path.is_file():
        return {} if default is None else default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {} if default is None else default


def _save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def load_baseline_config() -> dict:
    return _load_json(BASELINE_CONFIG_PATH)


def load_workspace_config() -> dict:
    return _load_json(WORKSPACE_CONFIG_PATH)


def load_cached_runtime_manifest(account: str, session: str, provider: str = "colab") -> dict | None:
    if str(provider).strip().lower() == "autodl":
        p = AUTODL_DATA_DIR / f"runtime_{session}.json"
    else:
        p = COLAB_DATA_DIR / "accounts" / account / f"runtime_{session}.json"
    if not p.is_file():
        return None
    data = _load_json(p)
    return data if isinstance(data, dict) else None


def http_json(url: str, payload: dict | None = None, timeout: int = 30) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {url}: {body}") from None


def extract_prompt_graph(raw: dict) -> dict:
    if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict):
        return raw["prompt"]
    if isinstance(raw, dict) and "nodes" in raw and "links" in raw:
        raise ValueError("输入是 ComfyUI 画布 UI JSON（含 nodes/links），请提供 API 格式工作流 JSON")
    if not isinstance(raw, dict) or not raw or not all(isinstance(v, dict) and "class_type" in v for v in raw.values()):
        raise ValueError("输入不是有效的 ComfyUI API 格式工作流 JSON")
    return raw


def detect_workflow_mode(graph: dict) -> str:
    types = {n.get("class_type", "") for n in graph.values() if isinstance(n, dict)}
    if "RelayVSRConditioning" in types:
        return "relayvsr-2k"
    if "KiSelfLiftH3Sampler" in types or "SelfLiftAvatarH3Sampler" in types:
        return "u32-selflift-1080p"
    if "MiniMaxH3ReferenceToVideo" in types:
        return "cobijada-ref2va"
    if "MiniMaxH3ImageToVideo" in types or "MiniMaxH3TextToVideo" in types:
        return "fl2va-8step"
    return "unknown"


def _resolve_local_input(rel_or_abs: str, input_root: Path, extra_dirs: list[Path]) -> Path | None:
    clean = rel_or_abs.removesuffix(" [input]").strip()
    cand = Path(clean)
    if cand.is_absolute() and cand.is_file():
        return cand
    for base in [input_root, *extra_dirs]:
        p = (base / clean)
        if p.is_file():
            return p
    return None


def _extract_object_info_choices(object_info: dict, class_type: str, input_name: str) -> set[str] | None:
    node_info = object_info.get(class_type)
    if not isinstance(node_info, dict):
        return None
    req = node_info.get("input", {}).get("required", {})
    opt = node_info.get("input", {}).get("optional", {})
    spec = req.get(input_name) or opt.get(input_name)
    if isinstance(spec, list) and spec and isinstance(spec[0], list):
        return set(str(x) for x in spec[0])
    return None


def validate_workflow_against_baseline(
    graph: dict,
    *,
    expected_mode: str = "auto",
    check_local_inputs: bool = True,
    extra_input_dirs: list[Path] | None = None,
    remote_manifest: dict | None = None,
    remote_object_info: dict | None = None,
    strict_baseline: bool = True,
) -> dict:
    """Validate an API workflow JSON against Obj004 Cobijada/FL2VA baseline rules and cloud readiness."""
    cfg = load_baseline_config()
    ws = load_workspace_config()
    rules = cfg.get("baseline_rules", {})
    input_root = Path(ws.get("input_root") or os.environ.get("H3_INPUT_DIR", "./input"))
    extra_dirs = list(extra_input_dirs or [])

    detected_mode = detect_workflow_mode(graph)
    mode = detected_mode if expected_mode == "auto" else expected_mode

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Known bad field name checks (e.g. MiniMaxH3SigmaShift video_shift -> shift_video)
    bad_fields_map = rules.get("known_bad_field_renames", {})
    for nid, node in graph.items():
        ctype = node.get("class_type", "")
        inputs = node.get("inputs", {}) if isinstance(node.get("inputs"), dict) else {}
        if ctype in bad_fields_map:
            for wrong_k, right_k in bad_fields_map[ctype].items():
                if wrong_k in inputs:
                    errors.append(f"节点 #{nid} ({ctype}) 字段名错误: 用了 `{wrong_k}`，正确字段应为 `{right_k}`")

    # 2. Extract core model / LoRA / sampler / prompt nodes
    unets = [(nid, n["inputs"].get("unet_name"), n["inputs"].get("weight_dtype")) for nid, n in graph.items() if n.get("class_type") == "UNETLoader"]
    clips = [(nid, n["inputs"].get("clip_name")) for nid, n in graph.items() if n.get("class_type") == "CLIPLoader"]
    vaes = [(nid, n["inputs"].get("vae_name")) for nid, n in graph.items() if n.get("class_type") == "VAELoader"]
    loras = [(nid, n["inputs"].get("lora_name"), n["inputs"].get("strength_model")) for nid, n in graph.items() if n.get("class_type") in ("LoraLoaderModelOnly", "LoraLoader")]
    samplers = [(nid, n["inputs"].get("sampler_name")) for nid, n in graph.items() if n.get("class_type") == "KSamplerSelect"]
    schedulers = [(nid, n["inputs"].get("scheduler"), n["inputs"].get("steps")) for nid, n in graph.items() if n.get("class_type") == "BasicScheduler"]
    sage_nodes = [nid for nid, n in graph.items() if n.get("class_type") == "MiniMaxH3MemoryEfficientSageAttentionPatch"]
    upscalers = [
        (nid, n["inputs"].get("upscaler_model"))
        for nid, n in graph.items()
        if n.get("class_type") in ("KiSelfLiftH3Sampler", "SelfLiftAvatarH3Sampler") and n.get("inputs", {}).get("upscaler_model") not in (None, "", "none")
    ]

    expected_spec = None
    if mode == "cobijada-ref2va":
        expected_spec = rules.get("cobijada_ref2va_expected")
    elif mode == "u32-selflift-1080p":
        expected_spec = rules.get("u32_selflift_1080p_expected")
    elif mode == "relayvsr-2k":
        expected_spec = rules.get("relayvsr_2k_expected")
    elif mode == "fl2va-8step":
        expected_spec = rules.get("fl2va_8step_expected")
    elif strict_baseline:
        warnings.append(f"未能自动识别为标准基线分支（detected_mode={detected_mode}）")

    if expected_spec and strict_baseline:
        unet_names = [Path(str(u[1])).name for u in unets if u[1]]
        allowed_unets = expected_spec.get("allowed_unets") or [expected_spec["unet"]]
        if not any(u in allowed_unets for u in unet_names):
            errors.append(
                f"主模型不符 {mode} 基线: 实际={unet_names}，应为 `{allowed_unets}`"
            )
        if expected_spec.get("clip"):
            clip_names = [c[1] for c in clips]
            if expected_spec["clip"] not in clip_names:
                errors.append(f"文本编码器不符基线: 实际={clip_names}，应为 `{expected_spec['clip']}`")
        vae_names = {Path(str(v[1])).name for v in vaes if v[1]}
        req_vaes = [expected_spec["vae"]] if expected_spec.get("vae") else [expected_spec.get("video_vae"), expected_spec.get("audio_vae")]
        for req_vae in req_vaes:
            if req_vae and req_vae not in vae_names:
                errors.append(f"缺少基线 VAE: `{req_vae}`（当前={sorted(x for x in vae_names if x)}）")
        if expected_spec.get("upscaler"):
            up_names = [u[1] for u in upscalers]
            if expected_spec["upscaler"] not in up_names:
                errors.append(f"缺少基线 3D 潜空间放大器: `{expected_spec['upscaler']}`（当前={up_names}）")

        lora_map = {name: strength for _nid, name, strength in loras}
        for req_l in expected_spec.get("loras", []):
            lname = req_l["name"]
            lstrength = float(req_l["strength"])
            if lname not in lora_map:
                errors.append(f"缺少基线 LoRA: `{lname}`（推荐强度 {lstrength}）")
            else:
                got = float(lora_map[lname])
                if abs(got - lstrength) > 0.01:
                    warnings.append(f"LoRA `{lname}` 强度为 {got}，与默认基线 {lstrength} 不同")

        sampler_names = [s[1] for s in samplers]
        allowed_samplers = expected_spec.get("allowed_samplers") or [expected_spec["sampler"]]
        if not any(s in allowed_samplers for s in sampler_names):
            errors.append(f"采样器不符基线: 实际={sampler_names}，允许={allowed_samplers}")
        if schedulers:
            for nid, sched, steps in schedulers:
                if sched != expected_spec["scheduler"]:
                    errors.append(f"节点 #{nid} 调度器为 `{sched}`，应为 `{expected_spec['scheduler']}`")
                if int(steps) != int(expected_spec["steps"]):
                    warnings.append(f"节点 #{nid} 步数为 {steps}，默认基线为 {expected_spec['steps']} 步")

    # 3. Prompt checks (speed slider slow-motion prohibition + placeholder check)
    uses_speed_slider = any(name == "H3_speed_slider_1.1.safetensors" for _nid, name, _s in loras)
    forbidden = rules.get("forbidden_prompt_phrases_with_speed_slider", [])
    for nid, node in graph.items():
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        prompt_val = inputs.get("prompt")
        if isinstance(prompt_val, str):
            if "__PROMPT__" in prompt_val:
                errors.append(f"节点 #{nid} 仍包含未替换的占位符 `__PROMPT__`")
            if uses_speed_slider:
                low = prompt_val.lower()
                hits = [kw for kw in forbidden if kw.lower() in low]
                if hits:
                    warnings.append(f"节点 #{nid} 使用了 H3_speed_slider_1.1，但提示词包含慢动作禁忌词: {hits}")
        if node.get("class_type") == "MiniMaxH3ReferenceToVideo":
            if inputs.get("ref_image_size") != "match":
                warnings.append(f"节点 #{nid} ref_image_size={inputs.get('ref_image_size')!r}（推荐 `match` 可提速 5-7×）")
        if node.get("class_type") == "SaveVideo" and "__OUTPUT_PREFIX__" in str(inputs.get("filename_prefix", "")):
            errors.append(f"节点 #{nid} 仍包含未替换的输出前缀占位符 `__OUTPUT_PREFIX__`")

    # 4. Local input asset existence checks
    referenced_inputs: list[dict] = []
    for nid, node in graph.items():
        ctype = node.get("class_type", "")
        if not ctype.startswith(("Load", "VHS_Load")):
            continue
        inputs = node.get("inputs", {})
        for field in ("image", "video", "audio", "file"):
            val = inputs.get(field)
            if isinstance(val, str) and val.strip():
                resolved = _resolve_local_input(val, input_root, extra_dirs)
                referenced_inputs.append({"node": nid, "field": field, "value": val, "local_path": str(resolved) if resolved else None})
                if check_local_inputs and resolved is None:
                    errors.append(f"节点 #{nid} ({ctype}.{field}) 引用素材本地不存在: `{val}`")

    unet_filenames = [Path(str(name)).name for _nid, name, _dtype in unets if name]
    clip_filenames = [Path(str(name)).name for _nid, name in clips if name]
    remote_unets = [LOCAL_TO_CLOUD_UNET.get(name, name) for name in unet_filenames]
    remote_clips = [LOCAL_TO_CLOUD_CLIP.get(name, name) for name in clip_filenames]

    # 5. Remote manifest asset verification (zero-mistake cloud gate)
    if remote_manifest:
        verified_files = {
            (v.get("subdir"), v.get("filename")): v
            for v in (remote_manifest.get("assets") or {}).values()
            if isinstance(v, dict)
        }
        needed_remote = [
            ("diffusion_models", name) for name in remote_unets
        ] + [
            ("text_encoders", name) for name in remote_clips
        ] + [
            ("vae", Path(str(name)).name) for _nid, name in vaes if name
        ] + [
            ("loras", Path(str(name)).name) for _nid, name, _s in loras if name
        ] + [
            ("latent_upscale_models", Path(str(name)).name) for _nid, name in upscalers if name
        ]
        for subdir, fname in needed_remote:
            rec = verified_files.get((subdir, fname))
            if not rec or not rec.get("ok"):
                errors.append(f"云端实例缺少或未校验通过权重: `{subdir}/{fname}`（当前云端 profile={remote_manifest.get('profile')}）")

    # 6. Live remote ComfyUI /object_info menu verification
    if remote_object_info:
        for req_node in ("KiSelfLiftH3Sampler", "KiSelfLiftH3TST", "H3SigmaRefiner", "BlockSparseAttention", "RelayVSRConditioning", "VSRDecode"):
            if any(n.get("class_type") == req_node for n in graph.values()) and req_node not in remote_object_info:
                errors.append(f"云端 ComfyUI 缺少必需节点 `{req_node}`")
        checks = [
            ("UNETLoader", "unet_name", remote_unets),
            ("CLIPLoader", "clip_name", remote_clips),
            ("VAELoader", "vae_name", [Path(str(name)).name for _n, name in vaes if name]),
            ("LoraLoaderModelOnly", "lora_name", [Path(str(name)).name for _n, name, _s in loras if name]),
            ("KiSelfLiftH3Sampler", "upscaler_model", [Path(str(name)).name for _n, name in upscalers if name]),
        ]
        for ctype, field, names in checks:
            choices = _extract_object_info_choices(remote_object_info, ctype, field)
            if choices is not None:
                norm_choices = {Path(c).name for c in choices} | set(choices)
                for name in names:
                    if name not in norm_choices:
                        errors.append(f"云端 ComfyUI `{ctype}.{field}` 列表中找不到 `{name}`")

    return {
        "ok": len(errors) == 0,
        "mode": mode,
        "detected_mode": detected_mode,
        "errors": errors,
        "warnings": warnings,
        "sage_nodes": sage_nodes,
        "summary": {
            "unets": [u[1] for u in unets],
            "clips": [c[1] for c in clips],
            "vaes": [v[1] for v in vaes],
            "loras": [{"name": l[1], "strength": l[2]} for l in loras],
            "samplers": [s[1] for s in samplers],
            "schedulers": [{"scheduler": s[1], "steps": s[2]} for s in schedulers],
            "inputs": referenced_inputs,
        },
    }


def adapt_graph_for_cloud(
    graph: dict,
    *,
    sage_runtime_ok: bool,
    sage_policy: str = "probe-then-bypass",
    remote_vram_mib: int = 0,
) -> tuple[dict, dict]:
    """Apply cloud model aliases, SageAttention bypass, and large-VRAM U32 tuning."""
    adapted = copy.deepcopy(graph)
    meta = {
        "sage_bypassed": False,
        "bypassed_nodes": [],
        "reason": "no_sage_node",
        "unet_remapped": [],
        "clip_remapped": [],
        "large_vram_tuned": False,
        "disabled_bridge_bypassed": [],
    }

    # 1. Remap local model filenames to cloud assets
    for loader, field, aliases, meta_key in (
        ("UNETLoader", "unet_name", LOCAL_TO_CLOUD_UNET, "unet_remapped"),
        ("CLIPLoader", "clip_name", LOCAL_TO_CLOUD_CLIP, "clip_remapped"),
    ):
        for nid, node in adapted.items():
            if node.get("class_type") != loader:
                continue
            inputs = node.get("inputs", {})
            name = inputs.get(field)
            mapped = aliases.get(Path(name).name) if isinstance(name, str) else None
            if mapped is not None:
                inputs[field] = mapped
                meta[meta_key].append(nid)

    # 2. Bypass disabled H3KitSemanticBridge cleanly so cloud doesn't need extra unused node packs
    for bid in [nid for nid, n in list(adapted.items()) if n.get("class_type") == "H3KitSemanticBridge" and not n.get("inputs", {}).get("enabled", False)]:
        upstream = adapted[bid].get("inputs", {}).get("conditioning")
        if isinstance(upstream, list) and len(upstream) == 2:
            for other_id, other in adapted.items():
                if other_id == bid:
                    continue
                for k, v in list(other.get("inputs", {}).items()):
                    if isinstance(v, list) and len(v) == 2 and str(v[0]) == str(bid):
                        other["inputs"][k] = list(upstream)
            del adapted[bid]
            meta["disabled_bridge_bypassed"].append(bid)

    # 3. Large-VRAM cloud GPUs (>=32GB: A100/G4/H100): disable 16GB-only SelfLift chunking for peak throughput
    if remote_vram_mib >= 32000:
        for nid, n in adapted.items():
            if n.get("class_type") == "KiSelfLiftH3Sampler":
                inp = n.get("inputs", {})
                inp["ffn_chunks"] = 1
                inp["attn_head_chunks"] = 1
                inp["upscale_chunk"] = "32"
                meta["large_vram_tuned"] = True

    # 4. SageAttention probe-then-bypass
    sage_ids = [nid for nid, n in adapted.items() if n.get("class_type") == "MiniMaxH3MemoryEfficientSageAttentionPatch"]
    if not sage_ids:
        return adapted, meta

    if sage_policy != "bypass" and sage_runtime_ok:
        meta["reason"] = "sage_runtime_ok"
        return adapted, meta

    if sage_policy == "require" and not sage_runtime_ok:
        raise RuntimeError("云端 SageAttention 运行时探测未通过，且当前策略为 require，已阻断提交。")

    bypassed: list[str] = []
    for sid in sage_ids:
        upstream = adapted[sid].get("inputs", {}).get("model")
        if not (isinstance(upstream, list) and len(upstream) == 2):
            raise RuntimeError(f"无法安全旁路 SageAttention 节点 #{sid}: 缺少上游 model 连线")
        for other_id, other in adapted.items():
            if other_id == sid:
                continue
            inputs = other.get("inputs", {})
            for k, v in list(inputs.items()):
                if isinstance(v, list) and len(v) == 2 and str(v[0]) == str(sid):
                    inputs[k] = list(upstream)
        del adapted[sid]
        bypassed.append(sid)

    meta.update(
        sage_bypassed=True,
        bypassed_nodes=bypassed,
        reason="policy=bypass" if sage_policy == "bypass" else "sage_runtime_probe_false",
    )
    return adapted, meta


def upload_input_multipart(base_url: str, file_path: Path, subfolder: str) -> str:
    boundary = f"----Obj004Cloud{uuid.uuid4().hex}"
    ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    body = bytearray()
    for k, v in (("subfolder", subfolder), ("type", "input"), ("overwrite", "true")):
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
    body.extend(
        f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{file_path.name}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n".encode("utf-8")
    )
    body.extend(file_path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/upload/image",
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.loads(r.read().decode("utf-8"))
    sub = resp.get("subfolder", "")
    return f"{sub}/{resp['name']}" if sub else resp["name"]


def _update_monitor_state(patch: dict) -> None:
    with _STATE_LOCK:
        cur = _load_json(MONITOR_STATE_PATH, {})
        if not isinstance(cur, dict):
            cur = {}
        cur.update(patch)
        cur["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_json(MONITOR_STATE_PATH, cur)


def _append_cloud_run(record: dict) -> None:
    with _STATE_LOCK:
        runs = _load_json(CLOUD_RUNS_PATH, [])
        if not isinstance(runs, list):
            runs = []
        runs.insert(0, record)
        _save_json(CLOUD_RUNS_PATH, runs[:100])


def _make_qa_strip(video_path: Path, out_jpg: Path) -> Path | None:
    try:
        import cv2
        from PIL import Image, ImageDraw
    except Exception:
        # Fallback to runtime python (configured workspace python) which has cv2 & PIL
        ws = load_workspace_config()
        py_vis = ws.get("python")
        if py_vis and Path(py_vis).is_file() and Path(py_vis).resolve() != Path(sys.executable).resolve():
            code = (
                "import sys, cv2; from PIL import Image, ImageDraw; from pathlib import Path; "
                "vp, oj = Path(sys.argv[1]), Path(sys.argv[2]); "
                "cap = cv2.VideoCapture(str(vp)); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); "
                "sys.exit(0 if total <= 0 else 0) if total <= 0 else None; "
                "idxs = [min(int(total * r), max(0, total - 1)) for r in (0.06, 0.25, 0.44, 0.63, 0.82, 0.96)]; "
                "tw, th, pad, hdr = 480, 274, 8, 22; "
                "canvas = Image.new('RGB', (tw * 3 + pad * 4, (th + hdr) * 2 + pad * 3), (18, 20, 26)); "
                "draw = ImageDraw.Draw(canvas); "
                "[(cap.set(cv2.CAP_PROP_POS_FRAMES, fi), "
                "  (lambda ok_bgr: (canvas.paste(Image.fromarray(cv2.cvtColor(ok_bgr[1], cv2.COLOR_BGR2RGB)).resize((tw, th), Image.Resampling.LANCZOS), (pad + (k % 3) * (tw + pad), pad + (k // 3) * (th + hdr + pad) + hdr)), "
                "                   draw.text((pad + (k % 3) * (tw + pad) + 4, pad + (k // 3) * (th + hdr + pad) + 3), f'{vp.stem} | f={fi}/{total} ({fi/24:.1f}s)', fill=(235, 238, 245))) if ok_bgr[0] else None)(cap.read())) "
                " for k, fi in enumerate(idxs)]; "
                "cap.release(); oj.parent.mkdir(parents=True, exist_ok=True); canvas.save(oj, quality=88)"
            )
            try:
                proc = subprocess.run([py_vis, "-c", code, str(video_path), str(out_jpg)], capture_output=True, timeout=60)
                if proc.returncode == 0 and out_jpg.is_file():
                    return out_jpg
            except Exception:
                return None
        return None
    try:
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return None
        idxs = [min(int(total * r), max(0, total - 1)) for r in (0.06, 0.25, 0.44, 0.63, 0.82, 0.96)]
        tw, th, pad, hdr = 480, 274, 8, 22
        canvas = Image.new("RGB", (tw * 3 + pad * 4, (th + hdr) * 2 + pad * 3), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)
        for k, fi in enumerate(idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok:
                continue
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.Resampling.LANCZOS)
            r, c = divmod(k, 3)
            x = pad + c * (tw + pad)
            y = pad + r * (th + hdr + pad)
            draw.text((x + 4, y + 3), f"{video_path.stem} | f={fi}/{total} ({fi/24:.1f}s)", fill=(235, 238, 245))
            canvas.paste(im, (x, y + hdr))
        cap.release()
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_jpg, quality=85)
        return out_jpg
    except Exception:
        return None


def _start_ws_progress_listener(base_url: str, client_id: str, graph: dict, stop_evt: threading.Event, state_box: dict) -> threading.Thread | None:
    try:
        import websocket
    except Exception:
        return None

    ws_url = base_url.rstrip("/").replace("http://", "ws://").replace("https://", "wss://") + f"/ws?clientId={client_id}"

    def _run():
        try:
            ws = websocket.create_connection(ws_url, timeout=5)
            ws.settimeout(2.0)
            try:
                while not stop_evt.is_set():
                    try:
                        msg = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        continue
                    except Exception:
                        break
                    if not isinstance(msg, str):
                        continue
                    try:
                        ev = json.loads(msg)
                    except Exception:
                        continue
                    etype = ev.get("type")
                    data = ev.get("data") or {}
                    if etype == "executing":
                        node_id = data.get("node")
                        if node_id is None:
                            state_box["phase"] = "完成/取回文件"
                        else:
                            ctype = graph.get(str(node_id), {}).get("class_type", str(node_id))
                            state_box["current_node"] = str(node_id)
                            state_box["current_node_type"] = ctype
                            if "Sampler" in ctype:
                                state_box["phase"] = "采样中"
                            elif ctype.startswith("VAEDecode"):
                                state_box["phase"] = "音频解码" if "Audio" in ctype else "视频 VAE 解码"
                            elif "Loader" in ctype:
                                state_box["phase"] = "加载模型权重"
                            elif ctype.startswith(("Save", "CreateVideo")):
                                state_box["phase"] = "封装视频"
                            else:
                                state_box["phase"] = f"执行 {ctype}"
                            _update_monitor_state({"active_job": dict(state_box)})
                    elif etype == "progress":
                        val = data.get("value")
                        mx = data.get("max")
                        state_box["step"] = val
                        state_box["total_steps"] = mx
                        if mx:
                            state_box["phase"] = f"采样 {val}/{mx}"
                            print(f"[cloud-runner] {state_box.get('title')}: 采样 {val}/{mx}", flush=True)
                        _update_monitor_state({"active_job": dict(state_box)})
            finally:
                ws.close()
        except Exception:
            pass

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def _run_cloud_relayvsr_2k(
    source_video: Path,
    *,
    backend_url: str,
    account: str,
    session: str,
    output_dir: Path,
    upload_subfolder: str = "obj004_cloud_2k",
    timeout_s: int = 900,
) -> dict:
    """Free VRAM on cloud ComfyUI and run native RelayVSR x2 -> 2560x1440 2K upscale preserving audio."""
    tpl_path = ROOT / "profiles" / "relayvsr_1080p_to_2k.api.json"
    graph = copy.deepcopy(_load_json(tpl_path))
    try:
        http_json(f"{backend_url.rstrip('/')}/free", {"unload_models": True, "free_memory": True}, timeout=30)
    except Exception:
        pass
    remote_input = upload_input_multipart(backend_url, source_video, upload_subfolder)
    graph["1"]["inputs"]["file"] = remote_input
    graph["14"]["inputs"]["filename_prefix"] = f"{source_video.stem}_2k"

    client_id = f"obj004-2k-{uuid.uuid4().hex[:8]}"
    t0 = time.time()
    resp = http_json(f"{backend_url.rstrip('/')}/prompt", {"prompt": graph, "client_id": client_id}, timeout=60)
    pid = resp["prompt_id"]
    print(f"[cloud-runner] Queued RelayVSR 2K upscale prompt_id={pid} for {source_video.name}", flush=True)
    while time.time() - t0 < timeout_s:
        hist = http_json(f"{backend_url.rstrip('/')}/history/{pid}", timeout=30)
        if pid in hist:
            rec = hist[pid]
            st = rec.get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f"云端 RelayVSR 2K 超分失败: {json.dumps(st, ensure_ascii=False)}")
            saved_2k: list[str] = []
            qa_2k: list[str] = []
            for node_out in rec.get("outputs", {}).values():
                for bucket in ("videos", "gifs", "images"):
                    for item in node_out.get(bucket, []):
                        if item.get("type", "output") != "output" or not item.get("filename"):
                            continue
                        qs = urllib.parse.urlencode({
                            "filename": item["filename"],
                            "subfolder": item.get("subfolder", ""),
                            "type": "output",
                        })
                        dst = output_dir / item["filename"]
                        tmp = dst.with_suffix(dst.suffix + ".tmp")
                        with urllib.request.urlopen(f"{backend_url.rstrip('/')}/view?{qs}", timeout=240) as r, tmp.open("wb") as f:
                            shutil.copyfileobj(r, f)
                        tmp.replace(dst)
                        saved_2k.append(str(dst))
                        if dst.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
                            qa = _make_qa_strip(dst, output_dir / f"{dst.stem}_qa.jpg")
                            if qa:
                                qa_2k.append(str(qa))
            return {
                "prompt_id": pid,
                "elapsed_s": round(time.time() - t0, 1),
                "outputs": saved_2k,
                "qa_strips": qa_2k,
            }
        time.sleep(3)
    raise TimeoutError(f"云端 RelayVSR 2K 超分超时 (>{timeout_s}s, prompt_id={pid})")


def submit_and_run_workflow(
    workflow_path: Path,
    *,
    backend_url: str,
    account: str,
    session: str,
    output_dir: Path,
    sage_policy: str = "probe-then-bypass",
    strict_baseline: bool = True,
    upload_subfolder: str = "obj004_cloud",
    timeout_s: int = 3600,
    upscale_2k: bool | None = None,
    provider: str = "colab",
) -> dict:
    """Preflight, adapt, submit, live-track, fetch outputs, and optionally chain RelayVSR 2K upscale."""
    raw = _load_json(workflow_path)
    graph = extract_prompt_graph(raw)
    manifest = load_cached_runtime_manifest(account, session, provider=provider)
    try:
        object_info = http_json(f"{backend_url.rstrip('/')}/object_info", timeout=30)
    except Exception as exc:
        raise RuntimeError(f"无法连接云端 ComfyUI 隧道 {backend_url}: {exc}") from None

    preflight = validate_workflow_against_baseline(
        graph,
        check_local_inputs=True,
        extra_input_dirs=[workflow_path.parent],
        remote_manifest=manifest,
        remote_object_info=object_info,
        strict_baseline=strict_baseline,
    )
    if not preflight["ok"]:
        raise RuntimeError(
            "防跑错预检未通过（已阻断提交，保留云端实例供修复）:\n- " + "\n- ".join(preflight["errors"])
        )

    sage_ok = bool(manifest.get("sage_runtime_ok")) if manifest else False
    remote_vram_mib = int(manifest.get("vram_mib") or 0) if manifest else 0
    adapted, sage_meta = adapt_graph_for_cloud(
        graph,
        sage_runtime_ok=sage_ok,
        sage_policy=sage_policy,
        remote_vram_mib=remote_vram_mib,
    )

    # Upload referenced input files
    ws_cfg = load_workspace_config()
    input_root = Path(ws_cfg.get("input_root") or os.environ.get("H3_INPUT_DIR", "./input"))
    uploaded_cache: dict[str, str] = {}
    for item in preflight["summary"]["inputs"]:
        lp = Path(item["local_path"])
        key = str(lp.resolve())
        if key not in uploaded_cache:
            uploaded_cache[key] = upload_input_multipart(backend_url, lp, upload_subfolder)
        adapted[item["node"]]["inputs"][item["field"]] = uploaded_cache[key]

    canonical_graph = json.dumps(adapted, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    executed_graph_hash = hashlib.sha256(canonical_graph.encode()).hexdigest()[:16]
    client_id = f"obj004-cloud-{uuid.uuid4().hex[:8]}"
    started_at = time.time()
    job_state = {
        "workflow": str(workflow_path),
        "title": workflow_path.stem,
        "mode": preflight["mode"],
        "backend_url": backend_url,
        "account": account,
        "session": session,
        "sage_bypassed": sage_meta["sage_bypassed"],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "phase": "提交任务",
        "step": 0,
        "total_steps": 8,
        "prompt_id": None,
        "status": "running",
    }
    _update_monitor_state({"active_job": dict(job_state), "last_error": None})

    stop_evt = threading.Event()
    ws_thread = _start_ws_progress_listener(backend_url, client_id, adapted, stop_evt, job_state)
    try:
        try:
            resp = http_json(f"{backend_url.rstrip('/')}/prompt", {"prompt": adapted, "client_id": client_id}, timeout=60)
        except Exception as exc:
            err_msg = f"ComfyUI 提交被拒（已保机不销毁，可直接热修后重试）: {exc}"
            job_state.update(status="failed", phase="提交失败(保机)", error=err_msg)
            _update_monitor_state({"active_job": None, "last_error": err_msg})
            _append_cloud_run({**job_state, "elapsed_s": round(time.time() - started_at, 1), "outputs": []})
            raise RuntimeError(err_msg) from None

        pid = resp["prompt_id"]
        job_state["prompt_id"] = pid
        job_state["phase"] = "排队/执行中"
        _update_monitor_state({"active_job": dict(job_state)})
        print(f"[cloud-runner] Queued prompt_id={pid} mode={preflight['mode']} sage_bypassed={sage_meta['sage_bypassed']}", flush=True)

        disconnect_since: float | None = None
        last_disconnect_log = 0.0
        while time.time() - started_at < timeout_s:
            try:
                hist = http_json(f"{backend_url.rstrip('/')}/history/{pid}", timeout=30)
                if disconnect_since is not None:
                    print(f"[cloud-runner] 隧道已恢复重连（中断 {time.time() - disconnect_since:.1f}s），继续跟踪 prompt_id={pid}", flush=True)
                    disconnect_since = None
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                now = time.time()
                if disconnect_since is None:
                    disconnect_since = now
                down_s = now - disconnect_since
                if down_s > 150:
                    err_msg = f"云端隧道持续失联超过 150s（已保机不销毁，可在 8198 重开隧道后继续）: {exc}"
                    job_state.update(status="failed", phase="隧道失联(保机)", error=err_msg, elapsed_s=round(now - started_at, 1))
                    _update_monitor_state({"active_job": None, "last_error": err_msg})
                    raise RuntimeError(err_msg) from None
                if now - last_disconnect_log >= 15:
                    print(f"[cloud-runner] 隧道暂时断开 ({down_s:.0f}s/150s)，等待 8198 自动重连...: {exc}", flush=True)
                    last_disconnect_log = now
                time.sleep(5)
                continue
            if pid in hist:
                rec = hist[pid]
                st = rec.get("status", {})
                elapsed = round(time.time() - started_at, 1)
                if st.get("status_str") == "error":
                    err_msg = f"云端执行失败（已保机不销毁）: {json.dumps(st, ensure_ascii=False)}"
                    job_state.update(status="failed", phase="执行失败(保机)", error=err_msg, elapsed_s=elapsed)
                    _update_monitor_state({"active_job": None, "last_error": err_msg})
                    _append_cloud_run({**job_state, "outputs": []})
                    raise RuntimeError(err_msg)

                output_dir.mkdir(parents=True, exist_ok=True)
                saved_files: list[str] = []
                qa_files: list[str] = []
                for node_out in rec.get("outputs", {}).values():
                    for bucket in ("videos", "gifs", "images"):
                        for item in node_out.get(bucket, []):
                            if item.get("type", "output") != "output":
                                continue
                            fname = item.get("filename", "")
                            if not fname:
                                continue
                            qs = urllib.parse.urlencode({
                                "filename": fname,
                                "subfolder": item.get("subfolder", ""),
                                "type": item.get("type", "output"),
                            })
                            dst = output_dir / fname
                            tmp = dst.with_suffix(dst.suffix + ".tmp")
                            with urllib.request.urlopen(f"{backend_url.rstrip('/')}/view?{qs}", timeout=240) as r, tmp.open("wb") as f:
                                shutil.copyfileobj(r, f)
                            tmp.replace(dst)
                            saved_files.append(str(dst))
                            if dst.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
                                qa = _make_qa_strip(dst, output_dir / f"{dst.stem}_qa.jpg")
                                if qa:
                                    qa_files.append(str(qa))

                cfg_base = load_baseline_config()
                want_2k = (
                    bool(upscale_2k)
                    if upscale_2k is not None
                    else (bool(cfg_base.get("default_upscale_2k", True)) and preflight["mode"] == "u32-selflift-1080p")
                )
                relay_available = (
                    (bool(manifest.get("relayvsr_2k_ready")) if manifest else True)
                    and "RelayVSRConditioning" in object_info
                    and "VSRDecode" in object_info
                )
                outputs_2k: list[str] = []
                qa_2k: list[str] = []
                upscale_2k_meta: dict | None = None
                if want_2k and relay_available and preflight["mode"] != "relayvsr-2k":
                    mp4s = [Path(p) for p in saved_files if Path(p).suffix.lower() in (".mp4", ".mov", ".mkv")]
                    if mp4s:
                        job_state["phase"] = "RelayVSR 2K 超分中"
                        _update_monitor_state({"active_job": dict(job_state)})
                        try:
                            up_res = _run_cloud_relayvsr_2k(
                                mp4s[0],
                                backend_url=backend_url,
                                account=account,
                                session=session,
                                output_dir=output_dir,
                                timeout_s=min(900, timeout_s),
                            )
                            outputs_2k = up_res["outputs"]
                            qa_2k = up_res["qa_strips"]
                            upscale_2k_meta = {"ok": True, "prompt_id": up_res["prompt_id"], "elapsed_s": up_res["elapsed_s"]}
                        except Exception as exc:
                            upscale_2k_meta = {"ok": False, "error": str(exc)}
                            print(f"[cloud-runner] WARNING: 1080P 母片已保存，但顺手 2K 超分失败: {exc}", flush=True)

                result = {
                    **job_state,
                    "status": "completed",
                    "phase": "已完成",
                    "elapsed_s": round(time.time() - started_at, 1),
                    "stage1_elapsed_s": elapsed,
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "outputs": saved_files,
                    "outputs_2k": outputs_2k,
                    "qa_strips": qa_files + qa_2k,
                    "upscale_2k": upscale_2k_meta,
                    "executed_graph_hash": executed_graph_hash,
                    "adapt_meta": sage_meta,
                    "warnings": preflight["warnings"],
                }
                _update_monitor_state({"active_job": None, "last_completed": result})
                _append_cloud_run(result)
                return result
            time.sleep(3)
        raise TimeoutError(f"云端任务超时（>{timeout_s}s，prompt_id={pid}；实例已保留）")
    finally:
        stop_evt.set()
        if ws_thread is not None:
            ws_thread.join(timeout=3)


def _request_cloud_stop(
    account: str,
    session: str,
    monitor_url: str | None = None,
    provider: str = "colab",
    release: bool = False,
) -> dict:
    """Stop cloud instance cleanly via autodl_pool.py or 8198 monitor / colab_pool.py."""
    if str(provider).strip().lower() == "autodl":
        cmd = [sys.executable, str(ROOT / "src" / "vendor" / "autodl_pool.py"), "stop", session]
        if release:
            cmd.append("--release")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        print(f"[cloud-runner] autodl_pool stop rc={proc.returncode} {out}", flush=True)
        return {"ok": proc.returncode == 0, "rc": proc.returncode, "output": out}

    cfg = load_baseline_config()
    mon_url = monitor_url or f"http://{cfg.get('monitor_host', '127.0.0.1')}:{cfg.get('monitor_port', 8198)}"
    try:
        resp = http_json(f"{mon_url.rstrip('/')}/api/stop", payload={}, timeout=45)
        print(f"[cloud-runner] Auto-stop via monitor {mon_url}: {json.dumps(resp, ensure_ascii=False)}", flush=True)
        return resp
    except Exception as exc:
        print(f"[cloud-runner] Monitor stop failed ({exc}), falling back to colab_pool.py stop...", flush=True)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "src" / "vendor" / "colab_pool.py"), "stop", account, "-s", session],
            capture_output=True, text=True, timeout=60,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        print(f"[cloud-runner] colab_pool stop rc={proc.returncode} {out}", flush=True)
        return {"ok": proc.returncode == 0, "rc": proc.returncode, "output": out}


def _find_existing_output(workflow_path: Path, output_dir: Path) -> Path | None:
    if not output_dir.is_dir():
        return None
    try:
        graph = extract_prompt_graph(_load_json(workflow_path))
        for n in graph.values():
            if n.get("class_type") == "SaveVideo":
                prefix = str(n.get("inputs", {}).get("filename_prefix", "")).strip()
                stem = Path(prefix).name if prefix else ""
                if stem:
                    hits = sorted(p for p in output_dir.glob(f"{stem}*.mp4") if p.stat().st_size > 100_000)
                    if hits:
                        return hits[-1]
    except Exception:
        pass
    return None


def main(argv: list[str] | None = None) -> int:
    cfg = load_baseline_config()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preflight", help="Validate workflow JSON against H3 baseline (offline or live)")
    p.add_argument("workflow", type=Path)
    p.add_argument("--mode", choices=["auto", "u32-selflift-1080p", "cobijada-ref2va", "fl2va-8step", "relayvsr-2k"], default="auto")
    p.add_argument("--provider", choices=["colab", "autodl"], default="colab")
    p.add_argument("--account", default=cfg.get("default_account", "head1"))
    p.add_argument("--session", default=cfg.get("default_session", "obj004-h3"))
    p.add_argument("--backend", help="Optional live tunnel URL e.g. http://127.0.0.1:8201 to verify live /object_info")
    p.add_argument("--no-local-inputs", action="store_true", help="Skip checking whether LoadImage files exist locally")
    p.add_argument("--no-remote-manifest", action="store_true", help="Skip checking cached remote manifest")

    p = sub.add_parser("run", help="Preflight, adapt, submit, track live progress, fetch outputs, and chain 2K upscale")
    p.add_argument("workflow", type=Path)
    p.add_argument("--backend", default=f"http://127.0.0.1:{cfg.get('tunnel_local_port', 8201)}")
    p.add_argument("--provider", choices=["colab", "autodl"], default="colab")
    p.add_argument("--account", default=cfg.get("default_account", "head1"))
    p.add_argument("--session", default=cfg.get("default_session", "obj004-h3"))
    p.add_argument("--out", type=Path, required=True, help="Local directory to save fetched videos and QA strips")
    p.add_argument("--sage-policy", choices=["probe-then-bypass", "bypass", "require"], default=cfg.get("sage_attention_policy", "probe-then-bypass"))
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--allow-non-baseline", action="store_true")
    p.add_argument("--upscale-2k", action=argparse.BooleanOptionalAction, default=None, help="Chain RelayVSR 2K upscale after generation (default: auto ON for u32-selflift-1080p)")
    p.add_argument("--result-json", type=Path)
    p.add_argument("--auto-stop", action="store_true", help="Stop cloud VM immediately after successful completion")

    p = sub.add_parser("batch", help="Run multiple workflows sequentially; auto-stop on full success, preserve VM on any error")
    p.add_argument("workflows", nargs="*", type=Path, help="Workflow JSON paths (or pass --manifest)")
    p.add_argument("--manifest", type=Path, help="JSON manifest containing items with `workflow_file`")
    p.add_argument("--backend", default=f"http://127.0.0.1:{cfg.get('tunnel_local_port', 8201)}")
    p.add_argument("--provider", choices=["colab", "autodl"], default="colab")
    p.add_argument("--account", default=cfg.get("default_account", "head1"))
    p.add_argument("--session", default=cfg.get("default_session", "obj004-h3"))
    p.add_argument("--out", type=Path, required=True, help="Local directory to save fetched videos and QA strips")
    p.add_argument("--sage-policy", choices=["probe-then-bypass", "bypass", "require"], default=cfg.get("sage_attention_policy", "probe-then-bypass"))
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--allow-non-baseline", action="store_true")
    p.add_argument("--upscale-2k", action=argparse.BooleanOptionalAction, default=None, help="Chain RelayVSR 2K upscale after each shot (default: auto ON for u32-selflift-1080p)")
    p.add_argument("--skip-existing", action="store_true", help="Skip workflows whose output MP4 already exists in --out")
    p.add_argument("--auto-stop", action="store_true", help="Stop cloud VM immediately once ALL batch workflows succeed")

    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        raw = _load_json(args.workflow)
        graph = extract_prompt_graph(raw)
        manifest = None if args.no_remote_manifest else load_cached_runtime_manifest(args.account, args.session, provider=args.provider)
        obj_info = http_json(f"{args.backend.rstrip('/')}/object_info", timeout=20) if args.backend else None
        res = validate_workflow_against_baseline(
            graph,
            expected_mode=args.mode,
            check_local_inputs=not args.no_local_inputs,
            extra_input_dirs=[args.workflow.parent],
            remote_manifest=manifest,
            remote_object_info=obj_info,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 2

    if args.cmd == "batch":
        wf_list: list[Path] = list(args.workflows or [])
        if args.manifest:
            mdata = _load_json(args.manifest, [])
            items = mdata.get("shots", mdata) if isinstance(mdata, dict) else mdata
            for it in items:
                if isinstance(it, dict) and it.get("workflow_file"):
                    wf_list.append(Path(it["workflow_file"]))
                elif isinstance(it, str):
                    wf_list.append(Path(it))
        if not wf_list:
            raise SystemExit("batch 需要至少一个工作流路径或 --manifest")
        results = []
        for idx, wf in enumerate(wf_list, 1):
            if args.skip_existing:
                existing = _find_existing_output(wf, args.out)
                if existing:
                    print(f"[cloud-runner] [{idx}/{len(wf_list)}] Skipping existing {wf.name} -> {existing.name}", flush=True)
                    results.append({"workflow": str(wf), "status": "skipped_existing", "existing": str(existing)})
                    continue
            print(f"[cloud-runner] [{idx}/{len(wf_list)}] Running {wf.name} ...", flush=True)
            res = submit_and_run_workflow(
                wf,
                backend_url=args.backend,
                account=args.account,
                session=args.session,
                output_dir=args.out,
                sage_policy=args.sage_policy,
                strict_baseline=not args.allow_non_baseline,
                timeout_s=args.timeout,
                upscale_2k=args.upscale_2k,
                provider=args.provider,
            )
            results.append(res)
        summary = {"completed": len(results), "results": results, "auto_stopped": False}
        if args.auto_stop:
            summary["auto_stop_result"] = _request_cloud_stop(args.account, args.session, provider=args.provider)
            summary["auto_stopped"] = True
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    res = submit_and_run_workflow(
        args.workflow,
        backend_url=args.backend,
        account=args.account,
        session=args.session,
        output_dir=args.out,
        sage_policy=args.sage_policy,
        strict_baseline=not args.allow_non_baseline,
        timeout_s=args.timeout,
        upscale_2k=args.upscale_2k,
        provider=args.provider,
    )
    if args.auto_stop:
        res["auto_stop_result"] = _request_cloud_stop(args.account, args.session, provider=args.provider)
    if args.result_json:
        from autodl_pool import sanitize_record
        _save_json(args.result_json, sanitize_record(res))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
