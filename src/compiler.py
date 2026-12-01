"""MiniMax H3 declarative Shot Spec compiler.

Upper-layer creative projects never touch ComfyUI node graphs. They submit a
small declarative Shot Spec; this compiler validates assets, computes 17k+5
frame counts, enforces baseline rules (e.g. forbidden slow-motion terms with
speed_slider), and injects exact ComfyUI API graphs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

ENGINE_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = ENGINE_ROOT / "profiles"
CONFIG_PATH = ENGINE_ROOT / "engine_config.json"
EXAMPLE_CONFIG_PATH = ENGINE_ROOT / "engine_config.example.json"

IMAGE_MODES = ("t2i", "i2i", "image_edit", "styleref")
DEFAULT_MAX_REFS = {"ref2va": 4, "i2va": 1, "i2i": 1, "image_edit": 5, "styleref": 1}
VALID_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VALID_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
FORBIDDEN_SPEED_SLIDER_PHRASES = ("慢动作", "slow motion", "slow-motion", "slowmo")

PROFILES: dict[str, dict[str, Any]] = {
    "local_cobijada_768p": {
        "id": "local_cobijada_768p",
        "label": "本机 768P 快速基线 (Cobijada 8步三LoRA Ref2VA)",
        "backend": "local",
        "mode": "ref2va",
        "template": "local_cobijada_768p.api.json",
        "steps": 8,
        "sampler": "res_multistep",
        "scheduler": "simple",
        "fps": 24,
        "default_duration_sec": 8,
        "uses_speed_slider": True,
        "max_refs": 4,
        "presets": {"16:9": (1344, 768), "9:16": (768, 1344), "1:1": (1024, 1024)},
        "summary": "Cobijada Hybrid INT8 + SageAttn + ref2v_turbo(1.0) + Motion_Repair_V2(0.6) + speed_slider_1.1(1.5)",
    },
    "cloud_u32_1080p": {
        "id": "cloud_u32_1080p",
        "label": "云端 1080P 高清基线 (U32 SelfLift + 可选顺手2K)",
        "backend": "cloud",
        "mode": "ref2va",
        "template": "cloud_u32_1080p.api.json",
        "steps": 11,
        "sampler": "euler",
        "scheduler": "simple",
        "fps": 24,
        "default_duration_sec": 8,
        "uses_speed_slider": False,
        "max_refs": 4,
        "default_upscale_2k": True,
        "presets": {"16:9": (1920, 1088), "9:16": (1088, 1920)},
        "summary": "Cobijada Hybrid INT8 + U32 Turbo v4 + KiSelfLift(t=6) + Sol-Attn + Motion_Repair_V2(0.25)",
    },
    "local_u32_1080p": {
        "id": "local_u32_1080p",
        "label": "本机 1080P 防OOM分块版 (U32 SelfLift 16GB)",
        "backend": "local",
        "mode": "ref2va",
        "template": "local_u32_1080p.api.json",
        "steps": 11,
        "sampler": "euler",
        "scheduler": "simple",
        "fps": 24,
        "default_duration_sec": 5,
        "uses_speed_slider": False,
        "max_refs": 4,
        "presets": {"16:9": (1920, 1088), "9:16": (1088, 1920)},
        "summary": "H3 Hybrid b25-49 INT8 + U32 SelfLift + VAEDecodeTiled (16GB显存防OOM)",
    },
    "fl2va_8step": {
        "id": "fl2va_8step",
        "label": "首帧锁死分支 (FL2VA 8步 I2VA)",
        "backend": "local",
        "mode": "i2va",
        "template": "fl2va_8step.api.json",
        "steps": 8,
        "sampler": "euler",
        "scheduler": "simple",
        "fps": 24,
        "default_duration_sec": 8,
        "uses_speed_slider": False,
        "max_refs": 1,
        "presets": {"16:9": (1344, 768), "9:16": (768, 1344)},
        "summary": "minimax_h3_fl2va_pruned_int8 + fl2v_turbo_8step(1.0) + SigmaShift(12/3)",
    },
    "relayvsr_2k": {
        "id": "relayvsr_2k",
        "label": "2K 超分分支 (RelayVSR x2 -> Lanczos 2K 保音轨)",
        "backend": "local",
        "mode": "upscale",
        "template": "relayvsr_1080p_to_2k.api.json",
        "steps": 1,
        "sampler": "euler",
        "scheduler": "simple",
        "fps": 24,
        "uses_speed_slider": False,
        "max_refs": 0,
        "presets": {"16:9": (2560, 1440), "9:16": (1440, 2560)},
        "summary": "RelayVSR x2 INT8 + Flash VAE x2 + Lanczos 2K (原音轨直通)",
    },
}


class CompileError(ValueError):
    """Raised when a Shot Spec violates hard production constraints."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def load_engine_config() -> dict[str, Any]:
    path = CONFIG_PATH if CONFIG_PATH.is_file() else EXAMPLE_CONFIG_PATH
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _normalize_presets(raw_presets: Any) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    if not isinstance(raw_presets, dict):
        return out
    for key, val in raw_presets.items():
        if isinstance(val, (list, tuple)) and len(val) == 2:
            out[str(key)] = (int(val[0]), int(val[1]))
        elif isinstance(val, str) and "x" in val.lower():
            parts = val.lower().split("x", 1)
            out[str(key)] = (int(parts[0].strip()), int(parts[1].strip()))
    return out


def load_profiles(profiles_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load built-in PROFILES merged with valid *.profile.json manifests."""
    profiles: dict[str, dict[str, Any]] = {k: copy.deepcopy(v) for k, v in PROFILES.items()}
    target_dir = profiles_dir or PROFILES_DIR
    if not target_dir.is_dir():
        return profiles

    for manifest_path in sorted(target_dir.glob("*.profile.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        pid = str(data.get("id") or manifest_path.name.removesuffix(".profile.json")).strip()
        tpl = str(data.get("template") or "").strip()
        if not pid or not tpl:
            continue
        tpl_path = (target_dir / tpl).resolve()
        try:
            tpl_path.relative_to(target_dir.resolve())
        except ValueError:
            continue
        if not tpl_path.is_file():
            continue

        merged = copy.deepcopy(profiles.get(pid, {}))
        merged.update(data)
        merged["id"] = pid
        merged["template"] = tpl
        merged["presets"] = _normalize_presets(merged.get("presets"))
        profiles[pid] = merged
    return profiles


def _derive_slots(mode: str, max_refs: int) -> list[dict[str, Any]]:
    image_labels = {
        "image_edit": ("待编辑主图 (<Picture 1>)", "输入待编辑主图"),
        "i2i": ("待精修 / 转译原图", "输入待质感精修或艺术化重绘的图片"),
        "styleref": ("画风参考底图 (<Picture 1>)", "锁定画风、色调与笔触的参考图"),
    }
    if mode in image_labels:
        label, description = image_labels[mode]
        slots = [{
            "key": "image1", "label": label, "mediaType": "image",
            "required": True, "maxCount": 1, "description": description,
        }]
        for idx in range(2, max_refs + 1):
            slots.append({
                "key": f"image{idx}", "label": f"参考图 {idx} (<Picture {idx}>)",
                "mediaType": "image", "required": False, "maxCount": 1,
                "description": "可选辅助参考图",
            })
        return slots
    if mode == "ref2va":
        count = max(1, max_refs or 4)
        slots: list[dict[str, Any]] = [
            {
                "key": "image1",
                "label": "主参考图/角色图",
                "mediaType": "image",
                "required": True,
                "maxCount": 1,
                "description": "主参考图/角色图（必填）",
            }
        ]
        for idx in range(2, count + 1):
            slots.append({
                "key": f"image{idx}",
                "label": f"参考图 {idx}",
                "mediaType": "image",
                "required": False,
                "maxCount": 1,
                "description": "可选辅助参考图",
            })
        return slots
    if mode == "i2va":
        return [
            {
                "key": "first_frame",
                "label": "首帧锁定图",
                "mediaType": "image",
                "required": True,
                "maxCount": 1,
                "description": "锁定视频首帧画面（必填）",
            }
        ]
    if mode == "upscale":
        return [
            {
                "key": "input_video",
                "label": "待超分输入视频",
                "mediaType": "video",
                "required": True,
                "maxCount": 1,
                "description": "待超分到 2K 的输入视频文件（必填）",
            }
        ]
    return []


def _derive_params(
    profile: dict[str, Any],
    kind: str,
    mode: str,
    presets: dict[str, tuple[int, int]],
    default_duration_sec: int | float | None,
    default_upscale_2k: bool,
) -> list[dict[str, Any]]:
    aspect_options = list(presets.keys()) or ["16:9"]
    default_aspect = _default_aspect(profile, kind)
    params: list[dict[str, Any]] = [
        {
            "key": "aspect",
            "label": "画幅比例",
            "type": "select",
            "options": aspect_options,
            "default": default_aspect,
        }
    ]
    if mode == "i2i" and aspect_options == ["follow_ref"]:
        params.clear()
    if kind == "video":
        params.append({
            "key": "duration_sec",
            "label": "时长（秒）",
            "type": "number",
            "min": 2,
            "max": 15,
            "step": 1,
            "default": default_duration_sec if default_duration_sec is not None else 8,
        })
    params.append({
        "key": "seed",
        "label": "随机种子",
        "type": "number",
        "min": 0,
        "max": 2147483647,
        "step": 1,
        "default": 2026112201,
    })
    if mode == "ref2va":
        params.append({
            "key": "ref_image_size",
            "label": "参考图尺寸模式",
            "type": "select",
            "options": ["match", "original"],
            "default": "match",
        })
    if default_upscale_2k or "default_upscale_2k" in profile:
        params.append({
            "key": "upscale_2k",
            "label": "顺手 2K 超分",
            "type": "boolean",
            "default": default_upscale_2k,
        })
    params.append({
        "key": "steps",
        "label": "采样步数",
        "type": "number",
        "default": int(profile.get("steps", 8)),
        "locked": True,
    })
    params.append({
        "key": "sampler",
        "label": "采样器",
        "type": "text",
        "default": str(profile.get("sampler", "euler")),
        "locked": True,
    })
    return params


def _derive_hints(kind: str, fps: int, uses_speed_slider: bool) -> dict[str, Any]:
    forbidden = list(FORBIDDEN_SPEED_SLIDER_PHRASES) if kind == "video" and uses_speed_slider else []
    if kind == "video":
        return {
            "forbiddenPhrases": forbidden,
            "frameGrid": "17k+5",
            "fps": fps,
            "minFrames": 39,
            "maxFrames": 362,
            "promptLanguage": "zh",
        }
    return {
        "forbiddenPhrases": forbidden,
        "frameGrid": None,
        "fps": fps,
        "promptLanguage": "en" if kind == "image" else "any",
    }


def build_profile_schema(profile: dict[str, Any]) -> dict[str, Any]:
    """Build complete declarative profile schema, deriving missing fields automatically."""
    mode = str(profile.get("mode") or "ref2va")
    kind = _profile_kind(profile)
    fps = int(profile.get("fps", 24))
    uses_speed_slider = bool(profile.get("uses_speed_slider", False))
    default_max_refs = DEFAULT_MAX_REFS.get(mode, 0)
    max_refs = int(profile["max_refs"]) if profile.get("max_refs") is not None else default_max_refs
    default_duration_sec = (
        profile["default_duration_sec"]
        if "default_duration_sec" in profile
        else (None if kind != "video" else 8)
    )
    default_upscale_2k = bool(profile.get("default_upscale_2k", False))
    presets_norm = _normalize_presets(profile.get("presets"))

    slots = (
        copy.deepcopy(profile["slots"])
        if profile.get("slots") is not None
        else _derive_slots(mode, max_refs)
    )
    params = (
        copy.deepcopy(profile["params"])
        if profile.get("params") is not None
        else _derive_params(profile, kind, mode, presets_norm, default_duration_sec, default_upscale_2k)
    )
    hints = (
        copy.deepcopy(profile["hints"])
        if profile.get("hints") is not None
        else _derive_hints(kind, fps, uses_speed_slider)
    )

    return {
        "id": profile["id"],
        "label": profile["label"],
        "backend": profile["backend"],
        "mode": mode,
        "kind": kind,
        "steps": int(profile.get("steps", 8)),
        "sampler": str(profile.get("sampler", "euler")),
        "fps": fps,
        "uses_speed_slider": uses_speed_slider,
        "max_refs": max_refs,
        "default_duration_sec": default_duration_sec,
        "default_upscale_2k": default_upscale_2k,
        "presets": {k: f"{v[0]}x{v[1]}" for k, v in presets_norm.items()},
        "summary": str(profile.get("summary") or ""),
        "slots": slots,
        "params": params,
        "hints": hints,
    }


def list_profiles(profiles_dir: Path | None = None) -> list[dict[str, Any]]:
    return [build_profile_schema(p) for p in load_profiles(profiles_dir).values()]


def snap_frames(duration_sec: float | None = None, frames: int | None = None, fps: int = 24) -> tuple[int, float]:
    """Snap target duration/frames to the MiniMax H3 17*k+5 frame grid."""
    if frames is not None:
        if isinstance(frames, bool):
            raise CompileError(["frames 必须是整数"])
        try:
            if isinstance(frames, float):
                if not math.isfinite(frames) or not frames.is_integer():
                    raise CompileError(["frames 必须是整数"])
            raw = int(frames)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CompileError([f"frames 必须是整数，当前为 {frames!r}"]) from exc
    elif duration_sec is not None:
        if isinstance(duration_sec, bool):
            raise CompileError(["duration_sec 必须是数字"])
        try:
            dur = float(duration_sec)
        except (TypeError, ValueError) as exc:
            raise CompileError([f"duration_sec 必须是数字，当前为 {duration_sec!r}"]) from exc
        if not math.isfinite(dur) or dur <= 0:
            raise CompileError([f"duration_sec 必须是大于 0 的有限数字，当前为 {duration_sec!r}"])
        scaled = dur * fps
        if not math.isfinite(scaled):
            raise CompileError([f"duration_sec 超出可计算范围，当前为 {duration_sec!r}"])
        raw = int(round(scaled))
    else:
        raw = 192
    # Allowed k values: 2..21 -> 39..362 frames
    clamped_raw = max(39, min(362, raw))
    k = max(2, min(21, int(round((clamped_raw - 5) / 17.0))))
    snapped = 17 * k + 5
    return snapped, round(snapped / float(fps), 2)


def _profile_kind(profile: dict[str, Any]) -> str:
    mode = profile.get("mode")
    default = "image" if mode in (*IMAGE_MODES, "image") else "video"
    return str(profile.get("kind") or ("upscale" if mode == "upscale" else default))


def _default_aspect(profile: dict[str, Any], kind: str) -> str:
    presets = _normalize_presets(profile.get("presets"))
    if kind == "image":
        for param in profile.get("params") or []:
            if param["key"] == "aspect" and param.get("default") in presets:
                return param["default"]
        return next(iter(presets), "16:9")
    return "16:9" if "16:9" in presets else next(iter(presets), "16:9")


def resolve_dimensions(
    profile: dict[str, Any],
    aspect: str | None = None,
    width: int | None = None,
    height: int | None = None,
) -> tuple[int, int]:
    kind = _profile_kind(profile)
    if (width is None) != (height is None) and kind == "image":
        raise CompileError(["自定义分辨率需要同时提供 width 和 height"])
    if width is not None and height is not None:
        try:
            w, h = int(width), int(height)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CompileError(["自定义分辨率必须使用整数"]) from exc
        grid = 16 if kind == "image" else 32
        if any(isinstance(v, float) and not v.is_integer() for v in (width, height)):
            raise CompileError(["自定义分辨率必须使用整数"])
        if w % grid != 0 or h % grid != 0:
            raise CompileError([f"自定义分辨率必须是 {grid} 的倍数，当前为 {w}x{h}"])
        if w < 256 or h < 256 or w > 4096 or h > 4096:
            raise CompileError([f"自定义分辨率越界: {w}x{h}"])
        return w, h
    presets = _normalize_presets(profile.get("presets"))
    key = (aspect or (_default_aspect(profile, kind) if kind == "image" else "16:9")).strip()
    if key not in presets:
        raise CompileError([f"profile '{profile['id']}' 不支持画幅 '{key}'，可选: {list(presets.keys())}"])
    return presets[key]


def _existing_file(raw_path: str) -> Path | None:
    if "\x00" in raw_path:
        return None
    try:
        p = Path(raw_path)
        return p if p.is_file() else None
    except (OSError, ValueError):
        return None


def _sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _normalize_refs(refs: Any) -> list[tuple[str, str]]:
    """Normalize refs dict/list into ordered [(slot_name, path_str), ...]."""
    if not refs:
        return []
    if isinstance(refs, list):
        return [(f"image{i + 1}", str(p)) for i, p in enumerate(refs) if p]
    if isinstance(refs, dict):
        ordered_keys = ["first_frame", "image1", "image2", "image3", "image4"]
        items: list[tuple[str, str]] = []
        seen = set()
        for k in ordered_keys:
            if k in refs and refs[k]:
                items.append((k, str(refs[k])))
                seen.add(k)
        for k, v in refs.items():
            if k not in seen and v:
                items.append((k, str(v)))
        return items
    return []


def _sanitize_token(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", s.strip()) or "shot"


def _inject_t2v_inputs(graph: dict[str, Any], prompt_exec: str, width: int, height: int, frames: int) -> None:
    if "20" in graph and isinstance(graph["20"], dict) and isinstance(graph["20"].get("inputs"), dict):
        node20_inputs = graph["20"]["inputs"]
        node20_inputs["prompt"] = prompt_exec
        node20_inputs["width"] = width
        node20_inputs["height"] = height
        node20_inputs["length"] = frames
        return
    for node in graph.values():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        inputs = node["inputs"]
        if "prompt" in inputs:
            inputs["prompt"] = prompt_exec
        elif inputs.get("text") == "__PROMPT__":
            inputs["text"] = prompt_exec
        if "width" in inputs and "height" in inputs:
            inputs["width"] = width
            inputs["height"] = height
            if "length" in inputs:
                inputs["length"] = frames


def _inject_seed(graph: dict[str, Any], seed: int) -> None:
    if "24" in graph and graph["24"].get("class_type") == "RandomNoise":
        graph["24"]["inputs"]["noise_seed"] = seed
        return
    if "26" in graph and graph["26"].get("class_type") == "KiSelfLiftH3Sampler":
        graph["26"]["inputs"]["seed"] = seed
        return
    for node in graph.values():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        ct = node.get("class_type")
        if ct == "RandomNoise" and "noise_seed" in node["inputs"]:
            node["inputs"]["noise_seed"] = seed
        elif ct in ("KSampler", "KSamplerAdvanced", "KiSelfLiftH3Sampler") and "seed" in node["inputs"]:
            node["inputs"]["seed"] = seed


def _image_number(
    spec: dict[str, Any], key: str, default: float, minimum: float, maximum: float,
    errors: list[str],
) -> float:
    value = spec.get(key, default)
    if type(value) in (int, float) and minimum <= value <= maximum:
        return float(value)
    errors.append(f"{key} 必须在 {minimum} 到 {maximum} 之间")
    return default


def _profile_choice(
    spec: dict[str, Any], param: dict[str, Any], fallback: str, errors: list[str],
) -> str:
    key = param["key"]
    value = spec.get(key, param.get("default", fallback))
    options = param.get("options", param.get("enum"))
    if options is not None and value not in options:
        errors.append(f"{key} 不支持 {value!r}，可选: {options}")
        return fallback
    return value


def _apply_unet_model(
    graph: dict[str, Any], spec: dict[str, Any], param: dict[str, Any], errors: list[str],
) -> None:
    for node in graph.values():
        if node["class_type"] == "UNETLoader":
            inputs = node["inputs"]
            inputs["unet_name"] = _profile_choice(spec, param, inputs["unet_name"], errors)
            return
    errors.append("profile 声明了 unet_model，但模板缺少 UNETLoader")


def _apply_model_lora(
    graph: dict[str, Any], node_id: str, spec: dict[str, Any],
    strength_key: str, errors: list[str], name: str | None,
) -> None:
    inputs = graph[node_id]["inputs"]
    if name not in (None, "", "none"):
        strength = _image_number(spec, strength_key, inputs["strength_model"], 0, 1.2, errors)
        if strength != 0:
            inputs.update(lora_name=name, strength_model=strength)
            return

    upstream = graph.pop(node_id)["inputs"]["model"]
    for node in graph.values():
        for key, value in node["inputs"].items():
            if value == [node_id, 0]:
                node["inputs"][key] = upstream.copy()


def compile_shot(spec: dict[str, Any], profiles_dir: Path | None = None) -> dict[str, Any]:
    """Validate and compile a single Shot Spec into an executable ComfyUI graph."""
    errors: list[str] = []
    warnings: list[str] = []

    target_dir = profiles_dir or PROFILES_DIR
    profiles = load_profiles(target_dir)

    project_id = str(spec.get("project_id") or "").strip()
    shot_id = str(spec.get("shot_id") or "").strip()
    profile_id = str(spec.get("profile") or "local_cobijada_768p").strip()

    if not project_id:
        errors.append("缺少必填字段: project_id")
    if not shot_id:
        errors.append("缺少必填字段: shot_id")
    if profile_id not in profiles:
        errors.append(f"未知 profile '{profile_id}'，可选: {list(profiles.keys())}")
    if errors:
        raise CompileError(errors)

    profile = profiles[profile_id]
    template_path = target_dir / profile["template"]
    if not template_path.exists():
        raise CompileError([f"引擎模板缺失: {template_path}"])
    graph: dict[str, Any] = copy.deepcopy(json.loads(template_path.read_text(encoding="utf-8-sig")))

    backend = str(spec.get("backend") or profile["backend"]).strip().lower()
    if backend not in ("local", "cloud"):
        errors.append(f"不支持的 backend '{backend}'，可选: local / cloud")

    cfg_defaults = load_engine_config() if CONFIG_PATH.is_file() else {}
    raw_provider = spec.get("cloud_provider")
    if raw_provider is None or str(raw_provider).strip() == "":
        cloud_provider = str(cfg_defaults.get("cloud_default_provider") or "autodl").strip().lower()
    else:
        cloud_provider = str(raw_provider).strip().lower()
    if cloud_provider not in ("autodl", "colab"):
        errors.append(f"不支持的 cloud_provider '{cloud_provider}'，可选: autodl / colab")
    cloud_release_after = bool(spec.get("cloud_release_after", True))
    cloud_instance = str(spec.get("cloud_instance") or "").strip()

    output_dir = str(spec.get("output_dir") or "").strip()
    resolved_output_dir = ""
    if not output_dir:
        errors.append("缺少必填字段: output_dir（成片落盘目录）")
    elif "\x00" in output_dir:
        errors.append("output_dir 路径无效: 包含非法空字符")
    else:
        try:
            resolved_output_dir = str(Path(output_dir).resolve())
        except (OSError, ValueError):
            errors.append(f"output_dir 路径无效: {output_dir!r}")

    raw_seed = spec.get("seed")
    if raw_seed is None:
        seed = 2026112201
    elif isinstance(raw_seed, bool) or (isinstance(raw_seed, float) and (not math.isfinite(raw_seed) or not raw_seed.is_integer())):
        errors.append(f"seed 必须是非负整数，当前为 {raw_seed!r}")
        seed = 2026112201
    else:
        try:
            seed = int(raw_seed)
        except (TypeError, ValueError, OverflowError):
            errors.append(f"seed 必须是非负整数，当前为 {raw_seed!r}")
            seed = 2026112201
        else:
            if seed < 0:
                errors.append(f"seed 必须是非负整数，当前为 {raw_seed!r}")
    kind = _profile_kind(profile)
    if kind == "image" and backend != "local":
        errors.append("图片工作流只支持 local backend")
    default_aspect = _default_aspect(profile, kind) if kind == "image" else "16:9"
    aspect = str(spec.get("aspect") or default_aspect).strip()
    try:
        width, height = resolve_dimensions(profile, aspect=aspect, width=spec.get("width"), height=spec.get("height"))
    except CompileError as e:
        errors.extend(e.errors)
        width, height = 1344, 768

    mode = profile["mode"]
    fps = int(profile.get("fps", 24))
    max_refs = int(profile.get("max_refs", DEFAULT_MAX_REFS.get(mode, 0)))
    steps = int(profile.get("steps", 8))
    input_files: list[dict[str, Any]] = []
    prompt_zh = str(spec.get("prompt_zh") or "").strip()
    prompt_exec = str(spec.get("prompt_exec") or prompt_zh).strip()
    frames = None
    actual_sec = None

    if mode in ("ref2va", "i2va", "t2v"):
        if not prompt_zh:
            errors.append("缺少必填字段: prompt_zh（完整中文拍摄提示词）")
        if profile.get("uses_speed_slider"):
            lower_all = f"{prompt_zh}\n{prompt_exec}".lower()
            hit = [w for w in FORBIDDEN_SPEED_SLIDER_PHRASES if w in lower_all]
            if hit:
                errors.append(f"profile '{profile_id}' 启用了 speed_slider_1.1，严禁出现慢动作词: {hit}")

        try:
            frames, actual_sec = snap_frames(
                duration_sec=spec.get("duration_sec", profile.get("default_duration_sec", 8)),
                frames=spec.get("frames"),
                fps=fps,
            )
            if spec.get("frames") is None and spec.get("duration_sec") is not None:
                req_sec = float(spec["duration_sec"])
                if abs(actual_sec - req_sec) > 0.35:
                    warnings.append(f"请求时长 {req_sec}s 已按 17k+5 网格对齐到 {frames} 帧 ({actual_sec}s @ {fps}fps)")
        except CompileError as exc:
            errors.extend(exc.errors)
            frames, actual_sec = 192, round(192 / float(fps), 2)

        norm_refs = _normalize_refs(spec.get("refs"))
        if mode == "ref2va":
            if not norm_refs:
                errors.append("ref2va 模式至少需要 1 张参考图 (refs.image1)")
            if len(norm_refs) > max_refs:
                errors.append(f"ref2va 最多绑定 {max_refs} 张互斥参考图，当前提供了 {len(norm_refs)} 张")
            for idx, (slot, raw_p) in enumerate(norm_refs[:4]):
                p = _existing_file(raw_p)
                if p is None:
                    errors.append(f"参考图 {slot} 不存在: {raw_p}")
                elif p.suffix.lower() not in VALID_IMAGE_EXTS:
                    errors.append(f"参考图 {slot} 格式不支持 ({p.suffix}): {raw_p}")
                else:
                    file_hash = _sha256_short(p)
                    stage_name = f"h3_stage/{_sanitize_token(project_id)}_{_sanitize_token(shot_id)}_{idx}_{file_hash}{p.suffix.lower()}"
                    node_id = str(40 + idx)
                    graph[node_id]["inputs"]["image"] = stage_name
                    input_files.append({
                        "slot": f"图{idx + 1} ({slot})",
                        "node_id": node_id,
                        "source_path": str(p.resolve()),
                        "stage_name": stage_name,
                        "sha256": file_hash,
                        "size_bytes": p.stat().st_size,
                    })
            # Prune unused ref image slots & LoadImage nodes cleanly
            node20_inputs = graph["20"]["inputs"]
            for unused_idx in range(len(norm_refs), 4):
                node20_inputs.pop(f"ref_images.ref_image_{unused_idx}", None)
                graph.pop(str(40 + unused_idx), None)
            node20_inputs["prompt"] = prompt_exec
            node20_inputs["width"] = width
            node20_inputs["height"] = height
            node20_inputs["length"] = frames
            node20_inputs["ref_image_size"] = str(spec.get("ref_image_size") or "match")

        elif mode == "i2va":
            if not norm_refs:
                errors.append(f"{profile_id} 模式必须提供首帧图 (refs.first_frame 或 refs.image1)")
            else:
                slot, raw_p = norm_refs[0]
                p = _existing_file(raw_p)
                if p is None:
                    errors.append(f"首帧图 {slot} 不存在: {raw_p}")
                elif p.suffix.lower() not in VALID_IMAGE_EXTS:
                    errors.append(f"首帧图格式不支持 ({p.suffix}): {raw_p}")
                else:
                    file_hash = _sha256_short(p)
                    stage_name = f"h3_stage/{_sanitize_token(project_id)}_{_sanitize_token(shot_id)}_ff_{file_hash}{p.suffix.lower()}"
                    graph["40"]["inputs"]["image"] = stage_name
                    input_files.append({
                        "slot": f"首帧 ({slot})",
                        "node_id": "40",
                        "source_path": str(p.resolve()),
                        "stage_name": stage_name,
                        "sha256": file_hash,
                        "size_bytes": p.stat().st_size,
                    })
            graph["20"]["inputs"]["prompt"] = prompt_exec
            graph["20"]["inputs"]["width"] = width
            graph["20"]["inputs"]["height"] = height
            graph["20"]["inputs"]["length"] = frames
            if profile_id == "fl2va_anime2d_768p":
                for node_id, key in (("12b", "anime_strength"), ("12c", "wushu_strength")):
                    _apply_model_lora(graph, node_id, spec, key, errors, graph[node_id]["inputs"]["lora_name"])

        elif mode == "t2v":
            _inject_t2v_inputs(graph, prompt_exec, width, height, frames)

        _inject_seed(graph, seed)

    elif mode in IMAGE_MODES:
        prompt_exec = prompt_exec or prompt_zh
        prompt_zh = prompt_zh or prompt_exec
        if not prompt_exec:
            errors.append("图片工作流必须提供 prompt_exec 或 prompt_zh")

        if mode in ("t2i", "i2i") and spec.get("steps") is not None:
            value = spec["steps"]
            if type(value) is int and 1 <= value <= 50:
                steps = value
            else:
                errors.append("steps 必须是 1 到 50 之间的整数")

        norm_refs = _normalize_refs(spec.get("refs"))
        if mode == "image_edit":
            if not norm_refs or norm_refs[0][0] != "image1":
                errors.append("image_edit 必须提供待编辑主图 (refs.image1)")
            if len(norm_refs) > max_refs:
                errors.append(f"image_edit 最多绑定 {max_refs} 张图片")
            conditioning = graph["32"]["inputs"]
            conditioning.update(prompt=prompt_exec, width=width, height=height)
            ref_nodes = []
            for idx in range(5):
                node_id = str(40 + idx)
                key = f"images.image_{idx + 1}"
                if idx < len(norm_refs):
                    conditioning[key] = [node_id, 0]
                    ref_nodes.append(node_id)
                else:
                    conditioning.pop(key, None)
                    graph.pop(node_id, None)
        elif mode == "i2i":
            if not norm_refs:
                norm_refs = _normalize_refs({key: spec.get(key) for key in ("image1", "first_frame")})
            if len(norm_refs) != 1 or norm_refs[0][0] not in ("image1", "first_frame"):
                errors.append(f"{mode} 必须提供一张图片 (image1 或 first_frame)")
            ref_nodes = ["5"]
        elif mode == "styleref":
            if not norm_refs:
                norm_refs = _normalize_refs({key: spec.get(key) for key in ("image1", "first_frame", "image2")})
            if not norm_refs or norm_refs[0][0] not in ("image1", "first_frame"):
                errors.append("styleref 必须提供画风参考图 (image1 或 first_frame)")
            if len(norm_refs) > max_refs:
                errors.append(f"styleref 最多绑定 {max_refs} 张参考图")
            ref_nodes = ["6"]
            conditioning = graph["7"]["inputs"]
            if len(norm_refs) == 2 and max_refs >= 2 and norm_refs[1][0] == "image2":
                ref_nodes.append("18")
                conditioning["image2"] = ["18", 0]
            else:
                if len(norm_refs) == 2 and norm_refs[1][0] != "image2":
                    errors.append("styleref 第二张参考图必须使用 image2")
                conditioning.pop("image2", None)
                graph.pop("18", None)
        else:
            ref_nodes = []

        for (slot, raw_p), node_id in zip(norm_refs, ref_nodes):
            p = _existing_file(raw_p)
            if p is None:
                errors.append(f"参考图 {slot} 不存在: {raw_p}")
                continue
            if p.suffix.lower() not in VALID_IMAGE_EXTS:
                errors.append(f"参考图 {slot} 格式不支持 ({p.suffix}): {raw_p}")
                continue
            file_hash = _sha256_short(p)
            stage_name = f"h3_stage/{_sanitize_token(project_id)}_{_sanitize_token(shot_id)}_{node_id}_{file_hash}{p.suffix.lower()}"
            graph[node_id]["inputs"]["image"] = stage_name
            input_files.append({
                "slot": slot,
                "node_id": node_id,
                "source_path": str(p.resolve()),
                "stage_name": stage_name,
                "sha256": file_hash,
                "size_bytes": p.stat().st_size,
            })

        params = {param["key"]: param for param in profile.get("params") or []}
        if mode in ("t2i", "i2i", "styleref") and "unet_model" in params:
            _apply_unet_model(graph, spec, params["unet_model"], errors)

        if mode == "t2i":
            if profile_id == "krea2_character_fourview":
                _apply_model_lora(graph, "2", spec, "fourview_strength", errors, graph["2"]["inputs"]["lora_name"])
            if profile_id in ("krea2_t2i", "krea2_character_fourview"):
                name = _profile_choice(spec, params["style_lora"], "none", errors)
                _apply_model_lora(graph, "12", spec, "lora_strength", errors, name)
            if profile_id == "moss_image_anime_t2i":
                _apply_model_lora(graph, "12", spec, "lora_strength", errors, graph["12"]["inputs"]["lora_name"])
            for node in graph.values():
                inputs = node["inputs"]
                ct = node["class_type"]
                if ct == "MiniMaxH3ImageConditioning":
                    inputs.update(prompt=prompt_exec, width=width, height=height)
                elif ct == "CLIPTextEncode" and inputs.get("text") == "__PROMPT__":
                    inputs["text"] = prompt_exec
                elif ct in ("EmptyFlux2LatentImage", "EmptyLatentImage", "ModelSamplingFlux"):
                    inputs.update(width=width, height=height)
                elif ct in ("KSampler", "BasicScheduler") and spec.get("steps") is not None:
                    inputs["steps"] = steps
        elif mode == "i2i":
            graph["6"]["inputs"]["text"] = prompt_exec
            sampler = graph["9"]["inputs"]
            sampler["steps"] = steps
            sampler["denoise"] = _image_number(spec, "denoise", sampler["denoise"], 0.05, 1.0, errors)
            name = spec.get("style_lora", graph["2"]["inputs"]["lora_name"])
            _apply_model_lora(graph, "2", spec, "lora_strength", errors, name)
        elif mode == "styleref":
            graph["7"]["inputs"]["prompt"] = prompt_exec
            for node_id in ("3", "14"):
                graph[node_id]["inputs"].update(width=width, height=height)
            if "lora_strength" in params:
                _apply_model_lora(graph, "2", spec, "lora_strength", errors, graph["2"]["inputs"]["lora_name"])
        _inject_seed(graph, seed)

    elif mode == "upscale":
        raw_v = str(spec.get("input_video") or "").strip()
        if not raw_v:
            errors.append("relayvsr_2k 模式必须提供 input_video 路径")
        else:
            vp = _existing_file(raw_v)
            if vp is None:
                errors.append(f"输入视频不存在: {raw_v}")
            elif vp.suffix.lower() not in VALID_VIDEO_EXTS:
                errors.append(f"输入视频格式不支持 ({vp.suffix}): {raw_v}")
            else:
                vhash = _sha256_short(vp)
                stage_name = f"h3_stage/{_sanitize_token(project_id)}_{_sanitize_token(shot_id)}_{vhash}{vp.suffix.lower()}"
                graph["1"]["inputs"]["file"] = stage_name
                input_files.append({
                    "slot": "输入视频",
                    "node_id": "1",
                    "source_path": str(vp.resolve()),
                    "stage_name": stage_name,
                    "sha256": vhash,
                    "size_bytes": vp.stat().st_size,
                })
        graph["12"]["inputs"]["width"] = width
        graph["12"]["inputs"]["height"] = height
        graph["7"]["inputs"]["noise_seed"] = seed

    if errors:
        raise CompileError(errors)

    out_prefix = f"h3_engine/{_sanitize_token(project_id)}/{_sanitize_token(shot_id)}"
    for node in graph.values():
        if isinstance(node, dict) and node.get("class_type") in ("SaveVideo", "SaveImage"):
            node["inputs"]["filename_prefix"] = out_prefix

    upscale_2k = bool(spec.get("upscale_2k", profile.get("default_upscale_2k", False)))
    compile_hash = hashlib.sha256(
        json.dumps(graph, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]

    return {
        "project_id": project_id,
        "shot_id": shot_id,
        "profile": profile_id,
        "profile_label": profile["label"],
        "backend": backend,
        "mode": mode,
        "media_type": "image" if kind == "image" else "video",
        "aspect": aspect,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frames,
        "actual_duration_sec": actual_sec,
        "steps": steps,
        "sampler": str(profile.get("sampler", "euler")),
        "seed": seed,
        "upscale_2k": upscale_2k,
        "cloud_provider": cloud_provider,
        "cloud_release_after": cloud_release_after,
        "cloud_instance": cloud_instance,
        "cloud_gpu": str(spec.get("cloud_gpu") or "A100"),
        "cloud_account": str(spec.get("cloud_account") or "head1"),
        "prompt_zh": prompt_zh,
        "prompt_exec": prompt_exec,
        "output_dir": resolved_output_dir,
        "output_prefix": out_prefix,
        "input_files": input_files,
        "warnings": warnings,
        "compile_hash": compile_hash,
        "graph": graph,
    }


def compile_batch(payload: dict[str, Any], profiles_dir: Path | None = None) -> dict[str, Any]:
    """Compile either a single Shot Spec dict or a batch dict with `shots: [...]`."""
    if not isinstance(payload, dict):
        raise CompileError(["Shot Spec 必须是 JSON 对象"])
    if "shots" in payload:
        if not isinstance(payload["shots"], list):
            raise CompileError(["shots 必须是列表"])
        raw_shots = payload["shots"]
        title = str(payload.get("title") or payload.get("project_id") or "未命名批次")
        base_project = payload.get("project_id")
        base_output = payload.get("output_dir")
    else:
        raw_shots = [payload]
        title = str(payload.get("title") or f"{payload.get('project_id', '')}/{payload.get('shot_id', '')}")
        base_project = None
        base_output = None

    if not raw_shots:
        raise CompileError(["批次中至少需要 1 个镜头 (shots 不能为空)"])

    compiled: list[dict[str, Any]] = []
    all_errors: list[str] = []
    for idx, item in enumerate(raw_shots, 1):
        if not isinstance(item, dict):
            all_errors.append(f"[#{idx}] 镜头配置必须是 JSON 对象")
            continue
        merged = dict(item)
        if base_project and not merged.get("project_id"):
            merged["project_id"] = base_project
        if base_output and not merged.get("output_dir"):
            merged["output_dir"] = base_output
        try:
            compiled.append(compile_shot(merged, profiles_dir=profiles_dir))
        except CompileError as exc:
            sid = merged.get("shot_id") or f"#{idx}"
            for e in exc.errors:
                all_errors.append(f"[{sid}] {e}")

    if all_errors:
        raise CompileError(all_errors)

    project_id = compiled[0]["project_id"]
    return {
        "project_id": project_id,
        "title": title,
        "shot_count": len(compiled),
        "shots": compiled,
    }
