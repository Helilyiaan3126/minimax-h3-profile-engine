#!/usr/bin/env bash
# Idempotent MiniMax H3 (U32 SelfLift 1080P + RelayVSR 2K / Cobijada 768P / FL2VA) ComfyUI bootstrap for Linux GPU runtimes.
# Uses standard open-source cloud stack: uv (fast pip) + HF Xet/hf_transfer parallel download + declarative custom_nodes.
# Usage:
#   bash colab_h3_bootstrap.sh [--profile u32-1080p-2k|cobijada-ref2va|cobijada-both|fl2va-8step] \
#                              [--sage-policy probe-then-bypass|bypass|require] \
#                              [--stage-dir /content/.obj004_stage] \
#                              [--port 8188]
set -euo pipefail

PROFILE="u32-1080p-2k"
SAGE_POLICY="probe-then-bypass"
STAGE_DIR="/content/.obj004_stage"
PORT="8188"
COMFY_DIR="/content/ComfyUI"
MANIFEST_OUT="/content/h3_runtime_manifest.json"
LEGACY_BRANCH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)     PROFILE="$2"; shift 2 ;;
    --sage-policy) SAGE_POLICY="$2"; shift 2 ;;
    --stage-dir)   STAGE_DIR="$2"; shift 2 ;;
    --port)        PORT="$2"; shift 2 ;;
    --preset)      shift 2 ;;
    --branch)      LEGACY_BRANCH="$2"; shift 2 ;;
    --te)          shift 2 ;;
    *) echo "[h3-bootstrap] Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -n "${LEGACY_BRANCH}" ]]; then
  case "${LEGACY_BRANCH}" in
    ref2va) PROFILE="cobijada-ref2va" ;;
    fl2va)  PROFILE="fl2va-8step" ;;
    both)   PROFILE="cobijada-both" ;;
    u32)    PROFILE="u32-1080p-2k" ;;
    *) echo "[h3-bootstrap] Unsupported legacy --branch: ${LEGACY_BRANCH}" >&2; exit 2 ;;
  esac
fi

echo "[h3-bootstrap] STEP 1/7 GPU & Disk Preflight | profile=${PROFILE} sage_policy=${SAGE_POLICY} port=${PORT}"
if ! nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; then
  echo "[h3-bootstrap] FATAL: No working NVIDIA GPU/driver on this runtime! Aborting before downloading weights." >&2
  exit 42
fi
df -h /content | tail -n 1

echo "[h3-bootstrap] STEP 2/7 Fast package & download toolchain (uv + HF Xet + hf_transfer)"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q --upgrade uv || true
fi
pip_install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system --quiet --no-cache "$@"
  else
    python3 -m pip install -q "$@"
  fi
}
pip_install --upgrade "huggingface_hub[hf_xet]" hf_transfer

if [[ -f "${STAGE_DIR}/.hf_token" ]]; then
  export HF_TOKEN="$(tr -d '\r\n' < "${STAGE_DIR}/.hf_token")"
  rm -f "${STAGE_DIR}/.hf_token"
  echo "[h3-bootstrap] HF_TOKEN loaded (authenticated HuggingFace Hub / private repo + Xet enabled)"
fi
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "[h3-bootstrap] STEP 3/7 ComfyUI core + CUDA PyTorch guard"
if [[ ! -d "${COMFY_DIR}/.git" ]]; then
  echo "[h3-bootstrap] Cloning ComfyUI..."
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
fi
REQ_FILTERED="/tmp/comfy_reqs_no_torch.txt"
grep -Ev '^(torch|torchvision|torchaudio)([[:space:]=<>!~]|$)' "${COMFY_DIR}/requirements.txt" > "${REQ_FILTERED}"
pip_install -r "${REQ_FILTERED}"
if ! python3 -c "import torch; assert torch.cuda.is_available(), f'cuda={torch.cuda.is_available()} ver={torch.__version__}'" 2>/dev/null; then
  echo "[h3-bootstrap] Reinstalling CUDA-enabled PyTorch (cu128)..."
  pip_install --reinstall --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio
fi
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA still unavailable'; print(f'[h3-bootstrap] PyTorch {torch.__version__} CUDA {torch.version.cuda} device={torch.cuda.get_device_name(0)}')"

echo "[h3-bootstrap] STEP 4/7 Declarative custom nodes install + SageAttention 2 probe (policy=${SAGE_POLICY})"
mkdir -p "${COMFY_DIR}/custom_nodes"
SAGE_STATUS_JSON="/content/.h3_sage_probe.json"
python3 - "${COMFY_DIR}/custom_nodes" "${STAGE_DIR}" "${SAGE_POLICY}" "${SAGE_STATUS_JSON}" <<'PY'
import importlib, json, os, shutil, subprocess, sys, tarfile, torch
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

nodes_dir = Path(sys.argv[1])
stage_dir = Path(sys.argv[2])
policy = sys.argv[3]
sage_out = Path(sys.argv[4])

cfg_file = stage_dir / "cloud-baseline.json"
if not cfg_file.is_file():
    raise SystemExit(f"FATAL: Missing {cfg_file}; deploy via `python tools/colab_pool.py deploy-h3`")
cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

use_uv = shutil.which("uv") is not None
def pip_req(req_path: Path) -> None:
    cmd = (["uv", "pip", "install", "--system", "--quiet", "--no-cache", "-r", str(req_path)]
           if use_uv else [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_path)])
    subprocess.run(cmd, check=True)

# 1. Install declarative custom_nodes (git or private HF tarball)
for spec in cfg.get("custom_nodes", []):
    name = spec["name"]
    dest = nodes_dir / name
    if dest.exists():
        print(f"[h3-bootstrap] Custom node already present: {name}", flush=True)
        continue
    src = spec.get("source")
    if src == "git":
        print(f"[h3-bootstrap] Cloning custom node {name} from {spec['repo_url']} ...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", spec["repo_url"], str(dest)], check=True)
    elif src == "hf_tarball":
        print(f"[h3-bootstrap] Fetching custom node {name} from hf:{spec['repo_id']}/{spec['repo_file']} ...", flush=True)
        tgz = hf_hub_download(repo_id=spec["repo_id"], filename=spec["repo_file"], local_dir="/content/.node_cache")
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(path=nodes_dir)
    else:
        raise SystemExit(f"Unsupported custom_node source for {name}: {src}")
    req = dest / "requirements.txt"
    if spec.get("install_requirements") and req.is_file():
        pip_req(req)
    print(f"[h3-bootstrap] Installed custom node: {name}", flush=True)

# 2. Probe / install cached SageAttention 2 wheel (for Cobijada 768P compatibility; U32 1080P uses native sol-attn)
wheel_repo = os.environ.get("OBJ004_SAGE_WHEEL_REPO") or cfg.get("sage_wheel_hf_repo") or ""

def probe_sage():
    try:
        for mod in list(sys.modules):
            if mod == "sageattention" or mod.startswith("sageattention."):
                del sys.modules[mod]
        importlib.invalidate_caches()
        sa = importlib.import_module("sageattention")
        core = importlib.import_module("sageattention.core")
        archs = core.get_cuda_arch_versions()
        if not archs:
            return False, "sageattention imported but get_cuda_arch_versions() returned empty", None
        for attr in ("per_thread_int8_triton", "per_warp_int8_cuda", "per_block_int8_triton", "per_channel_fp8"):
            if not hasattr(core, attr):
                return False, f"sageattention.core missing {attr}", getattr(sa, "__version__", None)
        return True, f"ok archs={archs}", getattr(sa, "__version__", "installed")
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", None

def try_install_cached_wheel():
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    local_wdir = stage_dir / "local_wheels"
    if local_wdir.is_dir():
        cands = sorted(p for p in local_wdir.glob("*.whl") if "sageattention" in p.name.lower() and py_tag in p.name)
        if cands:
            best_local = cands[-1]
            print(f"[h3-bootstrap] Installing local_push SageAttention 2 wheel {best_local.name} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", str(best_local)], check=True)
            return f"local_wheels/{best_local.name}"
    if not wheel_repo:
        return None
    try:
        cu_tag = "cu" + (torch.version.cuda or "").replace(".", "")
        t_parts = torch.__version__.split("+")[0].split(".")
        torch_tag = f"torch{t_parts[0]}{t_parts[1]}" if len(t_parts) >= 2 else ""
        api = HfApi()
        files = [f for f in api.list_repo_files(wheel_repo) if f.endswith(".whl") and "sageattention" in f.lower()]
        if not files:
            return None
        def score(fname: str) -> int:
            return (10 if py_tag in fname else 0) + (5 if cu_tag and cu_tag in fname else 0) + (3 if torch_tag and torch_tag in fname else 0)
        best = sorted(files, key=score, reverse=True)[0]
        if py_tag not in best:
            return None
        print(f"[h3-bootstrap] Installing cached SageAttention 2 wheel {wheel_repo}/{best} ...", flush=True)
        local_whl = hf_hub_download(repo_id=wheel_repo, filename=best, local_dir="/content/.wheel_cache")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", local_whl], check=True)
        return best
    except Exception as exc:
        print(f"[h3-bootstrap] Cached wheel lookup skipped ({wheel_repo}): {exc}", flush=True)
        return None

if policy == "bypass":
    res = {"policy": policy, "runtime_ok": False, "version": None, "reason": "policy=bypass"}
else:
    ok, reason, ver = probe_sage()
    installed_whl = None
    if not ok:
        installed_whl = try_install_cached_wheel()
        if installed_whl:
            ok, reason, ver = probe_sage()
    res = {"policy": policy, "runtime_ok": ok, "version": ver, "reason": reason, "cached_wheel": installed_whl}

sage_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[h3-bootstrap] SageAttention probe result: {json.dumps(res, ensure_ascii=False)}", flush=True)
if policy == "require" and not res["runtime_ok"]:
    raise SystemExit(f"FATAL: sage_policy=require but SageAttention runtime probe failed: {res['reason']}")
PY

echo "[h3-bootstrap] STEP 5/7 Parallel HF Xet weight download & exact byte-size verification"
python3 - "${COMFY_DIR}/models" "${PROFILE}" "${STAGE_DIR}" "${MANIFEST_OUT}" "${SAGE_STATUS_JSON}" <<'PY'
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

models_dir = Path(sys.argv[1])
profile = sys.argv[2]
stage_dir = Path(sys.argv[3])
manifest_out = Path(sys.argv[4])
sage_json_path = Path(sys.argv[5])

cfg = json.loads((stage_dir / "cloud-baseline.json").read_text(encoding="utf-8"))
if profile not in cfg["profiles"]:
    raise SystemExit(f"Unsupported profile: {profile}. Available: {list(cfg['profiles'])}")

asset_keys = cfg["profiles"][profile]["assets"]
total_assets = len(asset_keys)
api = HfApi()
repo_files_cache = {}
verified = {}

def resolve_hf_path(repo_id: str, preferred: str, filename: str) -> str:
    if repo_id not in repo_files_cache:
        try:
            repo_files_cache[repo_id] = api.list_repo_files(repo_id)
        except Exception:
            repo_files_cache[repo_id] = []
    files = repo_files_cache[repo_id]
    if preferred in files:
        return preferred
    for f in files:
        if Path(f).name == filename:
            return f
    return preferred

hf_jobs = []
for idx, key in enumerate(asset_keys, 1):
    spec = cfg["assets"][key]
    subdir = spec["subdir"]
    filename = spec["filename"]
    expected_size = int(spec["size_bytes"])
    dest_dir = models_dir / subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename

    if target.exists() and target.stat().st_size == expected_size:
        print(f"[h3-bootstrap] [{idx}/{total_assets}] Verified existing: {subdir}/{filename} ({expected_size:,} B)", flush=True)
        verified[key] = {"subdir": subdir, "filename": filename, "expected_bytes": expected_size, "actual_bytes": target.stat().st_size, "ok": True, "source": spec["source"]}
        continue

    staged_file = stage_dir / "local_push" / subdir / filename
    if staged_file.is_file():
        shutil.copy2(staged_file, target)
        actual_size = target.stat().st_size
        if actual_size != expected_size:
            target.unlink(missing_ok=True)
            raise SystemExit(f"FATAL: local_push size mismatch for {filename}: got {actual_size}, expected {expected_size}")
        print(f"[h3-bootstrap] [{idx}/{total_assets}] Installed local_push: {subdir}/{filename} ({actual_size:,} B) [SIZE OK]", flush=True)
        verified[key] = {"subdir": subdir, "filename": filename, "expected_bytes": expected_size, "actual_bytes": actual_size, "ok": True, "source": "local_push"}
        continue

    if not spec.get("repo_id"):
        raise SystemExit(f"FATAL: Missing staged local_push asset {staged_file} and no HF repo_id configured for {key}")

    repo_id = spec["repo_id"]
    repo_file = resolve_hf_path(repo_id, spec["repo_file"], filename)
    hf_jobs.append((idx, key, subdir, filename, expected_size, dest_dir, target, repo_id, repo_file))

def _dl_one(job):
    idx, key, subdir, filename, expected_size, dest_dir, target, repo_id, repo_file = job
    t0 = time.time()
    print(f"[h3-bootstrap] [{idx}/{total_assets}] Downloading {repo_id}/{repo_file} ({expected_size/1024**3:.2f} GiB) ...", flush=True)
    dl_root = models_dir if repo_file.startswith(subdir + "/") else dest_dir
    cached = hf_hub_download(repo_id=repo_id, filename=repo_file, local_dir=str(dl_root))
    actual = Path(cached)
    if actual.resolve() != target.resolve():
        if target.exists() or target.is_symlink():
            target.unlink()
        os.symlink(actual, target)
    actual_size = target.stat().st_size
    dt = max(time.time() - t0, 0.1)
    if actual_size != expected_size:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch after download for {filename}: got {actual_size}, expected {expected_size}")
    gb = actual_size / (1024**3)
    print(f"[h3-bootstrap] [{idx}/{total_assets}] Done {filename} ({gb:.2f} GiB in {dt:.1f}s, {gb*1024/dt:.0f} MiB/s) [SIZE OK]", flush=True)
    return key, {"subdir": subdir, "filename": filename, "expected_bytes": expected_size, "actual_bytes": actual_size, "ok": True, "source": f"hf:{repo_id}/{repo_file}"}

if hf_jobs:
    hf_jobs.sort(key=lambda j: j[4], reverse=True)
    workers = min(4, len(hf_jobs))
    t_all = time.time()
    print(f"[h3-bootstrap] Launching {workers}-way parallel HF Xet download for {len(hf_jobs)} assets...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_dl_one, j) for j in hf_jobs]):
            k, rec = fut.result()
            verified[k] = rec
    print(f"[h3-bootstrap] All {len(hf_jobs)} HF assets downloaded & verified in {time.time() - t_all:.1f}s!", flush=True)

gpu_csv = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
gpu_name, vram_mib, compute_cap = [x.strip() for x in gpu_csv.split(",")]
mem_kb = next((int(l.split()[1]) for l in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines() if l.startswith("MemTotal:")), 0)

import torch
try:
    import comfy_kitchen as ck
    sol_attn_ok = bool(ck.sol_attn_is_available(torch.device("cuda:0")))
except Exception:
    sol_attn_ok = False

sage_info = json.loads(sage_json_path.read_text(encoding="utf-8"))
has = lambda *keys: all(verified.get(k, {}).get("ok") for k in keys)
manifest = {
    "schema_version": 2,
    "ready_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "profile": profile,
    "gpu_name": gpu_name,
    "vram_mib": int(vram_mib),
    "compute_cap": compute_cap,
    "ram_gib": round(mem_kb / (1024 * 1024), 1),
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda,
    "sol_attn_available": sol_attn_ok,
    "sage_attention": sage_info,
    "sage_runtime_ok": bool(sage_info.get("runtime_ok")),
    "u32_1080p_ready": has("cobijada_unet", "qwen3vl_int8", "video_vae_fp16", "audio_vae_fp32", "turbo_v4_step600_ema", "motion_repair_v2", "latent_upscaler_3d_bf16"),
    "relayvsr_2k_ready": has("relayvsr_x2_unet", "relayvsr_x2_vae"),
    "cobijada_ready": has("cobijada_unet", "qwen3vl_int8", "video_vae_fp16", "audio_vae_fp32", "ref2v_turbo_8step_v10", "motion_repair_v2", "speed_slider_11"),
    "fl2va_ready": has("fl2va_unet", "qwen3vl_int8", "video_vae_fp16", "audio_vae_fp32", "fl2v_turbo_8step_v10"),
    "assets": verified,
}
Path(manifest_out).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[h3-bootstrap] Wrote runtime manifest -> {manifest_out}", flush=True)
PY

echo "[h3-bootstrap] STEP 6/7 Start ComfyUI on 127.0.0.1:${PORT} (VRAM-aware cache flags)"
if pgrep -f "ComfyUI/main.py.*--port ${PORT}" >/dev/null 2>&1; then
  pkill -f "ComfyUI/main.py.*--port ${PORT}" || true
  sleep 2
fi

VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || echo 0)
if [[ "${VRAM_MIB:-0}" -gt 0 && "${VRAM_MIB:-0}" -lt 32000 ]]; then
  EXTRA_FLAGS="--fast-disk --cache-none --reserve-vram 1.5"
else
  EXTRA_FLAGS="--fast-disk"
fi
echo "[h3-bootstrap] Starting ComfyUI on 127.0.0.1:${PORT} (VRAM=${VRAM_MIB}MiB flags='${EXTRA_FLAGS}')..."
nohup python3 "${COMFY_DIR}/main.py" --listen 127.0.0.1 --port "${PORT}" ${EXTRA_FLAGS} \
  >/content/comfyui.log 2>&1 </dev/null &

python3 - "${MANIFEST_OUT}" "${EXTRA_FLAGS}" "${PORT}" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if p.is_file():
    d = json.loads(p.read_text(encoding="utf-8"))
    d["comfy_flags"] = sys.argv[2]
    d["comfy_port"] = int(sys.argv[3])
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
PY

echo "[h3-bootstrap] STEP 7/7 Wait for ComfyUI HTTP readiness"
for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${PORT}/system_stats" >/dev/null 2>&1; then
    echo "[h3-bootstrap] ComfyUI READY on 127.0.0.1:${PORT}"
    echo "[h3-bootstrap] MANIFEST_SUMMARY:"
    cat "${MANIFEST_OUT}"
    echo ""
    exit 0
  fi
  sleep 2
done

echo "[h3-bootstrap] Timed out waiting for ComfyUI; last 40 lines of /content/comfyui.log:" >&2
tail -n 40 /content/comfyui.log >&2 || true
exit 1
