#!/usr/bin/env bash
# Idempotent zero-download MiniMax H3 bootstrap for AutoDL.Art containers (30GB system disk safe).
# Links pre-hosted /.autodl shared models via symlinks and mounts offline-staged custom_nodes.
set -euo pipefail

PROFILE="u32-1080p-2k"
SAGE_POLICY="probe-then-bypass"
STAGE_DIR="/root/.h3_stage"
PORT="6006"
COMFY_DIR=""
MANIFEST_OUT="/root/h3_runtime_manifest.json"
SAGE_STATUS_JSON="/root/.h3_sage_probe.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)     PROFILE="$2"; shift 2 ;;
    --sage-policy) SAGE_POLICY="$2"; shift 2 ;;
    --stage-dir)   STAGE_DIR="$2"; shift 2 ;;
    --port)        PORT="$2"; shift 2 ;;
    --comfy-dir)   COMFY_DIR="$2"; shift 2 ;;
    *) echo "[autodl-bootstrap] Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "[autodl-bootstrap] STEP 1/6 GPU & Disk Preflight | profile=${PROFILE} sage_policy=${SAGE_POLICY} port=${PORT}"
if ! nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; then
  echo "[autodl-bootstrap] FATAL: No working NVIDIA GPU/driver detected." >&2
  exit 42
fi
df -h /root | tail -n 1

echo "[autodl-bootstrap] STEP 2/6 Locate ComfyUI directory & CUDA Python interpreter"
RUNNING_PID=""
for pid in $(pgrep -f "main\.py" 2>/dev/null || true); do
  cmd_line=$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)
  if [[ "${cmd_line}" == *"ComfyUI"* || "${cmd_line}" == *"--port"* || "${cmd_line}" == *"main.py"* ]]; then
    cwd_cand=$(readlink -f "/proc/${pid}/cwd" 2>/dev/null || true)
    if [[ -n "${cwd_cand}" && -f "${cwd_cand}/main.py" && -d "${cwd_cand}/custom_nodes" ]]; then
      RUNNING_PID="${pid}"
      if [[ -z "${COMFY_DIR}" ]]; then
        COMFY_DIR="${cwd_cand}"
      fi
      break
    fi
  fi
done

if [[ -z "${COMFY_DIR}" ]]; then
  for cand in "/root/ComfyUI" "/root/ComfyUI-master" "/root/autodl-tmp/ComfyUI" "/opt/ComfyUI"; do
    if [[ -f "${cand}/main.py" && -d "${cand}/custom_nodes" ]]; then
      COMFY_DIR="${cand}"
      break
    fi
  done
fi

if [[ -z "${COMFY_DIR}" || ! -f "${COMFY_DIR}/main.py" ]]; then
  echo "[autodl-bootstrap] FATAL: Cannot locate ComfyUI main.py under /root or running processes." >&2
  exit 43
fi

PYTHON_BIN=""
if [[ -n "${RUNNING_PID}" ]]; then
  exe_cand=$(readlink -f "/proc/${RUNNING_PID}/exe" 2>/dev/null || true)
  if [[ -n "${exe_cand}" && -x "${exe_cand}" ]]; then
    if "${exe_cand}" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      PYTHON_BIN="${exe_cand}"
    fi
  fi
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  for py_cand in \
    "${COMFY_DIR}/venv/bin/python" \
    "/root/miniconda3/bin/python" \
    "/root/miniconda3/envs/"*"/bin/python" \
    "/root/autodl-tmp/miniconda3/envs/"*"/bin/python" \
    "$(command -v python3 2>/dev/null || true)" \
    "$(command -v python 2>/dev/null || true)"; do
    if [[ -n "${py_cand}" && -x "${py_cand}" ]]; then
      if "${py_cand}" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        PYTHON_BIN="${py_cand}"
        break
      fi
    fi
  done
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "[autodl-bootstrap] FATAL: Cannot find a CUDA-enabled Python interpreter." >&2
  exit 44
fi
echo "[autodl-bootstrap] ComfyUI=${COMFY_DIR} | Python=${PYTHON_BIN}"

echo "[autodl-bootstrap] STEP 3/6 Install staged custom_nodes & probe SageAttention"
mkdir -p "${COMFY_DIR}/custom_nodes"

if [[ -f /etc/network_turbo ]]; then
  # Best-effort domestic academic acceleration for optional pip/git fallbacks
  # shellcheck disable=SC1091
  source /etc/network_turbo >/dev/null 2>&1 || true
fi

"${PYTHON_BIN}" - "${COMFY_DIR}/custom_nodes" "${STAGE_DIR}" "${PYTHON_BIN}" <<'PY'
import json, shutil, subprocess, sys
from pathlib import Path

nodes_dir = Path(sys.argv[1])
stage_dir = Path(sys.argv[2])
py_exe = sys.argv[3]

cfg = json.loads((stage_dir / "cloud-baseline.json").read_text(encoding="utf-8-sig"))
staged_nodes_root = stage_dir / "custom_nodes"

for spec in cfg.get("custom_nodes", []):
    name = spec["name"]
    src_staged = staged_nodes_root / name
    dest = nodes_dir / name
    source_kind = spec.get("source", "git")

    installed_now = False
    if src_staged.is_dir():
        if source_kind != "git" or not dest.exists():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src_staged, dest)
            installed_now = True
            print(f"[autodl-bootstrap] Staged custom_node installed: {name}", flush=True)
        else:
            print(f"[autodl-bootstrap] Custom node already present: {name}", flush=True)
    elif dest.exists():
        print(f"[autodl-bootstrap] Custom node already present: {name}", flush=True)
    elif source_kind == "git" and spec.get("repo_url"):
        print(f"[autodl-bootstrap] Cloning missing custom_node {name} from {spec['repo_url']} ...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", spec["repo_url"], str(dest)], check=True)
        installed_now = True
    else:
        raise SystemExit(f"FATAL: Missing staged custom_node {name} in {staged_nodes_root}")

    req = dest / "requirements.txt"
    if installed_now and spec.get("install_requirements") and req.is_file():
        print(f"[autodl-bootstrap] Installing requirements for {name} ...", flush=True)
        subprocess.run([py_exe, "-m", "pip", "install", "-q", "-r", str(req)], check=True)
PY

"${PYTHON_BIN}" "${STAGE_DIR}/autodl_bootstrap_assets.py" probe-sage \
  --policy "${SAGE_POLICY}" \
  --out "${SAGE_STATUS_JSON}"

echo "[autodl-bootstrap] STEP 4/6 Mount zero-download AutoDL public symlinks & write manifest"
EXTRA_MODEL_ARGS=()
if [[ -d "/root/autodl-tmp/comfy-data/models" ]]; then
  EXTRA_MODEL_ARGS+=(--extra-models-dir "/root/autodl-tmp/comfy-data/models")
fi

"${PYTHON_BIN}" "${STAGE_DIR}/autodl_bootstrap_assets.py" stage-models \
  --models-dir "${COMFY_DIR}/models" \
  --profile "${PROFILE}" \
  --baseline "${STAGE_DIR}/cloud-baseline.json" \
  --models-map "${STAGE_DIR}/autodl-models-map.json" \
  --stage-dir "${STAGE_DIR}" \
  --sage-json "${SAGE_STATUS_JSON}" \
  --comfy-dir "${COMFY_DIR}" \
  --port "${PORT}" \
  --manifest-out "${MANIFEST_OUT}" \
  "${EXTRA_MODEL_ARGS[@]}"

echo "[autodl-bootstrap] STEP 5/6 Restart ComfyUI on 0.0.0.0:${PORT}"
for pid in $(pgrep -f "main\.py.*(--port|listen)" 2>/dev/null || true); do
  kill "${pid}" 2>/dev/null || true
done
sleep 2
for pid in $(pgrep -f "main\.py.*(--port|listen)" 2>/dev/null || true); do
  kill -9 "${pid}" 2>/dev/null || true
done
sleep 1

VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || echo 0)
EXTRA_FLAGS=""
if "${PYTHON_BIN}" "${COMFY_DIR}/main.py" --help 2>/dev/null | grep -q -- '--fast-disk'; then
  EXTRA_FLAGS="--fast-disk"
fi
if [[ "${VRAM_MIB:-0}" -gt 0 && "${VRAM_MIB:-0}" -lt 32000 ]]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} --cache-none --reserve-vram 1.5"
fi
EXTRA_FLAGS=$(echo "${EXTRA_FLAGS}" | xargs || true)

echo "[autodl-bootstrap] Starting ComfyUI (VRAM=${VRAM_MIB}MiB flags='${EXTRA_FLAGS}')..."
nohup "${PYTHON_BIN}" "${COMFY_DIR}/main.py" --listen 0.0.0.0 --port "${PORT}" ${EXTRA_FLAGS} \
  >/root/comfyui.log 2>&1 </dev/null &

"${PYTHON_BIN}" "${STAGE_DIR}/autodl_bootstrap_assets.py" patch-manifest \
  --manifest "${MANIFEST_OUT}" \
  --comfy-flags "${EXTRA_FLAGS}" \
  --port "${PORT}"

echo "[autodl-bootstrap] STEP 6/6 Wait for ComfyUI HTTP readiness"
for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${PORT}/system_stats" >/dev/null 2>&1; then
    echo "[autodl-bootstrap] ComfyUI READY on 0.0.0.0:${PORT}"
    echo "[h3-bootstrap] MANIFEST_SUMMARY:"
    cat "${MANIFEST_OUT}"
    echo ""
    exit 0
  fi
  sleep 2
done

echo "[autodl-bootstrap] Timed out waiting for ComfyUI; last 40 lines of /root/comfyui.log:" >&2
tail -n 40 /root/comfyui.log >&2 || true
exit 1
