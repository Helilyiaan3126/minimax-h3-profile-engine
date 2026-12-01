"""AutoDL.Art elastic GPU pool, zero-download symlink deployment, and headless ComfyUI runner.

Reuses local h3-engine workflows (cloud_runner.py) while mounting AutoDL's pre-hosted
`/.autodl/...` shared models via symlinks (0 disk download, 30GB-safe) and enforcing
unconditional power-off / release cleanup.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import os
import re
import ssl
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VENDOR_DIR = Path(__file__).resolve().parent
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

DATA_DIR = ROOT / "data" / "autodl"
SSH_KEY_PATH = DATA_DIR / "id_ed25519"
BASELINE_CONFIG_PATH = ROOT / "profiles" / "cloud_baseline.json"
MODELS_MAP_PATH = ROOT / "profiles" / "autodl_models_map.json"
BOOTSTRAP_SH_PATH = ROOT / "profiles" / "autodl_h3_bootstrap.sh"
BOOTSTRAP_ASSETS_PY_PATH = ROOT / "profiles" / "autodl_bootstrap_assets.py"
WORKSPACE_CONFIG_PATH = ROOT / "engine_config.json"
LOCAL_CUSTOM_NODES_DEFAULT = Path(os.environ.get("H3_CUSTOM_NODES_DIR", "./custom_nodes"))

AUTODL_HOST = "www.autodl.art"
SENSITIVE_KEY_RE = re.compile(
    r"(password|token|secret|cookie|authorization|ssh_command|proxy_host|backend_url)",
    re.IGNORECASE,
)
EXCLUDED_NODE_DIRS = {".git", "__pycache__", "presets"}
EXCLUDED_NODE_PREFIXES = ("_bak_",)
EXCLUDED_NODE_SUFFIXES = (".pyc", ".pyo", ".bak")

PROFILE_NAME_MAP = {
    "cloud_u32_1080p": "u32-1080p-2k",
    "local_u32_1080p": "u32-1080p-2k",
    "u32-1080p-2k": "u32-1080p-2k",
    "local_cobijada_768p": "cobijada-ref2va",
    "cobijada-ref2va": "cobijada-ref2va",
    "fl2va_8step": "fl2va-8step",
    "fl2va-8step": "fl2va-8step",
    "cobijada-both": "cobijada-both",
    "style-wash-k2-h3": "style-wash-k2-h3",
}


def _load_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(sanitize_record(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sanitize_record(obj: Any) -> Any:
    """Recursively redact passwords, tokens, cookies, and raw SSH/proxy host fields."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if SENSITIVE_KEY_RE.search(str(k)):
                out[k] = "[REDACTED]" if v else v
            else:
                out[k] = sanitize_record(v)
        return out
    if isinstance(obj, list):
        return [sanitize_record(item) for item in obj]
    return obj


def runtime_manifest_cache_path(session: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", session):
        raise SystemExit(f"Invalid AutoDL session name: {session!r}")
    return DATA_DIR / f"runtime_{session}.json"


def read_autodl_token(explicit: str | None = None) -> str:
    """Resolve AutoDL developer JWT from explicit arg, process env, or Windows HKCU User env."""
    if explicit and explicit.strip():
        return explicit.strip()
    env_tok = (os.environ.get("AUTODL_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                val, _ = winreg.QueryValueEx(key, "AUTODL_TOKEN")
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except OSError:
            pass
    raise RuntimeError("未检测到 AUTODL_TOKEN 环境变量，请先配置 AutoDL 开发者 Token。")


class AutodlApiClient:
    """Minimal stdlib client for https://www.autodl.art/docs/app_api/."""

    def __init__(self, token: str | None = None, host: str = AUTODL_HOST, timeout: int = 20) -> None:
        self._token = read_autodl_token(token)
        self.host = host
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        headers = {
            "Authorization": self._token,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "h3-engine-autodl/1.0",
        }
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        conn = http.client.HTTPSConnection(self.host, timeout=self.timeout)
        try:
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    parsed = {"code": "NonDict", "data": parsed, "msg": ""}
            except Exception:
                parsed = {"code": "InvalidJSON", "data": None, "msg": raw[:300]}
            return resp.status, parsed
        finally:
            conn.close()

    def _get_with_body_fallback(self, path: str, instance_uuid: str) -> dict[str, Any]:
        status, data = self._request("GET", path, {"instance_uuid": instance_uuid})
        if status == 200 and data.get("code") == "Success":
            return data
        qpath = f"{path}?{urllib.parse.urlencode({'instance_uuid': instance_uuid})}"
        status2, data2 = self._request("GET", qpath, None)
        if status2 == 200 and data2.get("code") == "Success":
            return data2
        raise RuntimeError(f"AutoDL GET {path} failed (http={status}): {data.get('msg') or data.get('code')}")

    def list_instances(self, page_index: int = 1, page_size: int = 20) -> list[dict[str, Any]]:
        status, data = self._request(
            "POST",
            "/api/v1/adl_dev/dev/instance/pro/list",
            {"page_index": page_index, "page_size": page_size},
        )
        if status != 200 or data.get("code") != "Success":
            raise RuntimeError(f"AutoDL list failed (http={status}): {data.get('msg') or data.get('code')}")
        return list((data.get("data") or {}).get("list") or [])

    def get_snapshot(self, instance_uuid: str) -> dict[str, Any]:
        resp = self._get_with_body_fallback("/api/v1/adl_dev/dev/instance/pro/snapshot", instance_uuid)
        return dict(resp.get("data") or {})

    def get_status(self, instance_uuid: str) -> str:
        resp = self._get_with_body_fallback("/api/v1/adl_dev/dev/instance/pro/status", instance_uuid)
        return str(resp.get("data") or "")

    def create_instance(
        self,
        *,
        application_uuid: str,
        gpu_spec_uuid: str,
        application_version: str = "latest",
        req_gpu_amount: int = 1,
        expand_system_disk_by_gb: int = 0,
        data_center_list: list[str] | None = None,
        instance_name: str = "h3-engine-autodl",
        start_command: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "req_gpu_amount": int(req_gpu_amount),
            "expand_system_disk_by_gb": int(expand_system_disk_by_gb),
            "gpu_spec_uuid": gpu_spec_uuid,
            "application_uuid": application_uuid,
            "application_version": application_version,
            "instance_name": instance_name,
        }
        if data_center_list:
            body["data_center_list"] = list(data_center_list)
        if start_command is not None:
            body["start_command"] = start_command
        status, data = self._request("POST", "/api/v1/adl_dev/dev/instance/pro/create", body)
        if status != 200:
            raise RuntimeError(f"AutoDL create HTTP {status}: {data.get('msg') or data}")
        return data

    def power_on(self, instance_uuid: str) -> dict[str, Any]:
        status, data = self._request(
            "POST",
            "/api/v1/adl_dev/dev/instance/pro/power_on",
            {"instance_uuid": instance_uuid, "payload": "gpu"},
        )
        if status != 200:
            raise RuntimeError(f"AutoDL power_on HTTP {status}: {data.get('msg') or data}")
        return data

    def power_off(self, instance_uuid: str) -> dict[str, Any]:
        status, data = self._request(
            "POST",
            "/api/v1/adl_dev/dev/instance/pro/power_off",
            {"instance_uuid": instance_uuid},
        )
        if status != 200 or data.get("code") != "Success":
            raise RuntimeError(f"AutoDL power_off failed (http={status}): {data.get('msg') or data}")
        return data

    def release_instance(self, instance_uuid: str) -> dict[str, Any]:
        cur = self.get_status(instance_uuid)
        if cur.lower() not in ("shutdown", "stopped", "stop"):
            self.power_off(instance_uuid)
            deadline = time.time() + 90
            while time.time() < deadline:
                cur = self.get_status(instance_uuid)
                if cur.lower() in ("shutdown", "stopped", "stop"):
                    break
                time.sleep(3)
        status, data = self._request(
            "POST",
            "/api/v1/adl_dev/dev/instance/pro/release",
            {"instance_uuid": instance_uuid},
        )
        if status != 200 or data.get("code") != "Success":
            raise RuntimeError(f"AutoDL release failed (http={status}): {data.get('msg') or data}")
        return data


def normalize_baseline_profile(profile_or_shot_profile: str | None, baseline_cfg: dict[str, Any]) -> str:
    raw = (profile_or_shot_profile or "").strip()
    if raw in (baseline_cfg.get("profiles") or {}):
        return raw
    if raw in PROFILE_NAME_MAP:
        return PROFILE_NAME_MAP[raw]
    return str(baseline_cfg.get("default_profile") or "u32-1080p-2k")


def select_gpu_fallbacks(
    profile: str,
    explicit_gpu: str | None = None,
    custom_fallbacks: list[str] | None = None,
    *,
    models_map: dict[str, Any] | None = None,
    engine_cfg: dict[str, Any] | None = None,
) -> list[str]:
    """Return ordered AutoDL gpu_spec_uuid candidates for a baseline profile."""
    mmap = models_map if models_map is not None else _load_json(MODELS_MAP_PATH, {})
    ecfg = engine_cfg if engine_cfg is not None else _load_json(WORKSPACE_CONFIG_PATH, {})
    gpu_specs = mmap.get("gpu_specs") or {}

    if custom_fallbacks:
        base_list = [str(g).strip() for g in custom_fallbacks if str(g).strip()]
    else:
        prof_map = mmap.get("profile_gpu_fallbacks") or {}
        if profile in prof_map:
            base_list = list(prof_map[profile])
        elif "1080" in profile:
            base_list = list(ecfg.get("autodl_gpu_fallback_1080p") or ["pro6000-p", "v-48g", "h800"])
        else:
            base_list = list(ecfg.get("autodl_gpu_fallback_768p") or ["v-32g-p", "5090-p", "pro6000-p"])

    ordered: list[str] = []
    if explicit_gpu and explicit_gpu.strip():
        cand = explicit_gpu.strip()
        if cand in gpu_specs or cand not in ("A100", "G4", "H100", "L4", "T4"):
            ordered.append(cand)
    for g in base_list:
        if g not in ordered:
            ordered.append(g)
    return ordered


def _is_out_of_stock_response(resp: dict[str, Any]) -> bool:
    code = str(resp.get("code") or "")
    msg = str(resp.get("msg") or "")
    return code == "InternalError" or any(kw in msg for kw in ("库存", "stock", "capacity", "资源不足"))


def _wait_until_running(client: AutodlApiClient, instance_uuid: str, timeout_s: int = 240) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last_status = ""
    while time.time() < deadline:
        last_status = client.get_status(instance_uuid)
        snap = client.get_snapshot(instance_uuid)
        if last_status == "running" and (snap.get("proxy_host") or snap.get("service_6006_domain")):
            return snap
        time.sleep(5)
    raise TimeoutError(f"AutoDL 实例 {instance_uuid} 未在 {timeout_s}s 内进入 running (last_status={last_status})")


def acquire_instance(
    client: AutodlApiClient,
    *,
    profile: str,
    app_uuid: str,
    app_version: str = "latest",
    data_centers: list[str] | None = None,
    explicit_instance: str | None = None,
    explicit_gpu: str | None = None,
    custom_fallbacks: list[str] | None = None,
    fallback_create: bool = True,
    wait_timeout_s: int = 240,
) -> tuple[str, str, bool, dict[str, Any]]:
    """Acquire a running AutoDL GPU instance via reuse/power_on or elastic create fallback."""
    if explicit_instance:
        cur = client.get_status(explicit_instance)
        if cur == "running":
            snap = client.get_snapshot(explicit_instance)
            return explicit_instance, str(snap.get("snapshot_gpu_alias_name") or explicit_gpu or "existing"), False, snap
        on_resp = client.power_on(explicit_instance)
        if on_resp.get("code") == "Success":
            snap = _wait_until_running(client, explicit_instance, timeout_s=wait_timeout_s)
            return explicit_instance, str(snap.get("snapshot_gpu_alias_name") or explicit_gpu or "existing"), False, snap
        if not (_is_out_of_stock_response(on_resp) and fallback_create):
            raise RuntimeError(f"AutoDL 实例 {explicit_instance} 开机失败: {on_resp.get('msg') or on_resp.get('code')}")
        print(
            f"[autodl-pool] 实例 {explicit_instance} 暂无库存 ({on_resp.get('msg')}); 自动切换弹性新开备选规格...",
            flush=True,
        )

    fallbacks = select_gpu_fallbacks(profile, explicit_gpu, custom_fallbacks)
    attempts: list[str] = []
    for spec in fallbacks:
        resp = client.create_instance(
            application_uuid=app_uuid,
            application_version=app_version,
            gpu_spec_uuid=spec,
            req_gpu_amount=1,
            expand_system_disk_by_gb=0,
            data_center_list=data_centers,
            instance_name=f"h3-{profile}",
        )
        if resp.get("code") == "Success" and resp.get("data"):
            new_id = str(resp["data"])
            print(f"[autodl-pool] Created elastic instance {new_id} (gpu_spec={spec}); waiting for running...", flush=True)
            try:
                snap = _wait_until_running(client, new_id, timeout_s=wait_timeout_s)
            except Exception:
                # Guarantee newly created instance does not leak if boot times out
                stop_and_optionally_release(client, new_id, release=True)
                raise
            return new_id, spec, True, snap
        msg = str(resp.get("msg") or resp.get("code"))
        attempts.append(f"{spec}: {msg}")
        if _is_out_of_stock_response(resp):
            print(f"[autodl-pool] 规格 {spec} 暂无库存 ({msg})，尝试下一备选...", flush=True)
            continue
        raise RuntimeError(f"AutoDL create_instance ({spec}) 失败: {msg}")

    raise RuntimeError("所有备选 GPU 规格均暂无库存: " + "; ".join(attempts))


def _should_skip_node_path(rel_parts: tuple[str, ...], filename: str) -> bool:
    for part in rel_parts:
        if part in EXCLUDED_NODE_DIRS or any(part.startswith(px) for px in EXCLUDED_NODE_PREFIXES):
            return True
    return filename.endswith(EXCLUDED_NODE_SUFFIXES)


def _add_tar_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int = 0o644) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mode = mode
    ti.mtime = int(time.time())
    tf.addfile(ti, io.BytesIO(data))


def _local_custom_nodes_dir() -> Path:
    ws = _load_json(WORKSPACE_CONFIG_PATH, {})
    rt = ws.get("runtime_root")
    if rt:
        cand = Path(rt) / "ComfyUI" / "custom_nodes"
        if cand.is_dir():
            return cand
    return LOCAL_CUSTOM_NODES_DEFAULT


def build_deploy_tar_bytes(
    profile: str,
    *,
    include_public_nodes: bool = True,
    allow_hf_token: bool = False,
    custom_nodes_root: Path | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Build gzip-compressed deployment bundle with zero credentials and AutoDL symlink map."""
    baseline = _load_json(BASELINE_CONFIG_PATH)
    models_map = _load_json(MODELS_MAP_PATH)
    if profile not in (baseline.get("profiles") or {}):
        raise SystemExit(f"Unsupported profile {profile!r}")

    ws = _load_json(WORKSPACE_CONFIG_PATH, {})
    model_root = Path(ws.get("model_root") or os.environ.get("H3_MODELS_DIR", "./models"))
    nodes_root = custom_nodes_root or _local_custom_nodes_dir()

    asset_keys: list[str] = list(baseline["profiles"][profile]["assets"])
    mapped_assets = set((models_map.get("assets") or {}).keys())
    symlink_hits = [k for k in asset_keys if k in mapped_assets]
    missing_map = [k for k in asset_keys if k not in mapped_assets]

    buf = io.BytesIO()
    included_nodes: list[str] = []
    local_pushed: list[str] = []

    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        _add_tar_bytes(
            tf,
            "autodl_h3_bootstrap.sh",
            BOOTSTRAP_SH_PATH.read_bytes().replace(b"\r\n", b"\n"),
            mode=0o755,
        )
        _add_tar_bytes(
            tf,
            "autodl_bootstrap_assets.py",
            BOOTSTRAP_ASSETS_PY_PATH.read_bytes().replace(b"\r\n", b"\n"),
            mode=0o644,
        )
        _add_tar_bytes(
            tf,
            "cloud-baseline.json",
            BASELINE_CONFIG_PATH.read_bytes().replace(b"\r\n", b"\n"),
            mode=0o644,
        )
        _add_tar_bytes(
            tf,
            "autodl-models-map.json",
            MODELS_MAP_PATH.read_bytes().replace(b"\r\n", b"\n"),
            mode=0o644,
        )

        for spec in baseline.get("custom_nodes", []):
            name = spec["name"]
            if spec.get("source") == "git" and not include_public_nodes:
                continue
            src_dir = nodes_root / name
            if not src_dir.is_dir():
                if spec.get("source") != "git":
                    raise FileNotFoundError(f"必需自定义节点目录缺失: {src_dir}")
                continue
            included_nodes.append(name)
            for root_str, dirs, files in os.walk(src_dir):
                rel_dir = Path(root_str).relative_to(src_dir)
                dirs[:] = [
                    d
                    for d in sorted(dirs)
                    if d not in EXCLUDED_NODE_DIRS and not any(d.startswith(px) for px in EXCLUDED_NODE_PREFIXES)
                ]
                for fname in sorted(files):
                    if _should_skip_node_path(rel_dir.parts, fname):
                        continue
                    fpath = Path(root_str) / fname
                    arc = f"custom_nodes/{name}/{(rel_dir / fname).as_posix()}" if rel_dir != Path(".") else f"custom_nodes/{name}/{fname}"
                    _add_tar_bytes(tf, arc, fpath.read_bytes(), mode=0o644)

        for key in missing_map:
            spec = baseline["assets"][key]
            if spec.get("source") != "local_push":
                continue
            rel = spec.get("local_relpath") or f"{spec['subdir']}/{spec['filename']}"
            local_file = model_root / rel
            if not local_file.is_file():
                raise SystemExit(f"Local push asset missing before deploy: {local_file}")
            _add_tar_bytes(tf, f"local_push/{spec['subdir']}/{spec['filename']}", local_file.read_bytes())
            local_pushed.append(key)

        if allow_hf_token and missing_map:
            hf_token = (os.environ.get("HF_TOKEN") or "").strip()
            if hf_token:
                _add_tar_bytes(tf, ".hf_token", (hf_token + "\n").encode("utf-8"), mode=0o600)

    tar_bytes = buf.getvalue()
    summary = {
        "profile": profile,
        "tar_bytes": len(tar_bytes),
        "tar_mib": round(len(tar_bytes) / (1024 * 1024), 2),
        "total_assets": len(asset_keys),
        "autodl_symlink_hits": len(symlink_hits),
        "missing_map_keys": missing_map,
        "local_pushed": local_pushed,
        "included_nodes": included_nodes,
    }
    return tar_bytes, summary


def _ensure_ssh_key() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pub = Path(str(SSH_KEY_PATH) + ".pub")
    if not SSH_KEY_PATH.is_file() or not pub.is_file():
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(SSH_KEY_PATH), "-q"], check=True)
    return SSH_KEY_PATH


def _create_askpass_helper(password: str | None) -> tuple[dict[str, str], Path | None]:
    env = dict(os.environ)
    if not password:
        return env, None
    suffix = ".bat" if sys.platform == "win32" else ".sh"
    fd, raw_path = tempfile.mkstemp(prefix="autodl_askpass_", suffix=suffix)
    os.close(fd)
    helper = Path(raw_path)
    if sys.platform == "win32":
        # Read password strictly from ephemeral env var, never write password literal to disk
        helper.write_text("@echo off\r\necho %_AUTODL_EPHEMERAL_PW%\r\n", encoding="ascii")
    else:
        helper.write_text("#!/bin/sh\nprintf '%s\\n' \"$_AUTODL_EPHEMERAL_PW\"\n", encoding="utf-8")
        os.chmod(helper, 0o700)
    env["_AUTODL_EPHEMERAL_PW"] = password
    env["SSH_ASKPASS"] = str(helper)
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env["DISPLAY"] = "none"
    return env, helper


def _ssh_cmd_args(proxy_host: str, ssh_port: int, *, use_key: bool, batch_mode: bool) -> list[str]:
    args = [
        "ssh",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "-o", "ConnectTimeout=20",
    ]
    if batch_mode:
        args += ["-o", "BatchMode=yes"]
    if use_key and SSH_KEY_PATH.is_file():
        args += ["-i", str(SSH_KEY_PATH)]
    args += ["-p", str(ssh_port), f"root@{proxy_host}"]
    return args


def _parse_ssh_endpoint(snapshot: dict[str, Any]) -> tuple[str, int, str | None]:
    proxy_host = str(snapshot.get("proxy_host") or "").strip()
    ssh_port = int(snapshot.get("ssh_port") or 22)
    if not proxy_host and snapshot.get("ssh_command"):
        m_port = re.search(r"-p\s+(\d+)", str(snapshot["ssh_command"]))
        m_host = re.search(r"@([^\s]+)", str(snapshot["ssh_command"]))
        if m_port:
            ssh_port = int(m_port.group(1))
        if m_host:
            proxy_host = m_host.group(1)
    if not proxy_host:
        raise RuntimeError("AutoDL snapshot 中缺少 proxy_host / ssh_command")
    pw = snapshot.get("root_password")
    return proxy_host, ssh_port, str(pw) if pw else None


def _extract_manifest_from_text(text: str) -> dict[str, Any] | None:
    marker = "[h3-bootstrap] MANIFEST_SUMMARY:\n"
    idx = text.rfind(marker)
    if idx < 0:
        return None
    tail = text[idx + len(marker) :].strip()
    start, end = tail.find("{"), tail.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(tail[start : end + 1])
    except Exception:
        return None


def deploy_via_ssh(
    snapshot: dict[str, Any],
    *,
    profile: str,
    sage_policy: str = "probe-then-bypass",
    port: int = 6006,
    tar_bytes: bytes | None = None,
    timeout_s: int = 600,
) -> dict[str, Any] | None:
    """Push tar.gz bundle over SSH stdin, authorize id_ed25519, and run autodl_h3_bootstrap.sh."""
    key_path = _ensure_ssh_key()
    pub_b64 = base64.b64encode(Path(str(key_path) + ".pub").read_bytes()).decode("ascii")
    if tar_bytes is None:
        tar_bytes, _ = build_deploy_tar_bytes(profile)

    proxy_host, ssh_port, root_pw = _parse_ssh_endpoint(snapshot)
    env, helper = _create_askpass_helper(root_pw)
    remote_cmd = (
        "mkdir -p /root/.ssh && chmod 700 /root/.ssh && "
        f"python3 -c 'import base64; p=open(\"/root/.ssh/authorized_keys\",\"a+\"); p.seek(0); k=base64.b64decode(\"{pub_b64}\").decode().strip(); "
        "cur=p.read(); pre=(\"\\n\" if cur and not cur.endswith(\"\\n\") else \"\"); (p.write(pre+k+\"\\n\") if k not in cur else None)' && chmod 600 /root/.ssh/authorized_keys && "
        "rm -rf /root/.h3_stage && mkdir -p /root/.h3_stage && "
        "tar -xzf - -C /root/.h3_stage && "
        f"bash /root/.h3_stage/autodl_h3_bootstrap.sh --profile {profile} --sage-policy {sage_policy} "
        f"--stage-dir /root/.h3_stage --port {int(port)}"
    )
    ssh_args = _ssh_cmd_args(proxy_host, ssh_port, use_key=True, batch_mode=root_pw is None) + [remote_cmd]
    try:
        proc = subprocess.run(
            ssh_args,
            input=tar_bytes,
            capture_output=True,
            env=env,
            timeout=timeout_s,
        )
        stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
        stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
        for line in stdout.splitlines():
            print(line, flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"AutoDL bootstrap SSH 失败 (rc={proc.returncode}): {stderr[-1200:] or stdout[-1200:]}")
        return _extract_manifest_from_text(stdout)
    finally:
        if helper and helper.exists():
            helper.unlink(missing_ok=True)


def _probe_http_json(url: str, timeout: int = 8) -> dict[str, Any] | None:
    ctx = ssl.create_default_context()
    for opener in (
        urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx)),
        urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ctx)),
    ):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with opener.open(req, timeout=timeout) as resp:
                final_u = str(resp.geturl() or "")
                if any(tok in final_u.lower() for tok in ("login", "passport", "auth")):
                    return None
                raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            continue
    return None


def probe_direct_6006(snapshot: dict[str, Any]) -> str | None:
    """Try AutoDL public service_6006_domain first; return working base URL or None."""
    domain = str(snapshot.get("service_6006_domain") or "").strip().rstrip("/")
    if not domain:
        return None
    if domain.startswith(("http://", "https://")):
        cands = [domain]
    elif ":8443" in domain:
        cands = [f"https://{domain}", f"http://{domain}"]
    else:
        proto = str(snapshot.get("service_6006_port_protocol") or "http").strip().lower()
        cands = [f"{proto}://{domain}", f"https://{domain}", f"http://{domain}"]
    seen: list[str] = []
    for c in cands:
        if c not in seen:
            seen.append(c)
    for base in seen:
        data = _probe_http_json(f"{base}/system_stats", timeout=8)
        if data and ("system" in data or "devices" in data):
            return base
    return None


def open_tunnel_6006(
    snapshot: dict[str, Any],
    *,
    local_port: int = 8202,
    remote_port: int = 6006,
    wait_timeout_s: int = 25,
) -> tuple[subprocess.Popen[bytes], str, Path | None]:
    """Open local SSH port-forward to remote ComfyUI 6006 and wait for /system_stats."""
    proxy_host, ssh_port, root_pw = _parse_ssh_endpoint(snapshot)
    use_key = SSH_KEY_PATH.is_file()
    env, helper = _create_askpass_helper(None if use_key else root_pw)
    args = _ssh_cmd_args(proxy_host, ssh_port, use_key=use_key, batch_mode=use_key) + [
        "-N",
        "-L",
        f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
    ]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    local_url = f"http://127.0.0.1:{local_port}"
    deadline = time.time() + wait_timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            out = (proc.stdout.read() if proc.stdout else b"").decode("utf-8", errors="replace")
            if helper and helper.exists():
                helper.unlink(missing_ok=True)
            raise RuntimeError(f"SSH 隧道提前退出 (rc={proc.returncode}): {out[-600:]}")
        if _probe_http_json(f"{local_url}/system_stats", timeout=4):
            return proc, local_url, helper
        time.sleep(1.5)
    proc.terminate()
    if helper and helper.exists():
        helper.unlink(missing_ok=True)
    raise TimeoutError(f"SSH 隧道 {local_url} 在 {wait_timeout_s}s 内未就绪")


def stop_and_optionally_release(
    client: AutodlApiClient,
    instance_uuid: str,
    *,
    release: bool = False,
    wait_timeout_s: int = 90,
) -> dict[str, Any]:
    """Unconditionally power off instance (with retries) and release if requested."""
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            client.power_off(instance_uuid)
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            time.sleep(2)
    if last_err is not None:
        raise RuntimeError(f"AutoDL 关机失败，请立刻去网页控制台手动关机 ({instance_uuid}): {last_err}")

    final_status = "unknown"
    deadline = time.time() + wait_timeout_s
    while time.time() < deadline:
        final_status = client.get_status(instance_uuid)
        if final_status.lower() in ("shutdown", "stopped", "stop"):
            break
        time.sleep(3)

    released = False
    if release:
        client.release_instance(instance_uuid)
        released = True
    return {
        "instance_uuid": instance_uuid,
        "final_status": final_status,
        "released": released,
    }


def _close_tunnel(proc: subprocess.Popen[bytes] | None, helper: Path | None) -> None:
    if proc is not None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    if helper and helper.exists():
        helper.unlink(missing_ok=True)


def cmd_list(args: argparse.Namespace) -> int:
    client = AutodlApiClient()
    rows = client.list_instances(page_index=1, page_size=args.limit)
    print(json.dumps(sanitize_record(rows), ensure_ascii=False, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    client = AutodlApiClient()
    st = client.get_status(args.instance)
    snap = client.get_snapshot(args.instance)
    print(json.dumps({"instance_uuid": args.instance, "status": st, "snapshot": sanitize_record(snap)}, ensure_ascii=False, indent=2))
    return 0


def _resolve_target_uuid(target: str) -> str:
    if not target.startswith("pro-") and runtime_manifest_cache_path(target).is_file():
        cached = _load_json(runtime_manifest_cache_path(target), {})
        if cached.get("instance_uuid"):
            return str(cached["instance_uuid"])
    return target


def cmd_stop(args: argparse.Namespace) -> int:
    client = AutodlApiClient()
    target = _resolve_target_uuid(args.target)
    res = stop_and_optionally_release(client, target, release=args.release)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_tunnel(args: argparse.Namespace) -> int:
    client = AutodlApiClient()
    target = _resolve_target_uuid(args.target)
    snap = client.get_snapshot(target)
    proc, local_url, helper = open_tunnel_6006(
        snap, local_port=args.local_port, remote_port=args.remote_port
    )
    print(json.dumps({"instance_uuid": target, "local_url": local_url}, ensure_ascii=False), flush=True)
    try:
        return int(proc.wait())
    except KeyboardInterrupt:
        return 0
    finally:
        _close_tunnel(proc, helper)


def cmd_deploy_h3(args: argparse.Namespace) -> int:
    baseline = _load_json(BASELINE_CONFIG_PATH)
    models_map = _load_json(MODELS_MAP_PATH)
    ecfg = _load_json(WORKSPACE_CONFIG_PATH, {})
    profile = normalize_baseline_profile(args.profile, baseline)
    tar_bytes, pkg_summary = build_deploy_tar_bytes(profile)
    print(f"[autodl-pool] Deploy bundle ready: {json.dumps(pkg_summary, ensure_ascii=False)}", flush=True)

    client = AutodlApiClient()
    app_uuid = args.app_uuid or models_map.get("default_app_uuid") or ecfg.get("autodl_default_app_uuid", "ioBLIFWG1b")
    app_ver = models_map.get("default_app_version") or ecfg.get("autodl_default_app_version", "latest")
    dcs = models_map.get("default_data_centers") or ecfg.get("autodl_data_centers")
    inst_id, used_gpu, created_new, snap = acquire_instance(
        client,
        profile=profile,
        app_uuid=app_uuid,
        app_version=app_ver,
        data_centers=dcs,
        explicit_instance=args.instance,
        explicit_gpu=args.gpu,
        fallback_create=not args.no_fallback_create,
    )
    try:
        manifest = deploy_via_ssh(
            snap,
            profile=profile,
            sage_policy=args.sage_policy,
            port=args.remote_port,
            tar_bytes=tar_bytes,
        )
        if manifest:
            manifest.update(
                provider="autodl",
                instance_uuid=inst_id,
                session=args.session,
                requested_gpu=used_gpu,
                created_new=created_new,
                state="ready",
                cached_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            _save_json(runtime_manifest_cache_path(args.session), manifest)
        print(json.dumps(sanitize_record(manifest or {"instance_uuid": inst_id, "state": "deployed"}), ensure_ascii=False, indent=2))
        return 0
    except Exception:
        if args.stop_on_fail:
            stop_and_optionally_release(client, inst_id, release=created_new)
        raise


def cmd_shoot(args: argparse.Namespace) -> int:
    """End-to-end shot runner: dry-run OR elastic acquire -> symlink deploy -> run -> auto stop/release."""
    import cloud_runner

    baseline = _load_json(BASELINE_CONFIG_PATH)
    models_map = _load_json(MODELS_MAP_PATH)
    ecfg = _load_json(WORKSPACE_CONFIG_PATH, {})
    profile = normalize_baseline_profile(args.profile, baseline)
    fallbacks = select_gpu_fallbacks(profile, args.gpu, models_map=models_map, engine_cfg=ecfg)
    tar_bytes, pkg_summary = build_deploy_tar_bytes(profile)

    if args.dry_run:
        out = {
            "dry_run": True,
            "provider": "autodl",
            "profile": profile,
            "app_uuid": args.app_uuid or models_map.get("default_app_uuid"),
            "data_centers": models_map.get("default_data_centers"),
            "gpu_fallbacks": fallbacks,
            "explicit_instance": args.instance or "",
            "deploy_bundle": pkg_summary,
            "workflow": str(args.workflow) if args.workflow else None,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.batch_manifest:
        shots = _load_json(args.batch_manifest)
        if not isinstance(shots, list) or not shots:
            raise ValueError("Expected a non-empty batch manifest")
    elif args.workflow and args.out:
        shots = [dict(workflow=args.workflow, out=args.out, upscale_2k=args.upscale_2k,
                      result_json=args.result_json)]
    else:
        raise SystemExit("Pass --workflow and --out, or --batch-manifest")

    for shot in shots:
        workflow = Path(shot["workflow"])
        if not shot.get("out"):
            raise ValueError("Missing shot output directory")
        raw_wf = cloud_runner._load_json(workflow)
        graph = cloud_runner.extract_prompt_graph(raw_wf)
        pre = cloud_runner.validate_workflow_against_baseline(
            graph,
            check_local_inputs=True,
            extra_input_dirs=[workflow.parent],
            strict_baseline=not args.allow_non_baseline,
        )
        if not pre["ok"]:
            raise RuntimeError("开拍前离线预检失败（未开机，0 扣费）:\n- " + "\n- ".join(pre["errors"]))

    client = AutodlApiClient()
    app_uuid = args.app_uuid or models_map.get("default_app_uuid") or ecfg.get("autodl_default_app_uuid", "ioBLIFWG1b")
    app_ver = models_map.get("default_app_version") or ecfg.get("autodl_default_app_version", "latest")
    dcs = models_map.get("default_data_centers") or ecfg.get("autodl_data_centers")

    inst_id, used_gpu, created_new, snap = acquire_instance(
        client,
        profile=profile,
        app_uuid=app_uuid,
        app_version=app_ver,
        data_centers=dcs,
        explicit_instance=args.instance,
        explicit_gpu=args.gpu,
        fallback_create=True,
    )
    release_after = args.release_after if args.release_after is not None else created_new

    tunnel_proc: subprocess.Popen[bytes] | None = None
    askpass_helper: Path | None = None
    try:
        manifest = deploy_via_ssh(
            snap,
            profile=profile,
            sage_policy=args.sage_policy,
            port=args.remote_port,
            tar_bytes=tar_bytes,
        )
        if manifest:
            manifest.update(
                provider="autodl",
                instance_uuid=inst_id,
                session=args.session,
                requested_gpu=used_gpu,
                created_new=created_new,
                state="ready",
                cached_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            _save_json(runtime_manifest_cache_path(args.session), manifest)

        backend_url = probe_direct_6006(snap)
        if backend_url:
            print(f"[autodl-pool] Using direct 6006 endpoint: {backend_url}", flush=True)
        else:
            local_port = int(args.local_port or ecfg.get("autodl_tunnel_local_port", 8202))
            tunnel_proc, backend_url, askpass_helper = open_tunnel_6006(
                snap, local_port=local_port, remote_port=args.remote_port
            )
            print(f"[autodl-pool] Using SSH tunnel endpoint: {backend_url}", flush=True)

        for shot in shots:
            result = cloud_runner.submit_and_run_workflow(
                Path(shot["workflow"]),
                backend_url=backend_url,
                account="autodl",
                session=args.session,
                output_dir=Path(shot["out"]),
                sage_policy=args.sage_policy,
                strict_baseline=not args.allow_non_baseline,
                timeout_s=args.timeout,
                upscale_2k=shot.get("upscale_2k"),
                provider="autodl",
            )
            result["autodl_instance_uuid"] = inst_id
            result["autodl_gpu_spec"] = used_gpu
            if shot.get("result_json"):
                _save_json(Path(shot["result_json"]), result)
            print(json.dumps(sanitize_record(result), ensure_ascii=False, indent=2))
        return 0
    finally:
        _close_tunnel(tunnel_proc, askpass_helper)
        try:
            stop_info = stop_and_optionally_release(client, inst_id, release=bool(release_after))
            print(f"[autodl-pool] Cleanup complete: {json.dumps(stop_info, ensure_ascii=False)}", flush=True)
        except Exception as exc:
            print(f"[autodl-pool] CRITICAL: {exc}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ecfg = _load_json(WORKSPACE_CONFIG_PATH, {})
    default_session = str(ecfg.get("autodl_default_session") or "autodl-h3")
    default_local_port = int(ecfg.get("autodl_tunnel_local_port") or 8202)

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="List AutoDL.Art instances (sanitized)")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("status", help="Get instance status and sanitized snapshot")
    p.add_argument("instance")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("stop", help="Power off and optionally release an AutoDL instance")
    p.add_argument("target", help="Instance UUID (pro-...) or session alias")
    p.add_argument("--release", action="store_true", help="Release instance after power_off")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("tunnel", help="Open local SSH port-forward to AutoDL ComfyUI 6006")
    p.add_argument("target", help="Instance UUID (pro-...) or session alias")
    p.add_argument("--local-port", type=int, default=default_local_port)
    p.add_argument("--remote-port", type=int, default=6006)
    p.set_defaults(func=cmd_tunnel)

    p = sub.add_parser("deploy-h3", help="Acquire AutoDL instance and deploy zero-download symlinks")
    p.add_argument("--profile", default="u32-1080p-2k")
    p.add_argument("--session", default=default_session)
    p.add_argument("--instance", default="")
    p.add_argument("--gpu", default="")
    p.add_argument("--app-uuid", default="")
    p.add_argument("--sage-policy", choices=["probe-then-bypass", "bypass", "require"], default="probe-then-bypass")
    p.add_argument("--remote-port", type=int, default=6006)
    p.add_argument("--no-fallback-create", action="store_true")
    p.add_argument("--stop-on-fail", action="store_true", default=True)
    p.set_defaults(func=cmd_deploy_h3)

    p = sub.add_parser("shoot", help="One-shot elastic AutoDL acquire + deploy + render + auto stop/release")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--batch-manifest", type=Path)
    source.add_argument("--workflow", type=Path)
    p.add_argument("--result-json", type=Path)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--profile", default="u32-1080p-2k")
    p.add_argument("--session", default=default_session)
    p.add_argument("--instance", default="")
    p.add_argument("--gpu", default="")
    p.add_argument("--app-uuid", default="")
    p.add_argument("--sage-policy", choices=["probe-then-bypass", "bypass", "require"], default="probe-then-bypass")
    p.add_argument("--remote-port", type=int, default=6006)
    p.add_argument("--local-port", type=int, default=default_local_port)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--allow-non-baseline", action="store_true")
    p.add_argument("--upscale-2k", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--release-after", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_shoot)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
