"""Multi-account Google Colab pool wrapper around google-colab-cli.

Isolates OAuth2 refresh tokens per account in OS keyring (`obj004-colab-pool`)
and isolates `sessions.json` under `data/colab/accounts/<account>/`.
Provides two-step remote OAuth, built-in SSH 429 cooldown/retry, base64 single-line
script execution, single-stream tar Cobijada baseline deployment (including local
push for H3_speed_slider_1.1.safetensors), remote runtime manifest caching, and
native `ssh -L` port forwarding.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
from importlib import resources
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "colab"
ACCOUNTS_DIR = DATA_DIR / "accounts"
LOGS_DIR = ROOT / "logs" / "cloud"
SSH_KEY_PATH = DATA_DIR / "id_ed25519"
BASELINE_CONFIG_PATH = ROOT / "profiles" / "cloud_baseline.json"
WORKSPACE_CONFIG_PATH = ROOT / "engine_config.json"
KEYRING_SERVICE = "obj004-colab-pool"
DEFAULT_SSH_COOLDOWN = 12.0
MINIMAL_SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/colaboratory",
]


def _load_json(path: Path, default=None):
    if not path.is_file():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _valid_account(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,32}", name):
        raise SystemExit(f"Invalid account name: {name!r}")
    return name


def _valid_session(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name):
        raise SystemExit(f"Invalid session name: {name!r}")
    return name


def _account_dir(account: str) -> Path:
    d = ACCOUNTS_DIR / _valid_account(account)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sessions_path(account: str) -> Path:
    return _account_dir(account) / "sessions.json"


def _pending_auth_path(account: str) -> Path:
    return _account_dir(account) / "pending_auth.json"


def _meta_path(account: str) -> Path:
    return _account_dir(account) / "meta.json"


def _ssh_state_path(account: str) -> Path:
    return _account_dir(account) / "ssh_state.json"


def runtime_manifest_cache_path(account: str, session: str) -> Path:
    return _account_dir(account) / f"runtime_{_valid_session(session)}.json"


def _cooldown_seconds() -> float:
    cfg = _load_json(BASELINE_CONFIG_PATH, {})
    return float(cfg.get("ssh_cooldown_seconds", DEFAULT_SSH_COOLDOWN))


def _wait_ssh_cooldown(account: str, session: str, quiet: bool = False) -> None:
    cd = _cooldown_seconds()
    state = _load_json(_ssh_state_path(account), {})
    last_end = float(state.get(session, 0.0) or 0.0)
    remaining = (last_end + cd) - time.time()
    if remaining > 0.2:
        if not quiet:
            print(f"[colab-pool] SSH cooldown for {account}/{session}: waiting {remaining:.1f}s to avoid HTTP 429...", flush=True)
        time.sleep(remaining)


def _record_ssh_end(account: str, session: str) -> None:
    path = _ssh_state_path(account)
    state = _load_json(path, {})
    state[session] = time.time()
    _save_json(path, state)


def _bind_account(account: str):
    """Monkey-patch colab_cli.auth to isolate keyring slot per account."""
    import colab_cli.auth as cauth

    cauth.KEYRING_SERVICE_NAME = KEYRING_SERVICE
    cauth.KEYRING_USERNAME = f"oauth_token:{_valid_account(account)}"
    cauth.LEGACY_TOKEN_PATH = str(_account_dir(account) / ".no-legacy-token")
    mp = _meta_path(account)
    if mp.exists():
        try:
            scopes = json.loads(mp.read_text(encoding="utf-8")).get("scopes")
            if isinstance(scopes, list) and scopes:
                cauth.PUBLIC_SCOPES = list(scopes)
        except Exception:
            pass
    return cauth


def _load_client_config() -> dict:
    cfg_file = resources.files("colab_cli").joinpath("oauth_config.json")
    return json.loads(cfg_file.read_text(encoding="utf-8"))


def _ensure_ssh_key() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pub = Path(str(SSH_KEY_PATH) + ".pub")
    if not SSH_KEY_PATH.exists() or not pub.exists():
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(SSH_KEY_PATH), "-q"],
            check=True,
        )
    return SSH_KEY_PATH


def cmd_auth_url(args: argparse.Namespace) -> int:
    from google_auth_oauthlib.flow import InstalledAppFlow

    cauth = _bind_account(args.account)
    scopes = list(MINIMAL_SCOPES) if args.minimal else list(cauth.PUBLIC_SCOPES)
    client_config = _load_client_config()
    flow = InstalledAppFlow.from_client_config(client_config, scopes)
    flow.redirect_uri = cauth.REMOTE_REDIRECT_URI
    auth_url, state = flow.authorization_url(prompt="consent", token_usage="remote")

    pending = {
        "account": args.account,
        "code_verifier": flow.code_verifier,
        "state": state,
        "redirect_uri": cauth.REMOTE_REDIRECT_URI,
        "scopes": scopes,
    }
    _pending_auth_path(args.account).write_text(
        json.dumps(pending, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"account": args.account, "scopes": scopes, "auth_url": auth_url}, ensure_ascii=False, indent=2))
    return 0


def cmd_auth_finish(args: argparse.Namespace) -> int:
    os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
    from google_auth_oauthlib.flow import InstalledAppFlow
    import keyring

    pending_path = _pending_auth_path(args.account)
    if not pending_path.exists():
        raise SystemExit(f"No pending auth for account {args.account!r}. Run auth-url first.")
    pending = json.loads(pending_path.read_text(encoding="utf-8"))

    cauth = _bind_account(args.account)
    scopes = pending.get("scopes") or list(cauth.PUBLIC_SCOPES)
    client_config = _load_client_config()
    flow = InstalledAppFlow.from_client_config(
        client_config,
        scopes,
        code_verifier=pending.get("code_verifier"),
        autogenerate_code_verifier=False,
    )
    flow.redirect_uri = pending["redirect_uri"]
    flow.fetch_token(code=args.code.strip())
    creds = flow.credentials
    granted_scopes = list(creds.scopes) if getattr(creds, "scopes", None) else scopes

    keyring.set_password(KEYRING_SERVICE, f"oauth_token:{args.account}", creds.to_json())
    pending_path.unlink(missing_ok=True)

    from google.auth.transport import requests as g_requests

    authed = g_requests.AuthorizedSession(creds)
    email = ""
    try:
        resp = authed.get("https://www.googleapis.com/oauth2/v2/userinfo", timeout=15)
        if resp.ok:
            email = resp.json().get("email", "")
    except Exception:
        pass

    meta = {"account": args.account, "email": email, "scopes": granted_scopes}
    try:
        meta["ccu_info"] = _fetch_raw_ccu_info(authed)
    except Exception as exc:
        meta["usage_error"] = str(exc)

    _meta_path(args.account).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


def _fetch_raw_ccu_info(authed) -> dict:
    from urllib.parse import urljoin
    from colab_cli.client import (
        ACCEPT_JSON_HEADER,
        COLAB_CLIENT_AGENT_HEADER,
        Prod,
        TUN_ENDPOINT,
    )

    url = urljoin(Prod().domain, f"{TUN_ENDPOINT}/ccu-info")
    resp = authed.get(
        url,
        params={"authuser": "0"},
        headers={
            ACCEPT_JSON_HEADER["key"]: ACCEPT_JSON_HEADER["value"],
            COLAB_CLIENT_AGENT_HEADER["key"]: COLAB_CLIENT_AGENT_HEADER["value"],
        },
        timeout=15,
    )
    resp.raise_for_status()
    text = resp.text
    if text.startswith(")]}'\n"):
        text = text[5:]
    return json.loads(text)


def query_quotas_data() -> list[dict]:
    rows = []
    if ACCOUNTS_DIR.exists():
        for entry in sorted(ACCOUNTS_DIR.iterdir()):
            if not entry.is_dir():
                continue
            acc = entry.name
            meta = _load_json(entry / "meta.json", {})
            row = {"account": acc, "email": meta.get("email", "")}
            try:
                cauth = _bind_account(acc)
                sess = cauth.get_credentials()
                row["ccu_info"] = _fetch_raw_ccu_info(sess)
            except Exception as exc:
                row["error"] = str(exc)
            rows.append(row)
    return rows


def cmd_quotas(_args: argparse.Namespace) -> int:
    print(json.dumps(query_quotas_data(), ensure_ascii=False, indent=2))
    return 0


def list_accounts_data() -> list[dict]:
    import keyring

    rows = []
    if ACCOUNTS_DIR.exists():
        for entry in sorted(ACCOUNTS_DIR.iterdir()):
            if not entry.is_dir():
                continue
            acc = entry.name
            auth_err = None
            try:
                has_token = bool(keyring.get_password(KEYRING_SERVICE, f"oauth_token:{acc}"))
            except Exception as exc:
                has_token = None
                auth_err = str(exc)
            meta = _load_json(entry / "meta.json", {})
            sessions = _load_json(entry / "sessions.json", {})
            row = {
                "account": acc,
                "authenticated": has_token,
                "email": meta.get("email", ""),
                "sessions": list(sessions.keys()),
                "cached_ccu_info": meta.get("ccu_info"),
            }
            if auth_err:
                row["auth_check_error"] = auth_err
            rows.append(row)
    return rows


def cmd_accounts(_args: argparse.Namespace) -> int:
    print(json.dumps(list_accounts_data(), ensure_ascii=False, indent=2))
    return 0


def _invoke_colab(account: str, colab_args: list[str]) -> int:
    _bind_account(account)
    from colab_cli.cli import app

    full_args = ["--config", str(_sessions_path(account)), *colab_args]
    try:
        app(args=full_args, prog_name="colab", standalone_mode=False)
        return 0
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1


def cmd_exec(args: argparse.Namespace) -> int:
    rest = list(args.colab_args)
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not rest:
        raise SystemExit("Pass colab arguments after `--`, e.g. exec main -- usage")
    return _invoke_colab(args.account, rest)


def cmd_stop(args: argparse.Namespace) -> int:
    rc = _invoke_colab(args.account, ["stop", "-s", args.session])
    cache_path = runtime_manifest_cache_path(args.account, args.session)
    if cache_path.is_file():
        data = _load_json(cache_path, {})
        data["stopped_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        data["state"] = "stopped"
        _save_json(cache_path, data)
    return rc


def cmd_proxy(args: argparse.Namespace) -> int:
    key = _ensure_ssh_key()
    colab_args = ["ssh", "--proxy-mode", "-s", args.session, "-i", str(key)]
    if args.gpu:
        colab_args += ["--gpu", args.gpu]
    if args.high_mem:
        colab_args.append("--high-mem")
    if args.rm:
        colab_args.append("--rm")
    return _invoke_colab(args.account, colab_args)


def _proxy_command_str(account: str, session: str) -> str:
    py = Path(sys.executable).resolve().as_posix()
    script = Path(__file__).resolve().as_posix()
    return f"{py} {script} proxy {account} -s {session}"


def _ssh_base(account: str, session: str) -> list[str]:
    key = _ensure_ssh_key()
    return [
        "ssh",
        "-i",
        str(key),
        "-o",
        f"ProxyCommand={_proxy_command_str(account, session)}",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={os.devnull}",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "LogLevel=ERROR",
    ]


def _is_ssh_429_collision(output: str, elapsed_s: float) -> bool:
    """True only when Colab rejected the SSH handshake with HTTP 429 (never after long execution)."""
    return elapsed_s < 45.0 and ("HTTP 429" in output or "Already-active SSH" in output)


def _run_ssh_streaming(
    account: str,
    session: str,
    remote_cmd: str,
    *,
    input_bytes: bytes | None = None,
    log_path: Path | None = None,
    max_retries: int = 6,
    capture_lines: list[str] | None = None,
    timeout_s: float | None = None,
    stall_timeout_s: float | None = None,
) -> int:
    """Run an SSH command with 429 handshake retry, live streaming, and hard wall/stall watchdogs."""
    ssh_args = _ssh_base(account, session) + ["-T", "root@colab-runtime", remote_cmd]
    for attempt in range(1, max_retries + 1):
        _wait_ssh_cooldown(account, session)
        log_fh = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            mode = "w" if attempt == 1 else "a"
            log_fh = log_path.open(mode, encoding="utf-8")
            if attempt > 1:
                log_fh.write(f"\n[colab-pool] Retry attempt {attempt}/{max_retries}\n")
                log_fh.flush()
        collected: list[str] = []
        attempt_start = time.time()
        last_output = [attempt_start]
        watchdog_reason: list[str] = []
        stop_wd = threading.Event()
        wd_thread: threading.Thread | None = None
        try:
            proc = subprocess.Popen(
                ssh_args,
                stdin=subprocess.PIPE if input_bytes is not None else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
            if timeout_s is not None or stall_timeout_s is not None:
                def _watchdog() -> None:
                    while not stop_wd.wait(0.5):
                        now = time.time()
                        if timeout_s is not None and (now - attempt_start) >= timeout_s:
                            watchdog_reason.append(f"wall_timeout>{timeout_s:.0f}s")
                            break
                        if stall_timeout_s is not None and (now - last_output[0]) >= stall_timeout_s:
                            watchdog_reason.append(f"output_stall>{stall_timeout_s:.0f}s")
                            break
                    if watchdog_reason and proc.poll() is None:
                        msg = f"\n[colab-pool] WATCHDOG KILLED SSH ({watchdog_reason[0]}) to prevent silent hang!\n"
                        sys.stdout.write(msg)
                        sys.stdout.flush()
                        if log_fh is not None:
                            try:
                                log_fh.write(msg)
                                log_fh.flush()
                            except Exception:
                                pass
                        collected.append(msg)
                        try:
                            proc.kill()
                        except Exception:
                            pass

                wd_thread = threading.Thread(target=_watchdog, daemon=True)
                wd_thread.start()

            if input_bytes is not None and proc.stdin is not None:
                try:
                    proc.stdin.write(input_bytes)
                    proc.stdin.flush()
                except BrokenPipeError:
                    pass
                finally:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
            assert proc.stdout is not None
            for raw_line in iter(proc.stdout.readline, b""):
                last_output[0] = time.time()
                line = raw_line.decode("utf-8", errors="replace")
                sys.stdout.write(line)
                sys.stdout.flush()
                if log_fh is not None:
                    log_fh.write(line)
                    log_fh.flush()
                collected.append(line)
            rc = proc.wait()
            if watchdog_reason:
                rc = 124
        finally:
            stop_wd.set()
            if wd_thread is not None:
                wd_thread.join(timeout=2)
            if log_fh is not None:
                log_fh.close()
            _record_ssh_end(account, session)

        elapsed = time.time() - attempt_start
        joined = "".join(collected)
        if rc == 0:
            if capture_lines is not None:
                capture_lines.extend(collected)
            return 0
        if not watchdog_reason and _is_ssh_429_collision(joined, elapsed) and attempt < max_retries:
            wait_s = int(_cooldown_seconds())
            print(f"[colab-pool] SSH 429 lock detected (attempt {attempt}/{max_retries}); cooling down {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue
        if capture_lines is not None:
            capture_lines.extend(collected)
        return rc
    return 1


def cmd_ssh_cmd(args: argparse.Namespace) -> int:
    remote_cmd = list(args.remote_cmd)
    if remote_cmd and remote_cmd[0] == "--":
        remote_cmd = remote_cmd[1:]
    if not remote_cmd:
        raise SystemExit("Pass remote command after `--`, e.g. ssh-cmd head1 -s obj004-h3 -- nvidia-smi")
    line = remote_cmd[0] if len(remote_cmd) == 1 else " ".join(remote_cmd)
    return _run_ssh_streaming(args.account, args.session, f"cd /content 2>/dev/null; {line}")


def cmd_ssh_b64(args: argparse.Namespace) -> int:
    if args.file:
        script_text = Path(args.file).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    elif args.script:
        script_text = args.script.replace("\r\n", "\n")
    else:
        raise SystemExit("Pass --file or --script to ssh-b64")
    b64 = base64.b64encode(script_text.encode("utf-8")).decode("ascii")
    return _run_ssh_streaming(args.account, args.session, f"echo {b64} | base64 -d | bash")


def build_deploy_tar_bytes(profile: str) -> tuple[bytes, list[dict]]:
    """Build an in-memory POSIX tar bundle containing bootstrap script, baseline config, and local_push assets.

    Validates all local_push assets against exact expected byte sizes BEFORE touching Colab (0 CU wasted).
    """
    script_path = ROOT / "profiles" / "colab_h3_bootstrap.sh"
    if not script_path.is_file():
        raise SystemExit(f"Missing bootstrap script: {script_path}")
    if not BASELINE_CONFIG_PATH.is_file():
        raise SystemExit(f"Missing baseline config: {BASELINE_CONFIG_PATH}")

    cfg = _load_json(BASELINE_CONFIG_PATH)
    if profile not in cfg.get("profiles", {}):
        raise SystemExit(f"Unsupported profile {profile!r}. Choose from: {list(cfg.get('profiles', {}))}")

    ws = _load_json(WORKSPACE_CONFIG_PATH, {})
    model_root = Path(ws.get("model_root") or os.environ.get("H3_MODELS_DIR", "./models"))

    buf = io.BytesIO()
    pushed: list[dict] = []
    with tarfile.open(fileobj=buf, mode="w") as tf:
        def add_bytes(arcname: str, data: bytes, mode: int = 0o644) -> None:
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(data)
            ti.mode = mode
            ti.mtime = int(time.time())
            tf.addfile(ti, io.BytesIO(data))

        add_bytes("colab_h3_bootstrap.sh", script_path.read_bytes().replace(b"\r\n", b"\n"), mode=0o755)
        add_bytes("cloud-baseline.json", BASELINE_CONFIG_PATH.read_bytes().replace(b"\r\n", b"\n"), mode=0o644)

        hf_token = (os.environ.get("HF_TOKEN") or "").strip()
        if not hf_token:
            try:
                import keyring
                hf_token = (keyring.get_password(KEYRING_SERVICE, "hf_token") or "").strip()
            except Exception:
                hf_token = ""
        if not hf_token:
            for cand in (Path.home() / ".cache" / "huggingface" / "token", Path.home() / ".huggingface" / "token"):
                if cand.is_file():
                    hf_token = cand.read_text(encoding="utf-8", errors="ignore").strip()
                    if hf_token:
                        break
        if hf_token:
            add_bytes(".hf_token", (hf_token + "\n").encode("utf-8"), mode=0o600)

        wheels_dir = DATA_DIR / "wheels"
        if wheels_dir.is_dir():
            for whl in sorted(wheels_dir.glob("*.whl")):
                add_bytes(f"local_wheels/{whl.name}", whl.read_bytes(), mode=0o644)
                pushed.append({"key": f"wheel:{whl.name}", "local": str(whl), "arcname": f"local_wheels/{whl.name}", "size_bytes": whl.stat().st_size})

        for key in cfg["profiles"][profile]["assets"]:
            spec = cfg["assets"][key]
            if spec.get("source") != "local_push":
                continue
            rel = spec.get("local_relpath") or f"{spec['subdir']}/{spec['filename']}"
            local_file = model_root / rel
            if not local_file.is_file():
                raise SystemExit(f"Local push asset missing before deploy: {local_file}")
            actual = local_file.stat().st_size
            expected = int(spec["size_bytes"])
            if actual != expected:
                raise SystemExit(
                    f"Local push asset size mismatch for {local_file}: got {actual:,} B, expected {expected:,} B"
                )
            arcname = f"local_push/{spec['subdir']}/{spec['filename']}"
            add_bytes(arcname, local_file.read_bytes(), mode=0o644)
            pushed.append({"key": key, "local": str(local_file), "arcname": arcname, "size_bytes": actual})

    return buf.getvalue(), pushed


def _extract_manifest_from_lines(lines: list[str]) -> dict | None:
    joined = "".join(lines)
    marker = "[h3-bootstrap] MANIFEST_SUMMARY:\n"
    idx = joined.rfind(marker)
    if idx < 0:
        return None
    tail = joined[idx + len(marker) :].strip()
    start = tail.find("{")
    end = tail.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(tail[start : end + 1])
    except Exception:
        return None


def _resolve_profile(args: argparse.Namespace) -> str:
    if getattr(args, "profile", None):
        return args.profile
    branch = getattr(args, "branch", None)
    if branch == "fl2va":
        return "fl2va-8step"
    if branch == "both":
        return "cobijada-both"
    if branch == "ref2va":
        return "cobijada-ref2va"
    cfg = _load_json(BASELINE_CONFIG_PATH, {})
    return str(cfg.get("default_profile") or "u32-1080p-2k")


def cmd_deploy_h3(args: argparse.Namespace) -> int:
    profile = _resolve_profile(args)
    sage_policy = args.sage_policy

    # Validate local staging & local_push weights BEFORE allocating any Colab GPU (0 CU risk).
    tar_bytes, pushed = build_deploy_tar_bytes(profile)
    print(
        f"[colab-pool] Prepared deploy bundle: profile={profile} sage_policy={sage_policy} "
        f"bundle={len(tar_bytes)/1024**2:.2f} MiB local_push={[p['key'] for p in pushed]}",
        flush=True,
    )

    sp = _sessions_path(args.account)
    existing = _load_json(sp, {})
    created_new = False
    if args.session not in existing:
        new_args = ["new", "-s", args.session]
        if args.gpu:
            new_args += ["--gpu", args.gpu]
        if args.high_mem:
            new_args.append("--high-mem")
        print(f"[colab-pool] Allocating new Colab session {args.account}/{args.session} (gpu={args.gpu}, high_mem={args.high_mem})...", flush=True)
        rc = _invoke_colab(args.account, new_args)
        if rc != 0:
            return rc
        created_new = True

    log_path = Path(args.log_file) if args.log_file else (LOGS_DIR / f"deploy_{args.account}_{args.session}.log")
    remote_cmd = (
        "rm -rf /content/.obj004_stage && mkdir -p /content/.obj004_stage && "
        "tar -xf - -C /content/.obj004_stage && "
        f"bash /content/.obj004_stage/colab_h3_bootstrap.sh "
        f"--profile {profile} --sage-policy {sage_policy} "
        f"--stage-dir /content/.obj004_stage --port {args.remote_port}"
    )

    captured: list[str] = []
    rc = _run_ssh_streaming(
        args.account,
        args.session,
        remote_cmd,
        input_bytes=tar_bytes,
        log_path=log_path,
        capture_lines=captured,
        timeout_s=1200,
        stall_timeout_s=240,
    )

    if rc != 0:
        print(f"[colab-pool] Bootstrap failed with rc={rc}.", flush=True)
        if args.stop_on_bootstrap_fail:
            print(f"[colab-pool] Stopping {args.account}/{args.session} immediately to halt CU billing (bootstrap-phase failure).", flush=True)
            _invoke_colab(args.account, ["stop", "-s", args.session])
        return rc

    manifest = _extract_manifest_from_lines(captured)
    if manifest:
        manifest.update(
            account=args.account,
            session=args.session,
            requested_gpu=args.gpu,
            created_new=created_new,
            state="ready",
            cached_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            deploy_log=str(log_path),
        )
        _save_json(runtime_manifest_cache_path(args.account, args.session), manifest)
        print(f"[colab-pool] Cached verified runtime manifest -> {runtime_manifest_cache_path(args.account, args.session)}", flush=True)
    return 0


def cmd_verify_remote(args: argparse.Namespace) -> int:
    captured: list[str] = []
    rc = _run_ssh_streaming(
        args.account,
        args.session,
        "cat /content/h3_runtime_manifest.json",
        capture_lines=captured,
    )
    if rc != 0:
        return rc
    raw = "".join(captured).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise SystemExit("Remote /content/h3_runtime_manifest.json did not return valid JSON")
    manifest = json.loads(raw[start : end + 1])
    manifest.update(
        account=args.account,
        session=args.session,
        state="ready",
        cached_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    _save_json(runtime_manifest_cache_path(args.account, args.session), manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def cmd_tunnel(args: argparse.Namespace) -> int:
    ssh_args = _ssh_base(args.account, args.session) + [
        "-N",
        "-L",
        f"127.0.0.1:{args.local_port}:127.0.0.1:{args.remote_port}",
        "root@colab-runtime",
    ]
    max_retries = 6
    for attempt in range(1, max_retries + 1):
        _wait_ssh_cooldown(args.account, args.session)
        print(
            json.dumps(
                {
                    "account": args.account,
                    "session": args.session,
                    "local": f"http://127.0.0.1:{args.local_port}",
                    "remote": f"127.0.0.1:{args.remote_port}",
                    "attempt": attempt,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        t0 = time.time()
        collected: list[str] = []
        try:
            proc = subprocess.Popen(ssh_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
            assert proc.stdout is not None
            for raw_line in iter(proc.stdout.readline, b""):
                line = raw_line.decode("utf-8", errors="replace")
                sys.stdout.write(line)
                sys.stdout.flush()
                collected.append(line)
            rc = proc.wait()
        finally:
            _record_ssh_end(args.account, args.session)

        joined = "".join(collected)
        if rc == 0:
            return 0
        # Retry fast 429 SSH lock collisions right after deploy-h3 exits
        if ("HTTP 429" in joined or "Already-active SSH" in joined) and (time.time() - t0) < 30 and attempt < max_retries:
            wait_s = int(_cooldown_seconds()) + 4
            print(f"[colab-pool] Tunnel hit SSH 429 lock (attempt {attempt}/{max_retries}); retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue
        return rc
    return 1


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in raw:
        idx = raw.index("--")
        passthrough = raw[idx + 1 :]
        raw = raw[:idx]

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("auth-url", help="Generate OAuth URL for an account")
    p.add_argument("account")
    p.add_argument("--minimal", action="store_true", help="Only request openid, userinfo.email, and colaboratory (no Drive/GCP)")
    p.set_defaults(func=cmd_auth_url)

    p = sub.add_parser("auth-finish", help="Finish OAuth flow with pasted authorization code")
    p.add_argument("account")
    p.add_argument("code")
    p.set_defaults(func=cmd_auth_finish)

    p = sub.add_parser("accounts", help="List configured accounts")
    p.set_defaults(func=cmd_accounts)

    p = sub.add_parser("quotas", help="Query live compute-unit balance and eligible GPUs for all accounts")
    p.set_defaults(func=cmd_quotas)

    p = sub.add_parser("exec", help="Run any google-colab-cli command under an isolated account")
    p.add_argument("account")
    p.set_defaults(func=cmd_exec)

    p = sub.add_parser("stop", help="Stop a Colab session and mark local runtime cache stopped")
    p.add_argument("account")
    p.add_argument("-s", "--session", default="obj004-h3")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("proxy", help="Internal OpenSSH ProxyCommand bridge")
    p.add_argument("account")
    p.add_argument("-s", "--session", required=True)
    p.add_argument("--gpu")
    p.add_argument("--high-mem", action="store_true")
    p.add_argument("--rm", action="store_true")
    p.set_defaults(func=cmd_proxy)

    p = sub.add_parser("ssh-cmd", help="Run a one-shot remote command via isolated SSH proxy (with 429 cooldown)")
    p.add_argument("account")
    p.add_argument("-s", "--session", required=True)
    p.set_defaults(func=cmd_ssh_cmd)

    p = sub.add_parser("ssh-b64", help="Run a multi-line bash script safely via base64 pipe (with 429 cooldown)")
    p.add_argument("account")
    p.add_argument("-s", "--session", required=True)
    p.add_argument("--file", help="Path to local bash script file")
    p.add_argument("--script", help="Inline bash script text")
    p.set_defaults(func=cmd_ssh_b64)

    base_cfg = _load_json(BASELINE_CONFIG_PATH, {})
    p = sub.add_parser("deploy-h3", help="Create (if needed) and bootstrap ComfyUI + U32 1080P/2K & Cobijada H3 baseline on Colab")
    p.add_argument("account")
    p.add_argument("-s", "--session", default=base_cfg.get("default_session", "obj004-h3"))
    p.add_argument("--gpu", default=base_cfg.get("default_gpu", "A100"), help="GPU type if creating a new session (A100, G4, H100, L4)")
    p.add_argument("--high-mem", action="store_true")
    p.add_argument(
        "--profile",
        choices=sorted(base_cfg.get("profiles", {}).keys())
        or ["u32-1080p-2k", "cobijada-ref2va", "cobijada-both", "fl2va-8step"],
        default=None,
    )
    p.add_argument("--sage-policy", choices=["probe-then-bypass", "bypass", "require"], default="probe-then-bypass")
    p.add_argument("--preset", choices=["int8", "bf16"], default="int8", help="Legacy flag (mapped to INT8 baseline)")
    p.add_argument("--branch", choices=["u32", "ref2va", "fl2va", "both"], default=None, help="Legacy flag (mapped to --profile)")
    p.add_argument("--te", choices=["int8", "nvfp4"], default="int8", help="Legacy flag (mapped to Qwen3-VL INT8)")
    p.add_argument("--remote-port", type=int, default=8188)
    p.add_argument("--log-file", help="Optional path to tee live deploy output")
    p.add_argument("--stop-on-bootstrap-fail", action=argparse.BooleanOptionalAction, default=True)
    p.set_defaults(func=cmd_deploy_h3)

    p = sub.add_parser("verify-remote", help="Fetch and cache remote /content/h3_runtime_manifest.json")
    p.add_argument("account")
    p.add_argument("-s", "--session", default="obj004-h3")
    p.set_defaults(func=cmd_verify_remote)

    p = sub.add_parser("tunnel", help="Forward remote port to local 127.0.0.1:<local_port>")
    p.add_argument("account")
    p.add_argument("-s", "--session", required=True)
    p.add_argument("--local-port", type=int, default=8201)
    p.add_argument("--remote-port", type=int, default=8188)
    p.set_defaults(func=cmd_tunnel)

    args = parser.parse_args(raw)
    args.colab_args = passthrough
    args.remote_cmd = passthrough
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
