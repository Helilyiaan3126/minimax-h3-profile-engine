#!/usr/bin/env python3
"""Portable CI & pre-commit repository hygiene scanner (stdlib-only).

Checks staged or repository files for secrets, forbidden binary/credential files,
oversized files (> 5 MB), and machine-specific paths without printing secret values.
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

MAX_FILE_BYTES = 5 * 1024 * 1024

SKIP_DIR_NAMES = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

FORBIDDEN_NAME_GLOBS = (
    "*cookie*",
    ".secrets",
    "id_ed25519*",
    "id_rsa*",
    "*.pem",
    "*.pfx",
    "*.key",
    "*.db",
    "*.sqlite",
    "*.sqlite3",
    "*.exe",
    "*.dll",
)

ALLOWED_ENV_NAMES = {".env.example", ".env.sample", ".env.template"}

PLACEHOLDER_VALUES = {
    "fake-test-key",
    "your-api-key",
    "your_api_key",
    "your-token",
    "your_token",
    "changeme",
    "placeholder",
    "example",
    "dummy",
    "redacted",
}

TEXT_EXTENSIONS = {
    ".py", ".pyw", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
    ".html", ".htm", ".css", ".scss", ".json", ".md", ".txt",
    ".ps1", ".psm1", ".sh", ".bash", ".bat", ".cmd",
    ".yml", ".yaml", ".toml", ".ini", ".cfg", ".conf", ".env",
    ".example", ".sample", ".template", ".svg", ".xml", ".csv",
}

HARDCODED_ASSIGN_RX = re.compile(
    r"""(?i)\b(?:api[_-]?key|password|passwd|secret[_-]?key|enc[_-]?key|passphrase_hex)\s*[:=]\s*["']([^"'\r\n]{4,})["']"""
)

RULES: list[tuple[str, re.Pattern[str]]] = [
    ("token_github_classic", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("token_github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("token_huggingface", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("token_openai_like", re.compile(r"\bsk-[A-Za-z0-9]{16,}\b")),
    ("private_key_header", re.compile(r"BEGIN [A-Z ]+ PRIVATE KEY")),
    ("sqlcipher_pragma_key", re.compile(r"(?i)\bpragma\s+key\s*=")),
    ("win_user_path", re.compile(r"(?i)[A-Za-z]:\x5cUsers\x5c[^\x5c\s\"'`]+")),
    ("local_hostname", re.compile(r"DESKTOP-[A-Z0-9]+")),
    ("wechat_wxid", re.compile(r"(?i)\bwxid_[a-z0-9_]+\b")),
    ("wechat_chatroom", re.compile(r"\x40chatroom\b")),
    ("tailscale_ip_or_domain", re.compile(r"(?i)(?:\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b|[a-z0-9.-]+\.ts\.net\b)")),
    ("hardcoded_drive_path", re.compile(r"(?i)[EF]:\x5c")),
]


def is_placeholder(val: str) -> bool:
    v = val.strip().lower()
    if v in PLACEHOLDER_VALUES:
        return True
    if v.startswith("<") and v.endswith(">"):
        return True
    if v.startswith("${") or v.startswith("__"):
        return True
    if "fake" in v or "dummy" in v or "example" in v or "placeholder" in v:
        return True
    return False


def check_filename(rel_path: Path) -> str | None:
    name = rel_path.name.lower()
    if (name == ".env" or name.startswith(".env.")) and name not in ALLOWED_ENV_NAMES:
        return "forbidden_env_file"
    for pattern in FORBIDDEN_NAME_GLOBS:
        if fnmatch.fnmatch(name, pattern):
            return f"forbidden_filename({pattern})"
    return None


def iter_repo_files(root: Path) -> list[Path]:
    result: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in SKIP_DIR_NAMES for part in rel_parts):
            continue
        result.append(p)
    return sorted(result)


def iter_staged_files(root: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--cached", "--name-only", "--diff-filter=ACM", "-z"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff --cached failed with code {proc.returncode}")
    files: list[Path] = []
    for raw in proc.stdout.split(b"\x00"):
        if not raw:
            continue
        rel = raw.decode("utf-8", errors="replace")
        p = root / rel
        if p.is_file():
            files.append(p)
    return sorted(files)


def scan_files(root: Path, files: list[Path]) -> list[str]:
    findings: list[str] = []
    for p in files:
        rel = p.relative_to(root)
        fname_issue = check_filename(rel)
        if fname_issue:
            findings.append(f"{rel}:0: {fname_issue}")
            continue
        try:
            size = p.stat().st_size
        except OSError as exc:
            findings.append(f"{rel}:0: stat_error({exc})")
            continue
        if size > MAX_FILE_BYTES:
            findings.append(f"{rel}:0: file_too_large({size}_bytes)")
            continue
        ext = p.suffix.lower()
        name_lower = p.name.lower()
        if ext not in TEXT_EXTENSIONS and name_lower not in {"dockerfile", "makefile", ".gitignore", ".gitattributes", "license"}:
            continue
        try:
            text = p.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            findings.append(f"{rel}:0: read_error({exc})")
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in RULES:
                if pattern.search(line):
                    findings.append(f"{rel}:{lineno}: {rule_name}")
            for m in HARDCODED_ASSIGN_RX.finditer(line):
                if not is_placeholder(m.group(1)):
                    findings.append(f"{rel}:{lineno}: hardcoded_secret_assignment")
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Portable repository hygiene scanner")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root directory")
    parser.add_argument("--staged", action="store_true", help="Scan only git staged files")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    if not root.is_dir():
        print(f"ERROR: root not found: {root}", file=sys.stderr)
        return 2

    files = iter_staged_files(root) if args.staged else iter_repo_files(root)
    findings = scan_files(root, files)
    if findings:
        print(f"[check_hygiene] FAILED ({len(findings)} issue(s)) in {root}:", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(f"[check_hygiene] OK ({len(files)} file(s) scanned, 0 issues) in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
