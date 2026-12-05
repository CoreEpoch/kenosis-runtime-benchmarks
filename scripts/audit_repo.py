#!/usr/bin/env python3
"""Hygiene audit for repository commits, working tree, and workflow artifacts.

Verifies that:
  1. No compiled binaries (ELF/PE/Mach-O, .so/.dll/.exe), native source
     archives, or model weight files (.onnx/.gguf/.safetensors/.bin) exist
     anywhere in the repository, git history, or uploaded artifact directory.
  2. No credential or private-key patterns appear in any tracked file, commit,
     or artifact.
  3. Every file in an artifact directory is listed with exact byte size and
     SHA-256 checksum.

Copyright 2026 Core Epoch LLC. Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

FORBIDDEN_EXTS = {
    ".rs", ".exe", ".dll", ".so", ".dylib", ".a", ".lib", ".o", ".obj",
    ".onnx", ".gguf", ".safetensors", ".tar", ".gz", ".zip", ".7z",
    ".bin", ".pt", ".pth",
}
ALLOWED_ARTIFACT_EXTS = {".json", ".svg", ".txt", ".md", ".csv"}

BINARY_MAGICS = (
    b"\x7fELF",            # Linux ELF
    b"MZ",                 # Windows PE/DLL
    b"\xcf\xfa\xed\xfe",   # Mach-O 64
    b"\xfe\xed\xfa\xcf",
    b"GGUF",               # GGUF model
    b"PK\x03\x04",         # ZIP archive
    b"\x1f\x8b",           # gzip archive
)

SECRET_REGEXES = [
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"BEGIN (RSA|EC|OPENSSH|PRIVATE) KEY"),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_blob(label: str, data: bytes, is_artifact: bool = False) -> list[str]:
    errs: list[str] = []
    ext = Path(label).suffix.lower()
    if ext in FORBIDDEN_EXTS:
        errs.append(f"forbidden extension: {label}")
    if is_artifact and ext not in ALLOWED_ARTIFACT_EXTS:
        errs.append(f"disallowed artifact extension ({ext}): {label}")
    if Path(label).name in ("Cargo.toml", "Cargo.lock"):
        errs.append(f"Rust manifest forbidden: {label}")
    for magic in BINARY_MAGICS:
        if data.startswith(magic):
            errs.append(f"binary/archive magic {magic!r} detected: {label}")
            break
    if b"\x00" in data[:8192]:
        errs.append(f"binary NUL bytes detected: {label}")
        return errs

    text = data.decode("utf-8", errors="replace")
    for rx in SECRET_REGEXES:
        if rx.search(text):
            errs.append(f"secret token pattern matched in {label}")
    return errs


def check_directory(root: Path, is_artifact: bool = False) -> tuple[list[dict], list[str]]:
    inventory: list[dict] = []
    errors: list[str] = []
    for p in sorted(root.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith(".git/"):
            continue
        if not is_artifact and ("/__pycache__/" in f"/{rel}" or rel.endswith(".pyc")):
            continue
        data = p.read_bytes()
        inventory.append({
            "file": rel,
            "bytes": len(data),
            "sha256": sha256_bytes(data),
        })
        errors.extend(check_blob(rel, data, is_artifact=is_artifact))
    return inventory, errors


def check_git_history(repo: Path) -> tuple[int, int, list[str]]:
    errors: list[str] = []
    revs = subprocess.check_output(
        ["git", "-C", str(repo), "rev-list", "--all"], text=True,
    ).splitlines()
    blobs_checked = 0
    for rev in revs:
        msg = subprocess.check_output(
            ["git", "-C", str(repo), "show", "-s", "--format=%B", rev], text=True,
        )
        errors.extend(check_blob(f"commit:{rev[:10]}:message", msg.encode("utf-8")))
        tree_lines = subprocess.check_output(
            ["git", "-C", str(repo), "ls-tree", "-r", rev], text=True,
        ).splitlines()
        for ln in tree_lines:
            meta, path = ln.split("\t", 1)
            _mode, obj_type, oid = meta.split()
            if obj_type != "blob":
                continue
            raw = subprocess.check_output(["git", "-C", str(repo), "cat-file", "blob", oid])
            blobs_checked += 1
            errors.extend(check_blob(f"{rev[:10]}:{path}", raw))
    return len(revs), blobs_checked, errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit repository, git history, or artifact directory for binary or secret leaks.")
    ap.add_argument("--check-dir", default=None, help="Artifact directory to inspect strictly (allowlist extensions + inventory).")
    ap.add_argument("--check-repo", default=None, help="Repository root to check working tree and every git commit.")
    ap.add_argument("--json-out", default=None, help="Optional JSON inventory/report path.")
    args = ap.parse_args()

    if not args.check_dir and not args.check_repo:
        ap.error("Provide --check-dir and/or --check-repo")

    report: dict = {"ok": True, "errors": []}

    if args.check_dir:
        d = Path(args.check_dir)
        inv, errs = check_directory(d, is_artifact=True)
        report["artifact_dir"] = str(d)
        report["artifact_files"] = inv
        report["errors"].extend(errs)
        print(f"=== Artifact Inventory ({len(inv)} files) ===")
        for item in inv:
            print(f"  {item['sha256']}  {item['bytes']:>10d}  {item['file']}")

    if args.check_repo:
        r = Path(args.check_repo)
        inv, errs = check_directory(r, is_artifact=False)
        report["repo_working_tree_files"] = len(inv)
        report["errors"].extend(errs)
        if (r / ".git").exists():
            n_commits, n_blobs, herrs = check_git_history(r)
            report["git_commits_checked"] = n_commits
            report["git_blobs_checked"] = n_blobs
            report["errors"].extend(herrs)
            print(f"=== Git History Audit: {n_commits} commit(s), {n_blobs} blob(s) checked ===")

    report["ok"] = len(report["errors"]) == 0
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if report["errors"]:
        print("\nAUDIT FAILED:", file=sys.stderr)
        for e in report["errors"]:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    print("AUDIT PASSED: zero binaries, zero model weights, zero secrets.")


if __name__ == "__main__":
    main()
