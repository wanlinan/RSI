#!/usr/bin/env bash
# User-local installation from an existing checkout. No downloads or sudo.
set -eu
umask 077
python=${PYTHON:-python3}
if ! command -v "$python" >/dev/null; then
    echo "Python 3.10+ is required. Set PYTHON=/path/to/python3 and retry." >&2
    exit 1
fi

exec "$python" -IB - "$0" "$@" <<'PY'
import argparse
import hashlib
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

if sys.platform != "linux" or sys.version_info < (3, 10):
    sys.exit("RSI requires Linux and Python 3.10+.")

parser = argparse.ArgumentParser(prog="bash install.sh")
parser.add_argument("--prefix", default="~/.local", help="installation root (default: ~/.local)")
args = parser.parse_args(sys.argv[2:])
if not args.prefix.strip():
    parser.error("empty prefix")
source = Path(sys.argv[1]).resolve().parent
prefix = Path(args.prefix).expanduser().resolve()
bin_dir = prefix / "bin"
command = bin_dir / "rsi"
store = prefix / "lib/rsi"


def payload():
    # Explicitly omit working directories, credentials and local user configuration.
    files = "agents.py flow.py rsi.py npu.py preflight.py training_box.py doctor.py settings.py recovery.py"
    files += " convergence.py metrics.py verification.py"
    names = files.split() + ["config.example.json", "task.example.json"]
    skills = source / ".agents/skills"
    if skills.parent.is_symlink() or skills.is_symlink():
        sys.exit("Expected a real .agents/skills directory.")
    for path in skills.rglob("*"):
        if path.is_symlink():
            sys.exit(f"Unexpected symlink in skill bundle: {path}")
    # Share the doctor's allowlist: a missing reference must fail before publishing.
    doctor = source / "doctor.py"
    if doctor.is_symlink() or not doctor.is_file():
        sys.exit(f"Missing or invalid runtime file: {doctor}")
    for relative in runpy.run_path(str(doctor))["SKILL_FILES"]:
        path = skills / relative
        if not path.is_file() or not path.read_text(encoding="utf-8").strip():
            sys.exit(f"Missing skill: {path}")
        names.append(str(path.relative_to(source)))
    data = {}
    for name in sorted(names):
        path = source / name
        if path.is_symlink() or not path.is_file():
            sys.exit(f"Missing or invalid runtime file: {name}")
        data[name] = path.read_bytes()
        if path.suffix == ".py":
            compile(data[name], name, "exec")
    return data


def install():
    data = payload()
    for path in (bin_dir, store.parent, store):
        if path.is_symlink():
            sys.exit(f"Refusing symlinked installation directory: {path}")
    if command.is_symlink():
        if not re.fullmatch(r"\.\./lib/rsi/[0-9a-f]{64}/launch", os.readlink(command)):
            sys.exit(f"Refusing to replace unrelated link: {command}")
    elif command.exists():
        sys.exit(f"Refusing to replace existing file: {command}")

    # Pin the selected interpreter, including a virtual environment's own path.
    digest = hashlib.sha256(os.fsencode(sys.executable))
    for name, content in data.items():
        digest.update(os.fsencode(name) + b"\0" + hashlib.sha256(content).digest())
    release = store / digest.hexdigest()
    argv = shlex.join([sys.executable, "-B", str(release / "rsi.py")])
    data["launch"] = f'#!/bin/sh\nexec {argv} "$@"\n'.encode()
    bin_dir.mkdir(parents=True, exist_ok=True)
    store.mkdir(parents=True, exist_ok=True)
    if release.is_symlink():
        sys.exit(f"Refusing symlinked release: {release}")
    if not release.exists():
        with TemporaryDirectory(dir=store) as tmp:
            tree = Path(tmp) / "payload"
            for name, content in data.items():
                dest = tree / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
            (tree / "launch").chmod(0o700)
            tree.rename(release)
    elif any((release / name).resolve() != release / name or (release / name).read_bytes() != content
             for name, content in data.items()):
        sys.exit(f"Installed files were modified. Choose a new --prefix or inspect {release}")

    # Publish only a complete release. Existing processes retain the original tree.
    with TemporaryDirectory(dir=bin_dir) as tmp:
        link = Path(tmp) / "rsi"
        link.symlink_to(os.path.relpath(release / "launch", bin_dir))
        link.replace(command)
    print(f"Installed RSI at {command}\nExamples in {release}", flush=True)
    if str(bin_dir) not in os.get_exec_path():
        print(f'Add to your shell: export PATH={shlex.quote(str(bin_dir))}:"$PATH"', flush=True)
    check = subprocess.run([command, "--doctor"])
    if check.returncode:
        print(f"Installed, but environment check failed (exit {check.returncode}). "
              f"Resolve the errors above and rerun {shlex.quote(str(command))} --doctor.", file=sys.stderr)


try:
    install()
except (OSError, SyntaxError, UnicodeError) as exc:
    sys.exit(f"RSI installation error: {exc}")
PY
