"""Load one pinned HyperParallel controller without copying its decision logic."""
from __future__ import annotations

import builtins
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

from graph_rsi.experiment.records import save

REVISION = "6c7d5462017fa1d025bc54aec34869229924100e"
SCRIPTS = Path(".agent/skills/mfu-riser/scripts")
TRACKED = (SCRIPTS / "mfu_riser.py", SCRIPTS / "riser_contract.py", SCRIPTS / "collect_state.py",
           Path(".agent/scripts/rsi_learning.py"), Path("hyper_parallel/compile/passes/pipeline.py"))


def check_checkout(hp: Path):
    """Require a trusted, clean checkout. Do not import paths from candidate data."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(hp), *args], text=True).strip()

    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != hp or git("rev-parse", "HEAD") != REVISION:
            raise ValueError(f"HyperParallel 需要独立检出 {REVISION}")
        if git("status", "--porcelain", "--", "hyper_parallel", ".agent/scripts", str(SCRIPTS)):
            raise ValueError("HyperParallel 的编译器或实验程序存在本地更改")
    except subprocess.CalledProcessError as exc:
        raise ValueError("请指定可信的 HyperParallel Git 工作区") from exc
    if any(not (hp / path).is_file() for path in TRACKED):
        raise ValueError("缺少上游控制器或编译器文件")


def _windows_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Only the isolated controller module sees these Windows substitutions.

    The offline adapter is single-process. Windows os.kill(pid, SIGTERM)
    terminates that worker. Do not use this bridge for distributed launchers.
    """
    if name == "fcntl":
        import msvcrt

        def flock(handle, flags):
            os.lseek(handle.fileno(), 0, os.SEEK_SET)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

        return SimpleNamespace(flock=flock, LOCK_EX=2, LOCK_NB=4)
    if name == "os" and fromlist == ("killpg",):
        return SimpleNamespace(killpg=os.kill)
    if name == "signal" and "SIGKILL" in (fromlist or ()):
        return SimpleNamespace(SIGKILL=signal.SIGTERM, SIGTERM=signal.SIGTERM)
    return builtins.__import__(name, globals, locals, fromlist, level)


@contextmanager
def _dependency(folder, name):
    # The pinned controller uses sibling imports. Never pick up an unrelated
    # top-level module with the same name, or leave it in the caller's cache.
    previous = sys.modules.get(name)
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        yield
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def controller(hp: Path):
    """Use upstream init/trial/status/recovery/report and its native learning module."""
    check_checkout(hp)
    folder = hp / SCRIPTS
    spec = importlib.util.spec_from_file_location("hp_mfu_riser", folder / "mfu_riser.py")
    ctl = importlib.util.module_from_spec(spec)
    if os.name == "nt":
        ctl.__builtins__ = dict(vars(builtins), __import__=_windows_import)
    with _dependency(folder, "collect_state"), _dependency(folder, "riser_contract"):
        spec.loader.exec_module(ctl)
    ctl.save = save  # UTF-8 even on hosts using a legacy default code page.
    complete_trial = ctl.complete_trial

    def record(root, state, result):
        # Include rejected trials' evidence under the upstream result hash too.
        folder = root / "trials" / result["id"]
        names = ("context.json", "audit.json", "precheck.json", "benchmark.json",
                 "profile.json", "memory.json", "flops.json", "measurement.json", "failure.json")
        result["graph_evidence"] = {name: ctl.hash_file(folder / name) for name in names
                                    if (folder / name).is_file()}
        result["simulation"] = True
        complete_trial(root, state, result)

    ctl.complete_trial = record
    return ctl
