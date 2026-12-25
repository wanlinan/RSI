"""Collect the eight-rank Ascend baseline and point the developer to its raw files."""

import json
import stat
import subprocess
import sys
from pathlib import Path

from . import sandbox
from .devices import lease
from .metrics import RANKS, WARMUP

# Configured sampling window in measure.py. The controller does not parse trace contents.
STEPS = (WARMUP + 1, WARMUP + 2)


def _nonempty_file(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def _manifest(out):
    graph = out / "rank-0.fx.py"
    if not _nonempty_file(graph):
        raise ValueError(f"基线缺少非空联合图文件 {graph}")
    profile = out / "profile"
    if profile.is_symlink() or not profile.is_dir():
        raise ValueError(f"基线采样目录无效 {profile}")
    rank_dirs = []
    for rank in range(RANKS):
        root = profile / f"rank_{rank}"
        if root.is_symlink() or not root.is_dir() or not any(_nonempty_file(p) for p in root.rglob("*")):
            raise ValueError(f"基线缺少有效采样文件 {root}")
        rank_dirs.append(root.relative_to(out).as_posix())
    return dict(ranks=RANKS, steps=list(STEPS), graph=graph.name, rank_dirs=rank_dirs)


def profile_baseline(best: Path, config: Path, out: Path) -> dict:
    """Only the full recipe and full device allocation can drive planning."""
    if out.is_symlink():
        raise ValueError(f"基线目录不能为符号链接 {out}")
    out = out.resolve()
    out.mkdir(parents=True)
    cmd = [sys.executable, str(Path(__file__).with_name("measure.py")),
           str(config.resolve(strict=True)), str(out), "--profile"]
    log = out / "train.log"
    print(f"[{RANKS} 卡基线采样] {out}", flush=True)
    with lease(None), log.open("wb") as stream:
        result = sandbox.train(cmd, cwd=best, config=config, output=out, devices=None,
                               stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"基线采样失败，见 {log}")
    data = _manifest(out)
    with (out / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return data
