"""All git writes are confined to the run's private HyperParallel clone."""

import subprocess
import sys
from pathlib import Path

from . import sandbox
from .metrics import evaluate


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def head(repo):
    return git(repo, "rev-parse", "HEAD").decode().strip()


def clone(hp, out):
    best = out / "best"
    git(out, "clone", "-q", "--no-hardlinks", str(hp), str(best))
    if head(best) != head(hp) or not (best / "hyper_parallel/compile/compiler.py").is_file():
        raise ValueError("请指定包含 GraphCompiler 的本地 HyperParallel Git 仓库")
    return best


def snapshot(src, base):
    if head(src) != base:
        raise RuntimeError("候选 HEAD 已变化，停止使用该工作树")
    git(src, "add", "-A")
    return git(src, "diff", "--cached", "--binary", "--no-ext-diff", "HEAD")


def scope_error(src):
    paths = git(src, "diff", "--cached", "--no-renames", "--name-only", "-z").decode().split("\0")[:-1]
    compiler = "hyper_parallel/compile/"
    for name in paths:
        if (not name.endswith(".py") or not name.startswith((compiler, "tests/"))
                or name.startswith(compiler + "examples/") or (src / name).is_symlink()):
            return f"超出允许修改范围，请撤回对 {name} 的变更"
    if not any(name.startswith(compiler) for name in paths):
        return "缺少 GraphCompiler 实现改动"
    return ""


def promote(best, src, base, patch, title):
    if (head(best) != base or git(best, "status", "--porcelain")
            or snapshot(src, base) != patch):
        raise RuntimeError("基线或候选与送测版本不一致，停止接收")
    git(src, "-c", "user.name=Graph RSI", "-c", "user.email=rsi@localhost",
        "-c", "commit.gpgSign=false", "commit", "-qm", title)
    git(best, "merge", "--ff-only", "-q", head(src))
    return head(best)


def benchmark(best, src, config, directory, min_gain):
    dirs = []
    for label, repo in [("A1", best), ("B1", src), ("B2", src), ("A2", best)]:
        run = directory / label
        run.mkdir()
        dirs.append(run)
        print(f"[八卡验证] {run}", flush=True)
        cmd = [sys.executable, str(Path(__file__).with_name("measure.py")), str(config), str(run)]
        log = run / "train.log"
        with log.open("wb") as stream:
            result = sandbox.train(cmd, cwd=repo, config=config, output=run,
                                   stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            if repo == best:
                raise RuntimeError(f"对照训练失败，检查设备、环境和配方，见 {log}")
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 2500))
                tail = stream.read().decode(errors="replace")
            return dict(passed=False, reason=f"{label} 候选训练失败，见 {log}\n{tail}")
    return evaluate(dirs, min_gain)
