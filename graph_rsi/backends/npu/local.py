"""Run the existing sealed NPU worker inside its Linux training container."""
import os
import subprocess
import sys
from pathlib import Path


def _check(folder):
    if not sys.platform.startswith("linux") or "LOCAL_RANK" in os.environ:
        raise ValueError("请在 Linux 训练容器中直接运行控制器，不要通过 torchrun 启动")
    if folder.is_symlink() or not all((folder.parent / name).is_file() for name in ("env.sh", "config.yaml")):
        raise ValueError("本机实验需要独立工作目录以及可信配方中的 env.sh 和 config.yaml")


def deploy(folder, files):
    """Freeze each source once. Never merge into an existing work directory."""
    _check(folder)
    folder.mkdir(mode=0o700)
    for rel, data in files.items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            os.fchmod(out.fileno(), 0o600)
            out.write(data)


# Fixed commands only. The selected devices are an argument and the JSON request
# stays on stdin, including when sourcing a recipe that reads from its own stdin.
_SETUP = """
set -e
umask 077
readonly _RSI_JOB="$PWD" _RSI_DEVICES="$1"
source ../env.sh </dev/null >&2
cd -- "$_RSI_JOB"
export ASCEND_RT_VISIBLE_DEVICES="$_RSI_DEVICES"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"""


def run(folder, devices, payload, timeout, *, smi=False, paired=False):
    _check(folder)
    # The recipe supplies training dependencies. Never forward controller keys,
    # model configuration, shell startup hooks or inherited distributed ranks.
    keep = {"HOME", "USER", "PATH", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH",
            "CONDA_PREFIX", "VIRTUAL_ENV", "PYTHONPATH"}
    env = {k: v for k, v in os.environ.items()
           if k in keep or k.startswith(("ASCEND_", "CANN_", "HCCL_", "NPU_"))}
    command = "exec npu-smi info" if smi else "exec python -B -m graph_rsi.backends.npu.remote"
    extra = []
    if paired:
        # The trusted controller wrapper runs under the unchanged recipe. Import
        # all graph_rsi modules from the original sealed deployment on PYTHONPATH.
        command = 'exec python -B "$2"'
        extra = [str(Path(__file__).resolve().with_name("paired_preflight.py"))]
    done = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", _SETUP + command, "graph-rsi", devices, *extra],
                          cwd=folder, env=env, input=payload, capture_output=True, timeout=timeout, close_fds=True)
    if done.returncode:
        raise RuntimeError(f"本机设备调用失败，退出码 {done.returncode}。请检查配方、训练依赖和设备占用")
    return done.stdout
