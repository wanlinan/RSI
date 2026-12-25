"""Hold the wln machine's per-device locks only while jobs are running."""

import fcntl
import os
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .sandbox import _training_devices


def quick_devices(ranks):
    if ranks not in (2, 4):
        raise ValueError("小网验证仅支持 2 或 4 卡")
    return _training_devices(None)[:ranks]


def _reserve(held, selected, width):
    for idx in sorted(map(int, selected)):
        file = held.enter_context(Path(f"/tmp/graph-rsi-die-{idx}.lock").open("a"))
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return f"设备 {idx} 已有其他 RSI 任务"
    state = subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
    for board in sorted({int(idx) // width for idx in selected}):
        if f"No running processes found in NPU {board} " not in state:
            return f"NPU {board} 未确认空闲，保留已有任务"
    return ""


@contextmanager
def lease(devices=None):
    # Site-specific opt-in. Externally scheduled deployments own their allocation.
    if not os.getenv("RSI_WLN_DIES_PER_BOARD"):
        yield
        return
    width = int(os.environ["RSI_WLN_DIES_PER_BOARD"])
    if width < 1:
        raise ValueError("每块 NPU 的设备数量必须是正数")
    selected = _training_devices(devices)
    wait = int(os.getenv("RSI_ABBA_WAIT_SECONDS", "0")) if devices is None else 0
    deadline = time.monotonic() + wait
    while True:
        with ExitStack() as held:
            reason = _reserve(held, selected, width)
            if not reason:
                yield
                return
        # Do not occupy a subset of the cards while waiting for the rest.
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(reason)
        print(f"[等待八卡] {reason}", flush=True)
        time.sleep(min(30, remaining))
