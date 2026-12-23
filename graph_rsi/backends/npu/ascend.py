"""Single-node eight-NPU adapter for HyperParallel's DSV4.1 joint FX recipe."""
from __future__ import annotations

import hashlib
import math
import os
import re
import signal
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_COMPILE = ("fsdp_allgather_prefetch", "fsdp_overlap_grad_reduce", "max_in_flight_gb",
            "aclgraph_mode", "aclgraph_min_capture_nodes")


def available(text, assigned):
    board = None
    chips, free, busy = {}, set(), set()
    for line in text.splitlines():
        cells = [item.strip() for item in line.split("|")]
        if len(cells) < 5:
            continue
        head = cells[1].split()
        if len(head) != 2 or not head[0].isdecimal():
            continue
        if head[1].startswith("Ascend"):
            board = int(head[0]) if cells[2] == "OK" else None
            continue
        if not head[1].isdecimal():
            continue
        if re.fullmatch(r"[\da-fA-F]+:[\da-fA-F]+:[\da-fA-F]+\.[0-9]", cells[2]):
            chip, physical = map(int, head)
            key = (board, chip)
            if board is None or physical in chips.values() or key in chips:
                return False
            chips[key] = physical
            hbm = re.search(r"(\d+)\s*/\s*(\d+)$", cells[-2])
            if hbm and int(hbm[2]) > 0 and int(hbm[1]) <= 4096 and cells[3].split()[0].rstrip("%") == "0":
                free.add(physical)
        elif cells[2].isdecimal():
            key = tuple(map(int, head))
            if key not in chips:
                return False
            busy.add(chips[key])
        else:
            return False
    return len(assigned) == 8 and len(set(assigned)) == 8 and set(assigned) <= free - busy


def check():
    ids = list(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
    text = subprocess.check_output(["npu-smi", "info"], text=True, timeout=25)
    if not available(text, ids):
        raise RuntimeError("The assigned Ascend devices are occupied or unavailable")


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(argv, cwd, env, log, timeout):
    """Keep torchrun and all child ranks together, including on cancellation."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("单次任务超时必须为正数")
    with log.open("wb") as stream:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except BaseException as exc:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise RuntimeError(f"作业超时，见 {log}") from exc
            raise
    if code:
        raise RuntimeError(f"作业退出码 {code}，见 {log}")


_CHECK = """
from pathlib import Path
import torch, torch_npu, hyper_parallel
from hyper_parallel.trainer.text_trainer import TextTrainer
from hyper_parallel.compile.compiler import GraphCompiler
from graph_rsi.backends.npu import worker
if not Path(hyper_parallel.__file__).resolve().is_relative_to(Path.cwd()):
    raise RuntimeError("HyperParallel loaded from a different checkout")
if torch.npu.device_count() != 8:
    raise RuntimeError("Expected eight allocated Ascend devices")
for rank in range(8):
    free, total = torch.npu.mem_get_info(rank)
    print(rank, torch.npu.get_device_name(rank), free, total, flush=True)
    if total <= 0 or free < 0.90 * total:
        raise RuntimeError(f"NPU {rank} has less than 90% free memory")
"""
