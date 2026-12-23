"""Single-node eight-NPU adapter for HyperParallel's DSV4.1 joint FX recipe."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import signal
import subprocess


ROOT = Path(__file__).resolve().parents[3]
_COMPILE = ("fsdp_allgather_prefetch", "fsdp_overlap_grad_reduce", "max_in_flight_gb",
            "aclgraph_mode", "aclgraph_min_capture_nodes")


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
