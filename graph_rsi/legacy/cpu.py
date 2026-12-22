"""A small, real PyTorch FX joint graph. No NPU or HyperParallel runtime needed."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns


def _reuse(torch):
    def joint(weight, indices, context):
        # Two independent branches look up the same rows and cast the same context.
        # Trace the derivative too, so the rewrite has to preserve its full tensor.
        left = torch.index_select(weight, 0, indices)
        right = torch.index_select(weight, 0, indices)
        a = context.to(dtype=torch.float32)
        b = context.to(dtype=torch.float32)
        loss = (left * a - (right + b)).square().mean()
        return loss, torch.autograd.grad(loss, weight)[0]

    def inputs(seed):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        return (torch.randn((2048, 128), device="cpu", generator=rng, requires_grad=True, dtype=torch.float32),
                torch.randint(2048, (4096,), device="cpu", generator=rng),
                torch.randn((4096, 128), device="cpu", generator=rng, dtype=torch.bfloat16))

    return joint, inputs


def _inverse_transpose(torch):
    def joint(weight):
        # The forward pair feeds a pure consumer. The backward pair is a graph
        # output and must remain intact even if both permutations cancel out.
        restored = weight.transpose(-1, 0).transpose(0, 2)
        loss = restored.relu().square().mean()
        return loss, torch.autograd.grad(loss, weight)[0]

    def inputs(seed):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        return (torch.randn((32, 128, 64), device="cpu", generator=rng, requires_grad=True, dtype=torch.float32),)

    return joint, inputs


def _measure(torch, prof, repeat, example):
    from torch.fx.experimental.proxy_tensor import make_fx
    from graph_rsi.tools.graph.passes import ProfilePass
    from graph_rsi.legacy.policy import designs

    if example == "inverse_transpose":
        joint, inputs = _inverse_transpose(torch)
        if prof is None:
            from graph_rsi.backends.simulation.demo import transpose_profile
            prof = transpose_profile()
    else:
        joint, inputs = _reuse(torch)
        if prof is None:
            from graph_rsi.backends.simulation.demo import example_profile
            prof = example_profile()

    args = inputs(1337)
    with torch.enable_grad():
        original = make_fx(joint)(*args)
    scan, audit = {}, {}
    ProfilePass([], scan).run(original, None)
    proposals = designs(prof, scan["opportunities"])
    rule = next((r for r in proposals if r["kind"] == example), None)
    if rule is None:
        if example == "inverse_transpose":
            raise ValueError("未匹配互逆转置，请使用包含 Transpose 或 TransposeV2 的采样")
        raise ValueError("当前采样与 CPU 示例图没有共同的复用机会，请使用包含 Gather 或 Cast 的采样")
    candidate = ProfilePass([rule], audit).run(deepcopy(original), None)
    if (not audit["hits"][0] or audit["before"] != scan["before"]
            or audit["after"] == audit["before"]):
        raise ValueError("CPU 示例图没有按预期完成改写")

    graphs = {"baseline": original, "candidate": candidate}

    def verify(batch):
        with torch.enable_grad():
            expected = joint(*batch)
        for name, graph in graphs.items():
            actual = graph(*batch)
            for key, left, right in zip(("loss", "grad"), expected, actual, strict=True):
                if (not torch.isfinite(left).all().item() or left.dtype != right.dtype
                        or not torch.equal(left, right)):
                    raise ValueError(f"CPU 图 {name} 的 {key} 与原始 PyTorch 计算不一致")

    with torch.no_grad():
        verify(args)
        verify(inputs(2026))
        # Both graphs include the derivative already. Avoid tracing a second
        # autograd graph while executing them. Flip order on every paired run.
        samples = {name: [] for name in graphs}
        warmup = 6
        for i in range(warmup + repeat):
            for name in (graphs if i % 2 == 0 else reversed(graphs)):
                graph = graphs[name]
                start = perf_counter_ns()
                graph(*args)
                elapsed = (perf_counter_ns() - start) / 1e6
                if i >= warmup:
                    samples[name].append(elapsed)
    before = median(samples["baseline"])
    after = median(samples["candidate"])
    if min(before, after) <= 0:
        raise ValueError("CPU 计时器分辨率不足")
    scope = "CPU 单线程合成联合图，仅验证改写与实测耗时，不代表 NPU 训练或显存收益"
    if example == "inverse_transpose" and prof.get("source") == "synthetic":
        scope += "。此例使用合成的 Transpose 热点，删除视图节点不保证减少设备计算"
    return dict(scope=scope, example=example, profile_source=prof.get("source"),
                torch_version=str(torch.__version__), threads=1, warmup=warmup, repeat=repeat,
                baseline_ms=before, candidate_ms=after, gain=1 - after / before,
                speedup=before / after, samples_ms=samples, loss_equal=True, grad_equal=True,
                checked_seeds=[1337, 2026], rule=rule, hits=audit["hits"][0], audit=audit,
                code={name: graph.code for name, graph in graphs.items()})


def benchmark(out: Path, prof: dict | None, repeat: int = 24, *, example="reuse") -> dict:
    """Verify an actual profile-guided FX edit and save the complete paired timings."""
    if type(repeat) is not int or repeat <= 0:
        raise ValueError("重复次数必须是正整数")
    if example not in ("reuse", "inverse_transpose"):
        raise ValueError("未知的 CPU 联合图示例")
    import torch

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = _measure(torch, prof, repeat, example)
    finally:
        torch.set_num_threads(previous)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cpu.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
                                 + "\n", encoding="utf-8")
    return result
