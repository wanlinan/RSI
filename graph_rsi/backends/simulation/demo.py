"""Deterministic synthetic observations for end-to-end policy and fault tests."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from graph_rsi.legacy.policy import baseline, traits


def example_profile():
    return dict(source="synthetic", comm_fraction=.38, steps=2, ops=[
        dict(name="GatherV3", count=90, us=3000, share=.30),
        dict(name="Cast", count=700, us=1000, share=.10),
        dict(name="Other", count=10, us=6000, share=.60)])


def transpose_profile():
    return dict(source="synthetic", comm_fraction=None, steps=0, ops=[
        dict(name="Transpose", count=2, us=12, share=.12),
        dict(name="Other", count=8, us=88, share=.88)])


def _torch_fx():
    try:
        import torch
        from torch.fx.experimental.proxy_tensor import make_fx
    except ImportError as exc:
        raise RuntimeError("transpose 场景需要支持 torch.fx.experimental.proxy_tensor.make_fx 的 PyTorch，普通模拟无需安装") from exc
    return torch, make_fx


def _transpose_audit(spec):
    """Check a single real CPU graph. The rank traces remain entirely synthetic."""
    from graph_rsi.legacy.cpu import _inverse_transpose
    from graph_rsi.tools.graph.passes import ProfilePass

    if {**spec, "rules": []} != baseline():
        from graph_rsi.legacy.campaign import NoEffect
        raise NoEffect("transpose 场景仅验证 CPU FX 规则，无法验证 FSDP 或 ACLGraph 开关")
    torch, make_fx = _torch_fx()
    joint, _ = _inverse_transpose(torch)

    def inputs(seed):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn((3, 5, 7), device="cpu", dtype=torch.float32, generator=rng, requires_grad=True)

    seeds = [1337, 2026]
    audit = {}
    with torch.enable_grad():
        original = make_fx(joint)(inputs(seeds[0]))
    candidate = ProfilePass(spec["rules"], audit).run(deepcopy(original), None)
    for seed in seeds:
        x = inputs(seed)
        with torch.enable_grad():
            expected = joint(x)
        with torch.no_grad():
            for graph in (original, candidate):
                for key, ref, actual in zip(("loss", "grad"), expected, graph(x), strict=True):
                    if (not torch.isfinite(ref).all().item() or ref.dtype != actual.dtype
                            or not torch.equal(ref, actual)):
                        raise ValueError(f"transpose 场景 {key} 与原始 PyTorch 计算不一致")
    audit["cpu_check"] = dict(loss_equal=True, grad_equal=True, checked_seeds=seeds,
                              simulated_rank_metrics=True)
    return audit


class Demo:
    def __init__(self, contract, scenario="normal"):
        self.identity = {"backend": "simulation", "scenario": scenario}
        self.contract = contract
        self.count = 0

    def check(self, timeout):
        if self.identity["scenario"] == "transpose":
            _torch_fx()

    def default_profile(self):
        return transpose_profile() if self.identity["scenario"] == "transpose" else example_profile()

    def _simulate(self, path, spec, tags):
        case = self.identity["scenario"]
        factors = {"prefetch": .05, "reduce": .033, "bucket": .017, "capture": .039,
                   "sink": .021, "commute": .01, "reuse": .025}
        # An unmodelled extension has no synthetic speedup or FX hit evidence.
        gain = sum(factors.get(t.split("/")[0], 0.) for t in tags)
        if case == "flat":
            gain = .001
        if case == "regression" and "confirm" in path.name:
            gain = -.04
        extra = (1.5 if spec["fsdp_allgather_prefetch"] and spec["max_in_flight_gb"] > .1
                 else .08 * len(tags))
        if case == "memory":
            extra = 2.0
        if not tags:
            gain = extra = 0.
        sites = [dict(kind="sink", op="_c10d_functional.wait_tensor.default", count=5),
                 dict(kind="reuse", op="aten.index_select.default", count=3),
                 dict(kind="commute", op="aten.index_select.default", count=1)]
        native = {}
        for t, name, field in (("prefetch", "fsdp_prefetch", "forward"),
                               ("reduce", "fsdp_grad_overlap", "launches_advanced"),
                               ("bucket", "fsdp_ag_bucketing", "buckets")):
            if t in tags:
                native[name] = {field: 2}
        hits = [int(case != "noop" and any(r["kind"] == s["kind"] and r["op"] == s["op"] for s in sites))
                for r in spec["rules"]]
        audit = dict(opportunities=sites, before="simulated", after="simulated-edited" if any(hits) else "simulated",
                     hits=hits, native=native, edits=[])
        return gain, extra, audit

    def execute(self, path, spec, timeout, profile=False):
        self.count += 1
        case = self.identity["scenario"]
        tags = traits(spec)
        if case == "transpose":
            # A removed view does not justify synthetic speedup or memory savings.
            gain, extra, phase = 0., 0., 0
            audit = _transpose_audit(spec)
        else:
            gain, extra, audit = self._simulate(path, spec, tags)
            phase = self.count
        for rank in range(self.contract["world_size"]):
            rows = []
            for i in range(self.contract["steps"]):
                loss = 2 / (1 + i)
                if case == "quality" and tags and rank == 3 and i == self.contract["steps"] - 1:
                    loss += .1
                ms = (100 + rank / 10 + ((i + phase) % 3) * .3) * (1 - gain)
                peak = int((34 + extra + rank / 50) * 2**30)
                rows.append(dict(step=i+1, ms=ms + (240 if i == 0 else 0), loss=loss, grad_norm=.23,
                                 peak_bytes=peak, reserved_bytes=peak + 2**30,
                                 replays=2 if i > 1 and "capture" in tags else 0,
                                 captures=int(i == 1 and "capture" in tags), tokens=8192,
                                 input_hash=hashlib.sha256(f"{rank}-{i}".encode()).hexdigest(),
                                 sample=[i * .001, rank * .05]))
            result = dict(rank=rank, world_size=self.contract["world_size"], sample_names=["demo"],
                          spec=spec, steps=rows, compile_ms=240., audit=audit)
            (path / f"rank-{rank}.json").write_text(json.dumps(result), encoding="utf-8")
