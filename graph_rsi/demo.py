"""Deterministic synthetic observations for end-to-end policy and fault tests."""
from __future__ import annotations

import hashlib
import json

from .policy import traits


def example_profile():
    return dict(source="synthetic", comm_fraction=.38, steps=2, ops=[
        dict(name="GatherV3", count=90, us=3000, share=.30),
        dict(name="Cast", count=700, us=1000, share=.10),
        dict(name="Other", count=10, us=6000, share=.60)])


class Demo:
    def __init__(self, contract, scenario="normal"):
        self.identity = {"backend": "simulation", "scenario": scenario}
        self.contract = contract
        self.count = 0

    def check(self, timeout):
        pass

    def execute(self, path, spec, timeout, profile=False):
        self.count += 1
        case = self.identity["scenario"]
        tags = traits(spec)
        factors = {"prefetch": .05, "reduce": .033, "bucket": .017, "capture": .039,
                   "sink": .021, "commute": .01, "reuse": .025}
        gain = sum(factors[t.split("/")[0]] for t in tags)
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
        audit = dict(opportunities=sites, before="simulated", after="simulated-edited" if spec["rules"] else "simulated",
                     hits=[int(case != "noop")] * len(spec["rules"]), native=native, edits=[])
        for rank in range(self.contract["world_size"]):
            rows = []
            for i in range(self.contract["steps"]):
                loss = 2 / (1 + i)
                if case == "quality" and tags and rank == 3 and i == self.contract["steps"] - 1:
                    loss += .1
                ms = (100 + rank / 10 + ((i + self.count) % 3) * .3) * (1 - gain)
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
