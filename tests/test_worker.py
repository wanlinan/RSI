"""Exercise the training hooks without importing PyTorch or HyperParallel."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from graph_rsi.experiment.judge import evaluate
from graph_rsi.backends.npu.worker import Probe, observe


class Tensor:
    requires_grad = True
    is_meta = False
    dtype = "int64"

    def __init__(self, *values):
        self.values = values
        self.shape = (len(values),)

    def identity(self, *args):
        return self

    cpu = detach = view = float = numpy = contiguous = identity

    def __getitem__(self, key):
        return Tensor(*self.values[key])

    def item(self):
        return self.values[0]

    def tobytes(self):
        return bytes(self.values)

    def numel(self):
        return len(self.values)

    def is_contiguous(self):
        return True

    def tolist(self):
        return list(self.values)


def trial(mode="static"):
    events = []
    spec = dict(fsdp_allgather_prefetch=True, fsdp_overlap_grad_reduce=False,
                max_in_flight_gb=.25, fsdp_bucketing=True, aclgraph_mode=mode,
                aclgraph_min_capture_nodes=0, rules=[{"kind": "example"}])
    cfg = NS(**spec, fsdp_enabled=True, dp_mode="fsdp", pp_enabled=False,
             inductor_mode="off", aclgraph_max_capture_regions=0)
    cfg.fsdp_bucketing = False
    npu = NS(synchronize=lambda: events.append("sync"), reset_peak_memory_stats=lambda: events.append("reset"),
             max_memory_allocated=lambda: 120, max_memory_reserved=lambda: 130)
    dist = NS(barrier=lambda: events.append("barrier"), get_rank=lambda: 0, get_world_size=lambda: 1)

    class ACL:
        def run(self):
            events.append("acl")

    class Profile:
        def __init__(self, rules, audit):
            self.rules, self.audit = rules, audit

        def run(self):
            events.append("profile")
            self.audit["applied"] = self.rules

    class Pipeline:
        config = cfg

        def build(self):
            self.passes = [NS(run=lambda: events.append("overlap"))]
            if mode == "static":
                self.passes.append(ACL())
            return self

    class Compiler:
        pass_config = cfg

        def compile(self):
            for stage in Pipeline().build().passes:
                stage.run()

    class Wrapper:
        def _capture(self):
            events.append("capture")

        def _replay_outputs(self, value):
            return value

    class Trainer:
        base = NS(graph_compiler=Compiler(), num_micro_batches=2, state=NS(global_step=0),
                  model=NS(named_parameters=lambda: [("w", Tensor(1, 2, 3, 4))]))

        def on_micro_step_begin(self, micro_batch):
            events.append("batch")

        def train_step(self, value):
            for i in range(2):
                self.on_micro_step_begin(dict(input_ids=Tensor(value, i), labels=Tensor(3, 4),
                                              shift_labels=Tensor(3, 4), position_ids=Tensor(0, 1),
                                              token_count=Tensor(2), loss_mask=Tensor(1, 1)))
                if not self.base.state.global_step and i == 0:
                    self.base.graph_compiler.compile()
                    if mode == "static":
                        Wrapper()._capture()
                if mode == "static":
                    Wrapper()._replay_outputs(1)
            self.base.state.global_step += 1
            return dict(loss=.9, grad_norm=.23)

    probe = Probe(0, 1, spec)
    hooks = observe(probe, Trainer, Compiler, Pipeline, ACL, Wrapper, Profile, npu, dist)
    return NS(probe=probe, hooks=hooks, trainer=Trainer(), cfg=cfg, events=events,
              compiler=Compiler, pipeline=Pipeline, wrapper=Wrapper)


class WorkerTest(unittest.TestCase):
    def test_profiler_does_not_collect_timing_or_synchronize(self):
        t = trial("static")
        t.probe.profiling = True
        with t.hooks:
            t.trainer.train_step(1)
        self.assertNotIn("barrier", t.events)
        self.assertNotIn("sync", t.events)
        self.assertFalse(t.probe.batches)
        self.assertEqual(t.probe.data["steps"], [dict(step=1, captures=1, replays=2)])

    def test_training_order_and_judge(self):
        for mode in ("off", "static"):
            t = trial(mode)
            with t.hooks:
                for i in (1, 1, 2):
                    self.assertEqual(t.trainer.train_step(i)["loss"], .9)
            self.assertEqual(t.events[:6], ["barrier", "sync", "reset", "batch", "overlap", "profile"])
            self.assertEqual(t.events[6], "acl" if mode == "static" else "batch")
            self.assertTrue(t.cfg.fsdp_bucketing)
            with tempfile.TemporaryDirectory() as tmp:
                t.probe.save(tmp)
                data = json.loads((Path(tmp) / "rank-0.json").read_text(encoding="utf-8"))
            self.assertEqual(data["audit"]["applied"], t.probe.spec["rules"])
            rows = data["steps"]
            self.assertEqual(rows[0]["input_hash"], rows[1]["input_hash"])
            self.assertNotEqual(rows[0]["input_hash"], rows[2]["input_hash"])
            self.assertEqual([r["captures"] for r in rows], [int(mode == "static"), 0, 0])
            self.assertEqual([r["replays"] for r in rows], [2 if mode == "static" else 0] * 3)
            self.assertEqual(rows[0]["tokens"], 4)
            self.assertEqual(rows[0]["sample"], [1, 2, 3, 4])
            contract = dict(world_size=1, steps=3, warmup=1, rtol=0., atol=0.)
            self.assertEqual(evaluate([data], t.probe.spec, contract)["allocated"], [120])

    def test_config_mismatch_and_restore(self):
        t = trial()
        original = t.pipeline.build, t.compiler.compile, t.wrapper._capture, t.trainer.train_step
        t.cfg.max_in_flight_gb = .5
        with self.assertRaisesRegex(RuntimeError, "实际编译选项"), t.hooks:
            t.trainer.train_step(1)
        self.assertEqual(original, (t.pipeline.build, t.compiler.compile, t.wrapper._capture, t.trainer.train_step))
        self.assertNotIn("spec", t.probe.data)

    def test_missing_evidence(self):
        t = trial()
        t.trainer.base.num_micro_batches = 3
        with self.assertRaisesRegex(RuntimeError, "微批次"), t.hooks:
            t.trainer.train_step(1)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                t.probe.save(tmp)
            self.assertFalse((Path(tmp) / "rank-0.json").exists())
