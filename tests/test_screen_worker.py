import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from graph_rsi.backends import npu
from graph_rsi.backends.npu import screen_worker as screen
from graph_rsi.experiment.contract import DSV41_PARALLELISM
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.source import sha
from graph_rsi.tools.graph.chain import pack, unpack


class ScreenTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.recipe = Path(tmp.name).resolve()
        self.root = self.recipe / "job"
        asset = str(self.recipe)
        cfg = dict(**DSV41_PARALLELISM,
                   model=dict(num_hidden_layers=4, num_routed_experts=16, load_base_model=False,
                              _target_="hyper_parallel.models.deepseek_v41.adapter.validation."
                                       "cropped_model.build_cropped_deepseek_v41",
                              config_path=asset, engram_assets_path=asset),
                   training=dict(max_steps=30, global_batch_size=8, micro_batch_size=1, seed=42),
                   compile=dict(enabled=True, use_joint_graph=True, fsdp_allgather_prefetch=False,
                                fsdp_overlap_grad_reduce=False),
                   profiler=dict(enable=False), checkpoint=dict(save_ckpt=False),
                   optimizer=dict(_target_="hyper_parallel.components.optim.builders.Muon"),
                   activation_checkpoint=dict(mode="full"),
                   dataset=dict(data_config=dict(max_seq_len=2304), data_path=asset,
                                model_assets=dict(tokenizer=dict(pretrained_model_name_or_path=asset))))
        save(self.recipe / "config.yaml", cfg)
        layers = ["def rewrite(gm): pass", "def rewrite(gm): return gm", "def rewrite(gm): return"]
        parent, child = pack(layers[:-1]), pack(layers)
        self.request = dict(stage="screen", deadline=time.time()+900, members=["launch"],
                            parent_source=parent.decode(), parent_sha256=sha(parent),
                            source=child.decode(), sha256=sha(child))
        self.launches = []
        self.fault = None
        self.cpus = [[rank] for rank in range(8)]
        env = dict(HP_ROOT=asset, ASCEND_RT_VISIBLE_DEVICES="8,9,10,11,12,13,14,15")
        for ctx in (patch.dict(os.environ, env),
                    patch.dict(sys.modules, yaml=SimpleNamespace(safe_load=json.loads, safe_dump=json.dumps)),
                    patch.object(npu, "affinity", SimpleNamespace(plan=lambda: self.cpus), create=True),
                    patch.object(screen.experiment, "environment", return_value=env),
                    patch.object(screen.guard, "check"),
                    patch.object(screen.experiment, "_run", side_effect=self.simulate)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def simulate(self, argv, directory, env, log, timeout):
        if "-c" in argv:
            return
        self.launches.append((argv[-2], env.get("RSI_SCREEN_CPU_MAP")))
        config = load(directory / "config.yaml")
        self.assertEqual(config["model"]["num_hidden_layers"], 3)
        self.assertEqual(config["training"]["max_steps"], 12)
        self.assertEqual(config["accelerator"], DSV41_PARALLELISM["accelerator"])
        self.assertFalse(load(directory / "request.json")["profile"])
        raw = (directory / "frozen_pass.py").read_bytes()
        layers = unpack(raw)
        candidate = directory.name.startswith("candidate-")
        topology = [sha(str(i).encode()) for i in range(len(layers)+1)]
        for rank in range(8):
            fault = self.fault if candidate and rank == 7 else None
            if env.get("RSI_SCREEN_CPU_MAP"):
                mask = [] if fault == "cpu" else self.cpus[rank]
                save(directory / f"affinity-{rank}.json", dict(rank=rank, cpus=mask))
            edits = [dict(sha256=sha(raw), before=topology[0], after=topology[-1])]
            details = [dict(sha256=sha(layer), before=topology[i], after=topology[i+1])
                       for i, layer in enumerate(layers)]
            changed = len(layers) == 3 and fault != "partial"
            audit = dict(edits=edits, hits=[len(layers)], before=topology[0], after=topology[-1],
                         layers=details, layer_hits=[1]*len(layers),
                         screen_windows={"launch": "new" if changed else "old"})
            if fault == "zero_hits":
                audit["layer_hits"][-1] = 0
            if fault == "extra":
                audit["screen_windows"]["other"] = "new"
            steps = [dict(step=i+1, tokens=128, input_hash="f"*64, ms=99 if candidate else 100,
                          captures=0, replays=0, loss=1., grad_norm=.1, sample=[.3],
                          peak_bytes=8000, reserved_bytes=10000) for i in range(12)]
            steps[0]["ms"] = 10000 if candidate else 2000
            if fault == "loss":
                steps[0]["loss"] = 5.
            if fault == "input":
                steps[-1]["input_hash"] = "0"*64
            if fault == "memory":
                steps[4]["reserved_bytes"] *= 2
            if fault == "tie":
                for step in steps[4:]:
                    step["ms"] = 100
            save(directory / f"rank-{rank}.json", dict(rank=rank, world_size=8, spec=screen.SPEC["spec"],
                 compile_ms=300, sample_names=["param"], steps=steps, audit=dict(python=audit)))

    def invoke(self, **kwargs):
        return screen.run(self.root, self.recipe, dict(self.request, **kwargs))

    def test_positive_steady_gain_and_tamper(self):
        first = self.invoke()
        self.assertEqual(first["decision"], "promising", first)
        self.assertEqual(first["metrics"]["gain"], .01)
        self.assertTrue(self.invoke()["metrics"]["cached_parent"])
        self.assertEqual(len(self.launches), 3)
        self.assertEqual(load(self.recipe / "config.yaml")["training"]["max_steps"], 30)
        self.assertEqual(screen.verify.CONTRACT["warmup"], 8)
        rank = next(self.root.glob("screen/*/parent-*/rank-3.json"))
        data = load(rank)
        data["steps"][-1]["ms"] = 999
        save(rank, data)
        self.assertEqual(self.invoke()["metrics"]["reason"], "invalid_parent_cache")
        self.assertEqual(len(self.launches), 3)

    def test_veto_on_any_rank(self):
        for fault, reason in (("loss", "numerical_mismatch"), ("input", "inputs_changed"),
                              ("memory", "memory_limit"), ("tie", "nonpositive_gain"),
                              ("partial", "strategy_coverage_mismatch"), ("extra", "strategy_coverage_mismatch"),
                              ("zero_hits", "candidate_failed")):
            with self.subTest(fault=fault):
                self.fault = fault
                result = self.invoke()
                self.assertEqual(result["metrics"]["reason"], reason, result)
                self.assertNotEqual(result["decision"], "promising")

    def test_block_before_launch(self):
        prior = self.request
        for kwargs in [dict(deadline=0), dict(members=["launch"] * 2), dict(sha256="0"*64),
                       dict(source=prior["parent_source"], sha256=prior["parent_sha256"])]:
            self.assertEqual(self.invoke(**kwargs)["decision"], "inconclusive")
        self.assertEqual(self.launches, [])

    def test_wait_only_move_and_unrelated_shift(self):
        launch = dict(name="start", target="_c10d_functional.all_reduce.default", users=["stop"])
        wait = dict(name="stop", target="_c10d_functional.wait_tensor.default")
        work = dict(name="matmul", target="aten.mm.default")
        self.assertEqual(screen._windows([work, launch, wait]), screen._windows([launch, wait, work]))
        self.assertNotEqual(screen._windows([launch, work, wait]), screen._windows([launch, wait, work]))

    def test_affinity_uses_fresh_pair_only(self):
        options = dict(mode="affinity", members=[], source=self.request["parent_source"],
                       sha256=self.request["parent_sha256"])
        self.assertEqual(self.invoke(cpu_map=[], **options)["decision"], "inconclusive")
        for _ in range(2):
            result = self.invoke(cpu_map=self.cpus, **options)
            self.assertEqual(result["decision"], "diagnostic", result)
            self.assertEqual(result["metrics"]["cpu_map"], self.cpus)
        self.assertEqual(self.launches, [("graph_rsi.backends.npu.pass_worker", None),
                         ("graph_rsi.backends.npu.affinity_worker", json.dumps(self.cpus))] * 2)
        self.fault = "cpu"
        self.assertEqual(self.invoke(cpu_map=self.cpus, **options)["metrics"]["reason"], "affinity_unverified")
