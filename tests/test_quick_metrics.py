"""Exercise small-network screening without torch, devices or a real dataset."""

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from graph_rsi import measure
from graph_rsi.metrics import evaluate, evaluate_quick


class QuickMetricsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dirs = [Path(temp.name) / name for name in ("A", "B")]
        for directory in self.dirs:
            directory.mkdir()

    def write_pair(self, ranks=2, candidate_ms=999, **changes):
        for directory, ms in zip(self.dirs, (1000, candidate_ms)):
            for rank in range(ranks):
                # The slow rank changes on each step. Only steps 4 through 8 count for timing.
                times = [9000, 9000, 9000, 100, 200, ms, 1100, 1300]
                rows = [dict(step=s, ms=t if rank == s % ranks else 1, input=f"{s}/{rank}",
                             loss=1, grad_norm=2, sample=[0.1], fx="same",
                             peak_bytes=10 * 1024**3, reserved_bytes=64 * 1024**3)
                        for s, t in enumerate(times, 1)]
                if directory == self.dirs[1] and rank == ranks - 1:
                    rows[0].update(changes)
                (directory / f"rank-{rank}.json").write_text(json.dumps(rows), encoding="utf-8")

    def test_positive_gain_does_not_require_fx_change_or_formal_threshold(self):
        self.write_pair()
        result = evaluate_quick(self.dirs, 2)
        self.assertTrue(result["passed"])
        self.assertEqual(result["times_ms"], [1000, 999])
        self.assertEqual(result["gains"], [0.001])
        self.assertEqual(result["fx_changed_ranks"], [])
        for ms in (1000, 1001):
            self.write_pair(4, ms, fx="changed")
            result = evaluate_quick(self.dirs, 4)
            self.assertFalse(result["passed"])
            self.assertEqual(result["fx_changed_ranks"], [3])

    def test_warmup_is_checked_for_accuracy_and_memory_on_every_rank(self):
        for key, value in (("input", "other"), ("sample", [0.2]), ("loss", 1.01), ("grad_norm", 2.01),
                           ("peak_bytes", 10 * 1024**3 + 320 * 1024**2),
                           ("reserved_bytes", 65 * 1024**3 + 1)):
            with self.subTest(key=key):
                self.write_pair(4, **{key: value})
                result = evaluate_quick(self.dirs, 4)
                self.assertFalse(result["passed"])
                self.assertIn("B rank 3", result["reason"])
                self.assertEqual(result["gains"], [0.001])

    def test_custom_measurement_window_is_distinct_from_full_recipe(self):
        self.write_pair(4, 950)
        for directory in self.dirs:
            for path in directory.glob("rank-*.json"):
                path.write_text(json.dumps(json.loads(path.read_bytes())[:6]), encoding="utf-8")
        result = evaluate_quick(self.dirs, 4, steps=6, warmup=5)
        self.assertTrue(result["passed"])
        self.assertEqual(result["times_ms"], [1000, 950])
        self.assertEqual(evaluate_quick(self.dirs, 4, steps=6, warmup=0)["times_ms"], [5000, 4975])
        with self.assertRaisesRegex(ValueError, "7 步"):
            evaluate_quick(self.dirs, 4, steps=7, warmup=5)

    def test_invalid_window_is_rejected_before_loading_ranks(self):
        for steps, warmup in ((0, 0), (1, 1), (4.0, 1), (True, 0), (4, -1), (4, False), (4, 4.0)):
            with self.subTest(steps=steps, warmup=warmup), self.assertRaisesRegex(ValueError, "max_steps"):
                evaluate_quick(self.dirs, 4, steps=steps, warmup=warmup)

    def test_missing_malformed_or_wrong_sized_measurements(self):
        for fields in (dict(fx=""), dict(step=2), dict(ms=float("nan")), dict(sample=[])):
            self.write_pair(**fields)
            with self.assertRaisesRegex(ValueError, "rank-1"):
                evaluate_quick(self.dirs, 2)
        self.write_pair()
        for ranks in (4, 8, 2.0):
            with self.assertRaises(ValueError):
                evaluate_quick(self.dirs, ranks)
        with self.assertRaises(ValueError):
            evaluate_quick([self.dirs[0]] * 2, 2)
        with self.assertRaises(ValueError):
            evaluate(self.dirs, 0.003)
        with self.assertRaisesRegex(ValueError, "30 步"):
            evaluate([*self.dirs, self.dirs[0] / "B2", self.dirs[0] / "A2"], 0.003)
        self.write_pair(4)
        with self.assertRaises(ValueError):
            evaluate_quick(self.dirs, 2)
        (self.dirs[0] / "rank-1.json").write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "8 步"):
            evaluate_quick(self.dirs, 4)


class QuickLaunchTest(unittest.TestCase):
    def test_launch_exactly_the_selected_devices_and_forward_both_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "quick.yaml"
            config.touch()
            for ranks, ids in ((2, "8,9"), (4, "8,9,10,11")):
                argv = ["measure.py", str(config), tmp, "--quick-ranks", str(ranks), "--profile"]
                with (patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": ids}, clear=True),
                      patch.object(sys, "argv", argv), patch("os.execv") as run):
                    measure.main()
                    cmd = run.call_args.args[1]
                    self.assertIn(f"--nproc_per_node={ranks}", cmd)
                    self.assertIn("--profile", cmd)
                    self.assertEqual(cmd[cmd.index("--quick-ranks") + 1], str(ranks))
            for ranks, ids in ((2, "8,8"), (2, "8,9,10,11"), (4, "8,9"), (8, "0,1,2,3,4,5,6,7")):
                with (patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": ids}, clear=True),
                      patch.object(sys, "argv", ["measure.py", str(config), tmp, "--quick-ranks", str(ranks)]),
                      patch("sys.stderr", io.StringIO()), patch("os.execv"), self.assertRaises(SystemExit)):
                    measure.main()

    def test_quick_worker_and_separate_profile_use_the_actual_world_size(self):
        cfg = NS(model=NS(to_dict=lambda: {"_target_": "hyper_parallel.models.deepseek_v41.load"}),
                 compile=NS(enabled=True, use_joint_graph=True), training=NS(max_steps=8),
                 accelerator=NS(pp_size=1), profiler=NS(enable=False, analysis=NS()))
        dist, npu = Mock(), Mock()
        dist.get_world_size.return_value, dist.get_rank.return_value = 2, 0
        npu.max_memory_allocated.return_value, npu.max_memory_reserved.return_value = 10, 12
        compiler = NS(is_compiled=True, joint_graph=NS(graph_module=NS(code="quick graph")))

        class Trainer:
            def __init__(self, config):
                self.base = NS(state=NS(global_step=0), graph_compiler=compiler, num_micro_batches=1, model=None)

            def train_step(self, iterator):
                self.batches = [{}]
                self.base.state.global_step += 1
                return dict(loss=1, grad_norm=2)

            def train(self):
                for _ in range(cfg.training.max_steps):
                    self.train_step(None)

        modules = {
            "torch": NS(distributed=dist), "torch.distributed": dist, "torch_npu": NS(npu=npu),
            "hyper_parallel": NS(__file__=Path.cwd() / "hyper_parallel/__init__.py"),
            "hyper_parallel.trainer.config.parser": NS(parse_training_args=lambda argv: cfg),
            "hyper_parallel.trainer.text_trainer": NS(TextTrainer=Trainer),
        }
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules),
              patch.object(measure, "sample", return_value=[1])):
            out = Path(tmp)
            with self.assertRaisesRegex(ValueError, "30 steps"):
                measure.worker("config.yaml", out)
            with self.assertRaisesRegex(RuntimeError, "4 GraphCompiler"):
                measure.worker("config.yaml", out, quick_ranks=4)
            for invalid in (0, -1, True, 2.5):
                cfg.training.max_steps = invalid
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    measure.worker("config.yaml", out, quick_ranks=2)
            cfg.training.max_steps = 13
            measure.worker("config.yaml", out, quick_ranks=2)
            self.assertEqual(len(json.loads((out / "rank-0.json").read_text())), 13)
            profile = out / "profile"
            profile.mkdir()
            dist.get_world_size.return_value = 4
            argv = ["measure.py", "--worker", "--quick-ranks", "4", "--profile", "config.yaml", str(profile)]
            with patch.object(sys, "argv", argv):
                measure.main()
            self.assertEqual(cfg.training.max_steps, 10)
            self.assertEqual(cfg.profiler.rank_ids, [0, 1, 2, 3])
            self.assertEqual((cfg.profiler.start_step, cfg.profiler.stop_step), (9, 10))
            self.assertEqual((profile / "rank-0.fx.py").read_text(), "quick graph")
            self.assertFalse((profile / "rank-0.json").exists())
