"""Check the TextTrainer probe and distributed launch without importing torch."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from graph_rsi import measure


class ProbeTest(unittest.TestCase):
    def test_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.yaml"
            config.touch()
            out = Path(tmp) / "trial"
            with (patch.object(sys, "argv", ["measure.py", str(config), str(out)]),
                  patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "8,9,10,11,12,13,14,15"}, clear=True),
                  patch("os.execv") as run):
                measure.main()
                cmd = run.call_args.args[1]
                self.assertIn("--nproc_per_node=8", cmd)
                self.assertIn("--worker", cmd)
                self.assertNotIn("--profile", cmd)
                self.assertEqual(cmd[-2:], [str(config.resolve()), str(out.resolve())])
                self.assertEqual(os.environ["PYTHONPATH"], os.getcwd())
                sys.argv.append("--profile")
                measure.main()
                self.assertIn("--profile", run.call_args.args[1])

    def test_profile_uses_native_trainer_and_flushes_before_reading_graph(self):
        cfg = NS(model=NS(to_dict=lambda: {"_target_": "hyper_parallel.models.deepseek_v41.load"}),
                 compile=NS(enabled=True, use_joint_graph=True), training=NS(max_steps=30),
                 accelerator=NS(pp_size=1), profiler=NS(enable=False, analysis=NS()))
        dist = NS(get_world_size=lambda: 8, get_rank=lambda: 0)
        compiler = NS(is_compiled=False)

        class Trainer:
            def __init__(self, config):
                self.base = NS(state=NS(global_step=0), graph_compiler=compiler)
                self.config = config

            def train(self):
                self.base.state.global_step = self.config.training.max_steps
                compiler.is_compiled = True
                compiler.joint_graph = NS(graph_module=NS(code="profiled joint graph"))

        modules = {
            "torch": NS(distributed=dist), "torch.distributed": dist, "torch_npu": NS(npu=NS()),
            "hyper_parallel": NS(__file__=Path.cwd() / "hyper_parallel/__init__.py"),
            "hyper_parallel.trainer.config.parser": NS(parse_training_args=lambda argv: cfg),
            "hyper_parallel.trainer.text_trainer": NS(TextTrainer=Trainer),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            out = Path(tmp)
            with patch.object(sys, "argv", ["measure.py", "--worker", "--profile", "recipe.yaml", tmp]):
                measure.main()
            self.assertEqual(cfg.training.max_steps, 10)
            self.assertTrue(cfg.profiler.enable and cfg.profiler.analysis.enable)
            self.assertFalse(cfg.profiler.analysis.async_mode)
            self.assertEqual(cfg.profiler.output_path, tmp)
            self.assertEqual(cfg.profiler.rank_ids, list(range(8)))
            self.assertEqual((cfg.profiler.start_step, cfg.profiler.stop_step), (9, 10))
            self.assertEqual((out / "rank-0.fx.py").read_text(), "profiled joint graph")
            self.assertFalse((out / "rank-0.json").exists())

    def test_trainer(self):
        cfg = NS(model=NS(to_dict=lambda: {"_target_": "hyper_parallel.models.deepseek_v41.load"}),
                 compile=NS(enabled=True, use_joint_graph=True), training=NS(max_steps=30),
                 accelerator=NS(pp_size=1), profiler=NS(enable=False))
        dist = Mock()
        dist.get_world_size.return_value, dist.get_rank.return_value = 8, 0
        npu = Mock()
        npu.max_memory_allocated.return_value, npu.max_memory_reserved.return_value = 10, 12
        compiler = NS(is_compiled=True, joint_graph=NS(graph_module=NS(code="joint graph")))

        class Trainer:
            def __init__(self, config):
                self.base = NS(state=NS(global_step=0), graph_compiler=compiler, num_micro_batches=1, model=None)

            def on_micro_step_begin(self, batch):
                pass

            def train_step(self, iterator):
                inputs = dict.fromkeys("input_ids position_ids labels shift_labels loss_mask token_count".split(), 1)
                self.on_micro_step_begin(dict(**inputs, packed_seq_params=NS(cu_seq_lens=[0, 2])))
                self.base.state.global_step += 1
                return dict(loss=0.5, grad_norm=0.1)

            def train(self):
                for _ in range(30):
                    self.train_step(None)

        modules = {
            "torch": NS(distributed=dist), "torch.distributed": dist, "torch_npu": NS(npu=npu),
            "hyper_parallel": NS(__file__=Path.cwd() / "hyper_parallel/__init__.py"),
            "hyper_parallel.trainer.config.parser": NS(parse_training_args=lambda argv: cfg),
            "hyper_parallel.trainer.text_trainer": NS(TextTrainer=Trainer),
        }
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules),
              patch.object(measure, "sample", return_value=[1]),
              patch.object(measure, "fingerprint", return_value="input")):
            out = Path(tmp)
            measure.worker("config.yaml", out)
            rows = json.loads((out / "rank-0.json").read_text())
            self.assertEqual([row["step"] for row in rows], list(range(1, 31)))
            self.assertEqual(rows[-1]["reserved_bytes"], 12)
            self.assertEqual((out / "rank-0.fx.py").read_text(), "joint graph")
            self.assertEqual(npu.synchronize.call_count, 60)
            self.assertEqual(dist.barrier.call_count, 30)
            cfg.profiler.enable = True
            with self.assertRaises(ValueError):
                measure.worker("config.yaml", out)
