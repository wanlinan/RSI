"""Exercise the native command path without importing torch or acquiring devices."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from graph_rsi.backends.npu import ascend


CONTRACT = dict(world_size=8, tp_size=2, steps=30, warmup=8)
SPEC = dict(fsdp_allgather_prefetch=True, fsdp_overlap_grad_reduce=False,
            max_in_flight_gb=0.125, aclgraph_mode="off", aclgraph_min_capture_nodes=0,
            fsdp_bucketing=True)


class LaunchTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.repo, self.out = root / "checkout", root / "trials"
        self.trial = self.out / "trial 01"
        self.trial.mkdir(parents=True)
        self.config = self.repo / ascend.CONFIG
        self.config.parent.mkdir(parents=True)
        self.config.write_text("model: {}", encoding="utf-8")
        model = root / "test model"
        model.mkdir()
        self.data, assets = root / "data.jsonl", root / "assets.json"
        self.data.write_text("test input", encoding="utf-8")
        assets.write_text("{}", encoding="utf-8")
        (model / "config.json").write_text(json.dumps(dict(v41_engram_assets_path=str(assets))), encoding="utf-8")
        self.env = dict(MODEL_DIR=str(model), TOKENIZER_DIR=str(model),
                        WIKITEXT_TRAIN_FILE=str(self.data), ENGRAM_ASSETS_FILE="",
                        ASCEND_RT_VISIBLE_DEVICES="8,9,10,11,12,13,14,15", LOCAL_RANK="")
        yaml = SimpleNamespace(safe_load=lambda _: {"model": {"config_overrides": {"num_hidden_layers": 4}}})
        # Clearing/restoring the real Windows environment drops empty Git config values.
        for ctx in (patch.object(os, "environ", {**os.environ, **self.env}), patch.dict(sys.modules, yaml=yaml),
                    patch.object(sys, "platform", "linux"), patch.object(ascend.platform, "node", return_value="test"),
                    patch.object(ascend.metadata, "version", return_value="fake"),
                    patch.object(subprocess, "check_output", side_effect=lambda cmd, **kw:
                                 ascend.REVISION if "rev-parse" in cmd else "")):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_regular_worker_has_no_profile_and_only_supported_pass_options(self):
        with patch.object(ascend, "_run") as run:
            system = ascend.Ascend(self.repo, self.out, CONTRACT)
            run.assert_not_called()
            system.check(10)
            self.assertEqual(run.call_args.args[3], self.out / "check.log")
            system.execute(self.trial, {**SPEC, "training.max_steps": 1}, 110)
        args, repo, env, log, timeout = run.call_args.args
        self.assertEqual(repo, self.repo)
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], self.env["ASCEND_RT_VISIBLE_DEVICES"])
        self.assertEqual(env["RSI_TRIAL_DIR"], str(self.trial))
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[:2], [str(self.repo), str(ascend.ROOT)])
        self.assertEqual(log, self.trial / "train.log")
        self.assertEqual(timeout, 110)
        self.assertEqual(json.loads((self.trial / "argv.json").read_text(encoding="utf-8")), args)
        self.assertEqual(args[3:10], ["torch.distributed.run", "--standalone", "--nproc_per_node=8",
                                      "--max_restarts=0", "--module", "graph_rsi.backends.npu.worker", str(self.config)])
        self.assertIn('--compile.aclgraph_mode="off"', args)
        self.assertIn("--compile.fsdp_allgather_prefetch=true", args)
        self.assertIn("--compile.fsdp_overlap_grad_reduce=false", args)
        self.assertIn("--compile.max_in_flight_gb=0.125", args)
        self.assertIn("--profiler.enable=false", args)
        self.assertIn("--training.max_steps=30", args)
        self.assertFalse(any("bucketing" in a or "max_steps=1" in a for a in args))
        overrides = next(a.split("=", 1)[1] for a in args if a.startswith("--model.config_overrides="))
        self.assertEqual(json.loads(overrides)["num_hidden_layers"], 4)
        self.assertIn("v41_engram_assets_path", json.loads(overrides))
        self.assertEqual(json.loads(json.dumps(system.identity)), system.identity)

    def test_profile_is_separate_and_synchronous(self):
        system = ascend.Ascend(self.repo, self.out, CONTRACT)
        with patch.object(ascend, "_run") as run:
            system.execute(self.trial, SPEC, 20, profile=True)
        argv = run.call_args.args[0]
        for token in ("--training.max_steps=10", "--profiler.enable=true", "--profiler.rank_ids=[0]",
                      "--profiler.start_step=9", "--profiler.stop_step=10", "--profiler.analysis.enable=true",
                      "--profiler.analysis.async_mode=false", "--profiler.output_path=" + json.dumps(str(self.trial), ensure_ascii=False)):
            self.assertIn(token, argv)

    def test_reject_mutated_input_before_next_run(self):
        system = ascend.Ascend(self.repo, self.out, CONTRACT)
        self.data.write_text("more data", encoding="utf-8")
        with patch.object(ascend, "_run") as run, self.assertRaises(ValueError):
            system.execute(self.trial, SPEC, 30)
        run.assert_not_called()
        self.assertNotEqual(system.identity, ascend.Ascend(self.repo, self.out, CONTRACT).identity)

    def test_missing_inputs_and_invalid_contract_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "预热"):
            ascend.Ascend(self.repo, self.out, dict(CONTRACT, warmup=30))
        with patch.dict(os.environ, ENGRAM_ASSETS_FILE="relative/asset.json"), self.assertRaises(ValueError):
            ascend.Ascend(self.repo, self.out, CONTRACT)
        system = ascend.Ascend(self.repo, self.out, CONTRACT)
        self.data.unlink()
        with patch.object(ascend, "_run") as run, self.assertRaisesRegex(RuntimeError, "不可用"):
            system.execute(self.trial, SPEC, 30)
        run.assert_not_called()

    def test_bad_topology_or_checkout_stops_early(self):
        for ids in ("", "0,1,2,3,4,5,6", "0,1,2,3,4,5,6,06", "0,1,2,3,4,5,6,x"):
            with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=ids), self.assertRaises(ValueError):
                ascend.Ascend(self.repo, self.out, CONTRACT)
        with patch.object(subprocess, "check_output", return_value="unexpected"), self.assertRaises(ValueError):
            ascend.Ascend(self.repo, self.out, CONTRACT)
        with patch.object(subprocess, "check_output", side_effect=[ascend.REVISION, "M scripts/train_lm.py"]), self.assertRaises(ValueError):
            ascend.Ascend(self.repo, self.out, CONTRACT)
        with self.assertRaises(ValueError):
            ascend.Ascend(self.repo, self.repo / "runs", CONTRACT)

    def test_timeout_terminates_process_group(self):
        with patch.object(subprocess, "Popen") as popen, patch.object(os, "killpg", create=True) as kill, \
             patch.object(signal, "SIGKILL", 9, create=True):
            popen.return_value.wait.side_effect = [subprocess.TimeoutExpired([], 1), None, None]
            with self.assertRaisesRegex(RuntimeError, "超时"):
                ascend._run(["fake"], self.repo, {}, self.trial / "timeout.log", 1)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        self.assertEqual([args.args[1] for args in kill.call_args_list], [signal.SIGTERM, 9])
