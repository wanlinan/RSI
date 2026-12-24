"""Check same-window parent timings without launching a training process."""
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu import experiment, job, paired_preflight as paired
from graph_rsi.experiment import judge, session
from graph_rsi.experiment.records import load, save, sha


class OriginalBracketTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.recipe = Path(tmp.name).resolve()
        self.root, self.ticket = self.recipe / "job", self.recipe / "ticket"
        self.root.mkdir()
        self.ticket.mkdir()
        (self.recipe / "config.yaml").write_bytes(b"config")
        self.request = dict(stage="preflight", parent_sha256="", restore=False, profile_candidate=True,
                            candidate="source", sha256=sha(b"source"), config_sha256=sha(b"config"),
                            deadline=time.time() + 7200, timeout=300, min_gain=.003)

    def test_eligible_only_for_explicit_parent_and_measured_candidates(self):
        self.assertTrue(paired.eligible(self.request))
        self.assertTrue(paired.eligible(dict(self.request, parent_sha256="a" * 64)))
        for value in (None, False, "x" * 64, "a" * 63, "a" * 65, " "):
            self.assertFalse(paired.eligible(dict(self.request, parent_sha256=value)))
        for key in ("parent_sha256", "min_gain"):
            self.assertFalse(paired.eligible({k: v for k, v in self.request.items() if k != key}))
        for change in (dict(stage="verify"), dict(stage="baseline"), dict(restore=True), dict(profile_candidate=False)):
            self.assertFalse(paired.eligible(dict(self.request, **change)))

    def baseline(self, root, ms, fault=None):
        directory = root / "baseline"
        directory.mkdir()
        (directory / "exit.code").write_text("0")
        (directory / "config.sha256").write_text(self.request["config_sha256"])
        policy = judge.LEGACY_CONTRACT if root == self.root else judge.DEFAULT
        save(directory / "request.json", dict(spec=judge.baseline(), contract=policy, profile=False))
        for rank in range(8):
            stamp = "b" * 64 if fault == "graph" and rank == 7 else "a" * 64
            steps = [dict(step=i, ms=ms, tokens=8, input_hash="c" * 64, loss=1., grad_norm=1., sample=[1.],
                          captures=0, replays=0, peak_bytes=10, reserved_bytes=12) for i in range(1, 31)]
            if fault == "loss" and rank == 7:
                steps[0]["loss"] += .5
            save(directory / f"rank-{rank}.json",
                 dict(rank=rank, world_size=8, spec=judge.baseline(), compile_ms=1., sample_names=["lm_head.weight"],
                      audit=dict(before=stamp, after=stamp, hp_contract=("f" if fault == "contract" and rank == 7 else "d") * 64), steps=steps))

    def test_original_runs_in_isolation_and_checks_every_rank(self):
        self.baseline(self.root, 100.)
        original = {p: p.read_bytes() for p in (self.root / "baseline").iterdir()}
        for fault in (None, "graph", "loss", "contract"):
            destination = self.ticket / (fault or "A1")

            def train(args):
                self.assertEqual(args[args.index("--stage") + 1], "baseline")
                self.assertEqual(Path(args[args.index("--out") + 1]), destination)
                self.assertNotIn("--pass-py", args)
                self.baseline(destination, 98., fault)

            with self.subTest(fault=fault), patch.dict(os.environ, HP_ROOT=str(self.recipe)), \
                    patch.object(job, "_guard"), patch.object(experiment, "main", side_effect=train) as run:
                if fault:
                    with self.assertRaises(ValueError):
                        paired._parent(self.root, self.recipe, self.request, destination)
                else:
                    self.assertEqual(paired._parent(self.root, self.recipe, self.request, destination), (98., 100.))
                    self.assertEqual(load(destination / "result.json")["decision"], "ok")
                run.assert_called_once()
        self.assertEqual({p: p.read_bytes() for p in (self.root / "baseline").iterdir()}, original)

    def test_original_requires_ok_not_candidate_verdict(self):
        self.baseline(self.root, 100.)
        with patch.object(job, "run", return_value=dict(decision="keep", metrics=dict(step_ms=98.))) as run:
            with self.assertRaises(ValueError):
                paired._parent(self.root, self.recipe, self.request, self.ticket / "A1")
            run.assert_called_once()

    def test_busy_parent_keeps_queue_history_without_accepting_an_interrupted_run(self):
        self.baseline(self.root, 100.)
        busy = dict(decision="blocked", metrics=dict(reason="devices_busy"))
        def launch(root, recipe, request, *, checkpoint):
            return dict(decision="failed", metrics=dict(reason="process_killed"))

        with patch.object(job, "run", return_value=busy) as run, patch.object(paired.traceback, "print_exc"):
            result = paired.run_window(self.ticket, self.root, self.recipe, self.request, lambda: None,
                                       launch, ready=lambda ticket, request, variant: variant == "B")
        run.assert_called_once()
        self.assertEqual(load(self.ticket / "A1" / "result.json"), busy)
        self.assertEqual(result["decision"], "failed")
        self.assertEqual(result["metrics"]["reason"], "process_killed")
        note = result["metrics"]["contemporary_parent"]
        self.assertFalse(note["available"])
        self.assertEqual(note["reason"], "A1_unavailable")
        self.assertEqual(note["busy_parent"], "A1")
        self.assertEqual(note["queued_before"], ["B"])
        self.assertNotIn("A2", note["stages"])
        self.assertNotIn("gain", note)

    def test_window_is_diagnostic_even_if_an_auxiliary_launch_fails(self):
        for fail in (None, "A1", "A2"):
            order = []

            def control(root, recipe, request, directory):
                order.append(directory.name)
                if directory.name == fail:
                    raise ValueError("unavailable")
                return 98., 100.

            def launch(root, recipe, request, *, checkpoint):
                order.append("B")
                result = dict(decision="keep", metrics=dict(step_ms=99., parent_sha256="", gain=.01))
                checkpoint(result)
                order.append("Prof")
                return result

            with self.subTest(fail=fail), patch.object(paired.traceback, "print_exc"):
                result = paired.run_window(self.ticket, self.root, self.recipe, self.request, lambda: None,
                                           launch, control=control, ready=lambda *_: False)
                self.assertEqual(order, ["A1", "B", "Prof"] if fail == "A1" else ["A1", "B", "A2", "Prof"])
                self.assertEqual(result["decision"], "keep")
                self.assertEqual(result["metrics"]["gain"], .01)
                note = result["metrics"]["contemporary_parent"]
                self.assertTrue(note["diagnostic_only"])
                self.assertEqual(note["available"], fail is None)
                if not fail:
                    self.assertLess(note["gain"], 0)
                event = dict(result, id="t01", stage="preflight", sha256=self.request["sha256"])
                summary = session._short(event)
                self.assertEqual(summary["gain"], .01)
                self.assertEqual(summary["contemporary_parent"]["available"], fail is None)
                if not fail:
                    self.assertLess(summary["contemporary_parent"]["gain"], 0)
