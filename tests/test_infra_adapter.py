"""Offline controller stage tests with a small FX audit fixture, no torch dependency."""
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.cpu import adapter


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class AdapterTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name).resolve()
        self.state = dict(baseline=None, result_hashes={})
        env = patch.object(os, "environ", os.environ.copy())
        env.start()
        self.addCleanup(env.stop)

    def start(self, name, count=0, scope="bounded", kind=None):
        root = self.run_dir / "trials" / name
        root.mkdir(parents=True)
        workspace = self.run_dir / name
        workspace.mkdir()
        candidate = dict(simulation=True, rules=[{"id": f"rule-{i}"} for i in range(count)],
                         scope=scope, prior={"ops": [{"name": "external"}]})
        write(workspace / "candidate.json", candidate)
        manifest = {"candidate.json": adapter._hash(workspace / "candidate.json")}
        plan = dict(kind=kind or ("candidate" if count else "baseline"), workspace=str(workspace),
                    operator_scope="equivalent_implementation", source_paths=["candidate.json"],
                    actions=adapter.actions(candidate))
        policy = dict(validation_level="acceptance", flops_accounting={"method": "architecture_aware"})
        config = dict(workload=adapter.workload(), performance_policy=policy)
        context = dict(source_manifest=manifest, source_digest=adapter._digest(manifest), trial_token=name,
                       config=config, plan=plan)
        write(root / "context.json", context)
        self.state.update(config_digest=adapter._digest(config), pending=name)
        write(self.run_dir / "controller.json", self.state)
        os.environ.update(RISER_CONTEXT=str(root / "context.json"), RISER_TRIAL_DIR=str(root),
                          RISER_WORKSPACE=str(workspace), RISER_SOURCE_DIGEST=context["source_digest"],
                          RISER_TRIAL_TOKEN=name)
        self.root = root
        return dict(audit=dict(hits=[1] * count, before="original", after="rewrite" if count else "original"),
                    baseline_units=22, work_units=[22, 19, 17][count],
                    numerics=dict(checked_seeds=[1337, 2026], passed=True, loss_equal=True,
                                  grad_equal=True, input_grad_equal=True, update_equal=True),
                    profile=dict(source="cpu", steps=2, ops=[dict(name="abs", count=2, us=5)]))

    def run_stages(self, audit):
        with patch("graph_rsi.backends.cpu.fx.probe", return_value=audit):
            for stage in ("precheck", "benchmark", "profile"):
                self.assertEqual(adapter.run(stage), 0)

    def reject(self, stage):
        with redirect_stderr(io.StringIO()):
            self.assertNotEqual(adapter.run(stage), 0)
        self.assertEqual(adapter.run("cleanup"), 0)
        self.assertFalse((self.root / "measurement.json").exists())
        return read(self.root / "failure.json")

    def accept(self, name, count=0, kind=None):
        self.run_stages(self.start(name, count, kind=kind))
        self.assertEqual(adapter.run("validate"), 0)
        result = read(self.root / "measurement.json")
        self.assertIs(result["simulation"], True)
        self.assertEqual(len(result["samples"]), 20)
        self.assertEqual(result["checks"]["timing_boundary"]["sha256"],
                         adapter._hash(self.root / "benchmark.json"))
        if name == "base":
            receipt = {"benchmark.json": adapter._hash(self.root / "benchmark.json")}
            write(self.root / "result.json", dict(decision="baseline", metrics=dict(artifacts=receipt)))
            self.state.update(baseline=name)
            self.state["result_hashes"][name] = adapter._hash(self.root / "result.json")
        return result["samples"][0]["mfu_percent"]

    def test_original_peaks_memory_veto_and_target(self):
        self.assertAlmostEqual(self.accept("base"), 30)
        self.assertAlmostEqual(self.accept("repeat", kind="confirm"), 30)
        self.run_stages(self.start("wide", 1, "wide"))
        failure = self.reject("validate")
        self.assertEqual(failure["reason"], "memory_limit")
        self.assertEqual(failure["metrics"]["violations"][0]["rank"], 1)
        self.assertEqual(failure["metrics"]["max_extra_mib"], 400)
        first = self.accept("first", 1)
        second = self.accept("second", 2)
        self.assertGreater(first, 30 * 1.02)
        self.assertLess(first, 33)
        self.assertGreater(second, 33)
        self.assertAlmostEqual(self.accept("confirmed", 2, "confirm"), second)
        self.assertEqual(read(self.root / "memory.json")["metrics"]["max_extra_mib"], 100)
        self.assertEqual(read(self.root / "profile.json")["operators"][0]["hotspots"][0]["name"], "abs")
        write(self.run_dir / "trials/base/benchmark.json", {})
        self.run_stages(self.start("stale", 1))
        self.assertIn("baseline", self.reject("validate")["detail"])

    def test_modified_receipts_and_missing_ranks(self):
        for name, file, mutate in [
            ("step", "benchmark", lambda data: data["samples"].pop()),
            ("rank", "benchmark", lambda data: data["runtime"].pop()),
            ("rank_step", "benchmark", lambda data: data["rank_steps"][4].pop()),
            ("trace", "profile", lambda data: data["profiling"].pop()),
            ("token", "profile", lambda data: data["measurement_binding"].update(trial_token="stale")),
            ("numerics", "audit", lambda data: data["numerics"].update(update_equal=False)),
            ("effect", "audit", lambda data: data["audit"].update(hits=[0])),
            ("units", "audit", lambda data: data.update(work_units=1)),
        ]:
            with self.subTest(name=name):
                self.run_stages(self.start(name, 1))
                path = self.root / f"{file}.json"
                data = read(path)
                mutate(data)
                write(path, data)
                failure = self.reject("validate")
                self.assertNotIn("baseline", failure["detail"])

    def test_frozen_precheck_and_binding(self):
        audit = self.start("checked")
        with patch("graph_rsi.backends.cpu.fx.probe", return_value=audit):
            self.assertEqual(adapter.run("precheck"), 0)
        data = read(self.root / "audit.json")
        data["profile"]["ops"][0]["name"] = "edited"
        write(self.root / "audit.json", data)
        self.assertIn("Audit changed", self.reject("benchmark")["detail"])

        self.start("bad_action", 1)
        context = read(self.root / "context.json")
        context["plan"]["actions"] = ["arbitrary"]
        write(self.root / "context.json", context)
        self.assertIn("disagree", self.reject("precheck")["detail"])

    def test_wrong_source_or_stale_trial(self):
        self.start("changed")
        write(self.run_dir / "changed/candidate.json", {"simulation": False})
        self.assertIn("source", self.reject("precheck")["detail"])
        self.start("expired")
        os.environ["RISER_TRIAL_TOKEN"] = "prior"
        self.assertIn("token", self.reject("precheck")["detail"])
