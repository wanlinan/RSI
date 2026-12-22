"""Exercise HyperInfraRSI contracts with synthetic records only. See docs/hyperinfrarsi.md."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REVISION = "6c7d5462017fa1d025bc54aec34869229924100e"


def write(folder, name, data):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(data, sort_keys=True).encode("utf-8"))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root):
    """Synthetic contract inputs. No launch, hardware counters or real numerical checks."""
    work = dict(model="toy", weights_id="init", dataset_id="batch", optimizer="sgd",
                precision="fp32", routing="dense", global_batch_size=2, world_size=2,
                nodes=1, peak_tflops_per_device=1, flops_convention="toy",
                model_config_sha256="a" * 64, timing_scope="full_step", train_steps=22,
                window=[3, 22])
    policy = dict(validation_level="acceptance", tunable_workload_fields=[],
                  flops_accounting={"method": "architecture_aware"})
    stages = ("precheck", "benchmark", "profile", "validate", "cleanup")
    config = dict(schema="mfu-riser/v1", workload=work, performance_policy=policy,
                  noise_fraction=0.02, target_mfu_percent=33, max_trials=4, max_seconds=60,
                  command_timeout_seconds=10, commands={stage: ["unused"] for stage in stages})
    contract.validate_config(config)
    binding = dict(trial_token="synthetic", source_digest="b" * 64)
    context = dict(config=config, plan=dict(actions=["wait"], operator_scope="communication"),
                   **binding)
    # 60 GFLOPs / (100 ms x 2 devices x 1 TFLOP/s) = 30% MFU.
    samples = [dict(step=i, time_s=0.1, model_tokens=128, model_flops=60e9, mfu_percent=30)
               for i in range(3, 23)]
    audit = dict(**binding, convention="toy", model_config_sha256=work["model_config_sha256"],
                 steps=[dict(step=s["step"], model_tokens=128, components={"toy": 60e9})
                        for s in samples])
    audit_hash = write(root, "audit.json", audit)
    stub = write(root, "stub.json", {"synthetic": True})
    checks = {key: dict(passed=True, evidence="stub.json", sha256=stub)
              for key in (*contract.CHECKS, "model_semantics", "candidate_active")}
    checks["independent_flops"] = dict(passed=True, evidence="audit.json", sha256=audit_hash)
    profile = dict(schema="mfu-riser-state/v1", valid=True, measurement_binding=binding,
                   profiling=[dict(rank=0, trace=dict(steps=2, context={"Stage": 1}),
                                   checks=[{"passed": True}], provenance={"schedule": {"warmup": 1}})],
                   operators=[dict(status="PASS", hotspots=[{"operator": "toy"}])])
    write(root, "profile.json", profile)
    data = dict(schema="mfu-riser-measurement/v1", workload=work, validation_level="acceptance",
                trial_token=binding["trial_token"], profiler_during_benchmark=False,
                samples=samples, profile_state="profile.json", checks=checks,
                runtime=[dict(rank=i, source_digest=binding["source_digest"], steps_completed=22)
                         for i in range(2)])
    return context, data


class OfflineChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_decisions(self):
        budget, savings = contract.step_time_budget(0.100, 30, 33)
        self.assertAlmostEqual(budget, 0.09090909)
        self.assertAlmostEqual(savings, 0.00909091)
        for best, new, kind, expected in [(30, 30.5, "candidate", "discard"),
                                          (30, 30.9, "candidate", "keep"),
                                          (33.1, 32.9, "confirm", "confirmed"),
                                          (33.1, 35, "confirm", "unstable")]:
            actual = contract.decide({"mfu_percent": new}, {"metrics": {"mfu_percent": best}},
                                     {"noise_fraction": 0.02}, kind)
            self.assertEqual(actual, expected)

    def test_memory_needs_project_validator(self):
        context, data = fixture(self.root)
        # Extra keys do not automatically extend the upstream list of required checks.
        data["checks"]["memory_budget"] = {**data["checks"]["real_weights"], "passed": False}
        metrics = contract.validate_measurement(data, context, self.root, None)
        self.assertAlmostEqual(metrics["mfu_percent"], 30)
        best = {"metrics": {"mfu_percent": 28}}
        self.assertEqual(contract.decide(metrics, best, context["config"], "candidate"), "keep")
        limits = dict(world_size=2, memory_slack=0.03, memory_mib=1024)
        base = dict(allocated=[10000 * MIB] * 2, reserved=[12000 * MIB] * 2)
        memory_check(base, [base], limits)
        candidate = dict(base, allocated=[10000 * MIB, 10400 * MIB])
        with self.assertRaisesRegex(MemoryViolation, "rank 1 allocated"):
            memory_check(candidate, [base], limits)

    def test_invalid_measurements(self):
        for reason, edit in [
            ("candidate_active", lambda d: d["checks"].pop("candidate_active")),
            ("without profiler", lambda d: d.update(profiler_during_benchmark=True)),
            ("rank coverage", lambda d: d["runtime"].pop()),
            ("MFU disagrees", lambda d: d["samples"][0].update(model_flops=61e9)),
            ("Stale trial", lambda d: d.update(trial_token="old")),
        ]:
            with self.subTest(reason=reason):
                context, data = fixture(self.root)
                edit(data)
                with self.assertRaisesRegex(ValueError, reason):
                    contract.validate_measurement(data, context, self.root, None)

    def test_graph_rsi_receipts_to_learning_queue(self):
        from graph_rsi.main import cli

        run, repo = self.root / "demo", self.root / "empty"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli(["agent-init", "--out", str(run), "--max-rounds", "2"]), 0)
            for cap in (0.25, 0.0625):
                ctx = learning.read(run / "context.json")
                self.assertIs(ctx["simulation"], True)
                plan = dict(context_id=ctx["context_id"], parent="baseline",
                            evidence="Simulated exposed communication",
                            hypothesis="Try a bounded prefetch and check memory.",
                            changes=dict(fsdp_allgather_prefetch=True, max_in_flight_gb=cap))
                write(run, "proposal.json", plan)
                self.assertEqual(cli(["agent-step", "--out", str(run),
                                      "--proposal", str(run / "proposal.json")]), 0)
        rows = []
        for folder in sorted(run.glob("round-*")):
            decision = learning.read(folder / "decision.json")
            self.assertIs(decision["simulation"], True)
            # Each measured control, screening and confirmation receives its own ID.
            for line in (folder / "trials.jsonl").read_text(encoding="utf-8").splitlines():
                trial = json.loads(line)
                name = f"{folder.name}/{trial['name']}"
                path = f"{name}/result.json"
                self.assertEqual(learning.read(run / path), trial)
                rows.append(dict(id=name, path=path, sha256=learning.file_hash(run / path),
                                 decision=trial["status"]))
        self.assertEqual(len(rows), 2 + 3 + 11)
        self.assertEqual(sum(r["decision"] == "memory" for r in rows), 1)
        write(run, "rsi/experiments.json", dict(experiments=rows))
        result = learning.synchronize(repo, run)
        self.assertEqual(result["state"], "QUEUED", result.get("reason"))
        self.assertEqual(result["queued_experiments"], len(rows))
        self.assertEqual(learning.events(run), rows)
        self.assertFalse((repo / learning.REGISTRY).exists())

    def test_learning_in_disposable_repository(self):
        repo, run = self.root / "repo", self.root / "run"
        owner = repo / ".agent/skills/toy/SKILL.md"
        owner.parent.mkdir(parents=True)
        owner.write_text("# Toy\n", encoding="utf-8")
        rows = []
        for name in ("baseline", "keep", "crash"):
            path = f"trials/{name}/result.json"
            checksum = write(run, path, dict(decision=name, synthetic=True))
            rows.append(dict(id=name, path=path, sha256=checksum, decision=name))
        write(run, "rsi/experiments.json", dict(experiments=rows))

        def check(phase, expected):
            result = learning.synchronize(repo, run, phase=phase, mode="acceptance")
            self.assertEqual(result["state"], expected, result.get("reason"))
            return result

        check("iteration", "QUEUED")
        check("acceptance", "REVIEW_REQUIRED")
        task = learning.read(run / "rsi/review-task.json")
        coverage = [dict(event_id=r["id"], sha256=r["sha256"], lesson_ids=[],
                         reason="Synthetic control") for r in rows]
        # Stand-in for the Agent's review, testing bookkeeping only.
        lesson = dict(id="toy-failure", title="Toy review coverage", owner="toy",
                      decision="new", qualification="negative", keywords=["receipt", "omission"],
                      reason="Exercise coverage validation", trigger="A trial fails",
                      claim="Include failed trials in review coverage.",
                      mechanism="An incomplete inventory blocks consolidation.",
                      applicability="Synthetic review example", limits="No hardware performance claim",
                      evidence=[{k: rows[-1][k] for k in ("path", "sha256")}])
        review = dict(schema="hp-rsi-learning-review/v1", inventory_digest=task["inventory_digest"],
                      lessons=[lesson], coverage=coverage[:-1])
        write(run, "rsi/review.json", review)
        self.assertIn("including failures", check("acceptance", "BLOCKED")["reason"])
        coverage[-1].update(lesson_ids=["toy-failure"], reason="Include the failure")
        review["coverage"] = coverage
        write(run, "rsi/review.json", review)
        check("acceptance", "COMPLETE")
        self.assertTrue((owner.parent / "references/experience/toy-failure.md").is_file())
        self.assertIn("toy-failure.md", owner.read_text(encoding="utf-8"))
        self.assertEqual(learning.read(repo / learning.REGISTRY)["lessons"]["toy-failure"]["revision"], 1)
        # Propose the same claim in a fresh review. The registry should resolve it to reuse.
        review["inventory_digest"] = learning.inventory(repo)["digest"]
        write(run, "rsi/review.json", review)
        self.assertEqual(check("acceptance", "COMPLETE")["lessons"][0]["decision"], "reuse")
        write(run, rows[-1]["path"], {"changed": True})
        self.assertIn("evidence changed", check("acceptance", "BLOCKED")["reason"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hyper_parallel", type=Path, help="Trusted HyperParallel Git checkout")
    hp = parser.parse_args().hyper_parallel.resolve()
    head = subprocess.check_output(["git", "-C", str(hp), "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        parser.error(f"Expected HyperParallel {REVISION}, found {head}")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(hp / ".agent/skills/mfu-riser/scripts"), str(hp / ".agent/scripts"),
                    str(Path(__file__).resolve().parents[2])]
    import riser_contract as contract
    import rsi_learning as learning
    from graph_rsi.experiment.judge import MIB, MemoryViolation, memory_check

    unittest.main(argv=[sys.argv[0]], verbosity=2)
