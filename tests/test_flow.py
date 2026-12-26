"""Exercise real git snapshots and handoffs with deterministic role responses."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import flow


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")


def requirement(key, *sources):
    return dict(id=key, description=f"Implement {key}",
                acceptance_criteria=[f"Demonstrate {key}"], sources=list(sources))


def review(*ids):
    return dict(report="reviewed", findings=[
        dict(id=key, location="value:1", issue=f"assessment {key}",
             evidence="observed in candidate", suggestion="correct the value") for key in ids
    ])


def decide(*, accepted=(), rejected=(), more=()):
    decisions = [dict(id=key, accept=True, reason="required") for key in accepted]
    decisions += [dict(id=key, accept=False, reason="outside scope") for key in rejected]
    return dict(completed=not more, summary="Intake decision", decisions=decisions,
                requirements=list(more), constraints=[])


def triage(action, *kinds, more=(), constraints=()):
    return dict(action=action, summary="Intake diagnosis", blockers=[
        dict(kind=kind, detail=f"{kind} problem", evidence="see development report",
             next_step=f"Resolve {kind} problem") for kind in kinds
    ], requirements=list(more), constraints=list(constraints))


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo, self.out = self.root / "source", self.root / "run"
        self.repo.mkdir()
        self.out.mkdir()
        self.git("init", "-q")
        write(self.repo / "value", "original")
        self.git("add", "value")
        self.git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
        self.task = dict(requirement="Change the value")
        self.calls = []
        self.requests = []
        self.marker = self.root / "controller-ran-script"
        self.state = self.out / "controller/state.json"

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo)

    def start(self, rounds=1):
        flow.start(self.repo, self.task, self.out, rounds, {}, self.ask)

    def ask(self, stage, root, request, schema):
        self.calls.append(stage)
        self.assertEqual(read(root / "inbox/request.json"), request)
        if stage == "analyze":
            write(root / "memory/private.md", "intake private note")
            return dict(requirements=[requirement("R1")], constraints=["Preserve behavior"])
        if stage == "develop":
            self.requests.append(request)
            self.assertNotIn("intake private note", json.dumps(request))
            self.assertNotIn("reviewer private note", json.dumps(request))
            self.assertNotIn("assessment F2", json.dumps(request))
            self.assertFalse((root / "inbox/delivery/review.json").exists())
            return self.develop(root, request)
        delivery = root / "inbox/delivery"
        self.assertTrue((delivery / "project/value").is_file())
        self.assertTrue((delivery / "candidate.patch").is_file())
        self.assertFalse((delivery / "project/private.md").exists())
        self.assertNotIn("developer private note", json.dumps(request))
        result = read(delivery / "development.json")
        if stage == "triage":
            self.assertEqual((root / "memory/private.md").read_text(), "intake private note")
            self.assertEqual(request["delivery"], "inbox/delivery/")
            self.assertEqual(result["status"], "blocked")
            self.assertTrue((delivery / "evidence").is_dir())
            self.assertFalse((delivery / "review.json").exists())
            return self.triage(delivery, request)
        self.assertEqual(result["status"], "passed")
        self.assertTrue((delivery / "acceptance/scripts/check.py").is_file())
        self.assertTrue(any(path.is_file() for path in (delivery / "evidence").rglob("*")))
        if stage == "review":
            write(root / "memory/private.md", "reviewer private note")
            return self.inspect(delivery)
        self.assertEqual(stage, "decide")
        self.assertEqual((root / "memory/private.md").read_text(), "intake private note")
        return self.decide(read(delivery / "review.json"))

    def develop(self, root, request):
        n = request["round"]
        write(root / "memory/private.md", "developer private note")
        write(root / "workspace/project/value", str(n))
        script = "acceptance/scripts/check.py"
        evidence = f"experiments/round-{n:03d}/result.log"
        # Any attempt by the controller to execute this script is a test failure.
        write(root / script, f"from pathlib import Path\nPath({str(self.marker)!r}).touch()\n")
        write(root / evidence, f"observed value {n}")
        ids = request["regression_requirements"] + [req["id"] for req in request["requirements"]]
        checks = [dict(id=key, passed=True, script=script, evidence=evidence, detail="checked")
                  for key in ids]
        return dict(report="developed", status="passed", checks=checks)

    def inspect(self, delivery):
        return review()

    def decide(self, report):
        return decide()

    def test_no_findings_still_requires_intake_and_never_executes_developer_scripts(self):
        self.start()
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide"])
        self.assertEqual(read(self.state)["status"], "completed")
        self.assertFalse(self.marker.exists())
        self.assertFalse((self.out / "accept.py").exists())
        self.assertEqual((self.repo / "value").read_text(), "original")
        final = self.out / "final"
        self.assertEqual((final / "project/value").read_text(), "1")
        self.assertTrue((final / "acceptance/scripts/check.py").is_file())
        self.assertTrue((final / "summary.md").is_file())
        self.assertFalse(list(final.rglob("private.md")))
        self.git("apply", str(final / "accepted.patch"))
        self.assertEqual((self.repo / "value").read_text(), "1")

    def test_mixed_decisions_limit_and_resume(self):
        self.inspect = lambda delivery: review("F1", "F2") if len(self.requests) == 1 else review("F3")

        def rule(report):
            if len(self.requests) == 1:
                self.assertEqual([row["id"] for row in report["findings"]], ["F1", "F2"])
                return decide(accepted=["F1"], rejected=["F2"], more=[requirement("R2", "F1")])
            return decide(rejected=["F3"])

        self.decide = rule
        self.start()
        self.assertEqual(read(self.state)["status"], "round_limit")
        self.assertFalse((self.out / "final").exists())
        old = self.out / "deliveries/round-001"
        self.assertEqual((old / "project/value").read_text(), "1")
        first_patch = (old / "candidate.patch").read_bytes()
        develop = self.develop

        def rework(root, request):
            self.assertEqual((root / "workspace/project/value").read_text(), "1")
            self.assertTrue((root / "acceptance/scripts/check.py").exists())
            return develop(root, request)

        self.develop = rework
        flow.resume(self.out, self.ask, 2)
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide",
                                      "develop", "review", "decide"])
        one, two = self.requests
        self.assertEqual(set(one), {"round", "objective", "requirements", "regression_requirements",
                                    "constraints", "previous_result"})
        self.assertEqual(set(one), set(two))
        self.assertEqual(one["objective"], two["objective"])
        self.assertIsNone(one["previous_result"])
        self.assertTrue(two["previous_result"])
        self.assertEqual(two["requirements"], [requirement("R2", "F1")])
        self.assertEqual(two["regression_requirements"], ["R1"])
        self.assertIn("Preserve behavior", two["constraints"])
        self.assertEqual(read(self.state)["status"], "completed")
        self.assertEqual((old / "project/value").read_text(), "1")
        self.assertEqual((old / "candidate.patch").read_bytes(), first_patch)
        self.assertEqual((self.out / "final/project/value").read_text(), "2")
        self.assertFalse(self.marker.exists())

    def test_intake_pause_resumes_same_round_with_work_in_place(self):
        develop = self.develop
        pause = triage("pause", "resource", "information")

        def blocked(root, request):
            self.assertEqual(request["round"], 1)
            source = root / "workspace/project/value"
            if len(self.requests) == 1:
                write(source, "work in progress")
                write(root / "experiments/round-001/result.log", "devices unavailable")
                return dict(status="blocked", report="no devices available", checks=[])
            self.assertEqual(source.read_text(), "work in progress")
            self.assertEqual(request["previous_result"]["triage"], pause)
            self.assertEqual(request["requirements"], [requirement("R1")])
            return develop(root, request)

        def diagnose(delivery, request):
            self.assertEqual(request["attempt"], 1)
            self.assertEqual((delivery / "evidence/result.log").read_text(), "devices unavailable")
            self.assertIn(b"work in progress", (delivery / "candidate.patch").read_bytes())
            return pause

        self.develop = blocked
        self.triage = diagnose
        self.start()
        self.assertEqual(self.calls, ["analyze", "develop", "triage"])
        state = read(self.state)
        self.assertEqual((state["status"], state["stage"], state["round"]), ("paused", "develop", 1))
        self.assertFalse((self.out / "final").exists())
        flow.resume(self.out, self.ask, 1)
        self.assertEqual(self.calls, ["analyze", "develop", "triage", "develop", "review", "decide"])
        self.assertEqual(set(self.requests[0]), set(self.requests[1]))
        self.assertEqual(read(self.state)["status"], "completed")
        old = self.out / "blockers/round-001/attempt-001"
        self.assertEqual(read(old / "triage.json"), pause)
        self.assertEqual(read(old / "development.json")["report"], "no devices available")
        self.assertEqual((old / "project/value").read_text(), "work in progress")
        self.assertEqual((old / "evidence/result.log").read_text(), "devices unavailable")

    def test_repeated_triage_extends_current_work_and_preserves_regressions(self):
        self.inspect = lambda _: review("F1") if len(self.requests) == 1 else review()
        fix = requirement("R2", "F1")
        self.decide = lambda report: (decide(accepted=["F1"], more=[fix])
                                      if report["findings"] else decide())
        plans = [triage("continue", "implementation", more=[requirement("R3")],
                        constraints=["Preserve settings"]),
                 triage("continue", "implementation", more=[requirement("R4")])]
        develop = self.develop

        def retry(root, request):
            if request["round"] == 1:
                return develop(root, request)
            attempt = len(self.requests) - 1
            self.assertEqual(set(request), set(self.requests[0]))
            self.assertEqual(request["regression_requirements"], ["R1"])
            self.assertEqual(request["requirements"],
                             [fix] + [p["requirements"][0] for p in plans[:attempt - 1]])
            self.assertIn("Preserve behavior", request["constraints"])
            source = root / "workspace/project/value"
            if attempt > 1:
                self.assertIn("Preserve settings", request["constraints"])
                self.assertEqual(request["previous_result"]["triage"], plans[attempt - 2])
                self.assertEqual(source.read_text(), f"partial {attempt - 1}")
            if attempt == 3:
                return develop(root, request)
            write(source, f"partial {attempt}")
            return dict(status="blocked", report=f"failure {attempt}", checks=[])

        def diagnose(delivery, request):
            attempt = len(self.requests) - 1
            self.assertEqual((request["round"], request["attempt"]), (2, attempt))
            self.assertEqual(read(delivery / "development.json")["report"], f"failure {attempt}")
            return plans[attempt - 1]

        self.develop = retry
        self.triage = diagnose
        self.start(rounds=2)
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide", "develop",
                                      "triage", "develop", "triage", "develop", "review", "decide"])
        self.assertEqual(read(self.state)["status"], "completed")
        self.assertEqual((self.out / "final/project/value").read_text(), "2")
        for attempt, plan in enumerate(plans, 1):
            old = self.out / f"blockers/round-002/attempt-{attempt:03d}"
            self.assertEqual(read(old / "triage.json"), plan)
            self.assertEqual((old / "project/value").read_text(), f"partial {attempt}")
            self.assertEqual(read(old / "development.json")["report"], f"failure {attempt}")
            self.assertFalse((old / "review.json").exists())

    def test_invalid_triage_stays_with_intake_until_corrected(self):
        self.develop = lambda *_: dict(status="blocked", report="cannot continue", checks=[])
        invalid = [
            triage("pause"),
            triage("pause", "resource", "implementation"),
            triage("pause", "information", more=[requirement("R2")]),
            triage("pause", "resource", constraints=["Change configuration"]),
            triage("continue", "implementation"),
            triage("continue", "implementation", more=[requirement("R1")]),
            triage("continue", "implementation", more=[requirement("R2", "F1")]),
            triage("continue", "implementation", more=[dict(requirement("R2"), acceptance_criteria=[])]),
        ]
        for i, plan in enumerate(invalid):
            with self.subTest(plan=plan):
                self.triage = lambda *_: plan
                with self.assertRaises(ValueError):
                    if i == 0:
                        self.start()
                    else:
                        flow.resume(self.out, self.ask, 1)
                self.assertEqual(read(self.state)["status"], "error")
                self.assertEqual(read(self.state)["stage"], "triage")
        self.triage = lambda *_: triage("pause", "information")
        flow.resume(self.out, self.ask, 1)
        self.assertEqual(read(self.state)["status"], "paused")
        self.assertEqual(self.calls, ["analyze", "develop"] + ["triage"] * (len(invalid) + 1))
        self.assertFalse((self.out / "final").exists())

    def test_missing_evidence_stops_before_review(self):
        develop = self.develop

        def missing(root, request):
            output = develop(root, request)
            output["checks"][0]["evidence"] = "experiments/round-001/absent.log"
            return output

        self.develop = missing
        with self.assertRaises(ValueError):
            self.start()
        self.assertEqual(self.calls, ["analyze", "develop"])
        self.assertEqual(read(self.state)["status"], "error")
        self.assertFalse((self.out / "final").exists())

    def test_unaddressed_finding_prevents_completion(self):
        self.inspect = lambda _: review("F1")
        with self.assertRaises(ValueError):
            self.start()
        self.assertEqual(read(self.state)["status"], "error")
        self.assertFalse((self.out / "final").exists())

    def test_accepted_finding_requires_new_task(self):
        self.inspect = lambda _: review("F1")
        self.decide = lambda _: decide(accepted=["F1"])
        with self.assertRaises(ValueError):
            self.start()
        self.assertEqual(read(self.state)["status"], "error")
        self.assertFalse((self.out / "final").exists())

    def test_resume_cannot_bypass_invalid_state(self):
        write(self.state, '{"stage":"unknown","status":"error"}')
        with self.assertRaises(ValueError):
            flow.resume(self.out, self.ask, 1)
        self.assertEqual(self.calls, [])

    def test_evidence_cannot_reference_private_memory(self):
        develop = self.develop

        def invalid(root, request):
            output = develop(root, request)
            output["checks"][0]["evidence"] = "experiments/round-001/../../memory/private.md"
            return output

        self.develop = invalid
        with self.assertRaises(ValueError):
            self.start()
        self.assertEqual(self.calls, ["analyze", "develop"])
        self.assertFalse((self.out / "final").exists())

    def test_regression_checks_cannot_be_omitted(self):
        self.inspect = lambda _: review("F1")
        self.decide = lambda _: decide(accepted=["F1"], more=[requirement("R2", "F1")])
        develop = self.develop

        def skip_old(root, request):
            output = develop(root, request)
            if request["round"] == 2:
                output["checks"] = [row for row in output["checks"] if row["id"] != "R1"]
            return output

        self.develop = skip_old
        with self.assertRaises(ValueError):
            self.start(rounds=2)
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide", "develop"])
        self.assertFalse((self.out / "final").exists())
