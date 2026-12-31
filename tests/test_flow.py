"""Exercise real git snapshots and handoffs with deterministic role responses."""
import errno
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import flow
import metrics
import verification


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")


def requirement(key, *sources):
    return dict(id=key, description=f"Implement {key}",
                acceptance_criteria=[f"Demonstrate {key}"], sources=list(sources))


def review(*ids):
    return dict(report="reviewed", scope_changed=False, rechecks=[], findings=[
        dict(id=key, location="value:1", issue=f"assessment {key}", severity="P1", blocking=True,
             root_cause="value", origin="new", reproducer="read value",
             evidence="observed in candidate", suggestion="correct the value") for key in ids
    ])


def decide(*, accepted=(), rejected=(), action="complete"):
    decisions = [dict(id=key, action="fix" if key in accepted else "reject", reason="evaluated",
                      requirement_ids=["R1"], merge_into="-") for key in [*accepted, *rejected]]
    return dict(action=action, summary="Leader decision", decisions=decisions, resolutions=[])


def audit(*keys, covered=True, failed=()):
    return dict(objective_covered=covered, summary="Independently checked the original goal",
                checks=[dict(id=key, passed=key not in failed, evidence="check.py and result.log")
                        for key in keys])


def triage(action, *kinds, constraints=()):
    return dict(action=action, summary="Leader diagnosis", blockers=[
        dict(kind=kind, detail=f"{kind} problem", evidence="see development report",
             next_step=f"Resolve {kind} problem") for kind in kinds
    ], constraints=list(constraints))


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
        self.reviews = []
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
            write(root / "memory/private.md", "leader private note")
            return dict(requirements=[requirement("R1")], constraints=["Preserve behavior"])
        if stage == "develop":
            self.requests.append(request)
            self.assertNotIn("leader private note", json.dumps(request))
            self.assertNotIn("reviewer private note", json.dumps(request))
            self.assertNotIn("assessment F2", json.dumps(request))
            self.assertFalse((root / "inbox/delivery/review.json").exists())
            return self.develop(root, request)
        delivery = root / "inbox/delivery"
        self.assertTrue((delivery / "project/value").is_file())
        self.assertTrue((delivery / "candidate.patch").is_file())
        self.assertFalse((delivery / "project/private.md").exists())
        self.assertNotIn("developer private note", json.dumps(request))
        if stage == "review":
            self.assertEqual(root.name, "reviewer")
            self.assertEqual(set(request), {"round", "attempt", "objective", "delivery", "accepted_findings",
                                            "recheck_ids", "changed_files", "mode"})
            self.assertEqual(request["objective"], self.task["requirement"])
            self.assertEqual({f.name for f in delivery.iterdir()},
                             {"project", "candidate.patch", "incremental.patch", "acceptance"})
            self.assertEqual({f.name for f in (delivery / "acceptance").iterdir()},
                             {"plan.json", "scripts", "configs"})
            self.assertEqual({f.name for f in (root / "inbox").iterdir()}, {"request.json", "delivery"})
            self.reviews.append(request)
            write(root / "memory/private.md", "reviewer private note")
            report = self.inspect(delivery)
            report["rechecks"] = [dict(id=k, passed=True, evidence="rechecked") for k in request["recheck_ids"]]
            return report
        self.assertEqual(root.name, "leader")
        self.assertFalse((delivery / "requirements.json").exists())
        self.assertFalse((delivery / "evidence/self-test.md").exists())
        self.assertFalse({"previous_result", "development", "review", "requirements",
                          "regression_requirements"}.intersection(request))
        self.assertEqual(request["requirements_path"], "public/requirements_registry.json")
        self.assertEqual(request["development_path"], "inbox/delivery/development.json")
        result = read(root / request["development_path"])
        self.assertNotIn("checks", result)
        if stage == "triage":
            self.assertEqual((root / "memory/private.md").read_text(), "leader private note")
            self.assertEqual(request["delivery"], "inbox/delivery/")
            self.assertEqual(result["status"], "blocked")
            self.assertTrue(result["report"])
            self.assertNotIn(result["report"], json.dumps(request))
            self.assertTrue((delivery / "evidence").is_dir())
            self.assertFalse((delivery / "review.json").exists())
            return self.triage(delivery, request)
        self.assertEqual(result["status"], "passed")
        self.assertTrue((delivery / "acceptance/scripts/check.py").is_file())
        self.assertTrue(any(path.is_file() for path in (delivery / "evidence").rglob("*")))
        self.assertEqual(stage, "decide")
        self.assertEqual((root / "memory/private.md").read_text(), "leader private note")
        self.assertEqual(request["review_path"], "inbox/delivery/review.json")
        self.assertTrue(read(root / request["results_path"])["complete"])
        review_data = read(root / request["review_path"])
        answer = self.decide(review_data)
        answer["resolutions"] = [dict(id=c["id"], verified=True, test_ids=["unit"], reason="checked")
                                 for c in review_data["rechecks"]]
        registry = read(self.out / request["requirements_path"])
        answer.setdefault("acceptance_review", audit(*(c["id"] for c in registry)))
        return answer

    def develop(self, root, request):
        n = request["round"]
        write(root / "memory/private.md", "developer private note")
        write(root / "workspace/project/value", str(n))
        # Only the role supplies evidence. Never let the controller run this script.
        write(root / "acceptance/scripts/check.py", f"from pathlib import Path\nPath({str(self.marker)!r}).touch()\n")
        ids = request["regression_requirements"] + [req["id"] for req in request["requirements"]]
        check = dict(id="unit", script="check.py", assertions=[dict(requirement=k, line="verified") for k in ids])
        flow.save(root / "acceptance/plan.json", dict(version=1, checks=[check]))
        out = verification.output_dir(root, request)
        log = out / "unit.log"
        write(log, "verified\n")
        record = dict(passed=True, exit_code=0, timeout=False, seconds=0, sha256=verification.digest(log),
                      assertions=verification.assertions(check, log))
        flow.save(out / "results.json", dict(revision=verification.fingerprint(root), checks={"unit": record},
                                             complete=True))
        return dict(status="passed")

    def inspect(self, delivery):
        return review()

    def decide(self, report):
        return decide()

    def test_development_notes_are_optional_only_on_success(self):
        for answer in (dict(status="passed"), dict(status="passed", report=None)):
            self.assertEqual(flow.validate_reply("develop", answer), {"status": "passed"})
        for answer in (dict(status="blocked"), dict(status="blocked", report=None),
                       dict(status="blocked", report="  "), dict(status="passed", report=123)):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                flow.validate_reply("develop", answer)

    def test_resumed_review_sees_frozen_tests_and_acceptance_without_developer_context(self):
        develop = self.develop
        test = "workspace/project/tests/test_value.py"
        config = "acceptance/configs/cpu/limits.json"
        script = "acceptance/scripts/check.py"

        def prepare(root, request):
            write(root / test, "def test_value(): assert 1 == 1")
            write(root / config, '{"limit": 1}')
            return dict(develop(root, request), report="developer-private-summary")

        self.develop = prepare
        with patch.object(self, "inspect", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.start()
        self.assertEqual(read(self.state)["stage"], "review")
        frozen = self.out / "deliveries/round-001"
        self.assertEqual(read(frozen / "development.json")["report"], "developer-private-summary")
        # A new file outside the defined inputs must not silently widen Reviewer access.
        write(frozen / "acceptance/private.md", "developer-private-summary")
        for name in (test, script, config, "acceptance/plan.json"):
            write(self.out / "agents/developer" / name, "live-workspace")
        self.assertEqual(flow.resume(self.out, self.ask, 1), 0)
        inbox = self.out / "agents/reviewer/inbox"
        for name in ("project/tests/test_value.py", script, config, "acceptance/plan.json"):
            self.assertEqual((inbox / "delivery" / name).read_bytes(), (frozen / name).read_bytes())
        self.assertEqual(read(inbox / "delivery" / config), {"limit": 1})
        for path in inbox.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"developer-private-summary", path.read_bytes())
        self.assertIn("developer-private-summary", (self.out / "final/evidence/self-test.md").read_text(encoding="utf-8"))
        self.assertFalse(self.marker.exists())

    def test_changed_review_cannot_reuse_a_pending_verdict(self):
        with patch("convergence.decide", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.start()
        self.assertEqual(read(self.state)["stage"], "decide")
        review_path = self.out / "deliveries/round-001/review.json"
        flow.save(review_path, dict(read(review_path), report="different review"))
        with self.assertRaisesRegex(ValueError, "does not match"):
            flow.resume(self.out, self.ask, 1)
        self.assertFalse((self.out / "final").exists())
        self.assertEqual(flow.resume(self.out, self.ask, 1), 0)
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide", "decide"])

    def test_pending_verdict_can_resume_with_the_same_referenced_inputs(self):
        with patch("convergence.decide", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.start()
        self.assertEqual(flow.resume(self.out, None, 1), 0)
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide"])
        log = self.out / "final/metrics.jsonl"
        self.assertEqual(metrics.summary(log)["leader"]["calls"], 2)
        verdicts = [r for r in metrics.events(log) if r["stage"] == "decide"]
        self.assertEqual([v["status"] for v in verdicts], ["interrupted", "ok"])
        self.assertTrue(verdicts[-1]["reused_reply"])
        self.assertEqual(verdicts[-1]["seconds"], 0)

    def test_final_report_can_retry_offline_without_rerunning_roles(self):
        with patch("verification.report", side_effect=OSError(errno.ENOSPC, "No space")):
            with self.assertRaises(OSError):
                self.start()
        self.assertEqual(read(self.state)["stage"], "export")
        self.assertFalse((self.out / "final").exists())
        self.assertEqual(flow.resume(self.out, None, 1), 0)
        self.assertTrue((self.out / "final/evidence/self-test.md").is_file())
        events = list(metrics.events(self.out / "final/metrics.jsonl"))
        self.assertEqual([r["status"] for r in events if r["stage"] == "export"], ["error", "ok"])
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide"])
        (self.out / "final/evidence/self-test.md").unlink()
        with self.assertRaises((OSError, ValueError)):
            flow.check_final(self.out, "round-001")

    def test_no_findings_still_requires_leader_and_never_executes_developer_scripts(self):
        self.start()
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide"])
        self.assertEqual(self.reviews[0]["accepted_findings"], [])
        self.assertEqual(read(self.state)["status"], "completed")
        self.assertFalse(self.marker.exists())
        self.assertFalse((self.out / "accept.py").exists())
        self.assertEqual((self.repo / "value").read_text(), "original")
        final = self.out / "final"
        decision = read(final / "review_history/round-001/decision.json")
        self.assertEqual(decision["acceptance_review"], audit("R1"))
        self.assertEqual((final / "project/value").read_text(), "1")
        self.assertTrue((final / "acceptance/scripts/check.py").is_file())
        self.assertTrue((final / "summary.md").is_file())
        self.assertNotIn("report", read(final / "review_history/round-001/development.json"))
        self.assertIn("unit.log", (final / "evidence/self-test.md").read_text(encoding="utf-8"))
        self.assertFalse((self.out / "deliveries/round-001/evidence/self-test.md").exists())
        self.assertFalse(list(final.rglob("private.md")))
        self.git("apply", str(final / "accepted.patch"))
        self.assertEqual((self.repo / "value").read_text(), "1")

    def test_mixed_decisions_limit_and_resume(self):
        self.inspect = lambda delivery: review("F1", "F2") if len(self.requests) == 1 else review("F3")

        def rule(report):
            if len(self.requests) == 1:
                self.assertEqual([row["id"] for row in report["findings"]], ["F1", "F2"])
                return decide(accepted=["F1"], rejected=["F2"], action="revise")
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
        self.assertEqual(self.reviews[1]["recheck_ids"], ["v1/F1"])
        self.assertEqual(self.reviews[1]["accepted_findings"][0]["issue"], "assessment F1")
        one, two = self.requests
        self.assertEqual(set(one), {"round", "objective", "requirements", "regression_requirements",
                                    "constraints", "previous_result", "attempt", "mode", "work"})
        self.assertEqual(set(one), set(two))
        self.assertEqual(one["objective"], two["objective"])
        self.assertIsNone(one["previous_result"])
        self.assertTrue(two["previous_result"])
        self.assertEqual(two["requirements"], [])
        self.assertEqual([r["id"] for r in two["work"]["findings"]], ["v1/F1"])
        self.assertEqual(two["regression_requirements"], ["R1"])
        self.assertIn("Preserve behavior", two["constraints"])
        self.assertEqual(read(self.state)["status"], "completed")
        self.assertEqual((old / "project/value").read_text(), "1")
        self.assertEqual((old / "candidate.patch").read_bytes(), first_patch)
        self.assertEqual((self.out / "final/project/value").read_text(), "2")
        self.assertFalse(self.marker.exists())

    def test_leader_can_require_acceptance_rework_without_code_findings(self):
        first = dict(decide(action="revise"), acceptance_review=audit("R1", failed=["R1"]))
        self.decide = lambda _: first if len(self.requests) == 1 else decide()
        self.start(rounds=2)
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide",
                                      "develop", "review", "decide"])
        self.assertEqual(self.requests[1]["requirements"], [])
        self.assertEqual(self.requests[1]["work"]["gaps"], first["acceptance_review"]["checks"])
        self.assertEqual(self.requests[1]["regression_requirements"], ["R1"])
        self.assertEqual(self.reviews[1]["accepted_findings"], [])
        history = self.out / "final/review_history"
        self.assertEqual(read(history / "round-001/decision.json")["action"], "revise")
        self.assertEqual(read(history / "round-002/decision.json")["acceptance_review"], audit("R1"))

    def test_review_history_preserves_rounds_and_excludes_leader_only_tasks(self):
        def inspect(_):
            if len(self.requests) == 3:
                return review()
            report = review("F1", "F2")
            # Distinct, nonblocking causes keep these rounds out of design review.
            report["findings"][0].update(root_cause=str(len(self.requests)), severity="P2", blocking=False)
            return report

        def rule(report):
            if not report["findings"]:
                return decide()
            return dict(decide(accepted=["F1"], rejected=["F2"], action="revise"),
                        summary="private acceptance detail")

        self.inspect, self.decide = inspect, rule
        self.start(rounds=3)
        self.assertEqual(self.reviews[2]["recheck_ids"], ["v1/F1", "v2/F1"])
        self.assertNotIn("private acceptance detail", json.dumps(self.reviews))
        self.assertNotIn("assessment F2", json.dumps(self.reviews[2]))
        self.assertEqual(self.calls, ["analyze"] + ["develop", "review", "decide"] * 3)

    def test_invalid_leader_audit_cannot_complete_even_with_no_findings(self):
        missing_evidence = audit("R1")
        missing_evidence["checks"][0]["evidence"] = " "
        cases = [audit(), audit("R1", "R1"), audit("unknown"), missing_evidence,
                 audit("R1", covered=False), audit("R1", failed=["R1"])]
        for i, record in enumerate(cases):
            with self.subTest(record=record):
                self.decide = lambda _: dict(decide(), acceptance_review=record)
                with self.assertRaises(ValueError):
                    if i:
                        flow.resume(self.out, self.ask, 1)
                    else:
                        self.start()
                self.assertEqual(read(self.state)["stage"], "decide")
                self.assertFalse((self.out / "final").exists())
        self.decide = lambda _: decide()
        flow.resume(self.out, self.ask, 1)
        self.assertEqual(self.calls, ["analyze", "develop", "review"] + ["decide"] * (len(cases) + 1))
        self.assertEqual(read(self.state)["status"], "completed")

    def test_leader_cannot_skip_regression_on_re_review(self):
        self.inspect = lambda _: review("F1") if len(self.requests) == 1 else review()
        self.decide = lambda report: (decide(accepted=["F1"], action="revise")
                                      if report["findings"] else dict(decide(), acceptance_review=audit("R2")))
        with self.assertRaisesRegex(ValueError, "including regressions"):
            self.start(rounds=2)
        self.assertEqual(read(self.state)["stage"], "decide")
        self.assertFalse((self.out / "final").exists())

    def test_leader_pause_resumes_same_round_with_work_in_place(self):
        develop = self.develop
        pause = triage("pause", "resource", "information")

        def blocked(root, request):
            self.assertEqual(request["round"], 1)
            source = root / "workspace/project/value"
            if len(self.requests) == 1:
                write(source, "work in progress")
                write(root / "experiments/round-001/result.log", "devices unavailable")
                return dict(status="blocked", report="no devices available")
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

    def test_repeated_triage_keeps_current_work_and_preserves_regressions(self):
        self.inspect = lambda _: review("F1") if len(self.requests) == 1 else review()
        self.decide = lambda report: (decide(accepted=["F1"], action="revise")
                                      if report["findings"] else decide())
        plans = [triage("continue", "implementation",
                        constraints=["Preserve settings"]),
                 triage("continue", "implementation")]
        develop = self.develop

        def retry(root, request):
            if request["round"] == 1:
                return develop(root, request)
            attempt = len(self.requests) - 1
            self.assertEqual(set(request), set(self.requests[0]))
            self.assertEqual(request["regression_requirements"], ["R1"])
            self.assertEqual(request["requirements"], [])
            self.assertEqual(request["work"]["findings"][0]["id"], "v1/F1")
            self.assertIn("Preserve behavior", request["constraints"])
            source = root / "workspace/project/value"
            if attempt > 1:
                self.assertIn("Preserve settings", request["constraints"])
                self.assertEqual(request["previous_result"]["triage"], plans[attempt - 2])
                self.assertEqual(source.read_text(), f"partial {attempt - 1}")
            if attempt == 3:
                return develop(root, request)
            write(source, f"partial {attempt}")
            return dict(status="blocked", report=f"failure {attempt}")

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

    def test_invalid_triage_stays_with_leader_until_corrected(self):
        self.develop = lambda *_: dict(status="blocked", report="cannot continue")
        invalid = [
            triage("pause"),
            triage("pause", "resource", "implementation"),
            dict(triage("pause", "information"), requirements=[requirement("R2")]),
            triage("pause", "resource", constraints=["Change configuration"]),
            triage("continue"),
            dict(triage("continue", "implementation"), requirements=[requirement("R2")]),
            triage("continue", "other"),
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
            (verification.output_dir(root, request) / "unit.log").unlink()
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

    def test_open_finding_prevents_completion(self):
        self.inspect = lambda _: review("F1")
        self.decide = lambda _: decide(accepted=["F1"])
        with self.assertRaises(ValueError):
            self.start()
        self.assertEqual(read(self.state)["status"], "error")
        self.assertFalse((self.out / "final").exists())

    def legacy_state(self, stage, n):
        old = read(self.state)
        return dict(base=old["base"], stage=stage, status="error", round=n, attempt=1,
                    registry=[requirement("R1")], requirements=[requirement("R1")], regression=[],
                    constraints=["Preserve behavior"], previous_result={"report": "old", "checks": []})

    def test_old_round_limit_migrates_accepted_findings_once(self):
        self.decide = lambda _: dict(decide(action="revise"), acceptance_review=audit("R1", failed=["R1"]))
        self.start()
        old = self.legacy_state("develop", 2)
        added = requirement("R2", "F1")
        old.update(status="round_limit", requirements=[added], regression=["R1"])
        old["registry"].append(added)
        folder = self.out / "deliveries/round-001"
        flow.save(folder / "decision.json", dict(completed=False, requirements=[added],
                  decisions=[dict(id="F1", accept=True, reason="fix"), dict(id="F2", accept=False, reason="skip")]))
        flow.save(folder / "review.json", review("F1", "F2"))
        flow.save(self.state, old)
        self.decide = lambda _: decide()
        self.assertEqual(flow.resume(self.out, self.ask, 1), 1)
        self.assertEqual(flow.resume(self.out, self.ask, 2), 0)
        self.assertEqual(self.reviews[-1]["recheck_ids"], ["v1/F1"])
        self.assertEqual(self.requests[-1]["work"]["findings"][0]["requirement_ids"], ["R2"])
        self.assertNotIn("checks", self.requests[-1]["previous_result"])
        self.assertEqual([r["id"] for r in read(self.state)["registry"]], ["R1", "R2"])
        self.assertEqual(read(self.out / "final/findings.json")[0]["status"], "verified")

    def test_old_review_requires_new_evidence_before_approval(self):
        with patch.object(self, "inspect", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.start()
        old = self.legacy_state("review", 1)
        old["pending"] = read(self.state)["pending"]
        flow.save(self.state, old)
        self.assertEqual(flow.resume(self.out, self.ask, 1), 0)
        self.assertEqual(self.calls, ["analyze", "develop", "review", "develop", "review", "decide"])
        self.assertTrue((self.out / "final/evidence/self-test.md").exists())

    def test_resume_cannot_bypass_invalid_state(self):
        write(self.state, '{"stage":"unknown","status":"error"}')
        with self.assertRaises(ValueError):
            flow.resume(self.out, self.ask, 1)
        self.assertEqual(self.calls, [])

    def test_disk_full_after_developer_reply_reuses_validated_answer(self):
        with patch("flow.snapshot", side_effect=OSError(errno.ENOSPC, "No space")):
            with self.assertRaises(OSError):
                self.start()
        self.assertTrue(read(self.state)["pending"])
        self.assertEqual(flow.resume(self.out, self.ask, 1), 0)
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide"])
        self.assertFalse(self.marker.exists())

    def test_missing_role_output_requires_a_new_role_call(self):
        with patch("flow.snapshot", side_effect=FileNotFoundError(errno.ENOENT, "configs")):
            with self.assertRaises(FileNotFoundError):
                self.start()
        self.assertNotIn("pending", read(self.state))
        self.assertEqual(flow.resume(self.out, self.ask, 1), 0)
        self.assertEqual(self.calls.count("develop"), 2)

    def test_interrupted_after_rename_can_finish_without_calling_roles(self):
        publish = flow._publish

        def interrupt(*args):
            publish(*args)
            raise KeyboardInterrupt

        with patch("flow._publish", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.start()
        self.assertEqual(read(self.state)["stage"], "export")
        self.assertEqual(flow.resume(self.out, None, 1), 0)
        self.assertEqual(read(self.state)["status"], "completed")
        self.assertEqual(len(self.calls), 4)

    def test_partial_final_never_reports_completion(self):
        with patch("flow._publish", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.start()
        write(self.out / "final/summary.md", "partial")
        with self.assertRaises((OSError, ValueError)):
            flow.resume(self.out, None, 1)
        self.assertEqual(read(self.state)["status"], "error")
        self.assertEqual((self.out / "final/summary.md").read_text(), "partial")

    def test_changed_request_never_reuses_a_pending_answer(self):
        with patch("flow.snapshot", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.start()
        flow.save(self.out / "public/objective.json", {"requirement": "different"})
        with self.assertRaisesRegex(ValueError, "does not match"):
            flow.resume(self.out, self.ask, 1)
        self.assertEqual(self.calls, ["analyze", "develop"])

    def test_evidence_cannot_reference_private_memory(self):
        develop = self.develop

        def invalid(root, request):
            output = develop(root, request)
            path = root / "acceptance/plan.json"
            plan = read(path)
            plan["checks"][0]["script"] = "../../memory/private.py"
            flow.save(path, plan)
            return output

        self.develop = invalid
        with self.assertRaises(ValueError):
            self.start()
        self.assertEqual(self.calls, ["analyze", "develop"])
        self.assertFalse((self.out / "final").exists())

    def test_regression_checks_cannot_be_omitted(self):
        self.inspect = lambda _: review("F1")
        self.decide = lambda _: decide(accepted=["F1"], action="revise")
        develop = self.develop

        def skip_old(root, request):
            output = develop(root, request)
            if request["round"] == 2:
                plan = root / "acceptance/plan.json"
                flow.save(plan, dict(version=1, checks=[]))
            return output

        self.develop = skip_old
        with self.assertRaises(ValueError):
            self.start(rounds=2)
        self.assertEqual(self.calls, ["analyze", "develop", "review", "decide", "develop"])
        self.assertFalse((self.out / "final").exists())
