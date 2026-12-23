"""Local-only checks for the controller's rejected-layer references."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.tools.graph import chain as npu_chain
from graph_rsi.memory import experience as npu_memory
from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import save
from graph_rsi.memory import refinement
from graph_rsi.experiment.session import DeviceTools

PARENT = "def rewrite(gm):\n    return 1\n"
CONTROL = sha(PARENT.encode())
ERROR = dict(loss=1e-6, sample=0, grad_norm=0)
MEMORY = dict(max_extra_mib=2., reserved_growth=.01, allocated_growth=.02)


class TestRefinement(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "previous"
        self.memory = self.root / "memory"
        self.scope = "9" * 64
        self.device = dict(host="test", recipe="fixed", devices="0,1,2,3,4,5,6,7", container="test",
                           identity=dict(resources=["8" * 64]), scope=self.scope, run="a" * 32)
        self.mission = dict(memory=str(self.memory), device=self.device, target=1.15, trials=20, seed="",
                            deadline=4e9, analyze_prof=True, profile_candidates=True,
                            continuous=dict(inherited=CONTROL, origin_id="t11-00000001", min_gain=.005,
                                            patience=20, direction_limit=20))
        self.frozen = dict(id="t01-11111111", stage="preflight", sha256=CONTROL, decision="keep",
                           restore=True, direction="", parent="", hypothesis={},
                           metrics=dict(step_ms=100, audit=[dict(before="1" * 64, after="2" * 64)] * 8))
        baseline = dict(self.frozen, id="t00-00000000", stage="baseline", sha256="", decision="ok", restore=False)
        prof = dict(self.frozen, id="t02-22222222", stage="profile-pass", decision="ok", restore=False)
        self.state = dict(events=[baseline, self.frozen, prof], pending=None, closed=False, reads=[],
                          report_sha256={}, reflected={})
        self.initial = deepcopy(self.state)
        self.init(self.out, self.mission)
        self.analyses = []
        patcher = patch.object(DeviceTools, "_rpc", side_effect=AssertionError("No device operations"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def init(self, out, spec):
        out.mkdir()
        save(out / "mission.json", spec)
        (out / (self.frozen["id"] + ".py")).write_bytes(PARENT.encode())

    def persist(self, out=None, state=None):
        out, state = out or self.out, state or self.state
        for event in state["events"]:
            save(out / (event["id"] + ".json"), event)
        save(out / "campaign.json", state)
        result = DeviceTools(out)._status(state)
        if state["closed"]:
            save(out / "summary.json", result)
        return result

    def candidate(self, gain=.004, recommendation="refine", previous="", prefix=PARENT, direction=None):
        i = len(self.state["events"])
        key = f"t{i:02d}-{i:08x}"
        layer = f"def rewrite(gm):\n    return {i}\n"
        raw = npu_chain.pack([prefix, layer])
        digest = sha(raw)
        (self.out / (key + ".py")).write_bytes(raw)
        label = "candidate-" + key
        report = self.out / ("prof-" + label + ".json")
        save(report, dict(test=i))
        self.state["report_sha256"][label] = sha(report.read_bytes())
        metrics = dict(step_ms=100 * (1 - gain), total_ms=3010, tokens_per_s=1234, gain=gain,
                       parent_sha256=CONTROL, reason="insufficient_gain", memory=MEMORY.copy(),
                       parent_memory=MEMORY.copy(), max_error=ERROR.copy(), parent_max_error=ERROR.copy(),
                       audit=[dict(before="1" * 64, after="3" * 64)] * 8,
                       candidate_profile=dict(sha256=digest, parent_sha256=CONTROL, available=True, profile_memory=False))
        event = dict(id=key, sha256=digest, parent=CONTROL, stage="preflight", restore=False, decision="discard",
                     metrics=metrics, direction=direction or f"branch_{i}", hypothesis=dict(revision_of=previous))
        self.state["events"].append(event)
        self.analyses.append(dict(trial_id=key, candidate=digest, parent=CONTROL, recommendation=recommendation,
                                  next_test="缩短预取距离", revision_of=previous, gain=gain))
        path = self.out / "api-run" / "sessions" / "reviewer" / f"{i:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, dict(result=dict(verdict="approve"),
                        view=dict(parent=CONTROL, layer_sha256=sha(layer.encode()), chain_sha256=digest,
                                  proposal=dict(source=layer, direction=event["direction"], kind="schedule"),
                                  plan=dict(query="all_gather"))))
        return event

    def select(self):
        return refinement.select(self.out, self.persist(), self.analyses)

    def test_two_revisions_then_retire_even_if_direction_changes(self):
        base = self.candidate()
        ref = self.select()
        self.assertEqual((ref["source"], ref["depth"], ref["kind"]),
                         ("def rewrite(gm):\n    return 3\n", 0, "schedule"))
        self.assertNotIn(PARENT, ref["source"])
        child = self.candidate(-.001, previous=base["id"])
        self.assertEqual(self.select()["depth"], 1)
        self.candidate(previous=child["id"])
        self.assertIsNone(self.select())

    def test_revision_depth_crosses_archive_boundary(self):
        child = self.candidate(previous="t12-12345678")
        self.assertEqual(self.select()["depth"], 1)
        child["hypothesis"]["revision_depth"] = 2
        self.assertIsNone(self.select())

    def test_analysis_bound_to_archived_evidence(self):
        save(self.out / "mission.json", dict(self.mission, candidate_analysis=True))
        trial = self.candidate()
        key = trial["id"]
        label = "candidate-" + key
        path = self.out / f"candidate-evidence-{key}.json"
        save(path, dict(trial_id=key, candidate=trial["sha256"], parent=CONTROL, decision="discard",
                        reference_id=self.frozen["id"], current_id=label,
                        report_hashes={label: self.state["report_sha256"][label]}))
        digest = sha(path.read_bytes())
        self.analyses[0].update(evidence_sha256=digest)
        self.state.update(candidate_reads={key: digest}, candidate_diagnoses={key: self.analyses[0]})
        save(self.out / f"candidate-diagnosis-{key}.json", self.analyses[0])
        status = self.persist()
        self.assertEqual(refinement.select(self.out, status, self.analyses)["trial_id"], key)
        self.assertIsNone(refinement.select(self.out, status, [dict(self.analyses[0], next_test="different")]))
        save(path, {})
        self.assertIsNone(refinement.select(self.out, status, self.analyses))

    def test_pivot_overrides_positive_gain_and_prior_direction(self):
        self.candidate(direction="expert")
        self.candidate(.002, "pivot", direction="expert")
        self.assertIsNone(self.select())
        other = self.candidate(.001, "insufficient")
        self.assertEqual(self.select()["trial_id"], other["id"])
        recommended = self.candidate(.0001)
        self.assertEqual(self.select()["trial_id"], recommended["id"])
        self.candidate(.004, "pivot", previous=recommended["id"])
        self.assertEqual(self.select()["trial_id"], other["id"])

    def test_ineligible_even_if_profiler_wants_to_retry(self):
        trial = self.candidate()
        valid = deepcopy(trial)
        for change in (dict(step_ms=0), dict(gain=.001), dict(reason="no_effect"),
                       dict(memory=dict(MEMORY, allocated_growth=.031)),
                       dict(parent_memory=dict(MEMORY, max_extra_mib=1025)),
                       dict(parent_max_error=dict(ERROR, sample=-1)), dict(max_error={}), dict(candidate_profile={}),
                       dict(parent_sha256=""), dict(audit=self.frozen["metrics"]["audit"])):
            with self.subTest(change=change):
                trial["metrics"] = dict(valid["metrics"], **change)
                self.assertIsNone(self.select())
        trial.update(valid)
        for decision in ("keep", "failed", "blocked"):
            trial["decision"] = decision
            self.assertIsNone(self.select())

    def test_rejected_abba_requires_two_clean_windows(self):
        trial = self.candidate(.009, "promote")
        trial["decision"] = "keep"
        trial["metrics"].pop("reason")
        windows = [dict(runs=list(names), gain=.002, throughput_gain=.002, total_gain=.01, accepted=False,
                        reasons=["steady_gain"],
                        memory={k: MEMORY for k in names if k.startswith("B")}, max_error=ERROR,
                        cumulative_memory={k: MEMORY for k in names}) for names in refinement.WINDOWS]
        report = dict(status="rejected", gain=.002, windows=windows, pass_sha256=trial["sha256"], parent_sha256=CONTROL,
                      config_sha256="8" * 64, min_gain=.005, contract=refinement.CONTRACT)
        rejected = dict(trial, stage="verify", id="t04-eeeeeeee", decision="rejected", metrics=report)
        self.state["events"].append(rejected)
        self.reflect_misses(rejected)
        self.assertEqual(self.select()["trial_id"], trial["id"])
        miss, = refinement.performance_misses(self.out, self.persist())
        self.assertEqual((miss["verification_id"], miss["verified_gain"]), (rejected["id"], .002))
        report["gain"] = .02
        self.assertIsNone(self.select())
        report["gain"] = .002
        windows[1]["memory"]["B4"] = dict(MEMORY, reserved_growth=.08)
        self.assertIsNone(self.select())
        self.assertEqual(refinement.performance_misses(self.out, self.persist()), [])
        windows.pop()
        self.assertIsNone(self.select())

    def test_never_return_an_unrelated_chain_or_stale_bytes(self):
        self.candidate(prefix="def rewrite(gm):\n    return 2\n")
        self.assertIsNone(self.select())
        trial = self.candidate()
        status = self.persist()
        self.assertIsNone(refinement.select(self.out, dict(status, best_sha256=""), self.analyses))
        for filename in [trial["id"] + ".json", trial["id"] + ".py", "prof-candidate-" + trial["id"] + ".json",
                         "api-run/sessions/reviewer/0004.json"]:
            path = self.out / filename
            data = path.read_bytes()
            try:
                path.write_bytes(b"{}")
                self.assertIsNone(refinement.select(self.out, status, self.analyses))
            finally:
                path.write_bytes(data)

    def reflect_misses(self, *events):
        notes = [dict(trial_id=e["id"], trigger="等待暴露", mechanism="提前发起", limits="原形状",
                      claim=f"实验{e['id']}未通过") for e in events]
        rows = npu_memory.commit(self.memory, self.scope, list(events), notes)
        self.state["reflected"].update({row["trial_id"]: row["id"] for row in rows})

    def test_unprofiled_observation_never_becomes_a_revision(self):
        trial = self.candidate()
        trial["metrics"].pop("candidate_profile")
        self.reflect_misses(trial)
        # Missing required evidence is not equivalent to profiling being disabled.
        self.assertEqual(refinement.performance_misses(self.out, self.persist()), [])
        save(self.out / "mission.json", dict(self.mission, profile_candidates=False))
        item, = refinement.performance_misses(self.out, self.persist())
        self.assertFalse(item["profiled"])
        self.assertNotIn("source", item)
        self.assertIsNone(self.select())

    def test_historical_misses_keep_the_original_threshold_and_exclude_source(self):
        near, slower = self.candidate(.004), self.candidate(-.001)
        self.reflect_misses(near, slower)
        self.state.update(closed=True, stop_reason="trials")
        self.persist()
        current = self.root / "current"
        spec = dict(self.mission, device=dict(self.device, run="c" * 32),
                    continuous=dict(self.mission["continuous"], min_gain=.003))
        self.init(current, spec)
        status = self.persist(current, self.initial)
        misses = refinement.performance_misses(current, status)
        self.assertCountEqual([(m["trial_id"], m["preflight_gain"], m["min_gain"]) for m in misses],
                              [(near["id"], .004, .005), (slower["id"], -.001, .005)])
        self.assertTrue(all(m["parent"] == CONTROL and m["failed_at"] == "preflight" for m in misses))
        for item in misses:
            self.assertNotIn("source", item)
        self.assertNotIn("def rewrite", str(misses))
        self.assertEqual((status["best_sha256"], status["min_gain"]), (CONTROL, .003))
        self.initial["events"][1]["metrics"]["audit"] = [dict(before="4" * 64, after="8" * 64)] * 8
        self.assertEqual(refinement.performance_misses(current, self.persist(current, self.initial)), [])

    def test_combination_evidence_requires_a_reflected_performance_miss_and_review(self):
        good = self.candidate()
        unsafe = []
        for reason in ("numerical_mismatch", "memory_limit", "no_effect"):
            trial = self.candidate()
            trial["metrics"]["reason"] = reason
            if reason == "numerical_mismatch":
                trial["decision"] = "failed"
            unsafe.append(trial)
        self.reflect_misses(good, *unsafe)
        self.candidate()  # Valid preflight, no reflection.
        status = self.persist()
        self.assertEqual([m["trial_id"] for m in refinement.performance_misses(self.out, status)], [good["id"]])
        (self.out / "api-run/sessions/reviewer/0003.json").unlink()
        self.assertEqual(refinement.performance_misses(self.out, status), [])

    def test_seed_is_read_only_and_requires_receipts_and_scope(self):
        trial = self.candidate()
        note = dict(trial_id=trial["id"], trigger="预取", mechanism="通信与计算并行", limits="缩短距离", claim="未过门槛")
        result, = npu_memory.commit(self.memory, self.scope, [trial], [note])
        self.state.update(closed=True, stop_reason="trials", reflected={trial["id"]: result["id"]})
        self.persist()
        current = self.root / "current"
        spec = dict(self.mission, device=dict(self.device, run="c" * 32))
        self.init(current, spec)
        status = self.persist(current, self.initial)
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        ref = refinement.seed(current, status)
        self.assertTrue(ref["historical"])
        self.assertEqual((ref["trial_id"], ref["next_test"]), (trial["id"], note["limits"]))
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        self.initial["events"][1]["metrics"]["audit"] = [dict(before="4" * 64, after="8" * 64)] * 8
        self.assertIsNone(refinement.seed(current, self.persist(current, self.initial)))
        self.initial["events"][1] = self.frozen
        self.persist(current, self.initial)
        save(current / "mission.json", dict(spec, device=dict(spec["device"], scope="5" * 64)))
        self.assertIsNone(refinement.seed(current, self.persist(current, self.initial)))
        save(current / "mission.json", spec)
        self.state["reflected"].clear()
        self.persist()
        self.assertIsNone(refinement.seed(current, status))
        self.state.update(closed=False, reflected={trial["id"]: result["id"]})
        self.persist()
        self.assertIsNone(refinement.seed(current, status, self.out))
