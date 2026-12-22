"""Scope, evidence binding and revalidation hand-off for cross-run CPU reuse."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.cpu import adapter, planner, upstream
from graph_rsi.experiment import source
from graph_rsi.experiment.records import load, save
from graph_rsi.backends.cpu import authoring as author
from graph_rsi.memory import cpu_bank as bank


WORK = b"# CPU workload"
SHA = source.sha(WORK)
FILES = [b"def rewrite(gm):\n    gm.graph.lint()\n",
         b"def rewrite(gm):\n    gm.graph.eliminate_dead_code()\n"]


def _hash(file):
    return source.sha(file.read_bytes())


def _manifest(folder, names):
    return {name: _hash(folder / name) for name in names}


def _archive(run, score=1.3, files=FILES):
    """A tiny controller stub with real frozen plan, audit, source and result files."""
    cfg = dict(workload_sha256=SHA, workload=adapter.workload(trainer=True, workload_sha256=SHA),
               revision=upstream.REVISION, trainer=True, target_speedup=1.1, noise_fraction=.05)
    state = dict(attempts=[], result_hashes={}, pending=None, target_confirmed=True, best=None)
    ctl = SimpleNamespace(load_run=lambda root: (cfg, state), hash_file=_hash, digest_json=bank._digest,
                          source_manifest=_manifest,
                          best_result=lambda root, data: load(root / "trials" / data["best"] / "result.json"))
    rules = []
    for index, kind in enumerate(["baseline", *(["candidate"] * len(files)), "confirm"]):
        name = f"trial-{index}"
        folder, work = run / "trials" / name, run / "candidates" / name
        folder.mkdir(parents=True)
        work.mkdir(parents=True)
        if kind == "candidate":
            rules.append(dict(sha256=source.sha(files[index-1]), hotspot="cat",
                              node=f"cat_{index}", name=f"fusion_{index}"))
        candidate = dict(simulation=True, scope="python", prior=None, rules=rules)
        plan = dict(kind=kind, parent=state["best"], candidate=candidate, actions=[],
                    workspace=str(work), source_paths=source.paths(rules))
        if kind == "candidate":
            plan.update({key: "新假设" for key in planner.FIELDS})
        save(work / "candidate.json", candidate)
        (work / "workload.py").write_bytes(WORK)
        for j in range(len(rules)):
            (work / source.filename(j)).write_bytes(files[j])
        speedup = 1 if not rules else score if len(rules) == len(files) else 1.08
        audit = dict(trainer=dict(entry="TextTrainer.train_step"),
                     numerics=dict(passed=True, checked_seeds=[1337, 2026], loss_equal=True,
                                   grad_equal=True, input_grad_equal=True, update_equal=True),
                     calibration=dict(accepted=True) if kind == "baseline" else None,
                     audit=dict(hits=[1]*len(rules), edits=[dict(sha256=x["sha256"]) for x in rules]),
                     reference_step_us=[100*speedup]*20, reference_step_median_us=100*speedup,
                     cpu_step_us=[100]*20, cpu_step_median_us=100, reference_allocation_bytes=100,
                     cpu_allocation_bytes=100)
        save(folder / "audit.json", audit)
        save(folder / "memory.json", dict(metrics=dict(violations=[])))
        result = dict(id=name, simulation=True, plan=plan, target_met=kind == "confirm",
                      source_digest=bank._digest(_manifest(work, plan["source_paths"])),
                      decision={"baseline": "baseline", "candidate": "keep", "confirm": "confirmed"}[kind],
                      graph_evidence={k: _hash(folder / k) for k in ("audit.json", "memory.json")})
        save(folder / "result.json", result)
        state["attempts"].append(name)
        state["result_hashes"][name] = _hash(folder / "result.json")
        if kind != "confirm":
            state["best"] = name
    return ctl, state


class CpuBankTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.memory = self.root / "history"
        self.bank = bank.Bank(self.memory, SHA)

    def test_verified_chain_roundtrip_rebinds_current_context(self):
        run = self.root / "first"
        ctl, state = _archive(run)
        self.assertTrue(self.bank.promote(ctl, run))
        self.assertFalse(self.bank.promote(ctl, run))
        restarted = bank.Bank(self.memory, SHA)
        ctx = dict(workload_sha256=SHA, history=[], profile=dict(ops=[dict(name="cat")]),
                   imported_profile=None, joint_graph=[], parent="new-parent", context_id="new", rules=[])
        layers = restarted.layers()
        self.assertEqual([raw for _, raw in layers], FILES)
        for i, (item, raw) in enumerate(layers, 1):
            self.assertNotIn("parent", item)
            ctx["joint_graph"] = [dict(name=f"cat_{i}", op="call_function")]
            proposal, frozen = author._prepare(ctx, dict(item, source=raw.decode()))
            self.assertEqual(proposal["parent"], "new-parent")
            self.assertEqual(proposal["context_id"], "new")
            self.assertEqual(frozen, FILES[i-1])
        ctx["joint_graph"] = []
        with self.assertRaises(ValueError):
            author._prepare(ctx, dict(item, source=raw.decode()))

    def test_lessons_are_bounded_data_and_cannot_grant_execution(self):
        obs = dict(id="t1", pass_sha256=source.sha(FILES[0]), decision="crash",
                   failure="numerical_mismatch", detail="private exception",
                   mismatch=dict(stage="verify", field="input_gradient", mismatch_count=3, first_index=[2, 1]))
        row = dict(observed=obs, reflection=dict(next_focus="graph", lesson="保留 `cat` 分支的梯度累加边界"))
        folder = self.root / "draft"
        folder.mkdir()
        (folder / "draft.py").write_bytes(FILES[0])
        save(folder / "binding.json", dict(parent="base", sha256=obs["pass_sha256"],
                                            name="fusion", node="cat_2", hotspot="cat"))
        save(folder / "proposal.json", dict(mechanism="展开两处拼接"))
        self.bank.record(row, folder)
        self.bank.record(row, folder)
        second = bank.Bank(self.memory, SHA)
        note, = second.recall()
        self.assertEqual(note["lesson"], "保留 cat 分支的梯度累加边界")
        self.assertEqual(note["mechanism"], "展开两处拼接")
        self.assertEqual(note["hotspot"], "cat")
        self.assertEqual(note["mismatch"]["mismatch_count"], 3)
        self.assertEqual(note["mismatch"]["first_index"], [2, 1])
        row.update(reflection=dict(next_focus="stop", lesson="secret=private-token"))
        obs.update(id="t2", target_confirmed=True)
        second.record(row, folder)
        self.assertEqual(self.bank.recall(1)[0]["trial"], "t2")
        self.assertEqual(self.bank.recall(0), [])
        self.assertEqual(self.bank.layers(), [])
        raw = self.bank.path.read_text(encoding="utf8")
        for s in ("private-token", "private exception", "def rewrite"):
            self.assertNotIn(s, raw)
        (folder / "draft.py").write_bytes(FILES[1])
        with self.assertRaises(ValueError):
            self.bank.record(row, folder)

    def test_restore_rechecks_layers_and_stops_at_rejection(self):
        run = self.root / "old"
        ctl, _ = _archive(run)
        self.bank.promote(ctl, run)
        ctx = dict(next_action="write_pass", workload_sha256=SHA, history=[], parent="new-baseline",
                   profile=dict(ops=[dict(name="cat")]), imported_profile=None, rules=[],
                   joint_graph=[dict(name="cat_1", op="call_function")], context_id="new-context")
        summary = dict(restoration=[])
        with patch.object(author, "_submit", return_value=(ctx, dict(decision="discard"), None)) as submit:
            author._restore(ctl, self.root / "new", ctx, self.bank.layers(), {}, summary)
        self.assertEqual(len(summary["restoration"]), 1)
        submit.assert_called_once()
        args = submit.call_args.args
        self.assertEqual(args[-2]["parent"], "new-baseline")
        self.assertEqual(args[-1], FILES[0])
        self.assertEqual(len(self.bank.layers()), 2)

    def test_reject_changes_and_scope_mismatch(self):
        run = self.root / "first"
        ctl, _ = _archive(run)
        self.bank.promote(ctl, run)
        self.assertFalse(bank.Bank(self.memory, "f"*64).layers())
        with patch.object(bank.platform, "processor", return_value="other"):
            self.assertNotEqual(bank.Bank(self.memory, SHA).scope, self.bank.scope)
        with patch.object(upstream, "REVISION", "a"*40):
            self.assertFalse(bank.Bank(self.memory, SHA).layers())
            with self.assertRaises(ValueError):
                bank.Bank(self.memory, SHA).promote(ctl, run)
        data = load(self.bank.path)
        data["best"]["layers"][0]["source"] += "# modified"
        save(self.bank.path, data)
        with self.assertRaises(ValueError):
            self.bank.layers()
        data.pop("checksum")
        save(self.bank.path, dict(data, checksum=bank._digest(data)))
        with self.assertRaises(ValueError):
            self.bank.layers()

    def test_no_confirmation_or_changed_receipt(self):
        run = self.root / "first"
        ctl, state = _archive(run)
        state["target_confirmed"] = False
        self.assertFalse(self.bank.promote(ctl, run))
        self.assertEqual(self.bank.layers(), [])
        state["target_confirmed"] = True
        folder = run / "trials" / state["attempts"][-1]
        result = load(folder / "result.json")
        result["decision"] = "unstable"
        save(folder / "result.json", result)
        with self.assertRaises(ValueError):
            self.bank.promote(ctl, run)
        state["result_hashes"][result["id"]] = _hash(folder / "result.json")
        with self.assertRaises(ValueError):
            self.bank.promote(ctl, run)
        self.assertEqual(self.bank.layers(), [])

    def test_weaker_result_or_faster_replay_does_not_replace_winner(self):
        for i, (score, files, promoted) in enumerate(((1.4, FILES, True), (1.5, FILES, False),
                                                       (1.2, FILES[:1], False))):
            run = self.root / str(i)
            ctl, _ = _archive(run, score, files)
            self.assertEqual(self.bank.promote(ctl, run), promoted)
        self.assertAlmostEqual(load(self.bank.path)["best"]["speedup"], 1.4)
        self.assertEqual(len(self.bank.layers()), 2)

    def test_disabled_and_exclusive(self):
        disabled = bank.Bank(None, SHA)
        self.assertEqual((disabled.layers(), disabled.recall()), ([], []))
        self.assertIsNone(disabled.record({}))
        with bank._exclusive(self.bank.path.parent, self.bank.path.with_suffix(".lock").name):
            with self.assertRaises(ValueError):
                self.bank.record(dict(observed=dict(decision="blocked", pass_sha256=SHA)))
