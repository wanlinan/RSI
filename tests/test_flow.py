"""Exercise autonomous developer experiments and winner-only ABBA without Codex or NPUs."""

import contextlib
import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
import yaml
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from graph_rsi.__main__ import main
from graph_rsi.agents import save, validate, ACTIONS
from graph_rsi.experiment import clone, git, head, promote, scope_error, snapshot
from graph_rsi.flow import required_fixes
from graph_rsi.npu import _run as run_developer_job


class FlowTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.hp, self.out = Path(temp.name) / "hp", Path(temp.name) / "run"
        home = Path(temp.name) / "codex"
        home.mkdir()
        env = patch("os.environ", dict(os.environ, CODEX_HOME=str(home), RSI_WLN_DIES_PER_BOARD="",
                                       ASCEND_RT_VISIBLE_DEVICES="8,9,10,11,12,13,14,15"))
        env.start()
        self.addCleanup(env.stop)
        self.file = Path("hyper_parallel/compile/compiler.py")
        (self.hp / self.file).parent.mkdir(parents=True)
        (self.hp / self.file).write_text("# original\n")
        self.config = self.hp / "config.yaml"
        self.config.write_text("""training: {max_steps: 30, global_batch_size: 8}
model:
  config:
    num_hidden_layers: 4
    n_routed_experts: 96
    num_experts_per_tok: 6
    v41_compress_ratios: [0, 0, 2, 2]
    v41_kv_source_layer_ids: [2]
    v41_index_source_layer_ids: [2]
    v41_engram_layer_ids: [1]
accelerator: {tp_size: 2, ep_size: 2}
fsdp_config: {dp_shard_size: 4, edp_shard_size: 4}
dataset: {data_config: {max_seq_len: 4096}}
""")
        git(self.hp, "init", "-q")
        git(self.hp, "add", ".")
        git(self.hp, "-c", "user.name=Test", "-c", "user.email=test@localhost",
            "-c", "commit.gpgSign=false", "commit", "-qm", "initial")
        self.original = head(self.hp)
        self.actions, self.runs, self.profiles = [], [], []
        self.screens = []
        self.screened_versions = []
        self.quick_gain = True
        self.scenarios = ("F3",)
        self.require_fx = False
        self.write_analysis = False
        self.auto_check = True
        self.small_steps = 7
        self.small_warmup = 2

    def small_recipe(self, full):
        """The simulated Developer chooses its own model, parallelism and timing window."""
        cfg = yaml.safe_load(full)
        cfg["model"]["config"].update(n_routed_experts=24)
        cfg["training"].update(max_steps=self.small_steps, global_batch_size=4, micro_batch_size=1)
        cfg["accelerator"].update(sequence_parallel=True, pp_size=1, cp_size=1)
        cfg["fsdp_config"].update(dp_shard_size=2, edp_shard_size=2)
        cfg["dataset"]["data_config"]["max_seq_len"] = 1024
        return yaml.safe_dump(cfg, sort_keys=False)

    def launch(self, *args):
        with (patch("graph_rsi.sandbox.agent", side_effect=self.dispatch),
              patch("graph_rsi.sandbox.train", side_effect=self.dispatch),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            return main(["--hp", str(self.hp), "--out", str(self.out),
                         "--config", str(self.config), *args])

    def dispatch(self, cmd, **kwargs):
        cwd = Path(kwargs["cwd"])
        if cmd[0] == "codex":
            dest = Path(cmd[cmd.index("--output-last-message") + 1])
            stage = dest.stem
            self.assertTrue(self.profiles, "the first model call must follow baseline profiling")
            self.assertLess(len(self.actions), 50, "unexpected unbounded loop in test fixture")
            self.assertEqual(cmd[cmd.index("--sandbox") + 1],
                             "workspace-write" if stage == "develop" else "read-only")
            context = json.loads(kwargs["input"].decode().splitlines()[-1])
            self.assertNotIn("plan", context)
            self.assertNotIn("excluded_scenarios", context)
            self.assertNotIn("quick", context)
            if stage == "develop":
                self.assertEqual(Path(context["analysis_dir"]),
                                 self.out / "private/developer" / cwd.name / "analysis")
                self.assertEqual(Path(context["baseline_dir"]), self.out / "best")
                knowledge = self.out / "private/developer/knowledge"
                self.assertEqual(Path(context["knowledge_dir"]), knowledge)
                self.assertTrue(knowledge.is_dir())
                self.assertEqual(context["recipe"], self.config.read_text(encoding="utf-8"))
                if not context["history"]:
                    self.assertIsNone(context["winner"])
            else:
                self.assertNotIn("analysis_dir", context)
                self.assertNotIn("knowledge_dir", context)
                self.assertNotIn("developer_npu", context)
                self.assertNotIn("custom.py", str(context))
                self.assertNotIn("any.csv", str(context))
            self.actions.append((stage, context))
            thread = cmd[-2] if "resume" in cmd else str(uuid4())
            event = dict(type="thread.started", thread_id=thread)
            kwargs["stdout"].write((json.dumps(event) + "\n").encode())
            save(dest, self.respond(stage, cwd, context))
        elif len(cmd) > 1 and Path(cmd[1]).name == "measure.py" and cmd[-1] == "--profile":
            out = Path(cmd[-2])
            self.assertEqual(cwd, self.out / "best")
            self.profiles.append(head(cwd))
            (out / "rank-0.fx.py").write_text("# baseline graph\n")
            self.assertNotIn("--quick-ranks", cmd)
            self.assertIsNone(kwargs["devices"])
            self.assertEqual(kwargs["config"], self.out / "recipe.yaml")
            self.assertEqual(kwargs["config"].read_bytes(), self.config.read_bytes())
            for rank in range(8):
                root = out / "profile" / f"rank_{rank}" / "sample" / "ASCEND_PROFILER_OUTPUT"
                root.mkdir(parents=True)
                # A controller should never require a particular profiler export format.
                (root / "trace_view.json").write_text(json.dumps({"rank": rank, "steps": [9, 10]}))
        elif "--quick-ranks" in cmd:
            run = Path(cmd[-1])
            ranks = int(cmd[cmd.index("--quick-ranks") + 1])
            self.assertEqual(ranks, 4)
            self.assertEqual(kwargs["devices"], tuple(map(str, range(8, 8 + ranks))))
            self.assertEqual(kwargs["config"], run.parent / "recipe.yaml")
            self.assertEqual(kwargs["assets_config"], self.out / "recipe.yaml")
            recipe = kwargs["config"].read_text(encoding="utf-8")
            self.assertEqual(recipe, self.small_recipe(self.config.read_text(encoding="utf-8")))
            steps = yaml.safe_load(recipe)["training"]["max_steps"]
            self.screens.append(run.name)
            self.screened_versions.append((cwd / self.file).read_text(encoding="utf-8"))
            ms = 100 if run.name == "A" or not self.quick_gain else 98
            rows = [dict(step=i, ms=ms, loss=1, input="same", peak_bytes=10,
                         reserved_bytes=12, fx=run.name, grad_norm=0.1, sample=[1]) for i in range(1, steps + 1)]
            for rank in range(ranks):
                save(run / f"rank-{rank}.json", rows)
        elif len(cmd) > 1 and Path(cmd[1]).name == "measure.py":
            self.assertIsNone(kwargs.get("devices"))
            self.assertEqual(kwargs["config"].read_bytes(), self.config.read_bytes())
            run = Path(cmd[-1])
            self.assertEqual(self.screens[-2:], ["A", "B"])
            self.runs.append(run.name)
            no_gain = "F2 try 1\n" in (cwd / self.file).read_text(encoding="utf-8")
            ms = 100 if run.name.startswith("A") or no_gain else 95
            rows = [dict(step=i, ms=ms, loss=1, input="same", peak_bytes=10,
                         reserved_bytes=12, fx=run.name[0], grad_norm=0.1, sample=[1]) for i in range(1, 31)]
            for rank in range(8):
                save(run / f"rank-{rank}.json", rows)
        else:
            self.fail(f"Unexpected external command {cmd[0]}")
        return subprocess.CompletedProcess(cmd, 0)

    def developer_check(self, cwd, data, **options):
        attempt = data["history"][-1]["attempt"] + 1 if data["history"] else 1
        trial = self.out / "developer-npu" / cwd.name / f"try-{attempt}"
        job = trial / f"run-{len(list(trial.glob('run-*'))) + 1:03d}"
        job.mkdir(parents=True)
        settings = data["developer_npu"]
        self.assertTrue(settings["enabled"])
        code, message = run_developer_job(self.out, cwd, job, dict(
            argv=["--check"], base=False, script="", timeout=0,
            recipe=self.small_recipe(data["recipe"]), warmup=self.small_warmup, **options), settings)
        save(job / "result.json", dict(base=False, returncode=code, ranks=4, check=True, seconds=1))
        self.assertEqual(json.loads(message)["passed"], code == 0)
        return job

    def respond(self, stage, cwd, data):
        name = data.get("feature", {}).get("title")
        if stage == "develop":
            profile = data["profile"]
            self.assertEqual(cwd.name, f"feature-{data['round_number']}")
            self.assertEqual(data["base"], self.profiles[-1])
            self.assertEqual(profile, dict(ranks=8, steps=[9, 10], graph="rank-0.fx.py",
                                           rank_dirs=[f"profile/rank_{r}" for r in range(8)]))
            baseline = Path(data["profile_dir"])
            for rank, relative in enumerate(profile["rank_dirs"]):
                raw, = (baseline / relative).rglob("trace_view.json")
                self.assertEqual(json.loads(raw.read_bytes())["rank"], rank)
            analysis = Path(data["analysis_dir"])
            self.assertTrue((analysis / "scripts").is_dir())
            self.assertTrue((analysis / "results").is_dir())
            if self.write_analysis and not data["history"]:
                (analysis / "scripts/custom.py").write_text("print('private calculation')\n")
                (analysis / "results/any.csv").write_text("rank,ms\n7,34\n")
                (analysis / "bottlenecks.md").write_text("shorten critical path")
                save(analysis / "opportunities.json", {"private rank 7 evidence": "custom format"})
            scenario = self.scenarios[data["round_number"] - 1]
            if isinstance(scenario, tuple):
                scenario = scenario[len(data["history"])]
            base = (self.out / "best" / self.file).read_text()
            (cwd / self.file).write_text(base + f"# {scenario} try {len(data['history']) + 1}\n")
            if self.auto_check and data["developer_npu"]["enabled"]:
                self.developer_check(cwd, data)
            return dict(ready=True, scenario=scenario, change="updated", checks="unit",
                        limitations="none", require_fx=self.require_fx)
        if stage == "review":
            if name == "F1" and not data["required_fixes"]:
                return dict(inspection="checked", findings=[dict(location="compiler.py", issue=s, evidence=s, fix=s)
                                      for s in ("needed", "dismissed")])
            return dict(inspection="checked", findings=[])
        if stage == "adjudicate":
            self.assertTrue(data["findings"])
            return dict(decisions=[dict(id=f["id"], required=f["issue"] == "needed" and not data["required_fixes"], reason="verified")
                                   for f in data["findings"]])
        self.fail(stage)

    def test_readme_updates_before_revision_and_keeps_reviews_out_of_public_history(self):
        report = self.out / "README.md"
        original = self.respond

        def observe(stage, cwd, data):
            if stage == "develop" and data["history"]:
                first = report.read_text(encoding="utf-8")
                self.assertIn("需返修", first)
                self.assertNotIn("第 002 轮", first)
                self.assertIn("**R1-1**（新增）needed", first)
                self.assertIn("必须修改", first.split("**R1-2**")[0])
                self.assertIn("无需修改", first.split("**R1-2**")[1])
            answer = original(stage, cwd, data)
            if stage == "adjudicate":
                answer["decisions"].reverse()
            return answer

        self.respond = observe
        self.scenarios = ("F1",)
        self.write_analysis = True
        self.assertEqual(self.launch(), 0)
        content = report.read_text(encoding="utf-8")
        self.assertEqual(content.count("## 第 "), 2)
        self.assertNotIn("shorten critical path", content)
        self.assertIn("private/developer/feature-1/analysis/opportunities.json", content)
        self.assertEqual(report.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("## 第 002 轮", content)
        second = content.split("## 第 001 轮 · F1 · 提交 2")[1]
        for value in ("updated", "unit", "checked", "R1-1", "复检", "无需修改", "verified",
                      "5.0000%", "已接收", head(self.out / "best"), "public/feature-1/try-2/change.patch"):
            self.assertIn(value, second)
        self.assertNotIn("dismissed", second)
        self.assertNotIn("dismissed", str(self.ledger()))
        self.assertFalse((self.out / "public/README.md").exists())
        self.assertNotIn(self.role_thread(1, 1, "review"), content)

    def test_readme_pairs_abba_times_and_does_not_publish_invalid_decisions(self):
        original = self.respond

        def incomplete(stage, cwd, data):
            if stage == "adjudicate":
                return dict(decisions=[dict(id="R1-1", required=False, reason="invalid verdict")])
            return original(stage, cwd, data)

        self.respond = incomplete
        self.scenarios = ("F1",)
        result = dict(passed=True, reason="passed", times_ms=[100, 96, 91, 101], gains=[0.04, 10 / 101])
        with patch("graph_rsi.flow.benchmark", return_value=result):
            self.assertEqual(self.launch(), 2)
        report = (self.out / "README.md").read_text(encoding="utf-8")
        self.assertIn("A1 → B1 | 100.000 ms | 96.000 ms | 4.0000%", report)
        self.assertIn("A2 → B2 | 101.000 ms | 91.000 ms | 9.9010%", report)
        self.assertIn("检视或接收中止", report)
        self.assertIn("未完成裁决", report)
        self.assertNotIn("invalid verdict", report)

    def test_only_confirmed_fixes_return_and_old_findings_must_be_closed(self):
        self.scenarios = ("F1",)
        self.assertEqual(self.launch(), 0)
        self.assertEqual([s for s, _ in self.actions], ["develop", "review", "adjudicate"] * 2)
        self.assertEqual(self.profiles, [self.original])
        self.assertEqual(self.actions[3][1]["history"][0]["status"], "revision_required")
        self.assertEqual(self.actions[3][1]["winner"], "F1")
        self.assertEqual(self.screens, ["A", "B"] * 2)
        self.assertEqual([f["issue"] for f in self.actions[3][1]["required_fixes"]], ["needed"])
        self.assertNotIn("dismissed", str(self.actions[3][1]))
        self.assertEqual([f["id"] for f in self.actions[5][1]["findings"]], ["R1-1"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 2)
        self.assertIn("F1 try 2", (self.out / "accepted.patch").read_text())

    def test_new_round_profiles_last_accepted_base_even_after_failure(self):
        self.scenarios = ("F3", "F2", "F4")
        self.assertEqual(self.launch("--rounds", "3", "--attempts", "1"), 1)
        self.assertEqual([s for s, _ in self.actions], ["develop", "review", "develop", "develop", "review"])
        developers = [data for stage, data in self.actions if stage == "develop"]
        self.assertEqual([c["round_number"] for c in developers], [1, 2, 3])
        self.assertTrue(all(c["history"] == [] for c in developers))
        prior = developers[-1]["previous_rounds"]
        self.assertEqual([(row["scenario"], row["status"]) for row in prior],
                         [("F3", "accepted"), ("F2", "failed")])
        for previous in prior:
            self.assertEqual(set(previous), {"round_number", "scenario", "status", "result", "measurements"})
        self.assertFalse(prior[-1]["result"]["passed"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 3)
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual([item["slot"] for item in summary["accepted"]], [1, 3])
        self.assertEqual([item["feature"]["title"] for item in summary["accepted"]], ["F3", "F4"])
        first = summary["accepted"][0]["commit"]
        self.assertEqual(self.profiles, [self.original, first, first])
        records = self.ledger(self.out / "private/developer/knowledge")
        self.assertEqual([r["round_number"] for r in records], [1, 2, 3])
        self.assertEqual([r["scenario"] for r in records], ["F3", "F2", "F4"])
        self.assertEqual([r["base"] for r in records], self.profiles)
        self.assertEqual([r["status"] for r in records], ["accepted", "failed", "accepted"])
        self.assertEqual([r["accepted"] for r in records], [True, False, True])
        self.assertFalse(records[1]["result"]["passed"])
        self.assertEqual([r["analysis_dir"] for r in records], [c["analysis_dir"] for c in developers])
        pending, = summary["pending"]
        self.assertEqual(pending["slot"], 2)
        self.assertEqual(pending["feature"]["title"], "F2")
        self.assertNotEqual(self.role_thread(2, 1, "develop"), self.role_thread(3, 1, "develop"))
        report = (self.out / "README.md").read_text(encoding="utf-8")
        self.assertEqual(report.count("## 第 "), 3)
        self.assertEqual(report.count("Lead 无需裁决"), 2)
        self.assertEqual(report.count("Reviewer 和 Lead 均未触发"), 1)
        self.assertEqual(summary["best"], head(self.out / "best"))
        combined = (self.out / "accepted.patch").read_text()
        for name in ["F3", "F4"]:
            self.assertIn(name, combined)
        self.assertNotIn("F2", combined)
        git(self.hp, "apply", "--check", str(self.out / "accepted.patch"))
        self.assertEqual(self.original, head(self.hp))
        self.assertEqual(git(self.hp, "status", "--porcelain"), b"")

    def test_lead_only_adjudicates_findings(self):
        self.assertEqual([stage for stage, (role, _) in ACTIONS.items() if role == "lead"], ["adjudicate"])
        self.assertEqual(set(ACTIONS), {"develop", "review", "adjudicate"})

    def role_thread(self, slot, attempt, stage):
        role = ACTIONS[stage][0]
        root = self.out / "private" / role / f"feature-{slot}" / f"try-{attempt}"
        for suffix in ("input.json", "json", "prompt.txt", "log", "schema.json"):
            self.assertTrue((root / f"{stage}.{suffix}").is_file(), (root, stage, suffix))
        event = json.loads((root / f"{stage}.events.jsonl").read_text())
        return event["thread_id"]

    def ledger(self, root=None):
        path = (root or self.out / "public") / "history.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_same_title_in_next_slot_starts_three_fresh_conversations(self):
        self.scenarios = ("F1", "F1")
        self.write_analysis = True
        self.assertEqual(self.launch("--rounds", "2"), 0)
        used = set()
        for slot in (1, 2):
            for stage in ("develop", "review", "adjudicate"):
                thread = self.role_thread(slot, 1, stage)
                self.assertEqual(thread, self.role_thread(slot, 2, stage))
                self.assertNotIn(thread, used)
                used.add(thread)
        self.assertEqual(len(used), 6)
        knowledge = self.ledger(self.out / "private/developer/knowledge")
        self.assertEqual([r["round_number"] for r in knowledge], [1, 2])
        public = self.out / "public"
        history = self.ledger()
        self.assertEqual([entry["status"] for entry in history], ["revision_required", "accepted"] * 2)
        for secret in (*used, "dismissed"):
            self.assertNotIn(secret, str(history))
        for pattern in ("*.events.jsonl", "*.input.json", "*.prompt.txt", "session.json",
                        "review.json", "opportunities.json", "bottlenecks.md", "custom.py", "any.csv"):
            self.assertFalse(list(public.rglob(pattern)))

    def test_developer_can_submit_without_private_planning_documents(self):
        self.assertEqual(self.launch(), 0)
        self.assertEqual(self.profiles, [self.original])
        self.assertEqual([s for s, _ in self.actions], ["develop", "review"])
        self.assertEqual(self.screens, ["A", "B"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"])
        feature = self.out / "public" / "feature-1"
        profile = json.loads((feature / "baseline" / "manifest.json").read_bytes())
        self.assertEqual(profile, self.actions[0][1]["profile"])
        self.assertFalse((feature / "baseline/summary.json").exists())
        analysis = self.out / "private/developer/feature-1/analysis"
        self.assertFalse((analysis / "opportunities.json").exists())
        self.assertFalse((analysis / "bottlenecks.md").exists())
        self.assertNotIn("opportunities.json", (self.out / "README.md").read_text(encoding="utf-8"))
        developer, review = (c for _, c in self.actions)
        self.assertEqual(developer["developer_npu"], dict(enabled=True, runs=None, ranks=4, timeout=900))
        self.assertEqual(developer["history"], [])
        self.assertEqual(developer["previous_rounds"], [])
        self.assertNotEqual(developer["feature"]["title"], "F3")
        self.assertEqual(review["feature"]["title"], "F3")
        self.assertIs(review["require_fx"], False)
        self.assertNotEqual(self.role_thread(1, 1, "review"), self.role_thread(1, 1, "develop"))
        trial = feature / "try-1"
        self.assertTrue((trial / "change.patch").stat().st_size)
        for label in ("A1", "B1", "B2", "A2"):
            self.assertTrue((trial / label / "rank-7.json").is_file())
        self.assertTrue(json.loads((trial / "result.json").read_bytes())["passed"])
        self.assertEqual([entry["status"] for entry in self.ledger()], ["accepted"])

    def test_developer_analysis_files_are_optional_and_remain_private(self):
        self.write_analysis = True
        self.assertEqual(self.launch(), 0)
        feature = self.out / "public" / "feature-1"
        analysis = self.out / "private/developer/feature-1/analysis"
        self.assertIn("shorten critical path", (analysis / "bottlenecks.md").read_text(encoding="utf-8"))
        self.assertIn("private calculation", (analysis / "scripts/custom.py").read_text())
        self.assertIn("7,34", (analysis / "results/any.csv").read_text())
        for path in (self.out / "README.md", self.out / "summary.json", self.out / "public/history.jsonl",
                     feature / "try-1/experiment.json"):
            contents = path.read_text(encoding="utf-8")
            for private in ("shorten critical path", "private rank 7 evidence", "custom.py", "any.csv",
                            "private calculation"):
                self.assertNotIn(private, contents, path)

    def test_private_direction_checks_only_send_the_selected_patch_to_abba(self):
        original = self.respond
        directions = ("private-first", "F3", "private-third")
        self.auto_check = False

        def compare(stage, cwd, data):
            if stage != "develop":
                for secret in (directions[0], directions[2]):
                    self.assertNotIn(secret, str(data))
                return original(stage, cwd, data)
            base = Path(data["baseline_dir"])
            analysis = Path(data["analysis_dir"])
            patches = {}
            for name in directions:
                folder = analysis / "directions" / name
                folder.mkdir(parents=True)
                src = folder / "src"
                git(base, "clone", "-q", "--no-hardlinks", str(base), str(src))
                self.assertEqual(head(src), data["base"])
                with (src / self.file).open("a", encoding="utf-8") as file:
                    file.write(f"# {name} best\n")
                change = snapshot(src, data["base"])
                patches[name] = folder / "best.patch"
                patches[name].write_bytes(change)
                job = self.developer_check(cwd, data, patch=change.decode("utf-8"))
                self.assertEqual((job / "change.patch").read_bytes(), change)
                self.assertEqual(git(cwd, "status", "--porcelain"), b"")
            (analysis / "comparison.md").write_text("private-first vs F3 vs private-third")
            git(cwd, "apply", str(patches["F3"]))
            self.developer_check(cwd, data)
            return dict(ready=True, scenario="F3", change="best", checks="tested",
                        limitations="none", require_fx=False)

        self.respond = compare
        self.assertEqual(self.launch("--attempts", "1"), 0)
        self.assertEqual(self.screens, ["A", "B"] * 4)
        self.assertEqual(self.screened_versions[::2], ["# original\n"] * 4)
        self.assertEqual(self.screened_versions[1::2],
                         [f"# original\n# {name} best\n" for name in (*directions, "F3")])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"])
        self.assertEqual([s for s, _ in self.actions], ["develop", "review"])
        entry, = self.ledger()
        self.assertEqual(entry["feature"], "F3")
        self.assertNotIn("developer_experiments", entry)
        submitted = Path(entry["directory"]) / "change.patch"
        self.assertIn("F3 best", submitted.read_text())
        self.assertEqual(submitted.read_bytes(), (self.out / "accepted.patch").read_bytes())
        for secret in (directions[0], directions[2]):
            self.assertNotIn(secret, submitted.read_text())
            self.assertNotIn(secret, str(entry))

    def test_no_speedup_in_small_model_stops_before_abba(self):
        self.quick_gain = False
        self.assertEqual(self.launch("--quick-ranks", "4", "--attempts", "1"), 1)
        self.assertEqual(self.profiles, [self.original])
        self.assertEqual(self.screens, ["A", "B"])
        self.assertEqual(self.runs, [])
        self.assertEqual([s for s, _ in self.actions], ["develop"])
        entry, = self.ledger()
        self.assertEqual(entry["status"], "quick_failed")
        self.assertEqual(entry["quick"]["ranks"], 4)
        self.assertFalse(entry["quick"]["passed"])
        self.assertNotIn("times_ms", entry["result"])
        self.assertEqual(self.actions[0][1]["profile"]["ranks"], 8)
        self.assertFalse((self.out / "quick.yaml").exists())
        recipe = self.out / "developer-npu/feature-1/try-1/run-001/recipe.yaml"
        small = yaml.safe_load(recipe.read_text())
        self.assertEqual(small["accelerator"]["tp_size"], 2)
        self.assertTrue(small["accelerator"]["sequence_parallel"])
        self.assertEqual(small["fsdp_config"], dict(dp_shard_size=2, edp_shard_size=2))
        self.assertEqual(self.config.read_bytes(), (self.out / "recipe.yaml").read_bytes())

    def test_private_exploratory_patch_needs_a_fresh_check_on_the_submission_tree(self):
        original = self.developer_check

        def only_probe(cwd, data):
            change = snapshot(cwd, data["base"])
            job = original(cwd, data, patch=change.decode("utf-8"))
            self.assertTrue(json.loads((job / "quick.json").read_bytes())["passed"])

        self.developer_check = only_probe
        self.assertEqual(self.launch("--attempts", "1"), 1)
        self.assertEqual(self.ledger()[0]["status"], "quick_failed")
        self.assertEqual(self.screens, ["A", "B"])
        self.assertFalse(self.runs)

    def test_developer_revises_chosen_direction_in_place_after_abba_failure(self):
        self.scenarios = ("F2",)
        original = self.respond

        def revise(stage, cwd, data):
            if stage == "develop" and data["history"]:
                self.assertEqual(data["winner"], "F2")
                prior, = data["history"]
                self.assertEqual(prior["attempt"], 1)
                self.assertEqual(prior["scenario"], "F2")
                self.assertEqual(prior["status"], "failed")
                self.assertTrue(prior["quick"]["passed"])
                self.assertFalse(prior["result"]["passed"])
                self.assertTrue((Path(prior["measurements"]) / "result.json").is_file())
                self.assertIn("F2 try 1", (cwd / self.file).read_text())
            return original(stage, cwd, data)

        self.respond = revise
        self.assertEqual(self.launch("--attempts", "2"), 0)
        self.assertEqual([s for s, _ in self.actions], ["develop", "develop", "review"])
        self.assertEqual(self.profiles, [self.original])
        self.assertEqual(self.role_thread(1, 1, "develop"), self.role_thread(1, 2, "develop"))
        self.assertEqual(self.screens, ["A", "B"] * 2)
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 2)
        self.assertEqual([row["feature"] for row in self.ledger()], ["F2", "F2"])
        approved = (self.out / "accepted.patch").read_text()
        self.assertIn("F2 try 2", approved)
        self.assertNotIn("F2 try 1", approved)

    def test_different_direction_cannot_enter_abba_in_the_same_round(self):
        self.scenarios = (("F2", "F3", "F2"),)
        self.assertEqual(self.launch("--attempts", "3"), 0)
        self.assertEqual([s for s, _ in self.actions], ["develop", "develop", "develop", "review"])
        self.assertEqual([c["winner"] for s, c in self.actions if s == "develop"], [None, "F2", "F2"])
        self.assertEqual([row["status"] for row in self.ledger()], ["failed", "not_ready", "accepted"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 2)
        self.assertFalse((self.out / "public/feature-1/try-2/change.patch").exists())
        self.assertEqual(self.role_thread(1, 1, "develop"), self.role_thread(1, 3, "develop"))
        approved = (self.out / "accepted.patch").read_text()
        self.assertIn("F2 try 3", approved)
        self.assertNotIn("F3", approved)

    def test_changing_direction_cannot_clear_a_lead_required_fix(self):
        self.scenarios = (("F1", "F3", "F1"),)
        self.assertEqual(self.launch("--attempts", "3"), 0)
        developers = [c for stage, c in self.actions if stage == "develop"]
        self.assertEqual([c["winner"] for c in developers], [None, "F1", "F1"])
        self.assertEqual([f["id"] for f in developers[-1]["required_fixes"]], ["R1-1"])
        self.assertEqual([row["status"] for row in self.ledger()],
                         ["revision_required", "not_ready", "accepted"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 2)
        for stage in ("review", "adjudicate"):
            self.assertEqual(self.role_thread(1, 1, stage), self.role_thread(1, 3, stage))
        self.assertIn("F1 try 3", (self.out / "accepted.patch").read_text())

    def test_failed_quick_returns_to_the_same_developer_until_ready(self):
        original = self.respond

        def retry(stage, cwd, data):
            if stage == "develop":
                self.quick_gain = bool(data["history"])
                if self.quick_gain:
                    failed, = data["history"]
                    self.assertEqual(failed["status"], "quick_failed")
                    self.assertFalse(failed["quick"]["passed"])
            return original(stage, cwd, data)

        self.respond = retry
        self.assertEqual(self.launch("--attempts", "2"), 0)
        self.assertEqual(self.profiles, [self.original])
        self.assertEqual(self.role_thread(1, 1, "develop"), self.role_thread(1, 2, "develop"))
        self.assertEqual(self.screens, ["A", "B"] * 2)
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"])
        self.assertEqual([row["status"] for row in self.ledger()], ["quick_failed", "accepted"])

    def test_test_file_only_difference_cannot_reenter_abba_on_same_base(self):
        self.scenarios = ("F2", "F2")
        original = self.developer_check

        def add_test(cwd, data):
            if data["round_number"] == 2:
                (cwd / "tests").mkdir()
                (cwd / "tests/test_extra.py").write_text("# additional coverage\n")
            return original(cwd, data)

        self.developer_check = add_test
        self.assertEqual(self.launch("--rounds", "2", "--attempts", "1"), 1)
        first, second = self.ledger()
        self.assertNotEqual(first["patch_sha256"], second["patch_sha256"])
        self.assertEqual(first["status"], "failed")
        self.assertIn("重复", second["result"]["reason"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"])

    def test_developer_runs_two_checks_only_final_patch_advances(self):
        original = self.developer_check

        def iterate(cwd, data):
            for i in (1, 2):
                (cwd / self.file).write_text(f"# variant {i}\n")
                self.quick_gain = i == 2
                self.small_steps, self.small_warmup = (5, 1) if i == 1 else (7, 2)
                job = original(cwd, data)
                self.assertEqual(json.loads((job / "quick.json").read_bytes())["passed"], self.quick_gain)

        self.developer_check = iterate
        self.assertEqual(self.launch(), 0)
        self.assertEqual(self.screens, ["A", "B", "A", "B"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"])
        self.assertEqual([s for s, _ in self.actions], ["develop", "review"])
        entry, = self.ledger()
        self.assertEqual(entry["quick"]["patch_sha256"], entry["patch_sha256"])
        self.assertEqual(entry["quick"]["ranks"], 4)
        self.assertNotEqual(entry["quick"]["recipe_sha256"], entry["recipe_sha256"])
        self.assertEqual(self.actions[0][1]["profile"]["ranks"], 8)
        self.assertFalse((self.out / "quick.yaml").exists())
        trial = self.out / "developer-npu/feature-1/try-1"
        first = yaml.safe_load((trial / "run-001/recipe.yaml").read_text())
        self.assertEqual(first["training"]["max_steps"], 5)
        recipe = (trial / "run-002/recipe.yaml").read_bytes()
        self.assertEqual(entry["quick"]["recipe_sha256"], hashlib.sha256(recipe).hexdigest())
        self.assertEqual((entry["quick"]["steps"], entry["quick"]["warmup"]), (7, 2))
        cfg = yaml.safe_load(recipe)
        model = cfg["model"]["config"]
        self.assertEqual((model["num_hidden_layers"], model["n_routed_experts"]), (4, 24))
        self.assertEqual(model["v41_compress_ratios"], [0, 0, 2, 2])
        self.assertEqual(model["v41_kv_source_layer_ids"], [2])
        self.assertEqual(model["v41_index_source_layer_ids"], [2])
        self.assertEqual(cfg["training"]["max_steps"], 7)
        self.assertEqual(cfg["training"]["global_batch_size"], 4)
        self.assertEqual(cfg["dataset"]["data_config"]["max_seq_len"], 1024)
        self.assertTrue(cfg["accelerator"]["sequence_parallel"])
        self.assertEqual(cfg["fsdp_config"], dict(dp_shard_size=2, edp_shard_size=2))

    def test_matching_quick_summary_without_all_four_ranks_cannot_admit_abba(self):
        original = self.developer_check

        def incomplete(cwd, data):
            job = original(cwd, data)
            (job / "B" / "rank-3.json").unlink()

        self.developer_check = incomplete
        self.assertEqual(self.launch("--attempts", "1"), 1)
        self.assertEqual(self.ledger()[0]["status"], "quick_failed")
        self.assertEqual(self.screens, ["A", "B"])
        self.assertFalse(self.runs)

    def test_changed_patch_and_reusing_a_previous_submission_check_both_fail(self):
        original = self.developer_check

        def revise(cwd, data):
            if not data["history"]:
                original(cwd, data)
                (cwd / self.file).write_text("# changed after check\n")
            else:
                # This matches try-1's measured patch exactly, but try-2 never requested a check.
                (cwd / self.file).write_text("# original\n# F3 try 1\n")

        self.developer_check = revise
        self.assertEqual(self.launch("--attempts", "2"), 1)
        self.assertEqual(self.screens, ["A", "B"])
        self.assertEqual(self.runs, [])
        self.assertEqual([entry["status"] for entry in self.ledger()], ["quick_failed"] * 2)

    def test_out_of_scope_patch_can_be_corrected_in_the_same_checkout(self):
        original = self.developer_check

        def revise(cwd, data):
            if not data["history"]:
                (cwd / "config.yaml").write_text("invalid edit\n")
            else:
                self.assertIn("config.yaml", data["history"][-1]["result"]["reason"])
                (cwd / "config.yaml").write_bytes(self.config.read_bytes())
                original(cwd, data)

        self.developer_check = revise
        self.assertEqual(self.launch("--attempts", "2"), 0)
        self.assertEqual(self.screens, ["A", "B"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"])
        self.assertEqual(self.role_thread(1, 1, "develop"), self.role_thread(1, 2, "develop"))

    def test_selected_scene_requiring_graph_change_cannot_pass_with_unchanged_fx(self):
        dispatch = self.dispatch

        def no_hit(cmd, **kwargs):
            result = dispatch(cmd, **kwargs)
            if "--quick-ranks" in cmd and Path(cmd[-1]).name == "B":
                for file in Path(cmd[-1]).glob("rank-*.json"):
                    rows = json.loads(file.read_bytes())
                    for row in rows:
                        row["fx"] = "A"
                    save(file, rows)
            return result

        self.dispatch = no_hit
        self.require_fx = True
        self.assertEqual(self.launch("--attempts", "1"), 1)
        self.assertEqual(self.runs, [])
        self.assertIn("FX", self.ledger()[0]["quick"]["reason"])

    def test_quick_fx_hit_alone_cannot_replace_full_graph_evidence(self):
        self.require_fx = True
        result = dict(passed=True, reason="fast", times_ms=[100, 95, 95, 100],
                      gains=[0.05, 0.05], fx_changed_ranks=[])
        with patch("graph_rsi.flow.benchmark", return_value=result):
            self.assertEqual(self.launch("--attempts", "1"), 1)
        entry, = self.ledger()
        self.assertTrue(entry["quick"]["passed"])
        self.assertEqual(entry["status"], "failed")
        self.assertFalse(entry["result"]["passed"])
        self.assertIn("FX", entry["result"]["reason"])
        self.assertEqual([s for s, _ in self.actions], ["develop"])

    def test_developer_experiments_do_not_replace_formal_results(self):
        original = self.respond

        def respond(stage, cwd, data):
            self.assertEqual(data["memory_limits"], dict(max_peak_increase_percent=3,
                                                         max_peak_increase_bytes=1024**3))
            if stage == "develop":
                self.assertEqual(data["developer_npu"], dict(enabled=True, runs=3, timeout=200, ranks=4))
                for n, code in enumerate([0, 124], 1):
                    path = self.out / "developer-npu/feature-1/try-1" / f"run-{n:03d}"
                    path.mkdir(parents=True)
                    save(path / "request.json", dict(script="private experiment"))
                    save(path / "result.json", dict(base=n == 1, returncode=code, seconds=n))
            return original(stage, cwd, data)

        self.respond = respond
        self.assertEqual(self.launch("--developer-npu-runs", "3", "--developer-npu-timeout", "200"), 0)
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"])
        entry, = self.ledger()
        self.assertNotIn("developer_experiments", entry)
        folder = self.out / "developer-npu/feature-1/try-1"
        probes = [json.loads(p.read_bytes()) for p in sorted(folder.glob("run-*/result.json"))]
        self.assertEqual([p["returncode"] for p in probes], [0, 124, 0])
        self.assertNotIn("private experiment", str(entry))
        self.assertIn("共 3 次，2 次正常退出", (self.out / "README.md").read_text(encoding="utf-8"))

    def test_disabled_developer_experiments_never_trigger_controller_training(self):
        self.assertEqual(self.launch("--developer-npu-runs", "0", "--attempts", "2"), 1)
        self.assertEqual([s for s, _ in self.actions], ["develop"])
        self.assertFalse(self.actions[0][1]["developer_npu"]["enabled"])
        self.assertEqual(self.ledger()[0]["status"], "not_ready")
        self.assertNotIn("developer_experiments", self.ledger()[0])
        self.assertFalse(self.screens)
        self.assertFalse(self.runs)

    def test_missing_check_is_not_run_by_the_controller(self):
        self.auto_check = False
        self.assertEqual(self.launch("--attempts", "1"), 1)
        self.assertEqual(self.ledger()[0]["status"], "quick_failed")
        self.assertFalse(self.screens)
        self.assertFalse(self.runs)

    def test_old_pass_cannot_replace_a_failure_on_the_last_check(self):
        original = self.developer_check

        def retry(cwd, data):
            original(cwd, data)
            self.quick_gain = False
            original(cwd, data)

        self.developer_check = retry
        self.assertEqual(self.launch("--attempts", "1"), 1)
        self.assertEqual(self.ledger()[0]["status"], "quick_failed")
        self.assertEqual(self.screens, ["A", "B"] * 2)
        self.assertFalse(self.runs)

    def test_interrupted_last_check_cannot_reuse_previous_pass(self):
        original = self.developer_check

        def interrupted(cwd, data):
            original(cwd, data)
            with patch("graph_rsi.npu.compare", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    original(cwd, data)

        self.developer_check = interrupted
        self.assertEqual(self.launch("--attempts", "1"), 1)
        self.assertEqual(self.ledger()[0]["status"], "quick_failed")
        self.assertEqual(self.screens, ["A", "B"])
        self.assertFalse(self.runs)

    def test_history_must_not_expose_parent_of_run(self):
        with self.assertRaises(SystemExit):
            self.launch("--history-dir", str(self.out.parent))
        self.assertFalse(self.out.exists())

    def test_shared_experiment_log_across_runs_preserves_private_threads(self):
        root = self.out.parent / "experiments"
        threads = set()
        for name in ("first", "second"):
            self.out = self.out.parent / name
            self.assertEqual(self.launch("--history-dir", str(root)), 0)
            self.assertEqual(Path(self.actions[-2][1]["experiment_log"]), root / "history.jsonl")
            thread = self.role_thread(1, 1, "develop")
            self.assertNotIn(thread, threads)
            threads.add(thread)
            trial = root / "runs" / name / "feature-1" / "try-1"
            record = json.loads((trial / "experiment.json").read_text(encoding="utf-8"))
            self.assertEqual(self.ledger(root)[-1], record)
            self.assertEqual(Path(record["directory"]), trial)
            self.assertTrue(record["result"]["passed"])
            report = (self.out / "README.md").read_text(encoding="utf-8")
            self.assertIn(f"../experiments/runs/{name}/feature-1/try-1/result.json", report)
            self.assertEqual(report.count("## 第 "), 1)
        self.assertEqual(len(self.ledger(root)), 2)
        self.assertFalse((root / "README.md").exists())
        self.assertFalse(list(root.rglob("*.input.json")))

    def test_extra_evidence_is_available_during_development(self):
        evidence = self.hp.parent / "profile.md"
        evidence.write_text("hotspot", encoding="utf-8")
        self.assertEqual(self.launch("--evidence", str(evidence)), 0)
        self.assertEqual([stage for stage, _ in self.actions], ["develop", "review"])
        self.assertEqual(self.actions[0][1]["evidence"], "hotspot")

    def test_legacy_task_inputs_and_invalid_round_or_device_count_stop_before_cloning(self):
        for args in (["--task", "F1"], ["--tasks", "plan.json"], ["--quick-ranks", "2"],
                     ["--rounds", "0"], ["--rounds", "-1"], ["--attempts", "-1"],
                     ["--developer-npu-runs", "-1"]):
            with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                self.launch(*args)
            self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.actions)
        self.assertFalse(self.profiles)

    def test_review_budget_exhausted_keeps_unresolved_findings(self):
        self.scenarios = ("F1",)
        self.assertEqual(self.launch("--attempts", "1"), 1)
        self.assertEqual([s for s, _ in self.actions], ["develop", "review", "adjudicate"])
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["pending"][0]["required_fixes"], ["R1-1"])
        self.assertNotIn("dismissed", str(summary))
        self.assertEqual(summary["best"], self.original)
        self.assertFalse((self.out / "accepted.patch").exists())

    def test_unready_patch_ends_round_even_with_spare_revision_budget(self):
        original = self.respond

        def delayed(stage, cwd, data):
            answer = original(stage, cwd, data)
            if stage == "develop" and answer["scenario"] == "F1" and not data["history"]:
                answer.update(ready=False, limitations="local checks failed")
            return answer

        self.respond = delayed
        self.scenarios = ("F1", "F3")
        self.assertEqual(self.launch("--rounds", "2", "--attempts", "2"), 1)
        self.assertEqual([row["status"] for row in self.ledger()], ["not_ready", "accepted"])
        first_public = self.ledger()[0]
        self.assertEqual(first_public["feature"], self.actions[0][1]["feature"]["title"])
        self.assertEqual(first_public["patch_sha256"], hashlib.sha256(b"").hexdigest())
        self.assertNotIn("local checks failed", str(first_public))
        self.assertNotIn("quick", first_public)
        private = self.ledger(self.out / "private/developer/knowledge")
        self.assertEqual(private[0]["scenario"], "F1")
        self.assertEqual(private[0]["limitations"], "local checks failed")
        self.assertFalse(private[0]["accepted"])
        self.assertEqual(self.profiles, [self.original] * 2)
        self.assertEqual([s for s, _ in self.actions],
                         ["develop", "develop", "review"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"])
        self.assertNotIn("F1 try", (self.out / "accepted.patch").read_text())
        report = (self.out / "README.md").read_text(encoding="utf-8")
        first = report.split("## 第 001 轮")[1].split("## 第 002 轮")[0]
        self.assertIn("未送测", first)
        self.assertIn("local checks failed", first)
        self.assertNotIn("change.patch", first)
        self.assertNotIn("5.0000%", first)

    def test_exhausted_winner_explains_failure_before_fresh_round(self):
        original = self.respond
        cause = "communication remained hidden behind the same computation on eight ranks"

        def explain(stage, cwd, data):
            if stage == "develop" and data["winner"] == "F2":
                self.assertEqual(data["history"][-1]["status"], "failed")
                return dict(ready=False, scenario="F2", change="same attempt", checks="profiled",
                            limitations=cause, require_fx=False)
            if stage == "develop" and data["round_number"] == 2:
                prior, = self.ledger(Path(data["knowledge_dir"]))
                self.assertFalse(prior["accepted"])
                self.assertEqual(prior["scenario"], "F2")
                self.assertEqual(prior["limitations"], cause)
                self.assertTrue((Path(prior["analysis_dir"]) / "scripts/custom.py").is_file())
                self.assertEqual(data["base"], self.original)
                self.assertIsNone(data["winner"])
                self.assertFalse(data["history"])
            return original(stage, cwd, data)

        self.respond = explain
        self.write_analysis = True
        self.scenarios = ("F2", "F3")
        self.assertEqual(self.launch("--rounds", "2", "--attempts", "3"), 1)
        self.assertEqual(self.profiles, [self.original, self.original])
        self.assertEqual([s for s, _ in self.actions], ["develop", "develop", "develop", "review"])
        self.assertEqual(self.role_thread(1, 1, "develop"), self.role_thread(1, 2, "develop"))
        self.assertNotEqual(self.role_thread(1, 2, "develop"), self.role_thread(2, 1, "develop"))
        self.assertIn(cause, (self.out / "README.md").read_text(encoding="utf-8"))
        self.assertNotIn(cause, str(self.ledger()))
        self.assertIn("F3 try 1", (self.out / "accepted.patch").read_text())
        self.assertNotIn("F2", (self.out / "accepted.patch").read_text())

    def test_incomplete_or_fabricated_verdict_fails_closed(self):
        for ids in (["R1"], ["R1", "R1"], ["R1", "R3"]):
            with self.assertRaises(ValueError):
                required_fixes([dict(id="R1"), dict(id="R2")],
                               [dict(id=i, required=False) for i in ids])
        with self.assertRaises(ValueError):
            validate(dict(decisions=[dict(id="R1", reason="ok", required="false")]),
                     ACTIONS["adjudicate"][1], "lead")

    def test_unmeasured_edits_and_recipe_changes_cannot_be_promoted(self):
        self.out.mkdir()
        best = clone(self.hp, self.out)
        src = self.out / "src"
        git(best, "worktree", "add", "--detach", "-q", str(src))
        (src / self.file).write_text("# measured\n")
        patch_bytes = snapshot(src, self.original)
        self.assertFalse(scope_error(src))
        (src / self.file).write_text("# changed after measurement\n")
        with self.assertRaises(RuntimeError):
            promote(best, src, self.original, patch_bytes, "invalid")
        (src / "config.yaml").write_text("changed\n")
        snapshot(src, self.original)
        self.assertIn("config.yaml", scope_error(src))
        self.assertEqual(head(best), self.original)

    def test_failed_control_stops_before_review(self):
        dispatch = self.dispatch

        def broken_control(cmd, **kwargs):
            if (len(cmd) > 1 and Path(cmd[1]).name == "measure.py"
                    and "--quick-ranks" not in cmd and "--profile" not in cmd):
                self.assertEqual(Path(cmd[-1]).name, "A1")
                return subprocess.CompletedProcess(cmd, 1)
            return dispatch(cmd, **kwargs)

        self.dispatch = broken_control
        self.assertEqual(self.launch(), 2)
        self.assertEqual([s for s, _ in self.actions], ["develop"])
        self.assertEqual([entry["status"] for entry in self.ledger()], ["aborted"])
        report = (self.out / "README.md").read_text(encoding="utf-8")
        self.assertIn("测量中止", report)
        self.assertIn("对照训练失败", report)
        self.assertIn("Reviewer 和 Lead 均未触发", report)
        self.assertFalse((self.out / "accepted.patch").exists())

    def test_missing_profiler_data_stops_before_development(self):
        dispatch = self.dispatch

        def incomplete_profile(cmd, **kwargs):
            if "--profile" in cmd:
                return subprocess.CompletedProcess(cmd, 0)
            return dispatch(cmd, **kwargs)

        self.dispatch = incomplete_profile
        self.assertEqual(self.launch(), 2)
        self.assertEqual(self.actions, [])
        self.assertEqual(self.runs, [])
