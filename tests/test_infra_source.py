"""Python source proposal, provenance, failure repair and native controller checks."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from graph_rsi.main import cli
from graph_rsi.backends.cpu import adapter, author, planner
from graph_rsi.experiment import source
from graph_rsi.experiment.records import load, save

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi/python"
SAMPLE = (EXAMPLE / "share_projection.py").read_bytes()


def context():
    return dict(workload_sha256="digest", next_action="write_pass", context_id="active", parent="base",
                history=[], lessons=[], rules=[], seconds_left=50, target_speedup=1.1, noise_fraction=.05,
                attempts_left=4, profile=dict(ops=[dict(name="mm")]), imported_profile=None,
                joint_graph=[dict(name="mm_1", op="call_function", target="aten.mm.default")])


def proposal(ctx):
    return dict(context_id=ctx["context_id"], parent=ctx["parent"], name="share_projection",
                node="mm_1", hotspot="mm", observation="两条分支读取相同输入", mechanism="共享投影结果",
                expected_effect="减少一次矩阵乘法", falsifier="任一梯度不一致就撤销", compatibility="同一前向区域")


class Contract(TestCase):
    def test_bind_graph_profile_source_and_attempt(self):
        ctx = context()
        plan = proposal(ctx)
        self.assertIsNone(planner.suggestion(ctx))
        item = planner._candidate(ctx, plan, SAMPLE)["rules"][0]
        self.assertEqual(item["sha256"], source.sha(SAMPLE))
        for delta in (dict(node="bogus"), dict(hotspot="Cast"), dict(name="../path"),
                      dict(context_id="stale"), dict(source="injected")):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                planner._candidate(ctx, dict(plan, **delta), SAMPLE)
        with self.assertRaises(ValueError):
            planner._candidate(ctx, plan)
        ctx["history"].append(dict(parent="base", pass_sha256=item["sha256"]))
        with self.assertRaisesRegex(ValueError, "已试"):
            planner._candidate(ctx, plan, SAMPLE)

    def test_measured_ratio_instead_of_node_count(self):
        data = dict(reference_step_us=[500] * 20, cpu_step_us=[400] * 20,
                    reference_step_median_us=500, cpu_step_median_us=400,
                    reference_allocation_bytes=100, cpu_allocation_bytes=100,
                    work_units=99, baseline_units=3)
        candidate = dict(scope="python", rules=[{}])
        bench = adapter._benchmark(data, candidate, {}, "hash")
        self.assertEqual(bench["samples"][0]["mfu_percent"], source.BASE_SCORE * 1.25)
        with self.assertRaises(ValueError):
            source.measures(dict(data, cpu_step_median_us=50))
        with self.assertRaises(ValueError):
            source.measures(dict(data, reference_step_us=[500]))
        with self.assertRaises(ValueError):
            source.measures(dict(data, cpu_allocation_bytes=float("nan")))

    def test_manifest_guards_and_frozen_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / source.filename(0)
            file.write_bytes(SAMPLE)
            model = (EXAMPLE / "workload.py").read_bytes()
            (root / "workload.py").write_bytes(model)
            items = [dict(sha256=source.sha(SAMPLE))]
            self.assertEqual(source.snapshot(root, source.sha(model), items), (model, [SAMPLE]))
            file.write_bytes(b"unexpected")
            with self.assertRaises(ValueError):
                source.snapshot(root, source.sha(model), items)
            with self.assertRaises(ValueError):
                source.read(file, "0" * 64)

    def test_autonomous_writer_is_bound_to_case_and_can_stop(self):
        ctx = context()
        plan = proposal(ctx)
        answer = {k: plan[k] for k in (*source.CODE_FIELDS, *planner.FIELDS)}
        answer.update(action="propose", source=SAMPLE.decode())

        def writer(cmd, *, cwd, input, **kwargs):
            self.assertIn("read-only", cmd)
            self.assertIn(b"aten.mm.default", input)
            save(cwd / "answer.json", answer)
            return SimpleNamespace(returncode=0)

        with TemporaryDirectory() as tmp, patch.object(author.shutil, "which", return_value="codex"), \
                patch.object(author.subprocess, "run", side_effect=writer):
            root = Path(tmp)
            self.assertEqual(author.generate(ctx, root), (plan, SAMPLE))
            answer.update(action="stop", source="")
            self.assertEqual(author.generate(ctx, root), (None, None))
            self.assertTrue((root / "author_stop.json").is_file())


@skipUnless(os.environ.get("HP_ROOT") and all(find_spec(p) for p in ("torch", "transformers", "torchdata")),
            "Install optional trainer dependencies and set HP_ROOT")
class PythonCampaign(TestCase):
    def test_bad_draft_is_repaired_without_changing_the_baseline(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp) / "experiment"
            argv = ["--out", str(root), "--workload-py", str(EXAMPLE / "workload.py"), "--max-trials", "2"]
            with self.assertRaisesRegex(ValueError, "trust-python"):
                cli(["infra", "init", *argv])
            self.assertFalse(root.exists())
            drafts = []

            def write(ctx, run):
                self.assertEqual(ctx["next_action"], "write_pass")
                self.assertFalse(ctx["designs"])
                self.assertEqual(ctx["history"][0]["id"], ctx["parent"])
                self.assertIn("aten.mm.default", author.task(ctx))
                drafts.append(ctx["context_id"])
                if len(drafts) == 1:
                    return proposal(ctx), b"def rewrite(gm): pass"
                self.assertIn("def rewrite(gm): pass", author.task(ctx))
                self.assertEqual(ctx["history"][-1]["failure"], "no_effect")
                return proposal(ctx), SAMPLE

            with patch.object(author, "generate", side_effect=write):
                self.assertEqual(cli(["infra", "run", *argv, "--trust-python", "--codex"]), 0)
            self.assertEqual(len(set(drafts)), 2)
            ctx = load(root / "graph_context.json")
            rows = ctx["history"]
            self.assertEqual([row["kind"] for row in rows], ["baseline", "candidate", "candidate"])
            self.assertEqual(rows[1]["decision"], "crash")
            self.assertIn(rows[2]["decision"], {"keep", "discard"})
            self.assertEqual(rows[2]["pass_sha256"], source.sha(SAMPLE))
            self.assertEqual(rows[2]["edits"][0]["sha256"], source.sha(SAMPLE))
            self.assertEqual(rows[2]["nodes"], rows[0]["nodes"] - 1)
            self.assertTrue(rows[2]["parity"]["input_grad_equal"])
            self.assertFalse(ctx["target_confirmed"])  # No remaining confirmation budget.
            self.assertTrue(ctx["learning"]["complete"])
            self.assertIn("negative", {row["qualification"] for row in ctx["lessons"]})
            with self.assertRaisesRegex(ValueError, "trust-python"):
                cli(["infra", "resume", "--out", str(root)])
            (Path(rows[2]["workspace"]) / "rewrite_000.py").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "摘要"):
                cli(["infra", "status", "--out", str(root)])
