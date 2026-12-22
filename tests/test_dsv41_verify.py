"""Synthetic eight-rank receipts exercise the offline verifier, never an NPU."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.backends.npu.verify import CONTRACT, WINDOWS, main, verify
from graph_rsi.experiment.judge import MIB
from graph_rsi.experiment.records import load
from graph_rsi.experiment.contract import baseline


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class InterleavedVerification(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "pass.py"
        self.file.write_bytes(b"raise RuntimeError('must not import a Pass to verify it')")
        digest = hashlib.sha256(self.file.read_bytes()).hexdigest()
        for group in WINDOWS:
            for name in group:
                folder = self.root / name
                folder.mkdir()
                write(folder / "request.json", dict(spec=baseline(), contract=CONTRACT, profile=False))
                (folder / "config.sha256").write_text("1" * 64 + "  /private/config.toml\n")
                (folder / "exit.code").write_text("0\n")
                for rank in range(8):
                    before = f"{rank:064x}"
                    comparison = dict(variant=name[0], sha256=digest, before=before,
                                      after="e" * 64 if name.startswith("B") else before)
                    ms = 90 if name.startswith("B") else 100
                    rows = [dict(step=i + 1, ms=300 if i < 8 else ms, loss=1., grad_norm=2.,
                                 sample=[3.], input_hash="a" * 64, tokens=1024,
                                 peak_bytes=(1000 + rank) * MIB, reserved_bytes=2000 * MIB,
                                 captures=0, replays=0) for i in range(30)]
                    write(folder / f"rank-{rank}.json", dict(rank=rank, world_size=8, spec=baseline(),
                          steps=rows, compile_ms=45, sample_names=["private_parameter"],
                          audit=dict(comparison=comparison)))

    def check(self, status):
        report = verify(self.root, self.file)
        self.assertEqual(report["status"], status)
        return report

    def test_two_windows_global_tokens_reference_errors_and_sanitized_cli(self):
        path = self.root / "B4/rank-7.json"
        rank = load(path)
        rank["steps"][0]["sample"] = [3.00001]
        rank["audit"]["comparison"]["after"] = "b" * 64
        write(path, rank)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["--root", str(self.root), "--pass-py", str(self.file)]), 0)
        summary = json.loads(out.getvalue())
        self.assertEqual(summary["status"], "accepted")
        self.assertAlmostEqual(summary["max_error"]["sample"], .00001)
        self.assertEqual(summary["varying_graph_ranks"]["after_b"], [7])
        self.assertEqual(summary["windows"][0]["control"]["tokens_per_s"], 40960)
        self.assertEqual(summary["windows"][1]["candidate"]["step_ms"], 90)
        self.assertGreater(summary["windows"][0]["total_gain"], 0)
        self.assertEqual(summary["gate"], .02)
        self.assertEqual(summary["gain"], .1)
        self.assertNotIn("private", out.getvalue())
        self.assertNotIn(str(self.root), out.getvalue())

    def test_second_window_noise_sets_gate_for_both_windows(self):
        path = self.root / "A4/rank-7.json"
        rank = load(path)
        for row in rank["steps"][8:]:
            row["ms"] = 112
        write(path, rank)
        summary = self.check("rejected")
        self.assertEqual(summary["gate"], .12)
        self.assertEqual(summary["windows"][0]["reasons"], ["steady_gain"])
        self.assertTrue(summary["windows"][1]["accepted"])

    def test_warmup_and_peak_of_each_rank_matter(self):
        path = self.root / "B3/rank-0.json"
        rank = load(path)
        rank["steps"][0].update(ms=740, peak_bytes=1031 * MIB, reserved_bytes=2080 * MIB)
        write(path, rank)
        second = self.check("rejected")["windows"][1]
        self.assertEqual(second["gain"], .1)
        self.assertEqual(second["total_gain"], 0.)
        self.assertEqual(set(second["reasons"]), {"total_gain", "B3_memory"})
        violations = second["memory"]["B3"]["violations"]
        self.assertEqual([(m["rank"], m["metric"]) for m in violations], [(0, "allocated"), (0, "reserved")])

    def test_wrong_source_variant_or_graph_effect_and_old_receipts(self):
        path = self.root / "B1/rank-7.json"
        rank = load(path)
        audit = rank["audit"]["comparison"]
        for changes in (dict(sha256="f" * 64), dict(variant="A"), dict(after=audit["before"]), dict(before="?")):
            with self.subTest(changes=changes):
                write(path, dict(rank, audit=dict(comparison=audit | changes)))
                self.assertEqual(self.check("invalid")["trial"], "B1")
        write(path, rank)
        self.file.write_bytes(b"def rewrite(gm): pass")
        self.assertEqual(self.check("invalid")["trial"], "A1")

    def test_reference_includes_every_rank_and_warmup_step(self):
        path = self.root / "A4/rank-7.json"
        rank = load(path)
        rank["steps"][0]["loss"] = 1.1
        write(path, rank)
        self.assertIn("loss", self.check("invalid")["error"])
        rank["steps"][0].update(loss=1., input_hash="b" * 64)
        write(path, rank)
        self.assertEqual(self.check("invalid")["trial"], "A4")
        path.unlink()
        self.assertIn("rank", self.check("invalid")["error"])

    def test_preflight_and_order_of_experiments(self):
        from graph_rsi.backends.npu.experiment import plan
        digest = hashlib.sha256(self.file.read_bytes()).hexdigest()
        config = "1" * 64
        directory, control = plan(self.root, "baseline", config, None)
        self.assertIsNone(control)
        (self.root / "A1").rename(directory)
        with self.assertRaises(ValueError):
            plan(self.root, "preflight", "2" * 64, digest)
        first, control = plan(self.root, "preflight", config, digest)
        self.assertEqual(len(control), 8)
        first.parent.mkdir()
        (self.root / "B1").rename(first)
        for rank in range(8):
            path = first / f"rank-{rank}.json"
            data = load(path)
            data["audit"]["python"] = dict(before="a", after="b", edits=[dict(sha256=digest)], hits=[198])
            write(path, data)
        self.assertEqual(plan(self.root, "A1", config, digest)[0], self.root / "A1")
        with self.assertRaises(FileNotFoundError):
            plan(self.root, "B1", config, digest)
        data["audit"]["python"]["hits"] = [0]
        write(path, data)
        with self.assertRaisesRegex(ValueError, "every rank"):
            plan(self.root, "A1", config, digest)
        data["audit"]["python"]["hits"] = [198]
        for step in data["steps"]:
            step["ms"] = 99
        write(path, data)
        with self.assertRaisesRegex(ValueError, "speedup"):
            plan(self.root, "A1", config, digest)

    def test_inconsistent_config_profile_and_incomplete_exit(self):
        folder = self.root / "A2"
        (folder / "config.sha256").write_text("2" * 64 + "  /private/config.toml")
        self.assertIn("configuration", self.check("invalid")["error"])
        path = folder / "request.json"
        write(path, dict(load(path), profile=True))
        self.assertIn("profile", self.check("invalid")["error"])
        write(path, dict(load(path), profile=False, contract=dict(CONTRACT, memory_slack=1.0)))
        self.assertIn("contract", self.check("invalid")["error"])
        (folder / "exit.code").write_text("1")
        self.assertIn("exit", self.check("invalid")["error"])
