"""Retired single-operator diagnostics remain evidence only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.agents import persistent
from graph_rsi.experiment.records import load, save, sha
from graph_rsi.experiment.rounds import export
from graph_rsi.tools.graph import hp_patch


class HistoricalDiagnostics(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        directory = self.out / "screens" / "swa"
        directory.mkdir(parents=True)
        self.token = "7" * 32
        self.file = directory / (self.token + ".json")
        self.layer = self.file.with_suffix(".py")
        source = b"# original diagnostic source\n"
        self.layer.write_bytes(source)
        self.row = dict(token=self.token, mode="swa", formal_trial=False, diagnostic_only=True,
                        started=9, finished=14, parent="", candidate=sha(source), trial_id="t18",
                        layer_sha256=sha(source), layer_source=self.layer.relative_to(self.out).as_posix(),
                        hypothesis="compare gradients", config=dict(seed=17, length=2304),
                        result=dict(status="measured", passed=False, dkv=dict(max_abs=.01)))
        save(self.file, self.row)

    def test_rebuild_preserves_the_whole_receipt_outside_formal_trials(self):
        save(self.out / "swa-focus.json", dict(trial_id="t18"))
        export(self.out, dict(events=[]))
        expected = dict(self.row, receipt=self.file.relative_to(self.out).as_posix())
        self.assertEqual(load(self.out / "rounds.json"), dict(rounds=[], screens=[expected]))
        self.assertEqual(load(self.file), self.row)
        self.assertNotIn("swa_probe", {t["name"] for t in persistent.catalog(True, True)})

    def test_archive_rejects_changed_sources_and_wrong_bindings(self):
        for change in (dict(token="8"*32), dict(mode="other"), dict(formal_trial=True),
                       dict(layer_source="../outside.py"), dict(layer_sha256="0"*64)):
            save(self.file, dict(self.row, **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                export(self.out, dict(events=[]))
        save(self.file, self.row)
        self.layer.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            export(self.out, dict(events=[]))

    def test_legacy_helper_name_has_the_same_checks_as_other_autograd_functions(self):
        original = "def call(x): return x\n"
        edited = """class _RSISWA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()
    @staticmethod
    def backward(ctx, grad):
        return grad

def call(x): return _RSISWA.apply(x)
"""
        for name in ("_RSISWA", "AnotherOp"):
            candidate = edited.replace("_RSISWA", name)
            hp_patch._check_change(original, candidate)
            for change in (candidate.replace("x.clone()", "open(x)"), candidate.replace("ctx, x", "ctx, x=load()"),
                           candidate.replace("staticmethod", "wrapper"), candidate.replace("backward", "other"),
                           candidate.replace("torch.autograd.Function", "other"), candidate + candidate):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    hp_patch._check_change(original, change)
