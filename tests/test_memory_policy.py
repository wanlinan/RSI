"""The ceiling is inclusive, independently per rank, counter and reference."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.backends.npu import verify
from graph_rsi.experiment import judge
from graph_rsi.experiment.records import save
from graph_rsi.memory import refinement


GIB = 1024 * judge.MIB


def sample(allocated, reserved, ms=100):
    return dict(allocated=[allocated] * 8, reserved=[reserved] * 8, step_ms=ms,
                total_ms=30 * ms, tokens_per_s=1e6 / ms, max_error=dict(loss=0, grad_norm=0, sample=0))


class MemoryPolicyTest(TestCase):
    def test_ten_percent_inclusive_without_mib_cap(self):
        ref, candidate = sample(20 * GIB, 30 * GIB), sample(22 * GIB, 33 * GIB)
        result = judge.memory_check(candidate, [ref], judge.DEFAULT)
        self.assertEqual(result, dict(allocated_growth=.1, reserved_growth=.1, max_extra_mib=3072))
        refinement._memory(result)
        with self.assertRaises(ValueError):
            refinement._memory(result, judge.LEGACY_CONTRACT)
        for key in ("allocated", "reserved"):
            with self.subTest(key=key), self.assertRaises(judge.MemoryViolation) as error:
                over = sample(22 * GIB, 33 * GIB)
                over[key][7] += 1
                judge.memory_check(over, [ref], judge.DEFAULT)
            violation, = error.exception.metrics["violations"]
            self.assertEqual((violation["rank"], violation["metric"]), (7, key))

    def test_abba_checks_both_parent_and_original(self):
        names = verify.WINDOWS[0]
        def reasons(parent, original, contract):
            stats = {k: sample(20 * GIB, parent * GIB) if k[0] == "A"
                     else sample(20 * GIB, 33 * GIB, 99) for k in names}
            return verify._window(names, stats, .003, 0, sample(20 * GIB, original * GIB), contract)["reasons"]
        self.assertEqual(reasons(30, 30, judge.DEFAULT), [])
        self.assertEqual(reasons(29, 30, judge.DEFAULT), ["B1_memory", "B2_memory"])
        self.assertEqual(reasons(30, 29, judge.DEFAULT), ["B1_cumulative_memory", "B2_cumulative_memory"])
        self.assertIn("B1_memory", reasons(30, 30, judge.LEGACY_CONTRACT))

    def test_recognize_only_exact_requests(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for contract in (judge.LEGACY_CONTRACT, judge.DEFAULT):
                for profile in (False, True):
                    request = dict(spec=judge.baseline(), contract=contract, profile=profile)
                    save(root / "request.json", request)
                    self.assertEqual(verify.request_contract(root, profile=profile), contract)
                    for change in (dict(profile=int(profile)), dict(extra=1), dict(profile=not profile),
                                   dict(contract=dict(contract, memory_slack=.11)),
                                   dict(contract=dict(contract, atol=1e-2)),
                                   dict(spec=dict(judge.baseline(), fsdp_bucketing=True))):
                        save(root / "request.json", dict(request, **change))
                        with self.assertRaises(ValueError):
                            verify.request_contract(root, profile=profile)

    def test_abba_cannot_mix_policies(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "exit.code").write_text("0")
            (root / "config.sha256").write_text("0" * 64 + "  config.yaml")
            save(root / "request.json", dict(spec=judge.baseline(), contract=judge.LEGACY_CONTRACT, profile=False))
            with self.assertRaisesRegex(ValueError, "mixed training contracts"):
                verify._read(root, "", None, parent="", min_gain=.003, expected={}, contract=judge.DEFAULT)
