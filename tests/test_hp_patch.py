"""No model, device, or shared checkout is used by these source-overlay tests."""
import importlib
import importlib.util
import inspect
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from graph_rsi.backends.npu import experiment, worker
from graph_rsi.experiment.records import save, sha
from graph_rsi.tools.graph import hp_patch


PATH = "hyper_parallel/components/functional/test_relu.py"
SOURCE = "def forward(x):\n    return x.relu()\n"
SECOND = "hyper_parallel/components/ops/impl/attention.py"

AUTOGRAD = """class LocalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.relu()

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return grad * (x > 0)
"""


def layer(old="x.relu()", new="x.clamp_min(0)", path=PATH):
    return ("hp_edits = " + repr(((path, old, new),)) + "\n").encode()


class SourceEdits(unittest.TestCase):
    def _patch(self, manager):
        self.addCleanup(manager.stop)
        manager.start()

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.file = self.root / PATH
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(SOURCE.encode())
        other = self.root / SECOND
        other.parent.mkdir(parents=True)
        other.write_bytes(SOURCE.encode())
        git = ["git", "-C", str(self.root), "-c", "core.autocrlf=false"]
        for args in (["init", "-q"], ["add", PATH, SECOND],
                     ["-c", "user.name=RSI", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
                      "commit", "-qm", "fixture"]):
            subprocess.run(git + args, check=True)
        rev = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        self._patch(patch.object(experiment, "REVISION", rev))

    def test_reject_unsafe_or_stale_edits(self):
        self.assertFalse(hp_patch.parse(b"def rewrite(gm): pass"))
        for raw in [layer(path="../test.py"), layer(path="hyper_parallel/trainer/text_trainer.py"),
                    layer(path="hyper_parallel/components/functional/__init__.py"), layer(old="x"),
                    layer(old="missing"), layer(old="forward(x)", new="forward(x, extra)"),
                    layer(new="__import__('os')"), layer(new="x.relu()  # no edit"),
                    layer(new="x\nimport sys"), layer(new="x\n    import os"),
                    layer() + b"\nprint('not a literal')"]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                hp_patch.prepare(self.root, [raw])
        self.file.write_bytes(b"# untracked change\n" + SOURCE.encode())
        with self.assertRaises(ValueError):
            hp_patch.prepare(self.root, [layer()])

    def test_combined_layer_checks_both_parts_and_roundtrips(self):
        from graph_rsi.tools.graph.review import pack, unpack
        from graph_rsi.tools.research import check_parent
        graph = ("# include-hp\ndef rewrite(gm):\n    for n in gm.graph.nodes:\n"
                 "        if n.op == 'call_method' and n.target == 'clamp_min':\n"
                 "            n.target = 'clamp'\n")
        source = hp_patch.combine(graph, layer().decode())
        raw = source.encode()
        self.assertTrue(hp_patch.joint(raw))
        self.assertFalse(hp_patch.source_only(raw))
        self.assertEqual(hp_patch.parse(raw), hp_patch.parse(layer()))
        self.assertEqual(hp_patch.prepare(self.root, [raw]), hp_patch.prepare(self.root, [layer()]))
        chain = pack([graph, source])
        self.assertEqual(unpack(chain), [graph.encode(), raw])
        check_parent(chain)
        for code in ("import os\n" + graph, "def rewrite(gm): return gm\n"):
            with self.assertRaises(ValueError):
                check_parent(hp_patch.combine(code, layer().decode()).encode())
        for bad in (raw.splitlines()[0], raw.splitlines()[0] + b"\n" + raw,
                    raw.replace(PATH.encode(), b"../trainer.py")):
            with self.assertRaises(ValueError):
                hp_patch.parse(bad)

    def test_computation_paths_and_excluded_control_files(self):
        for path in ("components/ops/impl/dsa_indexer_kl.py", "distributed/data_parallel/fsdp.py",
                     "collectives/all_gather.py", "compile/passes/scheduling.py", "core/dtensor.py",
                     "models/deepseek_v41/adapter/distributed/partition.py"):
            with self.subTest(path=path):
                self.assertTrue(hp_patch.parse(layer(path="hyper_parallel/" + path)))
        for path in ("core/data/input.py", "components/dataset/records.py", "compile/verify.py",
                     "models/deepseek_v41/adapter/validation/cropped_model.py", "core/checkpoint.py",
                     "distributed/trainers/trainer.py", "components/config.py", "components/optim/builders.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                hp_patch.parse(layer(path="hyper_parallel/" + path))

    def test_compatible_keyword_extensions_leave_the_original_contract_intact(self):
        original = "def forward(x, *, size=1):\n    return x.relu()\n"
        candidate = ("def forward(x, *, size=1, output_fp32: bool = False):\n"
                     "    return x.float().relu() if output_fp32 else x.relu()\n")
        hp_patch._check_change(original, candidate)
        for invalid in ("size=2, output_fp32=False", "size=1, output_fp32",
                        "size=1, output_fp32=run()", "size=1, output_fp32: run()=False"):
            with self.subTest(kwargs=invalid), self.assertRaises(ValueError):
                hp_patch._check_change(original, candidate.replace("size=1, output_fp32: bool = False", invalid))

    def test_multi_module_helpers_and_autograd(self):
        plain = ("def relu_block(x: torch.Tensor, threshold=0):\n    return x.clamp_min(threshold)\n"
                 "def forward(x):\n    return relu_block(x)\n")
        custom = AUTOGRAD + "def forward(x):\n    return LocalAttention.apply(x)\n"
        raw = ("hp_edits = " + repr(((PATH, SOURCE, plain), (SECOND, SOURCE, custom)))).encode()
        overlay = hp_patch.prepare(self.root, [raw])
        self.assertEqual({p.relative_to(self.root).as_posix(): text for p, text in overlay.values()},
                         {PATH: plain, SECOND: custom})
        self.assertEqual((self.root / SECOND).read_bytes(), SOURCE.encode())

    def test_new_helpers_cannot_change_import_time_behavior_or_use_system_access(self):
        body = "def forward(x):\n    return calc(x)\n"
        helper = "def calc(x):\n    return x.relu()\n"
        for addition in (helper * 2, "@decorate\n" + helper, helper.replace("x):", "x=load()):"),
                         helper.replace("x):", "x: f()):"), helper.replace("calc", "len"),
                         helper.replace("return x.relu()", "import sys"), helper.replace("x.relu()", "open(x)"),
                         AUTOGRAD.replace("x.relu()", "os.system(x)"), AUTOGRAD.replace("ctx, x", "ctx, x=1"),
                         AUTOGRAD.replace("staticmethod", "wrapper"), AUTOGRAD.replace("backward(ctx", "other(ctx"),
                         AUTOGRAD.replace("torch.autograd.Function", "Base"), "run_setup()\n" + helper):
            with self.subTest(addition=addition), self.assertRaises(ValueError):
                hp_patch._check_change(SOURCE, addition + body)

    def test_overlay_keeps_parent_text_only_for_last_layer(self):
        prior = {}
        layers = [layer(), layer(path=SECOND), layer("x.clamp_min(0)", "x + 1")]
        hp_patch.prepare(self.root, layers, prior=prior)
        self.assertEqual(prior, {PATH[:-3].replace("/", "."): SOURCE.replace("x.relu()", "x.clamp_min(0)")})

    def test_imports_isolated_and_no_source_writes(self):
        # Use an unrelated top-level test module to avoid importing any actual HP installation.
        modules = hp_patch.prepare(self.root, [layer(), layer("x.clamp_min(0)", "x + 1")])
        self.assertEqual(len(modules), 1)
        file, text = next(iter(modules.values()))
        self._patch(patch.object(sys, "path", [str(file.parent), *sys.path]))
        with hp_patch.overlay({"test_relu": (file, text)}) as overlay:
            with self.assertRaises(ValueError):
                overlay.receipt()
            function = importlib.import_module("test_relu").forward
            self.assertEqual(function(5), 6)
            self.assertIn("x + 1", inspect.getsource(function))
            self.assertEqual(overlay.receipt(), {"test_relu": sha(text.encode())})
            with self.assertRaises(ValueError), hp_patch.overlay({"test_relu": (file, text)}):
                self.fail("cannot patch an already loaded module")
        self.assertNotIn("test_relu", sys.modules)
        self.assertEqual(file.read_bytes(), SOURCE.encode())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch required")
    def test_graph_binding_preflight_and_both_variants(self):
        self._exercise_graph_binding(layer(), 1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch required")
    def test_joint_graph_binding_preflight_and_both_variants(self):
        graph = ("# include-hp\ndef rewrite(gm):\n    for n in gm.graph.nodes:\n"
                 "        if n.op == 'call_method' and n.target == 'clamp_min':\n"
                 "            n.target = 'clamp'\n")
        self._exercise_graph_binding(hp_patch.combine(graph, layer().decode()).encode(), 2)

    def _exercise_graph_binding(self, raw, hits):
        import torch
        from graph_rsi.tools.graph.codepass import _fingerprint

        file = self.file
        self._patch(patch.object(sys, "path", [str(file.parent), *sys.path]))
        candidate = self.root / "passes" / "test.py"
        candidate.parent.mkdir()
        candidate.write_bytes(raw)
        self._patch(patch.dict(os.environ, GRAPH_RSI_PASS=str(candidate), GRAPH_RSI_TRUST_PYTHON="1",
                               GRAPH_RSI_PARENT_SHA256="", GRAPH_RSI_SHA256=sha(raw), RANK="0",
                               GRAPH_RSI_MIN_GAIN="0.003", HP_ROOT=str(self.root)))
        base = torch.fx.symbolic_trace(lambda x: x.relu())
        original = dict(before=_fingerprint(base))
        worker._baseline(base, original)
        (self.root / "baseline").mkdir()
        save(self.root / "baseline/rank-0.json", dict(audit=original))

        def prepare(root, layers, *, prior=None):
            return {"test_relu": (file, SOURCE.replace("x.relu()", "x.clamp_min(0)"))}

        captures = []

        def capture(profile):
            if os.environ["GRAPH_RSI_VARIANT"] == "A":
                gm = base
            else:
                gm = torch.fx.symbolic_trace(importlib.import_module("test_relu").forward)
            audit = {}
            profile([], audit).run(gm, {})
            captures.append(audit)

        with patch.object(worker, "main", capture), patch.object(hp_patch, "prepare", prepare):
            for name in ("preflight", "A", "B"):
                os.environ["GRAPH_RSI_VARIANT"] = name
                worker.run_pass(compare=name != "preflight")
        candidate_audit, parent, tested = captures
        changed = candidate_audit["python"]
        self.assertNotEqual(changed["before"], changed["after"])
        self.assertEqual(parent["comparison"]["before"], parent["comparison"]["after"])
        for key in ("before", "after", "hp"):
            self.assertEqual(changed[key], tested["comparison"][key])
        self.assertEqual(changed["hits"], [hits])
        self.assertEqual(changed["layer_hits"], [hits])
        self.assertEqual(changed["hp"]["edits"], [1])
        if hp_patch.joint(raw):
            self.assertEqual(changed["hp"]["joint_layers"], [0])
            self.assertEqual(changed["layers"][0]["sha256"], sha(raw))
        experiment.check_pass([dict(audit=candidate_audit)], sha(raw))
