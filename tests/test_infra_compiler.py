"""Optional native CPU integration, using the HyperParallel checkout at HP_ROOT."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from graph_rsi.tools.graph.pipeline import compile_with_pass, design_for, training_pass


@unittest.skipUnless(os.environ.get("HP_ROOT"), "Set HP_ROOT to run the native GraphCompiler test")
class GraphCompilerTest(unittest.TestCase):
    def test_profile_synthesize_and_train(self):
        import torch

        root = Path(os.environ["HP_ROOT"]).resolve(strict=True)
        with patch.object(sys, "path", [str(root), *sys.path]):
            from hyper_parallel.compile import GraphCompiler, PassConfig, compiler

        self.assertEqual(Path(compiler.__file__).resolve(), root / "hyper_parallel/compile/compiler.py")

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.linspace(-1, 1, 16, device="cpu").reshape(4, 4))

            def forward(self, a, b):
                x = a.neg().abs().neg().abs() * 0.5
                y = b.relu().relu().relu() * 0.25
                return (x + y) * self.weight

        def objective(model, *, a, b):
            return model(a, b).square().mean()

        def make_compiler(model):
            config = PassConfig(fsdp_enabled=False, enable_overlap=False,
                                fsdp_allgather_prefetch=False, fsdp_overlap_grad_reduce=False)
            return GraphCompiler(model, objective, config, device=torch.device("cpu"))

        rng = torch.Generator(device="cpu").manual_seed(1337)

        def inputs():
            return {key: torch.randn((4, 4), generator=rng, device="cpu") for key in ("a", "b")}

        eager, native, edited = TinyModel(), TinyModel(), TinyModel()
        baseline = make_compiler(native)
        batch = inputs()
        baseline.compile(**batch)
        for _ in range(2):
            native.zero_grad(set_to_none=True)
            baseline.forward_backward(**batch)
        with torch.autograd.profiler.profile(use_device=None, use_kineto=False) as trace:
            for _ in range(2):
                native.zero_grad(set_to_none=True)
                baseline.forward_backward(**batch)
        profile = {"ops": [dict(name=e.key, us=e.self_cpu_time_total) for e in trace.key_averages()]}
        # Synthesize from HyperParallel's captured graph, not the offline fixture.
        rules = design_for(baseline, profile)
        self.assertCountEqual([rule["replacement"] for rule in rules], [["abs"], ["relu"]])

        # The trainer lazily compiles on the first forward_backward call.
        from hyper_parallel.compile.passes.pipeline import PassPipeline
        original = PassPipeline.build
        lazy_model = TinyModel()
        lazy = make_compiler(lazy_model)
        with training_pass(lazy, rules) as engaged:
            lazy_loss, _ = lazy.forward_backward(**batch)
        self.assertIs(PassPipeline.build, original)
        self.assertEqual(engaged["hits"], [1, 1])
        self.assertTrue(torch.equal(lazy_loss, objective(eager, **batch)))
        self.assertTrue(torch.equal(lazy_model.weight.grad, native.weight.grad))

        candidate = make_compiler(edited)
        audit = compile_with_pass(candidate, rules, **batch)
        self.assertEqual(audit["hits"], [1, 1])
        self.assertNotEqual(audit["before"], audit["after"])
        self.assertFalse(design_for(candidate, profile))
        with self.assertRaisesRegex(ValueError, "fresh"):
            compile_with_pass(candidate, rules, **batch)

        optimizers = [torch.optim.SGD(model.parameters(), lr=0.01) for model in (eager, native, edited)]
        for batch in (batch, inputs()):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss = objective(eager, **batch)
            loss.backward()
            for model, runner in ((native, baseline), (edited, candidate)):
                actual, _ = runner.forward_backward(**batch)
                self.assertTrue(torch.equal(loss, actual))
                self.assertTrue(torch.equal(eager.weight.grad, model.weight.grad))
            before = eager.weight.detach().clone()
            for optimizer in optimizers:
                optimizer.step()
            self.assertFalse(torch.equal(eager.weight, before))
            self.assertTrue(torch.equal(eager.weight, native.weight))
            self.assertTrue(torch.equal(eager.weight, edited.weight))
