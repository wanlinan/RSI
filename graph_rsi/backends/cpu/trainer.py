"""Optional CPU fixture using the original HyperParallel trainer and optimizer step."""
from __future__ import annotations

from contextlib import nullcontext
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from graph_rsi.backends.cpu import fx
from graph_rsi.tools.graph.pipeline import training_pass


def cpu_fixture(hp: Path, weight, loss):
    """Build independent TextTrainers and an eager model from one CPU weight."""
    import torch
    hp = hp.resolve(strict=True)
    with patch.object(sys, "path", [str(hp), *sys.path]):
        from hyper_parallel.compile import GraphCompiler, PassConfig, compiler
        from hyper_parallel.trainer import text_trainer
        from hyper_parallel.trainer.base import BaseTrainer
    if (Path(text_trainer.__file__).resolve() != hp / "hyper_parallel/trainer/text_trainer.py"
            or Path(compiler.__file__).resolve() != hp / "hyper_parallel/compile/compiler.py"):
        raise RuntimeError("Unexpected trainer installation")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(weight.detach().clone())

        def forward(self, a, b, use_cache=False):
            return loss(self.weight, a, b)

    def build():
        # Supply a one-process CPU fixture instead of launching the distributed
        # constructor. Use upstream microbatches, token normalization and SGD.
        trainer = text_trainer.TextTrainer.__new__(text_trainer.TextTrainer)
        base = trainer.base = BaseTrainer.__new__(BaseTrainer)
        base.model, base.device = Tiny(), torch.device("cpu")
        base.state = SimpleNamespace(global_step=0)
        base.config = SimpleNamespace(
            training=SimpleNamespace(empty_cache_before_backward=False, max_grad_norm=0),
            fsdp_config=SimpleNamespace(reshard_after_backward=True, dp_shard_size=1))
        base.mesh = SimpleNamespace(dp_size=1, cp_size=1, sequence_parallel=False,
                                    dp_cp_mesh=None, dp_replicate_size=1)
        base.optimizer = torch.optim.SGD(base.model.parameters(), lr=0.01)
        base.lr_scheduler = base.fsdp_runtime_diagnostics = base.pipeline_runtime = None
        base._optimizer_needs_layouts = False
        base._callbacks, base.hsdp_model_parts = [], []
        base.num_micro_batches, base.train_dataloader = 1, None
        base.get_batch, base.model_fwd_context = next, nullcontext
        base.loss_fn = lambda model_output, labels: model_output
        gradients = []
        noop = lambda *args: None
        base.model_integration = SimpleNamespace(
            begin_step=noop, runtime_enabled=False, record_batch=noop, after_clip=noop, after_optimizer=noop,
            after_backward_before_clip=lambda: gradients.append(base.model.weight.grad.detach().clone()))
        config = PassConfig(fsdp_enabled=False, enable_overlap=False,
                            fsdp_allgather_prefetch=False, fsdp_overlap_grad_reduce=False)
        base.graph_compiler = GraphCompiler(base.model, base._graph_train_fn, config, device=base.device)
        return trainer, gradients

    return text_trainer, Tiny, build


def cpu_batch(a, b):
    """One fresh microbatch with four valid targets after causal shift."""
    import torch
    return iter([(dict(a=a.clone(), b=b.clone()), dict(labels=torch.zeros(1, 5, dtype=torch.long)))])


def cpu_profile(prof):
    """Summarize a separate two-step operator profile of the warmed trainer."""
    rows = [dict(name=e.key.removeprefix("aten::"), us=float(e.self_cpu_time_total), count=e.count)
            for e in prof.key_averages() if e.key.startswith("aten::") and e.self_cpu_time_total > 0]
    total = sum(row["us"] for row in rows)
    if not rows or not math.isfinite(total):
        raise ValueError("CPU profiler yielded no usable measurements")
    for row in rows:
        row["share"] = row["us"] / total
    return dict(source="torch_cpu", graph="TextTrainer.train_step", steps=2, warmup=2, comm_fraction=None,
                ops=sorted(rows, key=lambda row: -row["us"]))


def verify(hp: Path, graph, rules, prior=None):
    """Compare two actual train_step calls with both unedited and eager runs."""
    import torch
    text_trainer, Tiny, build = cpu_fixture(
        hp, fx._inputs(1337, graph)[0], lambda w, a, b: fx._loss(w, a, b, graph=graph))
    torch.set_num_threads(1)
    original, original_grads = build()
    edited, edited_grads = build()
    eager = Tiny()
    optimizer = torch.optim.SGD(eager.parameters(), lr=0.01)
    with patch.object(text_trainer, "synchronize", torch.cpu.synchronize):
        for step, seed in enumerate((1337, 2026)):
            _, a, b = fx._inputs(seed, graph)
            optimizer.zero_grad(set_to_none=True)
            loss = eager(a, b)
            loss.backward()
            optimizer.step()

            base_metrics = original.train_step(cpu_batch(a, b))
            if not step:
                with training_pass(edited.base.graph_compiler, rules) as audit:
                    metrics = edited.train_step(cpu_batch(a, b))
            else:
                metrics = edited.train_step(cpu_batch(a, b))
            if (base_metrics != metrics or metrics["loss"] != loss.item()
                    or not torch.equal(original_grads[step], eager.weight.grad)
                    or not torch.equal(edited_grads[step], eager.weight.grad)
                    or not torch.equal(original.base.model.weight, eager.weight)
                    or not torch.equal(edited.base.model.weight, eager.weight)):
                raise ValueError("TextTrainer loss, gradients or parameters differ")
        # Collect a separate warmed trainer profile after parity, never while timing.
        with torch.autograd.profiler.profile(use_device=None, use_kineto=False) as prof:
            for _ in range(2):
                edited.train_step(cpu_batch(a, b))
    profile = cpu_profile(prof)
    gm = edited.base.graph_compiler.joint_graph.graph_module
    designs, sites = fx._rank(gm, prior or profile)
    measured = fx.synthesize(gm, profile)
    before, after = [sum(n.op == "call_function" for n in trainer.base.graph_compiler.joint_graph.graph_module.graph.nodes)
                     for trainer in (original, edited)]
    if (before > after) != bool(rules) or edited.base.state.global_step != 4:
        raise ValueError("Unexpected trainer graph or step count")
    return dict(entry="TextTrainer.train_step", updates=2, nodes=[before, after],
                hits=audit["hits"], loss_grad_update_equal=True, profile=profile,
                designs=[rule for rule in designs if rule in measured], sites=sites)
