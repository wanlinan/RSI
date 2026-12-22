"""Paired CPU measurements on the actual TextTrainer graph for trusted Python passes."""
from __future__ import annotations

import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from graph_rsi.backends.cpu.trainer import cpu_batch, cpu_fixture, cpu_profile


_SEEDS = (1337, 2026)
_WARMUP = 6
_STEPS = 20
AA_LIMIT = .05
AA_ATTEMPTS = 3


class NumericalMismatch(ValueError):
    """Only aggregate counts and locations can be sent back to the author."""

    def __init__(self, location, field, reason, count=None, first=None, error=None):
        super().__init__("numerical_mismatch")
        self.mismatch = dict(**location, field=field, reason=reason, mismatch_count=count,
                             first_index=first, max_absolute_error=error)


class BaselineNoise(ValueError):
    def __init__(self, calibration):
        super().__init__("baseline_noise")
        self.calibration = calibration


def _load_workload(source):
    """Execute frozen, trusted workload code in the local worker."""
    import torch

    namespace = {"__name__": "graph_rsi_workload"}
    exec(compile(source, "workload.py", "exec", dont_inherit=True), namespace)
    if not all(callable(namespace.get(key)) for key in ("inputs", "loss")):
        raise ValueError("Workload must define inputs(seed) and loss(weight, a, b)")
    batches = []
    for seed in _SEEDS:
        args = namespace["inputs"](seed)
        if (not isinstance(args, tuple) or len(args) != 3 or
                not all(isinstance(x, torch.Tensor) and x.device.type == "cpu"
                        and x.dtype == torch.float32 and x.isfinite().all() for x in args)):
            raise ValueError("inputs(seed) must return three finite CPU float32 tensors")
        batches.append(tuple(x.detach() for x in args))
    return namespace["loss"], batches


def _equal(actual, expected, field, location):
    import torch

    if actual is None or expected is None:
        raise NumericalMismatch(location, field, "missing")
    if actual.dtype != expected.dtype:
        raise NumericalMismatch(location, field, "dtype")
    if actual.shape != expected.shape:
        raise NumericalMismatch(location, field, "shape")
    with torch.no_grad():
        finite = torch.isfinite(actual) & torch.isfinite(expected)
        different = (actual != expected) | (actual.signbit() != expected.signbit()) | ~finite
        count = int(different.sum())
        if count:
            # argmax on the flattened mask avoids materializing every mismatched index.
            index = int(different.flatten().byte().argmax())
            first = []
            for size in reversed(actual.shape):
                index, pos = divmod(index, size)
                first.append(pos)
            error = float((actual.double() - expected.double()).abs().max())
            reason = "nonfinite" if not finite.all() else "signed_zero" if error == 0 else "value"
            raise NumericalMismatch(location, field, reason, count, first[::-1],
                                    error if math.isfinite(error) else None)


def _metrics(actual, expected, location):
    for field in ("loss", "grad_norm"):
        if field not in expected:
            continue
        x, y = actual[field], expected[field]
        if not math.isfinite(x) or not math.isfinite(y):
            raise NumericalMismatch(location, field, "nonfinite", 1, [])
        if x != y:
            error = abs(x - y)
            raise NumericalMismatch(location, field, "value", 1, [],
                                    error if math.isfinite(error) else None)
    if actual != expected:
        raise NumericalMismatch(location, "metrics", "value")


def _check_inputs(base, weight, a, b, loss, location):
    """Differentiate the *executed* FX loss, including any candidate edits.

    The compiler normally executes under no_grad and emits only parameter
    gradients. Replay its fixed one-parameter input layout with autograd
    enabled and undo the trainer's token scaling before taking derivatives.
    """
    import torch

    gm = base.graph_compiler.joint_graph.graph_module
    inputs, labels = next(cpu_batch(a.detach(), b.detach()))
    for x in inputs.values():
        x.requires_grad_(True)
    counts = base.current_token_counts
    flat, _ = torch.utils._pytree.tree_flatten(dict(model_inputs=inputs, **labels, current_token_counts=counts))
    actual = gm(weight.clone(), *flat)[0] / counts["foundation_tokens"]
    _equal(actual, loss, "replayed_loss", location)
    if not actual.requires_grad:
        raise NumericalMismatch(location, "input_gradient", "no_gradient")
    grads = torch.autograd.grad(actual, tuple(inputs.values()), allow_unused=True)
    for grad, feature, name in zip(grads, (a, b), ("a", "b"), strict=True):
        _equal(grad, feature.grad, "input_gradient_" + name, location)


def _verify(build, eager, batches, sources):
    import torch
    from graph_rsi.tools.graph.codepass import code_pass

    original, original_grads = build()
    edited, edited_grads = build()
    optimizer = torch.optim.SGD(eager.parameters(), lr=0.01)
    for step, (_, a, b) in enumerate(batches):
        weight = eager.weight.detach().clone()
        x, y = a.clone().requires_grad_(), b.clone().requires_grad_()
        optimizer.zero_grad(set_to_none=True)
        loss = eager(x, y)
        if loss.ndim or loss.dtype != torch.float32:
            raise ValueError("loss(weight, a, b) must return a scalar float32 tensor")
        loss.backward()
        optimizer.step()

        if not step:
            with code_pass(original.base.graph_compiler, []) as baseline:
                reference = original.train_step(cpu_batch(a, b))
            with code_pass(edited.base.graph_compiler, sources) as audit:
                metrics = edited.train_step(cpu_batch(a, b))
            if baseline["after"] != audit["before"]:
                raise ValueError("Initial trainer graphs differ")
        else:
            reference = original.train_step(cpu_batch(a, b))
            metrics = edited.train_step(cpu_batch(a, b))
        location = dict(stage="verify", seed=_SEEDS[step], step=step + 1)
        try:
            _metrics({"loss": reference["loss"]}, {"loss": loss.item()},
                     dict(location, comparison="original_vs_eager"))
            _metrics(metrics, reference, dict(location, comparison="candidate_vs_original"))
            for trainer, gradients, role in ((original, original_grads, "original"), (edited, edited_grads, "candidate")):
                where = dict(location, comparison=role + "_vs_eager")
                _equal(gradients[step], eager.weight.grad, "weight_gradient", where)
                _equal(trainer.base.model.weight, eager.weight, "weight_update", where)
                _check_inputs(trainer.base, weight, x, y, loss, where)
        except NumericalMismatch as exc:
            if sources and os.environ.get("GRAPH_RSI_ACCURACY_REPLAY") == "1":
                try:
                    from graph_rsi.backends.cpu.accuracy_trace import replay
                    exc.trace = replay(original.base, edited.base, weight, x, y, audit)
                except Exception:
                    # Never replace a failed acceptance check with a diagnostic error.
                    exc.trace = {"unavailable": True}
            raise
    if len(audit["hits"]) != len(sources) or any(n <= 0 for n in audit["hits"]):
        raise ValueError("no_effect")
    return original, edited, audit


def _measure(original, edited, a, b):
    """Alternate the order of otherwise identical full optimizer steps."""
    samples = [[], []]
    trainers = (original, edited)
    for trainer in trainers:
        # Gradient snapshots belong only to verification.
        trainer.base.model_integration.after_backward_before_clip = lambda: None
    for step in range(_WARMUP + _STEPS):
        metrics = [None, None]
        for index in ((0, 1) if step % 2 == 0 else (1, 0)):
            batch = cpu_batch(a, b)
            start = perf_counter_ns()
            result = trainers[index].train_step(batch)
            elapsed = (perf_counter_ns() - start) / 1000
            if step >= _WARMUP:
                samples[index].append(elapsed)
            metrics[index] = result
        where = dict(stage="warmup" if step < _WARMUP else "measure", seed=_SEEDS[-1],
                     step=step + 1, comparison="candidate_vs_original")
        _metrics(metrics[1], metrics[0], where)
    _equal(edited.base.model.weight, original.base.model.weight, "weight_update", where)
    return samples


def _paired(build, model, batches, sources):
    """Only a no-edit A/A baseline can be retried. Rebuild both SGD states each time."""
    _, a, b = batches[-1]
    calibration = dict(accepted=False, limit=AA_LIMIT, attempts=[])
    for _ in range(AA_ATTEMPTS):
        base, target, audit = _verify(build, model(), batches, sources)
        reference, samples = _measure(base, target, a, b)
        if sources:
            return base, target, audit, reference, samples, None
        left, right = median(reference), median(samples)
        if not (0 < left < math.inf and 0 < right < math.inf):
            raise ValueError("Invalid A/A timing")
        spread = abs(left - right) / min(left, right)
        calibration["attempts"].append(dict(original_us=left, edited_us=right, spread=spread))
        if spread <= AA_LIMIT:
            calibration["accepted"] = True
            return base, target, audit, reference, samples, calibration
    raise BaselineNoise(calibration)


def _profile(trainer, a, b):
    import torch

    for _ in range(2):
        trainer.train_step(cpu_batch(a, b))
    batches = [cpu_batch(a, b) for _ in range(2)]
    with torch.autograd.profiler.profile(use_device=None, use_kineto=False, profile_memory=True) as prof:
        for batch in batches:
            trainer.train_step(batch)
    # Per-step allocation traffic estimate from individual events. Nested
    # operators' allocations are counted only at their own level.
    allocated = sum(max(0, event.self_cpu_memory_usage) for event in prof.function_events)
    return cpu_profile(prof), allocated / len(batches)


def observe(hp: Path, sources: list[bytes], workload: bytes) -> dict:
    """Compare trusted Python passes and an unedited pipeline on the same CPU."""
    import torch

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        loss, batches = _load_workload(workload)
        module, model, build = cpu_fixture(hp, batches[0][0], loss)
        with patch.object(module, "synchronize", torch.cpu.synchronize), torch.enable_grad():
            base, target, audit, reference, samples, calibration = _paired(build, model, batches, sources)
            _, a, b = batches[-1]
            _, original_alloc = _profile(base, a, b)
            profile, edited_alloc = _profile(target, a, b)
        nodes = []
        for trainer in (base, target):
            if trainer.base.state.global_step != len(_SEEDS) + _WARMUP + _STEPS + 4:
                raise ValueError("Unexpected trainer step count")
            gm = trainer.base.graph_compiler.joint_graph.graph_module
            nodes.append(sum(n.op == "call_function" for n in gm.graph.nodes))
        return dict(
            audit=audit, profile=profile, designs=[], sites=[], work_units=nodes[1], baseline_units=nodes[0],
            calibration=calibration,
            numerics=dict(passed=True, checked_seeds=list(_SEEDS), loss_equal=True, grad_equal=True,
                          input_grad_equal=True, update_equal=True),
            trainer=dict(entry="TextTrainer.train_step", updates=len(_SEEDS), nodes=nodes, hits=audit["hits"],
                         loss_grad_update_equal=True),
            cpu_warmup=_WARMUP, cpu_step_us=samples, cpu_step_median_us=median(samples),
            reference_step_us=reference, reference_step_median_us=median(reference),
            cpu_allocation_bytes=edited_alloc, reference_allocation_bytes=original_alloc,
        )
    finally:
        torch.set_num_threads(previous)
