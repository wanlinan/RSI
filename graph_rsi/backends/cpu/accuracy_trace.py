"""Optional, bounded FX replay. Keep tensors in the failed CPU worker only."""
import math

from graph_rsi.backends.cpu.trainer import cpu_batch


def replay(original, edited, weight, a, b, audit):
    import torch
    from torch.fx import Interpreter

    changed = set(audit["edits"][-1]["changed"])
    captures = {}
    rows = []
    skipped = 0
    budget = 64 * 1024 * 1024

    def capture(key, value, spec, candidate):
        nonlocal budget, skipped
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            return
        tensor = value.detach()
        if not candidate:
            cost = tensor.numel() * tensor.element_size()
            if len(captures) >= 256 or cost > budget:
                skipped += 1
                return
            budget -= cost
            captures[key] = tensor.clone()
            return
        expected = captures.pop(key, None)
        if expected is None:
            skipped += 1
            return
        delta = 0.
        reason = ""
        if expected.shape != tensor.shape or expected.dtype != tensor.dtype:
            reason = "shape_or_dtype"
        elif not (expected.isfinite().all() and tensor.isfinite().all()):
            reason = "nonfinite"
        elif tensor.numel():
            delta = float((tensor.double() - expected.double()).abs().max())
            if not math.isfinite(delta) or delta > 1e30:
                delta, reason = 0., "extreme"
            elif (tensor.signbit() != expected.signbit()).logical_and(tensor == 0).logical_and(expected == 0).any():
                reason = "signed_zero"
        name, target, phase = key
        rows.append(dict(node=name, target=target, phase=phase, reason=reason, delta=delta,
                         changed=int(name in changed), fanout=spec, elements=tensor.numel()))

    for candidate, base in ((False, original), (True, edited)):
        gm = base.graph_compiler.joint_graph.graph_module
        inputs, labels = next(cpu_batch(a.detach(), b.detach()))
        for x in inputs.values():
            x.requires_grad_(True)
        counts = base.current_token_counts
        flat, _ = torch.utils._pytree.tree_flatten(dict(model_inputs=inputs, **labels, current_token_counts=counts))

        class Probe(Interpreter):
            def run_node(self, node):
                result = super().run_node(node)
                if node.op in ("call_function", "placeholder") and isinstance(result, torch.Tensor):
                    name, op, users = node.name, str(node.target), len(node.users)
                    phase = "backward" if node.meta.get("autograd_backward") else "forward"
                    capture((name, op, phase), result, users, candidate)
                    if result.requires_grad:
                        def hook(grad):
                            capture((name, op, "gradient"), grad, users, candidate)
                        result.register_hook(hook)
                return result

        loss = Probe(gm).run(weight.detach().clone(), *flat)[0] / counts["foundation_tokens"]
        if loss.requires_grad:
            torch.autograd.grad(loss, tuple(inputs.values()), allow_unused=True)
    return dict(rows=rows, skipped=skipped + len(captures),
                changed=sorted(changed)[:32], sha256=audit["edits"][-1]["sha256"])
