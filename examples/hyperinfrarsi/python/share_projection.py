"""Share a projection between a feature branch and its hard gate.

This is an example author response. The framework never imports or registers it.
"""
import torch


def _forward(node):
    meta = node.meta
    return (not meta.get("autograd_backward") and not meta.get("ac_recomputed")
            and not meta.get("comm_type") and meta.get("fsdp_bucket_id") is None
            and meta.get("fsdp_compute_dtype") is None)


def _matrix(node):
    value = node.meta.get("val")
    return (isinstance(value, torch.Tensor) and value.dtype == torch.float32
            and value.device.type == "cpu" and value.layout == torch.strided
            and value.dim() == 2 and all(type(n) is int and n > 0 for n in value.shape)
            and all(type(s) is int for s in value.stride())
            and value.is_contiguous() and value.storage_offset() == 0)


def rewrite(gm):
    """Reuse only a private, immutable projection. Do not extend it across other work."""
    aten = torch.ops.aten
    for first in list(gm.graph.nodes):
        if first.op != "call_function" or first.target is not aten.mm.default:
            continue
        branch = first.next
        second = branch.next
        gate = second.next
        if (branch.op != "call_function" or branch.target is not aten.tanh.default
                or second.op != "call_function" or second.target is not aten.mm.default
                or gate.op != "call_function" or gate.target is not aten.gt.Scalar):
            continue
        if (len(first.args) != 2 or first.args != second.args or branch.args != (first,)
                or len(gate.args) != 2 or gate.args[0] is not second
                or type(gate.args[1]) not in (int, float)
                or set(first.users) != {branch} or set(second.users) != {gate}):
            continue
        ops = (first, branch, second, gate)
        if any(n.kwargs or n.is_impure() or not _forward(n) for n in ops):
            continue
        if not all(isinstance(n, torch.fx.Node) and _matrix(n) and _forward(n)
                   for n in (*first.args, first, second)):
            continue
        # Only pure, non-aliasing ATen consumers can observe the shared buffer.
        # Tanh is the only intervening call and writes neither input.
        gate.replace_input_with(second, first)
        gm.graph.erase_node(second)
