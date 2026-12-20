"""Distribute repeated lookups of row zero in DSV4.1's masked KL key gathers."""
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.passes.shape_prop import _extract_tensor_metadata


def rewrite(gm):
    graph, aten = gm.graph, torch.ops.aten
    replicas = 128
    for take in list(graph.nodes):
        if (take.op != "call_function" or take.target is not aten.index_select.default or take.kwargs
                or len(take.args) != 3 or type(take.args[1]) is not int or take.args[1] != 0):
            continue
        bank, _, ids = take.args
        view, cast = take.next, take.next.next
        if (view.op != "call_function" or view.target is not aten.view.default or view.kwargs
                or len(view.args) != 2 or view.args[0] is not take or tuple(take.users) != (view,)
                or cast.op != "call_function" or cast.target is not aten._to_copy.default
                or cast.args != (view,) or cast.kwargs != {"dtype": torch.float32}
                or tuple(view.users) != (cast,)):
            continue
        chain = (bank, ids, take, view, cast)
        if any(not isinstance(n, torch.fx.Node) or n.meta.get("comm_type") or n.meta.get("autograd_backward")
               or n.meta.get("ac_recomputed") for n in chain):
            continue
        if bank.target is not aten.view.default or ids.target is not aten.view.default:
            continue
        b, i, result = [n.meta.get("val") for n in (bank, ids, take)]
        if any(not isinstance(x, FakeTensor) or x.layout != torch.strided or x.device != b.device
               or any(type(d) is not int for d in (*x.shape, *x.stride())) for x in (b, i, result)):
            continue
        if (b.dtype != torch.bfloat16 or i.dtype != torch.int64 or b.ndim != 2 or b.shape[0] != 1152
                or b.shape[1] not in (128, 512) or tuple(i.shape) != (131072,)
                or result.dtype != b.dtype or tuple(result.shape) != (i.numel(), b.shape[1])):
            continue
        rows, width = b.shape

        def emit(op, *args, **kwargs):
            node = graph.call_function(op, args, kwargs)
            def sample(arg):
                data = arg.meta["val"]
                if data.fake_mode is b.fake_mode:
                    return data
                return torch.empty_strided(data.shape, data.stride(), device=data.device, dtype=data.dtype)

            with b.fake_mode:
                value = op(*torch.fx.map_arg(args, sample), **kwargs)
            node.meta["val"] = value
            node.meta["tensor_meta"] = _extract_tensor_metadata(value)
            return node

        # The private new table dies at this gather. Reuse the exact same index_select
        # result node, its layout and its consumers. No gradient operators are moved.
        with graph.inserting_before(take):
            first = emit(aten.slice.Tensor, bank, 0, 0, 1)
            copies = emit(aten.expand.default, first, [replicas, width])
            table = emit(aten.cat.default, [bank, copies], 0)
            positions = emit(aten.arange.default, i.numel(), dtype=torch.int64, device=i.device)
            slot = emit(aten.remainder.Scalar, positions, replicas)
            translated = emit(aten.add.Scalar, slot, rows)
            zero = emit(aten.eq.Scalar, ids, 0)
            # Do not turn any out-of-bounds index into an in-range lookup.
            high = emit(aten.ge.Scalar, ids, rows)
            original = emit(aten.where.ScalarSelf, high, rows + replicas, ids)
            updated = emit(aten.where.self, zero, translated, original)
        take.args = (table, 0, updated)
