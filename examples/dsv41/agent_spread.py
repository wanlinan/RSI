import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.passes.shape_prop import _extract_tensor_metadata


def emit(graph, op, args, kwargs, ref, val):
    node = graph.call_function(op, args, kwargs)
    node.meta.update(ref.meta)
    node.meta["val"] = val
    node.meta["tensor_meta"] = _extract_tensor_metadata(val)
    return node


def rewrite(gm):
    graph = gm.graph
    aten = torch.ops.aten
    for take in list(graph.nodes):
        if (take.op != "call_function" or take.target is not aten.index_select.default
                or take.kwargs or len(take.args) != 3 or type(take.args[1]) is not int
                or take.args[1] != 0 or len(take.users) != 1):
            continue
        bank, dim, ids = take.args
        view = take.next
        cast = view.next
        if (view.op != "call_function" or view.target is not aten.view.default
                or tuple(take.users) != (view,) or tuple(view.users) != (cast,)
                or cast.op != "call_function" or cast.target is not aten._to_copy.default
                or cast.args != (view,) or cast.kwargs != {"dtype": torch.float32}):
            continue
        chain = (bank, ids, take, view, cast)
        if any(not isinstance(n, torch.fx.Node) or n.meta.get("comm_type")
               or n.meta.get("autograd_backward") or n.meta.get("ac_recomputed") for n in chain):
            continue
        b, i, t, v, c = values = [n.meta.get("val") for n in chain]
        if any(not isinstance(x, FakeTensor) or x.layout != torch.strided
               or x.device != b.device or not x.is_contiguous()
               or any(type(s) is not int for s in (*x.shape, *x.stride())) for x in values):
            continue
        if (b.ndim != 2 or b.dtype != torch.bfloat16 or b.shape[0] != 1152
                or b.shape[1] not in (128, 512) or i.dtype != torch.int64
                or tuple(i.shape) != (131072,) or t.dtype != b.dtype or v.dtype != b.dtype
                or tuple(t.shape) != (131072, b.shape[1]) or c.dtype != torch.float32
                or tuple(v.shape) != (1, 256, 512, b.shape[1]) or v.shape != c.shape):
            continue
        rows = b.shape[0]
        copies = 4096
        with graph.inserting_before(take), b.fake_mode:
            ix = i
            if i.fake_mode is not b.fake_mode:
                ix = torch.empty_strided(i.shape, i.stride(), dtype=i.dtype, device=i.device)
            first = aten.slice.Tensor(b, 0, 0, 1)
            head = emit(graph, aten.slice.Tensor, (bank, 0, 0, 1), {}, bank, first)
            tiled = aten.repeat.default(first, [copies, 1])
            replicas = emit(graph, aten.repeat.default, (head, [copies, 1]), {}, bank, tiled)
            expanded = emit(graph, aten.cat.default, ([bank, replicas], 0), {}, bank,
                            aten.cat.default([b, tiled], 0))
            opts = {"dtype": torch.int64, "device": b.device}
            run = aten.arange.start(rows, rows + copies, **opts)
            base = emit(graph, aten.arange.start, (rows, rows + copies), opts, ids, run)
            reps = [i.numel() // copies]
            cycle = aten.repeat.default(run, reps)
            positions = emit(graph, aten.repeat.default, (base, reps), {}, ids, cycle)
            # Keep invalid indices out of the enlarged bank, including int64 extremes.
            # Negative offsets stay negative and retain their distance from the old end.
            bounded = aten.clamp.default(ix, -rows - 1, rows)
            safe = emit(graph, aten.clamp.default, (ids, -rows - 1, rows), {}, ids, bounded)
            neg = emit(graph, aten.lt.Scalar, (ids, 0), {}, ids, ix < 0)
            lower = emit(graph, aten.sub.Scalar, (safe, copies), {}, ids, bounded - copies)
            down = aten.where.self(ix < 0, bounded - copies, bounded)
            signed = emit(graph, aten.where.self, (neg, lower, safe), {}, ids, down)
            high = emit(graph, aten.ge.Scalar, (ids, rows), {}, ids, ix >= rows)
            upper = emit(graph, aten.add.Scalar, (safe, copies), {}, ids, bounded + copies)
            fixed = aten.where.self(ix >= rows, bounded + copies, down)
            checked = emit(graph, aten.where.self, (high, upper, signed), {}, ids, fixed)
            zero = emit(graph, aten.eq.Scalar, (ids, 0), {}, ids, ix == 0)
            mapped = emit(graph, aten.where.self, (zero, positions, checked), {}, ids,
                          aten.where.self(ix == 0, cycle, fixed))
        take.args = (expanded, dim, mapped)
