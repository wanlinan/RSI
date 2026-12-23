import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.passes.shape_prop import _extract_tensor_metadata


def static_tensor(v):
    return (isinstance(v, FakeTensor) and v.layout == torch.strided
            and all(type(d) is int for d in (*v.shape, *v.stride())))


def rewrite(gm):
    graph = gm.graph
    aten = torch.ops.aten
    for fill in list(graph.nodes):
        if (fill.op != "call_function" or fill.target is not aten.masked_fill.Scalar
                or fill.kwargs or len(fill.args) != 3 or fill.meta.get("comm_type")):
            continue
        data, condition, value = fill.args
        if not isinstance(data, torch.fx.Node) or not isinstance(condition, torch.fx.Node):
            continue
        x, mask, out = [n.meta.get("val") for n in (data, condition, fill)]
        if not all(static_tensor(v) for v in (x, mask, out)):
            continue
        if (x.device != mask.device or x.device != out.device or mask.dtype != torch.bool
                or out.dtype != x.dtype or tuple(out.shape) != tuple(x.shape)
                or not out.is_contiguous() or not mask.is_contiguous()):
            continue
        shape = tuple(x.shape)
        if x.dtype == torch.int64:
            if (shape not in ((1, 256, 512), (2304, 128)) or tuple(mask.shape) != shape
                    or type(value) is not int or value < -2147483648 or value > 2147483647):
                continue
        elif x.dtype == torch.bfloat16:
            if (shape not in ((1, 32, 2304, 2304), (1, 32, 2304, 3456))
                    or tuple(mask.shape) != (1, 1, 2304, shape[-1])
                    or type(value) not in (float, int) or value not in (0, -float("inf"))):
                continue
        else:
            continue
        opts = {"dtype": x.dtype, "device": x.device}
        with x.fake_mode:
            m = mask
            if mask.fake_mode is not x.fake_mode:
                m = torch.empty_strided(mask.shape, mask.stride(), dtype=mask.dtype, device=mask.device)
            scalar = aten.scalar_tensor.default(value, **opts)
            y = aten.where.self(m, scalar, x)
        if (y.dtype != out.dtype or tuple(y.shape) != shape or y.device != out.device
                or tuple(y.stride()) != tuple(out.stride())):
            continue
        with graph.inserting_before(fill):
            constant = graph.call_function(aten.scalar_tensor.default, (value,), opts)
            constant.meta.update(fill.meta)
            constant.meta["val"] = scalar
            constant.meta["tensor_meta"] = _extract_tensor_metadata(scalar)
            choose = graph.call_function(aten.where.self, (condition, constant, data))
            choose.meta.update(fill.meta)
            choose.meta["val"] = y
            choose.meta["tensor_meta"] = _extract_tensor_metadata(y)
        fill.replace_all_uses_with(choose)
        graph.erase_node(fill)
