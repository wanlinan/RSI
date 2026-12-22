"""Offline authoring fixture. Synthesize a workload-specific FX program from live evidence.

The live Responses path doesn't call this module. Its Graph Agent writes its own code.
"""
from __future__ import annotations

from hashlib import sha256

from graph_rsi.backends.cpu import author


# Pure deterministic operators eligible for the offline author's common-subexpression search.
_PURE = {"mm", "bmm", "tanh", "sin", "cos", "exp", "sigmoid", "relu", "neg", "abs", "sqrt",
         "mul", "add", "sub", "silu", "gelu", "rsqrt"}
_ALIASES = {"matmul": "mm", "batchmatmul": "bmm", "concat": "cat", "concatd": "cat"}


def _concat(rows):
    """Identify adjacent, same-axis, single-use inner concatenations."""
    for end, outer in enumerate(rows):
        if outer["target"] != "aten.cat.default" or len(outer["args"]) != 2:
            continue
        inputs, axis = outer["args"]
        if not isinstance(inputs, list) or len(inputs) < 2 or end < len(inputs) or type(axis) is not int:
            continue
        start = end - len(inputs)
        inner = rows[start:end]
        if inputs != [{"node": n["name"]} for n in inner] or any(n["users"] != [outer["name"]] for n in inner):
            continue
        if all(n["target"] == "aten.cat.default" and not n["kwargs"] and n["args"][1:] == [axis]
               and not n["recomputed"] and n["phase"] == "forward" and n.get("dtype") == "torch.float32"
               and n.get("device") == "cpu" for n in [*inner, outer]):
            yield start, end


def _emit_concat(rows, start, end, preserve_prefix):
    axis = rows[end]["args"][1]
    return f'''import torch


def rewrite(gm):
    graph = gm.graph
    nodes = list(graph.nodes)
    if len(nodes) != {len(rows)}:
        return
    block = nodes[{start}:{end+1}]
    *inner, outer = block
    for n in block:
        if n.op != "call_function" or n.target is not torch.ops.aten.cat.default:
            return
        if n.kwargs or len(n.args) != 2 or n.args[1] != {axis} or n.is_impure():
            return
        if n.meta.get("autograd_backward") or n.meta.get("ac_recomputed") or n.meta.get("comm_type"):
            return
        for item in [n, *n.args[0]]:
            if not isinstance(item, torch.fx.Node):
                return
            x = item.meta.get("val")
            if not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.dtype != torch.float32:
                return
            if x.ndim != {len(rows[end]["shape"])} or not x.is_contiguous() or x.numel() == 0:
                return
    if list(outer.args[0]) != inner or any(list(n.users) != [outer] for n in inner):
        return
    # On gradient mismatch, retain the earlier branch and its accumulation boundary.
    prefix = {preserve_prefix}
    flattened = inner[:prefix] + [arg for n in inner[prefix:] for arg in n.args[0]]
    outer.args = (flattened, {axis})
    for n in inner[prefix:]:
        graph.erase_node(n)
'''


def _find(view):
    rows = view["joint_graph"]
    for op in sorted(view["profile"]["ops"], key=lambda item: -item["share"]):
        kind = op["name"].lower().removeprefix("aten::")
        kind = _ALIASES.get(kind, kind)
        if kind == "cat" and op["share"] > 0:
            for start, end in _concat(rows):
                yield op, kind, start, end
            continue
        if kind not in _PURE or op["share"] <= 0:
            continue
        seen = {}
        for i, row in enumerate(rows):
            if (row["op"] != "call_function" or row["target"] not in (f"aten.{kind}.default", f"aten.{kind}.Tensor")
                    or row.get("phase") != "forward" or row.get("recomputed") or row.get("mutable", True)
                    or row.get("aliases", True) or row.get("kwargs") or not row.get("users")
                    or row.get("device") != "cpu" or not row.get("shape") or not row.get("stride")
                    or not all(type(n) is int for n in [*row["shape"], *row["stride"]])
                    or not row["args"] or not all(isinstance(a, dict) and set(a) == {"node"} for a in row["args"])):
                continue
            signature = (row["target"], tuple(a["node"] for a in row["args"]), row.get("dtype"),
                         tuple(row["shape"]), tuple(row["stride"]), row.get("offset"))
            if signature in seen:
                first = seen[signature]
                users = rows[first]["users"] + row["users"]
                block = rows[first:i+1] + [n for n in rows if n["name"] in users]
                if all(n["op"] == "call_function" and n.get("phase") == "forward"
                       and not n.get("recomputed") and not n.get("mutable", True)
                       and not n.get("aliases", True) and not n.get("comm_type") for n in block):
                    yield op, kind, first, i
            seen[signature] = i


def _emit(rows, first, last, preserve_prefix=0):
    """Generate a specialized matcher and data-flow edit, without importing a pass registry."""
    if rows[last]["target"] == "aten.cat.default":
        return _emit_concat(rows, first, last, preserve_prefix)
    sample = rows[first]
    layout = (sample["dtype"], tuple(sample["shape"]), tuple(sample["stride"]), sample["offset"])
    block = tuple(n["target"] for n in rows[first:last+1])
    consumers = tuple(tuple(n["target"] for n in rows if n["name"] in node["users"])
                      for node in (sample, rows[last]))
    return f'''import torch


def rewrite(gm):
    graph = gm.graph
    nodes = list(graph.nodes)
    if len(nodes) != {len(rows)}:
        return
    window = nodes[{first}:{last+1}]
    if tuple(str(n.target) for n in window) != {block!r}:
        return
    keep, drop = window[0], window[-1]
    if keep.target is not drop.target or keep.kwargs or drop.kwargs:
        return
    if not keep.args or len(keep.args) != len(drop.args):
        return
    if any(not isinstance(a, torch.fx.Node) or a is not b for a, b in zip(keep.args, drop.args)):
        return
    if tuple(tuple(str(u.target) for u in n.users) for n in (keep, drop)) != {consumers!r}:
        return
    for n in window + list(keep.users) + list(drop.users):
        if n.op != "call_function" or not isinstance(n.target, torch._ops.OpOverload):
            return
        if n.is_impure() or n.target._schema.is_mutable or any(r.alias_info is not None for r in n.target._schema.returns):
            return
        if n.meta.get("autograd_backward") or n.meta.get("ac_recomputed") or n.meta.get("comm_type"):
            return
    for n in (keep, drop):
        x = n.meta.get("val")
        if not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.layout != torch.strided:
            return
        if (str(x.dtype), tuple(x.shape), tuple(x.stride()), x.storage_offset()) != {layout!r}:
            return
    drop.replace_all_uses_with(keep)
    graph.erase_node(drop)
'''


def _author(view):
    tried = set(view["attempted"])
    for op, kind, i, j in _find(view):
        rows = view["joint_graph"]
        diagnosis = view.get("diagnosis", {})
        if diagnosis.get("hotspot") and (op["name"] != diagnosis["hotspot"]
                                         or rows[j]["name"] not in diagnosis["nodes"]):
            continue
        prefix = 0
        previous = view["previous"]
        if (kind == "cat" and previous and previous["failure"] == "numerical_mismatch"
                and sha256(_emit(rows, i, j).encode()).hexdigest() == previous["pass_sha256"]):
            prefix = j - i - 1
        raw = _emit(rows, i, j, prefix)
        if sha256(raw.encode()).hexdigest() in tried:
            continue
        if kind == "cat":
            name = f"flatten_cat_{i+prefix}_{j}"
            evidence = f'{rows[j]["name"]} 消费了 {j-i} 个同维度的中间拼接。'
            mechanism = "依原顺序把内层输入展开给外层 cat，删除单消费者内层节点。"
            if prefix:
                evidence += "上轮整体展开数值不一致。"
                mechanism = "保留较早分支的梯度累加边界，只把最后一个单消费者 cat 展开到外层，重新校验输入梯度。"
            effect = f"每步减少 {j-i-prefix} 次 cat 与中间缓冲区分配，比较配对步时。"
        else:
            name = f"share_{kind}_{i}_{j}"
            evidence = f'{rows[i]["name"]} 和 {rows[j]["name"]} 参数相同。'
            mechanism = "仅在相同的纯前向算子和布局上复用先前的结果，重连后一个节点的消费者。"
            effect = f"每个训练步减少一次 {kind}，检查配对中位步时与分配量。"
        return dict(action="propose", name=name, hotspot=op["name"], node=rows[j]["name"],
                    observation=f'{op["name"]} 占采样算子时间 {op["share"]:.2%}。' + evidence,
                    mechanism=mechanism, expected_effect=effect,
                    falsifier="未命中、任一梯度或权重变化、分配超限或步时没有改善时淘汰。",
                    compatibility="限定当前 CPU 联合图的形状和依赖，跳过别名、写入、反向、重计算和通信。",
                    source=raw)
    result = {key: "" for key in author.schema()["required"]}
    result.update(action="stop", observation="当前热点和父图中未找到尚未尝试的安全改写。")
    return result


def decide_pass(role, view):
    if role == "profiler":
        match = next(_find(view), None)
        if not match:
            return dict(focus="graph", finding="未发现可优化的重复计算或嵌套拼接，请核对当前父图。")
        op, _, left, right = match
        return dict(focus="graph", finding=f'{op["name"]} 占 {op["share"]:.2%}，核对位置 {left} 至 {right} 的依赖。')
    if role == "planner":
        return dict(developer="graph", reason=(view["reflection"] or {}).get("lesson") or view["diagnosis"]["finding"])
    if role == "graph":
        return _author(view)
    if role == "reviewer":
        # Offline approval is limited to a fresh reconstruction from the supplied evidence.
        for op, kind, left, right in _find(view):
            variants = (0, right-left-1) if kind == "cat" else (0,)
            if (view["proposal"]["hotspot"] == op["name"]
                    and view["proposal"]["node"] == view["joint_graph"][right]["name"]
                    and any(_emit(view["joint_graph"], left, right, p) == view["source"] for p in variants)):
                return dict(verdict="approve", reason="热点、节点及受保护的依赖重连与本轮证据一致，允许 CPU 验证。")
        return dict(verdict="reject", reason="无法从当前联合图与采样复核该草稿。")
    if role == "reflection":
        data = view["observed"]
        if data["failure"] == "numerical_mismatch":
            if data.get("accuracy", {}).get("advice"):
                return dict(next_focus="graph", lesson=data["accuracy"]["advice"])
            return dict(next_focus="graph", lesson="数值对照失败，缩小改写范围，保留分支的梯度累加边界并检查输入梯度。")
        if data["failure"]:
            return dict(next_focus="graph", lesson=f'本轮未通过 {data["failure"]}，保留父版，检查其他依赖。')
        verdict = "已独立复测达标" if data["target_confirmed"] else "未确认达标，继续检查父图"
        if data.get("stop_reason") == "confirmation_limit":
            verdict = "复测未确认，保留波动证据并停止"
        return dict(next_focus="stop" if data.get("stop_reason") or data["target_confirmed"] else "graph",
                    lesson=f'CPU 候选配对加速比 {data["paired_cpu"]["speedup"]:.3f}，{verdict}。')
    raise ValueError("源码模式没有该角色")
