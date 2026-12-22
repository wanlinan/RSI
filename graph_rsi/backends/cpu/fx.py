"""Synthesize bounded, data-only unary and cast rewrites from measured operators.

A rule is a subsequence of an observed chain. It never names a callable or
imports code from a proposal. The sign proof assumes finite real arithmetic,
including signed zero, with PyTorch's ReLU/abs pullbacks. Numerical validation
on the target backend is still required before accepting any candidate.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import lru_cache
import hashlib
from itertools import chain, combinations
import math

from graph_rsi.tools.graph.passes import _fingerprint, _phase, _pure


_OPS = ("neg", "abs", "relu")
_MAX_CHAIN = 8
_FORMATS = ("float16", "float32", "float64")
_CASTS = {f"cast:{src}>{dst}": (src, dst) for src in _FORMATS for dst in _FORMATS if src != dst}


def _signature(pattern):
    # The operators only flip signs, take magnitudes, or select zero. The four
    # sign classes cover their value and derivative for every finite input.
    # Check the reverse product too: an abs derivative at zero multiplies by
    # +0, whereas ReLU's backward returns +0 regardless of gradient sign.
    signature = []
    classes = (-1.0, -0.0, 0.0, 1.0)
    for value in classes:
        factors = []
        for name in pattern:
            if name == "neg":
                value = -value
                factors.append(-1.0)
            elif name == "abs":
                factors.append(float((value > 0) - (value < 0)))
                value = abs(value)
            elif name == "relu":
                factors.append(1.0 if value > 0 else None)
                value = 0.0 if value < 0 else value
            else:
                raise ValueError("Unsupported unary operator")
        signature.append(value.hex())
        for grad in classes:
            for factor in reversed(factors):
                grad = 0.0 if factor is None else grad * factor
            signature.append(grad.hex())
    return signature


@lru_cache(maxsize=512)
def _retained(pattern):
    if pattern[0] in _CASTS:
        # Strict widening, then one return to the original precision. Every
        # finite FP16 value (including signed zero and the smallest subnormal)
        # is exactly representable in the intervening formats. The reverse
        # cast sequence starts with an FP16 cotangent and is also exact.
        # Exclude BF16: its subnormals can be flushed on FP32 conversion.
        current = "float16"
        for index, op in enumerate(pattern):
            src, dst = _CASTS[op]
            if src != current:
                return None
            if index == len(pattern) - 1:
                return () if dst == "float16" else None
            if _FORMATS.index(dst) <= _FORMATS.index(src):
                return None
            current = dst
    target = _signature(pattern)
    for length in range(len(pattern)):
        for indices in combinations(range(len(pattern)), length):
            if _signature(tuple(pattern[i] for i in indices)) == target:
                return indices
    return None


def _indices(pattern, requested):
    """A Codex proposal may retain a nonminimal but equivalent subsequence."""
    if requested is None:
        return _retained(pattern)
    if len(requested) >= len(pattern):
        return None
    if pattern[0] in _CASTS:
        return _retained(pattern) if not requested else None
    if not all(name in _OPS for name in requested) or _signature(requested) != _signature(pattern):
        return None
    return next((indices for indices in combinations(range(len(pattern)), len(requested))
                 if [pattern[i] for i in indices] == requested), None)


def _design(pattern, requested=None):
    keep = _indices(pattern, requested)
    if keep is None:
        return None
    replacement = [pattern[i] for i in keep]
    key = ",".join(pattern) + "->" + ",".join(replacement)
    prefix = "cast-" if pattern[0] in _CASTS else "unary-"
    return dict(id=prefix + hashlib.sha256(key.encode("ascii")).hexdigest()[:16],
                pattern=list(pattern), replacement=replacement)


def validate_rule(rule, *, allow_unsigned=False):
    """Prove the rewrite and derive its content ID, even for Agent-written rules."""
    pattern = rule.get("pattern") if isinstance(rule, dict) else None
    if (not isinstance(pattern, list) or not 2 <= len(pattern) <= _MAX_CHAIN
            or not all(isinstance(op, str) for op in pattern)
            or not (all(op in _OPS for op in pattern) or all(op in _CASTS for op in pattern))):
        raise ValueError("Invalid operator pattern")
    replacement = rule.get("replacement")
    if not isinstance(replacement, list) or not all(isinstance(op, str) for op in replacement):
        raise ValueError("Invalid replacement")
    canonical = _design(tuple(pattern), replacement)
    if canonical is None or (canonical != rule and not (allow_unsigned and set(rule) == {"pattern", "replacement"})):
        raise ValueError("Unproven or noncanonical rewrite")
    return canonical


def _layout(node):
    import torch
    from torch._subclasses.fake_tensor import FakeTensor

    value = node.meta.get("val")
    if (not (type(value) is FakeTensor or (type(value) is torch.Tensor and value.is_meta))
            or value.layout != torch.strided or value.is_nested or value.is_quantized
            or value.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or value.is_conj() or value.is_neg()):
        return None
    shape, stride = tuple(value.shape), value.stride()
    if (not all(type(n) is int and n > 0 for n in (*shape, *stride))
            or type(value.storage_offset()) is not int or value.storage_offset() != 0
            or not value.is_contiguous()):
        return None
    return shape, stride, value.dtype, value.device, value.requires_grad


def _unary_chains(gm):
    """Only adjacent, single-use, non-aliasing sites in one phase can shrink."""
    import torch

    unary = {getattr(torch.ops.aten, name).default: name for name in _OPS}

    def op(node):
        if (node.op == "call_function" and len(node.args) == 1 and not node.kwargs
                and type(node.target) is torch._ops.OpOverload and _pure(node)):
            return unary.get(node.target)
        return None

    for start in gm.graph.nodes:
        if not op(start):
            continue
        src = start.args[0]
        if (not isinstance(src, torch.fx.Node) or len(src.users) != 1 or src.target in unary
                or (src.op != "placeholder" and not _pure(src))):
            continue
        nodes = [start]
        while len(nodes) <= _MAX_CHAIN and op(nodes[-1].next) and nodes[-1].next.args[0] is nodes[-1]:
            nodes.append(nodes[-1].next)
        consumer = nodes[-1].next
        if (not 2 <= len(nodes) <= _MAX_CHAIN or not _pure(consumer)
                or any(set(n.users) != {n.next} for n in nodes)):
            continue
        if any(_phase(n) != _phase(src) or n.meta.get("comm_type")
               or n.meta.get("fsdp_bucket_id") is not None or n.meta.get("fsdp_compute_dtype") is not None
               for n in (src, *nodes, consumer)):
            continue
        layout = _layout(src)
        if layout is None or any(_layout(n) != layout for n in nodes):
            continue
        yield tuple(op(n) for n in nodes), nodes


def _cast_chains(gm):
    """Prove a private forward-only dtype round trip before bypassing copies."""
    import torch

    cast = torch.ops.aten._to_copy.default
    names = {torch.float16: "float16", torch.float32: "float32", torch.float64: "float64"}
    for start in gm.graph.nodes:
        if start.target is not cast or len(start.args) != 1:
            continue
        src = start.args[0]
        if (not isinstance(src, torch.fx.Node) or src.target is cast or len(src.users) != 1
                or (src.op != "placeholder" and not _pure(src))):
            continue
        original = _layout(src)
        if original is None or original[2] != torch.float16:
            continue
        nodes, pattern = [], []
        prev, dtype, node = src, original[2], start
        while node.target is cast and len(nodes) < len(_FORMATS):
            if (not _pure(node) or node.args != (prev,) or set(node.kwargs) != {"dtype"}
                    or set(node.users) != {node.next}):
                break
            target = node.kwargs["dtype"]
            if (target not in names or target == dtype
                    or _layout(node) != (*original[:2], target, *original[3:])):
                break
            nodes.append(node)
            pattern.append(f"cast:{names[dtype]}>{names[target]}")
            prev, dtype, node = node, target, node.next
        if (node.target is cast or len(nodes) < 2 or not _pure(node)
                or any(any(_phase(n)) or n.meta.get("comm_type")
                       or n.meta.get("fsdp_compute_dtype") is not None or n.meta.get("fsdp_bucket_id") is not None
                       for n in (src, *nodes, node))):
            continue
        yield tuple(pattern), nodes


def _chains(gm):
    return chain(_unary_chains(gm), _cast_chains(gm))


def _rank(gm, profile):
    weights = Counter()
    for row in profile["ops"]:
        name = row["name"].lower().removeprefix("aten::").removeprefix("aten.").removesuffix(".default")
        if name == "_to_copy":
            name = "cast"
        weight = float(row.get("share", row.get("us", 0)))
        if name in (*_OPS, "cast") and math.isfinite(weight) and weight > 0:
            weights[name] += weight
    scores, sites = Counter(), []
    for pattern, nodes in _chains(gm):
        rule = _design(pattern)
        if rule is None:
            continue
        operations = tuple(name.partition(":")[0] for name in pattern)
        removed = Counter(operations) - Counter(rule["replacement"])
        matched = sorted(set(removed) & weights.keys())
        if len(sites) < 64:
            sites.append(dict(id=rule["id"], pattern=list(pattern), matched_ops=matched,
                              first=nodes[0].name[:96], last=nodes[-1].name[:96],
                              backward=_phase(nodes[0])[0], recomputed=_phase(nodes[0])[1]))
        # CPU self-times on the tiny fixture are noisy. Use the measured op
        # inventory for eligibility and removed call counts for reproducible order.
        if matched:
            if profile.get("source") == "torch_cpu":
                scores[pattern] += sum(removed[name] for name in matched)
            else:
                scores[pattern] += sum(weights[name] * removed[name] / operations.count(name) for name in matched)
    return [_design(pattern) for pattern, _ in scores.most_common(64)], sites


def synthesize(gm, profile):
    """Enumerate only proved rules that can remove work seen in this profile."""
    return _rank(gm, profile)[0]


def apply(gm, rules):
    """Apply a sequence to a fresh joint graph, recording exact engagement per rule."""
    if not isinstance(rules, list) or len(rules) > 64:
        raise ValueError("Expected a list of at most 64 rules")
    rules = [validate_rule(r) for r in rules]
    if len({r["id"] for r in rules}) != len(rules):
        raise ValueError("Duplicate rule")
    before = _fingerprint(gm)
    hits = []
    for rule in rules:
        hits.append(0)
        target = tuple(rule["pattern"])
        keep = _indices(target, rule["replacement"])
        for pattern, nodes in list(_chains(gm)):
            if pattern != target:
                continue
            for index in reversed(range(len(nodes))):
                if index not in keep:
                    node = nodes[index]
                    node.replace_all_uses_with(node.args[0])
                    gm.graph.erase_node(node)
            hits[-1] += 1
        gm.graph.lint()
    if any(hits):
        gm.recompile()
    return dict(before=before, after=_fingerprint(gm), hits=hits)


class SynthesizedPass:
    """GraphPass-compatible hook for an uncaptured FX graph."""

    name = "profile_synthesized_rewrite"

    def __init__(self, rules):
        self.rules = deepcopy(rules)
        self.audit = None

    def run(self, graph_module, pass_config, **kwargs):
        self.audit = apply(graph_module, self.rules)
        return graph_module


DEFAULT_GRAPH = {"left": ["neg", "abs", "neg", "abs"], "right": ["relu", "relu", "relu"]}


def validate_graph(graph):
    """Two static, CPU-only feature chains. No imports or expressions in input."""
    if not isinstance(graph, dict) or set(graph) != {"left", "right"}:
        raise ValueError("图描述需要 left 和 right 两条链")
    for ops in graph.values():
        if (not isinstance(ops, list) or not 1 <= len(ops) <= _MAX_CHAIN
                or not all(isinstance(op, str) for op in ops)):
            raise ValueError("每条链需要 1 至 8 个算子")
        if all(op in _OPS for op in ops):
            continue
        if not (all(op in _CASTS for op in ops) and _retained(tuple(ops)) == ()):
            raise ValueError("只支持 neg/abs/relu 链或 FP16 严格升精度再返回的 Cast 链")
    return graph


def _branch(value, ops):
    import torch

    conversions = {"float16": torch.float16, "float32": torch.float32, "float64": torch.float64}
    for op in ops:
        if op in _CASTS:
            value = value.to(dtype=conversions[_CASTS[op][1]])
        else:
            value = {"neg": torch.neg, "abs": torch.abs, "relu": torch.relu}[op](value)
    return value


def _loss(weight, a, b, *, graph):
    x = _branch(a, graph["left"]) * 0.5
    y = _branch(b, graph["right"]) * 0.25
    return ((x + y) * weight).square().mean()


def _joint(weight, a, b, *, graph):
    import torch

    loss = _loss(weight, a, b, graph=graph)
    grad = torch.autograd.grad(loss, weight)[0]
    return loss, grad, weight - grad * 0.01


def _inputs(seed, graph):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    args = [torch.randn((128, 128), generator=generator, device="cpu", dtype=torch.float32)
            for _ in range(3)]
    for arg in args:
        arg[0, :4] = torch.tensor([-0.0, 0.0, -1.0, 1.0], device="cpu")
    for index, key in enumerate(("left", "right"), start=1):
        if graph[key][0] in _CASTS:
            args[index] = args[index].half()
    args[0].requires_grad_(True)
    return tuple(args)


def joint_graph(graph=None):
    """Trace loss, full parameter gradients and one SGD update on CPU."""
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx

    graph = validate_graph(DEFAULT_GRAPH if graph is None else graph)
    with torch.enable_grad():
        traced = make_fx(lambda w, a, b: _joint(w, a, b, graph=graph))
        return traced(*_inputs(1337, graph))


def _verify(gm, graph):
    import torch

    seeds = [1337, 2026]
    for seed in seeds:
        args = _inputs(seed, graph)
        with torch.enable_grad():
            expected = _joint(*args, graph=graph)
        with torch.no_grad():
            actual = gm(*args)
        # The mini trainer differentiates its parameter. Check both activation
        # branches independently, including the VJP through the removed operators.
        with torch.enable_grad():
            features = tuple(x.requires_grad_() for x in args[1:])
            expected += torch.autograd.grad(_loss(*args, graph=graph), features)
            actual += torch.autograd.grad(gm(*args)[0], features)
        for a, b in zip(expected, actual, strict=True):
            if (a.dtype != b.dtype or not torch.isfinite(a).all().item()
                    or not torch.equal(a, b) or not torch.equal(a.signbit(), b.signbit())):
                raise ValueError("FX rewrite changed loss, gradient or update")
    return dict(passed=True, checked_seeds=seeds, loss_equal=True, grad_equal=True,
                input_grad_equal=True, update_equal=True)


def _cpu_profile(gm, graph):
    import torch

    args = _inputs(2026, graph)
    with torch.no_grad():
        for _ in range(2):
            gm(*args)
        with torch.autograd.profiler.profile(use_device=None, use_kineto=False) as prof:
            for _ in range(2):
                gm(*args)
    records = [dict(name=event.key.removeprefix("aten::"), us=float(event.self_cpu_time_total),
                    count=event.count) for event in prof.key_averages()
               if event.key.startswith("aten::") and event.self_cpu_time_total > 0]
    total = sum(row["us"] for row in records)
    if not records or not math.isfinite(total):
        raise ValueError("CPU profiler yielded no usable measurements")
    for row in records:
        row["share"] = row["us"] / total
    records.sort(key=lambda row: (-row["us"], row["name"]))
    return dict(source="torch_cpu", ops=records, steps=2, warmup=2, comm_fraction=None)


def probe(rules, profile=None, *, pipeline=None, graph=None):
    """Execute real CPU checks. Node counts support only synthetic cost modeling."""
    import torch

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        graph = validate_graph(DEFAULT_GRAPH if graph is None else graph)
        gm = joint_graph(graph)
        baseline = sum(n.op == "call_function" for n in gm.graph.nodes)
        audit = (apply if pipeline is None else pipeline)(gm, rules)
        if 0 in audit["hits"]:
            raise ValueError("Candidate did not match the joint graph")
        numerics = _verify(gm, graph)
        measured = _cpu_profile(gm, graph)
        designs, sites = _rank(gm, measured if profile is None else profile)
        units = sum(n.op == "call_function" for n in gm.graph.nodes)
        return dict(designs=designs, audit=audit, work_units=units, baseline_units=baseline,
                    sites=sites, profile=measured, numerics=numerics)
    finally:
        torch.set_num_threads(previous)
