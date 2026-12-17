"""Generate data-only FX instructions, then revise the search after each trial."""
from __future__ import annotations

from collections import Counter
import json
import math

from .generated_passes import REGISTRY


def baseline():
    return dict(fsdp_allgather_prefetch=False, fsdp_overlap_grad_reduce=False,
                max_in_flight_gb=0.25, fsdp_bucketing=False,
                aclgraph_mode="off", aclgraph_min_capture_nodes=0, rules=[])


_OPS = {
    "aten.index_select.default": {"gatherv3", "gather", "indexselect"},
    "aten.gather.default": {"gatherelements", "gather"},
    "aten._to_copy.default": {"cast"},
    "aten.div.Tensor": {"div", "realdiv"},
    "aten.mul.Tensor": {"mul"},
    "aten.masked_fill.Scalar": {"maskedfill"},
    "aten.sum.dim_IntList": {"reducesum"},
    "aten.mm.default": {"matmul", "matmulv2", "matmulv3"},
    "aten.bmm.default": {"batchmatmul", "batchmatmulv2", "batchmatmulv3"},
}


def _priority(prof, site):
    if site["kind"] == "sink":
        return prof["comm_fraction"] or 0
    names = _OPS.get(site["op"], set())
    if site["kind"] in REGISTRY:
        names = REGISTRY[site["kind"]].HOTSPOTS
    if site["kind"] == "commute":
        names = names | {"cast"}
    return sum(op["share"] for op in prof["ops"] if op["name"].lower().replace("_", "") in names)


def designs(prof, opportunities):
    """Specialize the target, radius and ordering to this profile and actual FX matches."""
    rules = []
    for site in opportunities:
        weight = _priority(prof, site)
        if weight <= 0 or site["count"] <= 0:
            continue
        limit = {"reuse": 64, "chain": 64, "sink": 32}.get(site["kind"], min(64, site["count"]))
        span = min(limit, max(4, math.ceil(64 * weight)))
        rule = dict(kind=site["kind"], op=site["op"], span=span)
        if site["kind"] == "chain":
            rule["pattern"] = site["pattern"]
        rules.append((weight * (1 + 0.1 * math.log2(site["count"])), rule))
    return [r for _, r in sorted(rules, key=lambda pair: -pair[0])]


def key(spec):
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def validate_spec(spec):
    """Validate persisted suggestions independently of the search policy."""
    defaults = baseline()
    if (not isinstance(spec, dict) or set(spec) != set(defaults)
            or any(type(spec[k]) is not type(v) for k, v in defaults.items())
            or spec["aclgraph_mode"] not in ("off", "static")
            or spec["aclgraph_min_capture_nodes"] not in (0, 32)
            or spec["max_in_flight_gb"] not in (.25, .0625, 0.)
            or not (spec["fsdp_allgather_prefetch"] or spec["fsdp_overlap_grad_reduce"]
                    or spec["fsdp_bucketing"] or spec["aclgraph_mode"] == "static" or spec["rules"])
            or len(spec["rules"]) > 4):
        raise ValueError("搜索方案不在允许的静态图改动范围")
    for rule in spec["rules"]:
        if (not isinstance(rule, dict) or not isinstance(rule.get("op"), str)
                or not isinstance(rule.get("kind"), str)
                or type(rule.get("span")) is not int or not 1 <= rule["span"] <= 64):
            raise ValueError("改写规则的参数不合法")
        kind, op = rule.get("kind"), rule["op"]
        fields = {"kind", "op", "span"}
        if kind == "chain":
            fields.add("pattern")
        if set(rule) != fields:
            raise ValueError("改写规则包含未知字段或缺少字段")
        if ((kind == "sink" and op == "_c10d_functional.wait_tensor.default")
                or (kind == "commute" and op == "aten.index_select.default")
                or (kind == "reuse" and op in _OPS)
                or (kind in REGISTRY and op == REGISTRY[kind].OP)):
            continue
        pattern = rule.get("pattern")
        if (kind != "chain" or op not in _OPS or not isinstance(pattern, list)
                or not 2 <= len(pattern) <= 4 or pattern[-1] != op
                or not all(isinstance(n, str) and n.startswith("aten.") for n in pattern)):
            raise ValueError("未知的改写规则")


def label(rule):
    return rule["kind"] + "/" + " → ".join(rule.get("pattern", [rule["op"]]))


def traits(spec):
    labels = [label(r) for r in spec["rules"]]
    if spec["fsdp_allgather_prefetch"]:
        labels.append("prefetch")
    if spec["fsdp_overlap_grad_reduce"]:
        labels.append("reduce")
    if spec["fsdp_bucketing"]:
        labels.append("bucket")
    if spec["aclgraph_mode"] == "static":
        labels.append("capture")
    return labels


def learn(state, spec, status, gain=0.0):
    """An unsuccessful verification overwrites the attractive screening score."""
    table = state.setdefault("history", {})
    previous = table.get(key(spec), {})
    score = max(-.2, min(.2, gain)) if status == "ok" else -.2
    if previous and status == "ok" and previous["status"] == "ok":
        score = (score + previous["score"]) / 2
    table[key(spec)] = dict(spec=spec, status=status, score=score, n=previous.get("n", 0) + 1)
    if status == "memory":
        state["tight"] = True


def propose(prof, sites, state, tested, best, *, fixed=False):
    """Score edits of the original graph and of the best passing parent.

    Never copy a command or an executable callback from a profile or policy file.
    """
    start = baseline()
    tried = {key(s) for s in tested}
    seen = {} if fixed else state.get("history", {})
    tight = not fixed and state.get("tight", False)
    comm = prof["comm_fraction"] or 0
    choices = {}
    prior = None if fixed else state.get("champion")
    if prior and not tried:
        return prior, "重新验证上轮冠军"
    values = Counter()
    counts = Counter()
    for item in seen.values():
        for tag in traits(item["spec"]):
            values[tag] += item["score"]
            counts[tag] += 1

    def add(spec, why, priority):
        k = key(spec)
        if k in tried or k == key(start):
            return
        old = seen.get(k)
        if old and old["status"] in ("invalid", "memory", "no_effect"):
            return
        tags = traits(spec)
        estimate = sum(values[t] / (1 + counts[t]) for t in tags)
        novelty = sum(counts[t] == 0 for t in tags) / len(tags)
        score = priority + estimate + .08 * novelty - (.12 if old else 0)
        if k not in choices or choices[k][0] < score:
            choices[k] = (score, spec, why)

    generated = designs(prof, sites)
    for rule in generated:
        # Back off on memory pressure. Widen when a narrow match didn't fire.
        prev = [r for r in seen.values() if label(rule) in traits(r["spec"])]
        if any(r["status"] == "no_effect" for r in prev):
            rule["span"] = 32 if rule["kind"] == "sink" else 64
        elif tight and rule["kind"] in ("reuse", "chain"):
            rule["span"] = max(1, rule["span"] // 2)
    patches = []
    for r in generated:
        why = {"sink": "通信未覆盖，等待后移", "reuse": "消除重复计算", "commute": "在更小的张量上转换类型",
               "chain": "按图中发现的算子链合并重复计算"}
        action = why.get(r["kind"], "执行已注册的扩展 " + r["kind"])
        patches.append((dict(rules=[r]), f"{action} {r['op']}，范围 {r['span']}",
                        .18 + _priority(prof, r) * .4))
    caps = (0.0, .0625) if tight else (.25, .0625)
    patches += [
        (dict(fsdp_overlap_grad_reduce=True), "提前启动反向梯度归约", .13 + comm * .25),
        (dict(fsdp_bucketing=True), "合并 FSDP 小通信", .105 + comm * .20),
        (dict(aclgraph_mode="static", aclgraph_min_capture_nodes=32), "只回放较大的安全片段", .12),
        (dict(aclgraph_mode="static"), "回放全部安全片段", .065),
    ]
    for i, cap in enumerate(caps):
        patches.append((dict(fsdp_allgather_prefetch=True, max_in_flight_gb=cap),
                        f"参数预取预算 {cap:g} GiB", .125 + comm * .22 - i * .04))
    parents = [start]
    if not fixed and best and len(traits(best)) < 4:
        parents.append(best)
    for parent in parents:
        extending = parent != start
        for patch, why, priority in patches:
            candidate = {**parent, **patch}
            if "rules" in patch:
                r = patch["rules"][0]
                if label(r) in traits(parent):
                    continue
                candidate["rules"] = parent["rules"] + [r]
            if len(traits(candidate)) == len(traits(parent)):
                continue
            if extending:
                why = "叠加到当前最快合格图，" + why
                priority += .09 if len(tested) % 3 != 2 else -.25
            add(candidate, why, priority)
    if not choices:
        return None
    _, spec, why = max(choices.values(), key=lambda t: t[0])
    return spec, why
