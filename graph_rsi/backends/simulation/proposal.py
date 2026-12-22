"""Accept a data-only change to one measured parent, never code or launch options."""
from __future__ import annotations

import json

from graph_rsi.legacy.policy import baseline, key, label, traits, validate_spec


def _unique(pairs):
    fields = dict(pairs)
    if len(pairs) != len(fields):
        raise ValueError("提案中有重复字段")
    return fields


def read_proposal(path):
    with path.open("rb") as f:
        payload = f.read(16385)
    if len(payload) > 16384:
        raise ValueError("提案不能超过 16 KiB")
    try:
        return json.loads(payload.decode("utf-8-sig"), object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("提案嵌套过深") from exc


def resolve(plan, context, history):
    required = {"context_id", "evidence", "hypothesis", "parent", "changes"}
    if not isinstance(plan, dict) or set(plan) not in (required, required | {"reflection"}):
        raise ValueError("提案必须只包含 context_id、evidence、hypothesis、parent、changes 和可选的 reflection")
    if plan["context_id"] != context["context_id"]:
        raise ValueError("提案对应的上下文已过期或属于其他实验，请重新读取 context.json")
    for name in ("evidence", "hypothesis", "reflection"):
        if name not in plan:
            continue
        value = plan[name]
        if (not isinstance(value, str) or not value.strip() or len(value) > 600
                or not value.isprintable()):
            raise ValueError(f"{name} 需要 1 至 600 个可打印字符")
    if plan["parent"] not in ("baseline", "best"):
        raise ValueError("parent 只能是 baseline 或 best")
    parent = baseline() if plan["parent"] == "baseline" else context["best"]
    if parent is None:
        raise ValueError("目前没有通过验收的 best")
    patch = plan["changes"]
    if not isinstance(patch, dict) or not patch or set(patch) - set(baseline()):
        raise ValueError("changes 只允许非空的图配置改动")
    spec = {**parent, **patch}
    cap = spec["max_in_flight_gb"]
    if type(cap) is int and cap == 0:
        spec["max_in_flight_gb"] = 0.0
    validate_spec(spec)
    if (not spec["fsdp_allgather_prefetch"] and spec["max_in_flight_gb"] != .25
            or spec["aclgraph_mode"] == "off" and spec["aclgraph_min_capture_nodes"] != 0):
        raise ValueError("未开启的优化不能调整相关参数，请恢复默认值")
    tags = traits(spec)
    if len(tags) > 4 or len(set(tags)) != len(tags):
        raise ValueError("每次最多组合 4 个互不重复的优化")
    supported = {label(site) for site in context["sites"]}
    if any(rule not in parent["rules"] and label(rule) not in supported for rule in spec["rules"]):
        raise ValueError("缺少当前 FX 图的匹配证据，请先检查 sites 或为新 Pass 重新建立基线")
    if spec == parent or any(key(item["spec"]) == key(spec) for item in history):
        raise ValueError("重复实验或没有实际配置变更")
    return spec
