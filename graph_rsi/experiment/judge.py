"""Independent acceptance checks for measurements from a static training graph."""
from __future__ import annotations

import math
import re
from statistics import median

# The campaign supplies its gain threshold separately. Retain the original
# serialized policy for replaying completed measurements, never for new runs.
LEGACY_CONTRACT = dict(world_size=8, tp_size=2, steps=30, warmup=8, atol=1e-5, rtol=1e-4,
                       memory_slack=.03, memory_mib=1024., min_gain=.02)
DEFAULT = dict(LEGACY_CONTRACT, memory_slack=.10, memory_mib=None)


DSV41_PARALLELISM = {
    "accelerator": {"tp_size": DEFAULT["tp_size"], "ep_size": 2, "pp_size": 1, "cp_size": 1,
                    "sequence_parallel": True},
    "fsdp_config": {"dp_shard_size": 4, "edp_shard_size": 4},
}


def baseline():
    return dict(fsdp_allgather_prefetch=False, fsdp_overlap_grad_reduce=False,
                max_in_flight_gb=0.25, fsdp_bucketing=False,
                aclgraph_mode="off", aclgraph_min_capture_nodes=0, rules=[])


MIB = 1 << 20


class NumericalMismatch(ValueError):
    """First failed quality check. Keep scalar diagnostics separate from logs."""

    def __init__(self, tag, field, delta, limit):
        super().__init__(f"{tag} {field} 超差，绝对误差 {delta:.6g}，容许 {limit:.6g}")
        match = re.fullmatch(r"rank ([0-9]{1,6}) step ([0-9]{1,9})", tag)
        self.detail = None
        if (match and field in ("loss", "grad_norm", "sample")
                and math.isfinite(delta) and math.isfinite(limit)):
            self.detail = dict(rank=int(match[1]), step=int(match[2]), field=field,
                               absolute_error=delta, tolerance=limit)


class MemoryViolation(ValueError):
    """A valid measurement exceeded a memory budget."""

    def __init__(self, message, metrics):
        super().__init__(message)
        self.metrics = metrics


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _nonnegative(obj, key):
    value = obj.get(key)
    _require(_finite(value) and value >= 0, f"{key} 必须是非负有限数")
    return value


def _world_size(contract):
    _require(isinstance(contract, dict), "缺少验收配置")
    size = contract.get("world_size")
    _require(type(size) is int and size > 0, "卡数必须是正整数")
    return size


def _quality(row, ref, errors, atol, rtol, tag):
    tokens, digest = row.get("tokens"), row.get("input_hash")
    _require(type(tokens) is int and 0 < tokens < 2**63 and isinstance(digest, str)
             and re.fullmatch("[0-9a-f]{64}", digest), f"{tag} 有效 token 数或输入摘要无效")
    if ref is not None:
        _require(tokens == ref["tokens"] and digest == ref["input_hash"], f"{tag} 训练输入或 token 数改变")
    for key in errors:
        values = row.get(key) if key == "sample" else [row.get(key)]
        _require(isinstance(values, list) and values and all(map(_finite, values)), f"{tag} {key} 无效")
        if ref is None:
            continue
        expected = ref[key] if key == "sample" else [ref[key]]
        _require(len(expected) == len(values), f"{tag} {key} 抽样长度改变")
        for current, target in zip(values, expected):
            delta = abs(float(current) - float(target))
            limit = float(atol) + float(rtol) * abs(float(target))
            if not (math.isfinite(limit) and delta <= limit):
                raise NumericalMismatch(tag, key, delta, limit)
            errors[key] = max(errors[key], delta)


def _accuracy_trace(ranks, reference, atol, rtol):
    """Replay the failed comparator on completed rows, retaining bounded scalar evidence only."""
    trace = []
    for rank, (actual, expected) in enumerate(zip(ranks, reference, strict=True)):
        if actual.get("rank") != rank or actual.get("sample_names") != expected["sample_names"]:
            continue
        for step, (row, ref) in enumerate(zip(actual["steps"], expected["steps"], strict=True), 1):
            if row.get("step") != step or not ref["step"] == step:
                continue
            for field in ("loss", "grad_norm", "sample"):
                try:
                    _quality(row, ref, {field: 0.}, atol, rtol, f"rank {rank} step {step}")
                except NumericalMismatch as issue:
                    if issue.detail:
                        trace.append(issue.detail)
                except ValueError:
                    continue
    return trace


def _sample_parameter(names, width, index):
    # worker._parameter_sample takes up to four values from each of at most
    # three local shards. A short shard makes subsequent offsets ambiguous.
    if (not isinstance(names, list) or not 1 <= len(names) <= 3
            or not (width == 4 * len(names) or len(names) == 1 and 0 < width < 4)
            or not all(type(name) is str and len(name) <= 128 for name in names)
            or len(set(names)) != len(names)):
        return None
    name = names[index // 4]
    if re.fullmatch(r"(?:model(?:\.(?:[A-Za-z][A-Za-z0-9_]{0,47}|[0-9]{1,6})){1,12}|lm_head)\.(?:weight|bias)", name):
        return name
    return None


def mismatch_summary(rows, reference, contract):
    """First discrepancy per field and rank. Diagnostic only, never a verdict.

    Steps are one-based. sample_index is the zero-based position in the local
    flattened sample, not a global tensor offset. Never include sampled values.
    """
    try:
        size, count = _world_size(contract), contract["steps"]
        if size > 8 or type(count) is not int or not 1 <= count <= 30:
            return {}
        for batch in (rows, reference):
            if not isinstance(batch, list) or len(batch) != size:
                return {}
            for rank, data in enumerate(batch):
                steps = data["steps"]
                if (type(data["rank"]) is not int or data["rank"] != rank or data.get("world_size", size) != size
                        or not isinstance(steps, list) or len(steps) != count
                        or any(type(s["step"]) is not int or s["step"] != i for i, s in enumerate(steps, 1))):
                    return {}
        atol, rtol = _nonnegative(contract, "atol"), _nonnegative(contract, "rtol")
        result = dict(sample=[], loss=[], grad_norm=[])
        for issue in _accuracy_trace(rows, reference, atol, rtol):
            rank, step, field = issue["rank"], issue["step"], issue["field"]
            if result[field] and result[field][-1]["rank"] == rank:
                continue
            item = {key: issue[key] for key in ("rank", "step", "absolute_error", "tolerance")}
            if field == "sample":
                actual, expected = rows[rank]["steps"][step - 1], reference[rank]["steps"][step - 1]
                # Locate the first failing element with the same comparator, even
                # if a later one has a larger absolute error.
                for i, (a, b) in enumerate(zip(actual["sample"], expected["sample"], strict=True)):
                    try:
                        _quality(dict(actual, sample=[a]), dict(expected, sample=[b]), {"sample": 0.}, atol, rtol, "")
                    except NumericalMismatch:
                        item["sample_index"] = i
                        name = _sample_parameter(reference[rank]["sample_names"], len(actual["sample"]), i)
                        if name:
                            item["parameter"] = name
                        break
            result[field].append(item)
        return result if any(result.values()) else {}
    except (KeyError, IndexError, ValueError, TypeError, ArithmeticError, AttributeError):
        return {}  # Missing evidence must not replace the original failure.


def _check_step(row, index, tag):
    _require(isinstance(row, dict) and type(row.get("step")) is int and row["step"] == index,
             f"{tag} 步号不符")
    _require(_finite(row.get("ms")) and row["ms"] > 0, f"{tag} 训练耗时无效")
    _require(all(type(row.get(k)) is int for k in ("peak_bytes", "reserved_bytes"))
             and 0 < row["peak_bytes"] <= row["reserved_bytes"] < 2**63, f"{tag} 显存记录无效")


def evaluate(ranks, spec, contract, reference=None):
    """Validate every update, including warmup. Only steady updates count for throughput.

    Each rank observes local tokens before TP, so replica counts are divided out.
    The supported topology has no pipeline parallelism. The reference can come
    from a different set of graph passes and is itself checked before use.
    """
    size = _world_size(contract)
    count, warmup = contract.get("steps"), contract.get("warmup")
    _require(type(count) is int and type(warmup) is int and 0 <= warmup < count,
             "预热步数必须非负且小于训练步数")
    tp = contract.get("tp_size", 1)
    _require(type(tp) is int and tp > 0 and size % tp == 0, "张量并行度必须整除卡数")
    atol, rtol = _nonnegative(contract, "atol"), _nonnegative(contract, "rtol")
    _require(isinstance(spec, dict) and spec.get("aclgraph_mode") in ("off", "static"), "无效的 ACLGraph 模式")
    mode = spec["aclgraph_mode"]
    _require(isinstance(ranks, list) and len(ranks) == size, "训练结果卡数不符")
    if reference is not None:
        _require(isinstance(reference, list) and len(reference) == size
                 and isinstance(reference[0], dict), "训练参照卡数不符")
        evaluate(reference, reference[0].get("spec"), contract)

    times = [0.0] * count
    tokens, compile_ms = 0, 0.0
    allocated, reserved = [], []
    errors = dict(loss=0.0, grad_norm=0.0, sample=0.0)
    for rank, data in enumerate(ranks):
        label = f"rank {rank}"
        _require(isinstance(data, dict) and type(data.get("rank")) is int and data["rank"] == rank
                 and type(data.get("world_size")) is int and data["world_size"] == size, f"{label} 卡号或卡数不符")
        actual = data.get("spec")
        _require(actual == spec and all(type(actual[k]) is type(v) for k, v in spec.items())
                 and data.get("mode", mode) == mode, f"{label} 实际图配置与计划不符")
        names, rows = data.get("sample_names"), data.get("steps")
        _require(isinstance(names, list) and names and all(isinstance(n, str) and n for n in names),
                 f"{label} 缺少抽样参数名")
        _require(isinstance(rows, list) and len(rows) == count, f"{label} 训练步数不符")
        compile_ms = max(compile_ms, _nonnegative(data, "compile_ms"))
        if reference is not None:
            _require(names == reference[rank]["sample_names"], f"{label} 抽样参数改变")
        peak, cache = 0, 0
        for i, row in enumerate(rows):
            tag = f"{label} step {i + 1}"
            _check_step(row, i + 1, tag)
            times[i] = max(times[i], float(row["ms"]))
            peak = max(peak, row["peak_bytes"])
            cache = max(cache, row["reserved_bytes"])
            _require(all(type(row.get(k)) is int and row[k] >= 0 for k in ("captures", "replays")),
                     f"{tag} 录制或回放次数无效")
            if mode == "off":
                _require(row["captures"] == row["replays"] == 0, f"{tag} 关闭 ACLGraph 时出现录制或回放")
            elif i >= warmup:
                _require(row["replays"] > 0 and row["captures"] == 0, f"{tag} 未稳定回放或发生重新录制")
            ref = reference[rank]["steps"][i] if reference is not None else None
            try:
                _quality(row, ref, errors, atol, rtol, tag)
            except NumericalMismatch as exc:
                if size == 8 and count <= 30 and ref is not None:
                    try:
                        exc.trace = _accuracy_trace(ranks, reference, atol, rtol)
                    except (KeyError, IndexError, ValueError, TypeError, ArithmeticError, AttributeError):
                        pass  # Incomplete later ranks cannot replace the primary rejection.
                raise
            if i >= warmup:
                tokens += row["tokens"]
        allocated.append(peak)
        reserved.append(cache)

    steady = times[warmup:]
    total = sum(times)
    rate = tokens * 1000 / tp / sum(steady)
    _require(math.isfinite(total) and math.isfinite(rate) and rate > 0, "总耗时或吞吐量无效")
    return dict(step_ms=median(steady), total_ms=total, tokens_per_s=rate, compile_ms=compile_ms,
                allocated=allocated, reserved=reserved, max_error=errors)


def memory_check(metrics, baselines, contract):
    """Bound the increase of both per-rank peaks against matching baseline medians."""
    size = _world_size(contract)
    slack = _nonnegative(contract, "memory_slack")
    cap = None if contract.get("memory_mib", 0) is None else _nonnegative(contract, "memory_mib")
    _require(isinstance(baselines, list) and baselines, "缺少显存基线")
    for record in [metrics, *baselines]:
        _require(isinstance(record, dict), "显存记录格式错误")
        for key in ("allocated", "reserved"):
            peaks = record.get(key)
            _require(isinstance(peaks, list) and len(peaks) == size
                     and all(type(v) is int and 0 < v < 2**63 for v in peaks), f"{key} 显存峰值缺失或无效")
        _require(all(a <= b for a, b in zip(record["allocated"], record["reserved"])),
                 "已分配显存峰值大于预留显存峰值")

    result = {"max_extra_mib": 0.0}
    violations = []
    for key in ("allocated", "reserved"):
        growth = []
        for rank, peak in enumerate(metrics[key]):
            base = median(b[key][rank] for b in baselines)
            extra = (peak - base) / MIB
            ratio = (peak - base) / base
            if ratio > slack or (cap is not None and extra > cap):
                violations.append(dict(rank=rank, metric=key, growth=ratio, extra_mib=extra))
            growth.append(ratio)
            result["max_extra_mib"] = max(result["max_extra_mib"], extra)
        result[key + "_growth"] = max(growth)
    if violations:
        first = violations[0]
        limit = f"{slack:.3%}" + (f"、{cap:g} MiB" if cap is not None else "")
        raise MemoryViolation(
            f"rank {first['rank']} {first['metric']} 显存超限，增加 {first['growth']:.3%}、"
            f"{first['extra_mib']:.3f} MiB，上限 {limit}",
            dict(result, violations=violations),
        )
    return result


def _series(rows):
    """Use only rank, step, duration and the two per-step device peak counters."""
    world, count = DEFAULT["world_size"], DEFAULT["steps"]
    if not isinstance(rows, list) or len(rows) != world:
        raise ValueError("Incomplete ranks")
    result = []
    for rank, row in enumerate(rows):
        steps = row["steps"]
        if (type(row["rank"]) is not int or row["rank"] != rank or row.get("world_size", world) != world
                or not isinstance(steps, list) or len(steps) != count):
            raise ValueError("Incomplete rank or step sequence")
        for index, item in enumerate(steps, 1):
            _check_step(item, index, f"rank {rank} step {index}")
            _require(item["ms"] < 1e15, "Invalid step")
        allocated = [s["peak_bytes"] for s in steps]
        reserved = [s["reserved_bytes"] for s in steps]
        times = [s["ms"] for s in steps[DEFAULT["warmup"]:]]
        result.append(dict(allocated=allocated, reserved=reserved, times=times, slowest=0))
    for update in zip(*(r["times"] for r in result)):
        slow = max(update)
        for rank, ms in enumerate(update):
            result[rank]["slowest"] += int(ms == slow)
    return result


def _delta(actual, ref):
    """Do not confuse first differing step, first increase, and peak-to-peak change."""
    values, baseline = actual["reserved"], ref["reserved"]
    extra = [a - b for a, b in zip(values, baseline)]
    peak = max(baseline)
    delta = max(values) - peak
    return dict(allocated_delta_mib=(max(actual["allocated"]) - max(ref["allocated"])) / MIB,
                reserved_delta_mib=delta / MIB,
                reserved_growth_pct=round(100 * delta / peak, 6),
                first_reserved_change_step=next((i for i, d in enumerate(extra, 1) if d), None),
                first_reserved_increase_step=next((i for i, d in enumerate(extra, 1) if d > 0), None),
                first_above_ref_peak_step=next((i for i, v in enumerate(values, 1) if v > peak), None),
                above_ref_peak_steps=sum(v > peak for v in values),
                slowest_steps_delta=actual["slowest"] - ref["slowest"])


def pressure(rows, original, parent):
    """Summarize complete measured preflight records, including memory vetoes.

    The caller authenticates the runs and checks inputs/numerics. Neither the
    presence nor the absence of this optional evidence should affect the gate.
    """
    try:
        current, base = _series(rows), _series(original)
        previous = _series(parent) if parent is not None else None
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return dict(available=False, reason="missing_or_invalid_rank_steps")
    ranks = []
    for rank, data in enumerate(current):
        peak = max(data["reserved"])
        ranks.append(dict(rank=rank, allocated_mib=max(data["allocated"]) / MIB,
                          reserved_mib=peak / MIB, reserved_peak_step=data["reserved"].index(peak) + 1,
                          slowest_steps=data["slowest"], median_ms=round(median(data["times"]), 4),
                          vs_original=_delta(data, base[rank]),
                          vs_parent=_delta(data, previous[rank]) if previous else None))
    def timing(records):
        durations = [max(step["ms"] for step in tick) for tick in
                     zip(*(r["steps"] for r in records), strict=True)]
        warm = DEFAULT["warmup"]
        return dict(first_step_ms=durations[0], warmup_ms=sum(durations[:warm]),
                    steady_total_ms=sum(durations[warm:]), total_ms=sum(durations))

    return dict(available=True, steps=DEFAULT["steps"], warmup=DEFAULT["warmup"],
                timing=dict(candidate=timing(rows), original=timing(original),
                            parent=timing(parent) if previous else None),
                parent_available=previous is not None, by_rank=ranks,
                basis="Same-rank all-step peaks in MiB. Change/increase use matching 1-based steps. "
                      "Above-ref count uses the reference run peak. Median and slowest counts exclude warmup, "
                      "including all tied ranks. No inference of allocation sites or waits.")
