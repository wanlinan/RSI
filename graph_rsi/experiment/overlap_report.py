"""Summarize local immutable NPU receipts without calling an agent or a device."""
from __future__ import annotations

import argparse
from pathlib import Path

from graph_rsi.experiment import scheduler as npu_continuous
from graph_rsi.experiment.records import load
from graph_rsi.experiment import candidate_evidence, candidate_review


def _num(value, scale=1, places=3, sign=""):
    if type(value) not in (int, float):
        return "—"
    return f"{value * scale:{sign}.{places}f}"


def _pair(tools, state, trial):
    key = trial["id"]
    if key not in state.get("candidate_reads", {}):
        return None
    frozen = candidate_review._document(tools, state, trial)
    # Recompute from the original rank-step captures, never from a later incumbent.
    doc = candidate_evidence.build(tools, state, key, frozen)
    for metric in ("before", "after", "delta", "steps", "ranks"):
        if doc.get("cross_rank", {}).get(metric) != frozen.get("cross_rank", {}).get(metric):
            raise ValueError("Archived rank-step comparison differs from its snapshots")
    return doc


def _rs(doc):
    rows = (doc.get("target_comparison") or {}).get("phases", [])
    return next((r for r in rows if r["phase"] == "backward" and r["op"] == "reducescatter"), None)


def _memory(m, has_parent):
    memory = m.get("parent_memory" if has_parent else "memory") or {}
    if all(k in memory for k in ("allocated_growth", "reserved_growth")):
        return (f'- 逐卡峰值最大增幅为已分配 {_num(memory["allocated_growth"], 100, 2, "+")}%，'
                f'预留 {_num(memory["reserved_growth"], 100, 2, "+")}%。')
    rows = m.get("pressure", {}).get("by_rank", [])
    control = "vs_parent" if has_parent else "vs_original"
    changes = []
    for label, key in (("已分配", "allocated_delta_mib"), ("预留", "reserved_delta_mib")):
        deltas = [((r.get(control) or {}).get(key), r["rank"]) for r in rows]
        if deltas and all(type(v) in (float, int) for v, _ in deltas):
            delta, rank = max(deltas)
            changes.append(f"{label} {delta:+.2f} MiB（卡 {rank}）")
    return "- 相对父版逐卡峰值最大变化为" + "、".join(changes) + "。" if changes else "- 未获得配对显存峰值。"


def _profile(lines, doc):
    c = doc["cross_rank"]
    a, b, d = (c[k] for k in ("before", "after", "delta"))
    n = len(c["ranks"])
    per_step = "，".join(f'第 {r["step"]} 步 {_num(r["delta"]["overlap_pp"], sign="+")} 个百分点'
                        for r in c["by_step"])
    lines.append(f'- {n} 卡共同采样，掩盖率变化为{per_step}。')
    lines.append(f'- 每卡每步重叠时间 {_num(a["mean_overlap_us"], .001)} → {_num(b["mean_overlap_us"], .001)} ms，'
                 f'未掩盖通信变化 {_num(d["mean_exposed_us"], .001, sign="+")} ms。')
    if d.get("slowest_comm_with_compute_us") is not None:
        lines.append(f'- 各步最慢卡的通信工作与计算交集变化 '
                     f'{_num(d["slowest_comm_with_compute_us"], .001, sign="+")} ms。')
    rs = _rs(doc)
    if rs and rs.get("total_ms") and rs.get("exposed_ms"):
        total, bare = rs["total_ms"], rs["exposed_ms"]
        if min(total["before"], total["after"]) > 0:
            shares = [_num(1 - bare[k] / total[k], 100, 2) for k in ("before", "after")]
            lines.append(f'- 图内反向 FSDP ReduceScatter 掩盖率 {shares[0]}% → {shares[1]}%，'
                         f'总时长 {_num(total["before"])} → {_num(total["after"])} ms，'
                         f'未掩盖 {_num(bare["before"])} → {_num(bare["after"])} ms。')
    target = doc.get("target_comparison") or {}
    if target.get("available"):
        timing = target["exposed_ms"]
        suffix = "，同尺寸可能有歧义" if target["ambiguous_size"] else ""
        lines.append(f'- 按序列匹配的目标族 `{target["family"]}` 未掩盖 '
                     f'{_num(timing["before"])} → {_num(timing["after"])} ms{suffix}。')
        balance = target.get("family_delta_ms", {})
        for name, label in (("lower", "减少"), ("higher", "增加")):
            if balance.get(name):
                top = balance[name][0]
                lines.append(f'- 同阶段可区分的参数族中，未掩盖时间{label}最多的是 '
                             f'`{top["family"]}`，变化 {_num(top["exposed_ms"], sign="+")} ms。')
    if any("direction_varies" in signal for signal in c["signals"]):
        lines.append("- 各步暴露时间、等待或慢卡耗时的变化方向有分歧。")


def _joint(check, cross):
    """A profile is diagnostic evidence, not a performance verification window."""
    if not check or check.get("decision") != "accepted":
        return "未同时达标，训练性能尚未通过复验"
    delta = cross.get("delta") or {}
    if not (cross.get("available") and cross.get("complete") and
            type(delta.get("overlap_pp")) in (int, float)):
        return "训练性能通过复验，缺少完整配对采样"
    if delta["overlap_pp"] <= 0:
        return "训练性能通过复验，掩盖率未提高"
    steps = cross.get("by_step") or []
    consistent = len(steps) >= 2 and all(row["delta"]["overlap_pp"] > 0 for row in steps)
    return ("训练性能通过复验，采样掩盖率提高" +
            ("，各采样步方向一致" if consistent else "，未确认逐步一致性"))


def render(tools, state):
    events = state["events"]
    trials = [e for e in events if e["stage"] == "preflight" and not e.get("restore")]
    winner = npu_continuous.winner(events)
    best = winner["id"] if winner else "原图"
    verified = {e["sha256"]: e for e in events if e["stage"] == "verify"}
    prefix = "已结束" if state["closed"] else "进行中"
    lines = ["# 通信计算重叠实验", "", f'{prefix}，提交 {len(trials)} 个新候选。当前保留版本为 {best}。', ""]
    for e in events:
        if e["stage"] == "baseline" or e.get("restore"):
            label = "原图" if e["stage"] == "baseline" else "继承版本重测"
            lines.append(f'- {label} {e["id"]}，稳态步时 {_num(e["metrics"].get("step_ms"))} ms。')
    lines += ["", "各行独立对照提交时的父版。前两列掩盖率按共同卡步的重叠时间之和除以通信时间之和计算。"
              "步时与显存来自无采样初筛，只有正式复验通过才能晋级。", "",
              "| 候选 | 父版掩盖率 % | 候选掩盖率 % | 增量（百分点） | 未掩盖 ms | 步时 ms | 步时缩短 % | 结果 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    details = []
    for trial in trials:
        key, m = trial["id"], trial["metrics"]
        doc = _pair(tools, state, trial)
        cross = (doc or {}).get("cross_rank", {})
        paired = cross.get("available") and cross.get("complete")
        a, b, d = (cross[k] if paired else {} for k in ("before", "after", "delta"))
        check = verified.get(trial["sha256"])
        result = {"accepted": "复验通过", "rejected": "复验未通过"}.get(check["decision"], "复验失败") if check else {
            "keep": "待复验", "discard": "初筛未通过"}.get(trial["decision"], "实验失败")
        lines.append(f'| {key} | {_num(a.get("overlap_pct"), places=4)} | {_num(b.get("overlap_pct"), places=4)} '
                     f'| {_num(d.get("overlap_pp"), places=4, sign="+")} | {_num(b.get("mean_exposed_us"), .001)} '
                     f'| {_num(m.get("step_ms"))} | {_num(m.get("gain"), 100, sign="+")} | {result} |')
        details.extend(["", f'## {key} · {trial["direction"]}', ""])
        details.append("- 相对提交时父版，" + _joint(check, cross) + "。")
        hypothesis = trial["hypothesis"]
        origin = hypothesis.get("origin", {})
        if origin.get("mode") == "hyperparallel":
            details.append(f'- 直接调用 HyperParallel 上游 `{origin["module"]}.{origin["name"]}`。')
        elif origin.get("mode") == "authored":
            details.append("- Agent 独立提交 FX 源码。")
        if hypothesis.get("citations"):
            references = dict.fromkeys(f'`{r["path"]}:{r["line"]}`' for r in hypothesis["citations"])
            details.append("- 已核对上游源码 " + "、".join(references) + "。")
        if hypothesis.get("authorship"):
            details.append(f'- [角色审查与源码摘要](authorship-{trial["sha256"]}.json) · [实际提交的完整链]({key}.py)')
        ref = hypothesis.get("revision_of")
        if ref:
            details.append(f"- 基于 {ref} 的反馈修订，对照本轮提交时的父版。")
        if m.get("reason"):
            details.append(f'- 初筛原因 `{m["reason"]}`。')
        details.append(_memory(m, bool(trial["parent"])))
        if paired:
            details.append(f'- 父版采样 {doc["reference_id"]}，父版步时 '
                           f'{_num(doc["timed"]["parent"].get("step_ms"))} ms。')
            _profile(details, doc)
        else:
            details.append("- 缺少完整配对的 Prof，跳过掩盖率判断。")
        if check:
            if check["metrics"].get("performance_metric") == "steady_step_ms":
                details.append("- 性能只比较稳态步时。含编译的全程耗时仅供诊断。")
            for i, w in enumerate(check["metrics"].get("windows", []), 1):
                details.append(f'- ABBA 第 {i} 组稳态缩短 {_num(w.get("gain"), 100, sign="+")}%，'
                               f'全程缩短 {_num(w.get("total_gain"), 100, sign="+")}%，'
                               f'未满足项 `{", ".join(w.get("reasons", [])) or "无"}`。')
    return "\n".join(lines + details + ["", "采样只用于诊断。不同通信可能同时发生，局部时间不能直接相加。", ""])


def write(tools, state):
    text = render(tools, state)
    path = tools.out / "overlap-report.md"
    if path.is_symlink():
        raise ValueError("Indirect report path")
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=tools.out, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(text)
            f.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def export(tools, state):
    """A derived view must not turn a sealed experiment into an interrupted run."""
    import sys
    try:
        write(tools, state)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        print(f"实验已归档，但未能导出 overlap-report.md（{exc}）。可用 overlap_report 命令重试。", file=sys.stderr)


def main():
    from graph_rsi.experiment.session import DeviceTools
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    tools = DeviceTools(parser.parse_args().out.resolve())
    state = load(tools.path)
    if not tools.spec.get("candidate_analysis"):
        parser.error("Expected a campaign with candidate profiling enabled")
    tools._check_archive(state)
    print(write(tools, state))


if __name__ == "__main__":
    main()
