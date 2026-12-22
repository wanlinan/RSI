"""Render the immutable observations alongside the optimizer's decision."""
from __future__ import annotations

import html
import json
from graph_rsi.legacy.policy import traits


def render(decision, rows, profile, cfg):
    sim = decision["simulation"]
    title = "模拟实验，不能推断真机收益" if sim else "昇腾实测"
    lines = [f"# 静态图优化报告 · {title}", ""]
    status = dict(accepted="复测通过", baseline="保留原图", stopped="已停止", aborted="中断")
    lines += [f"**{status[decision['status']]}**　{decision['reason']}", ""]
    if "gain" in decision:
        lines += [f"两组复测中较小的稳态步时降幅为 **{decision['gain']:.2%}**。", ""]
    if "promoted" in decision:
        best = decision["best_round"] or "暂无"
        action = "已更新最佳方案" if decision["promoted"] else "本轮未更新最佳方案"
        lines += [f"{action}，当前最佳轮次为 {best}。"
                  "查看 [Codex 提案](proposal.json) 和 [实验反馈](feedback.json)。", ""]
    lines += [f"逐卡已分配与预留峰值的增幅均须同时满足 ≤ {cfg['memory_slack']:.2%}"
              f" 和 ≤ {cfg['memory_mib']:g} MiB。前 {cfg['warmup']} 步不计入稳态，全部步骤核对数值。", ""]
    if profile and profile.get("source") != "recheck":
        comm = profile["comm_fraction"]
        lines += ["## 性能采样", "", "未被覆盖的通信占步时" + (f" {comm:.2%}。" if comm is not None else "数据缺失。"),
                  "下表分母为计算核总耗时，不能直接当成步时占比。", "",
                  "| 算子 | 次数 | 计算核耗时占比 |", "| --- | ---: | ---: |"]
        for op in profile["ops"][:6]:
            name = html.escape(" ".join(op["name"].split())).replace("|", "&#124;")
            lines.append(f"| {name} | {op['count']} | {op['share']:.2%} |")
    lines += ["", "## 逐次结果", "",
              "| 任务 | 改动 | 步时 ms | 词元/秒 | 已分配 / 预留峰值 GiB | 结论及依据 |",
              "| --- | --- | ---: | ---: | --- | --- |"]
    for row in rows:
        m = row.get("metrics")
        timing = f"{m['step_ms']:.2f} | {m['tokens_per_s']:.0f}" if m else "— | —"
        mem = " / ".join(f"{max(m[k])/2**30:.3f}" for k in ("allocated", "reserved")) if m else "—"
        why = (row.get("reason") or row["why"]).replace("|", " / ").replace("\n", " ")
        tags = " + ".join(traits(row["spec"])) or "原图"
        lines.append(f"| [{row['name']}]({row['name']}/result.json) | {tags} | {timing} | {mem} "
                     f"| {row['status']} · {why} |")
    if decision.get("windows"):
        lines += ["", "## 交错复测", "", f"稳态步时降幅须严格超过 {decision['gate']:.2%}。", ""]
        for n, w in enumerate(decision["windows"], 1):
            lines.append(f"- 第 {n} 组从 {w['base_ms']:.2f} ms 变为 {w['step_ms']:.2f} ms，"
                         f"降幅 {w['gain']:.2%}，累计耗时降幅 {w['total_gain']:.2%}，"
                         f"最大额外显存 {w['max_extra_mib']:.1f} MiB。")
    if decision.get("spec"):
        lines += ["", "## 本轮选择", "", "```json", json.dumps(decision["spec"], indent=2), "```"]
    if decision["status"] not in ("stopped", "aborted"):
        lines += ["", "[改写设计](designs.json) · [下一轮策略](policy-out.json) · [逐次记录](trials.jsonl)"]
    return "\n".join(lines) + "\n"
