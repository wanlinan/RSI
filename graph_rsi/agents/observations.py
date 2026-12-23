"""Controller-generated observations. No model turn, submission or acceptance decision."""

from graph_rsi.experiment import candidates
from graph_rsi.memory import bank


def _result(row):
    decision = {"failed": "执行失败", "discard": "初筛落选", "keep": "初筛通过",
                "accepted": "复验通过", "rejected": "复验落选"}.get(row.get("decision"), "未记录判决")
    reason = {"numerical_mismatch": "精度超差", "memory_limit": "显存超限",
              "insufficient_gain": "步时收益不足", "no_effect": "未确认相对父版的新增执行效果，计时仅供诊断"}.get(row.get("reason"))
    return decision + ("，" + reason if reason else "")


def _candidate(doc):
    timed = doc.get("timed", {})
    trial = timed.get("candidate", {})
    result = _result(dict(trial, decision=doc["decision"]))
    findings = "自动归档，" + result
    if trial.get("step_ms") is not None:
        findings += f"，候选稳态步时 {trial['step_ms']:.3f} 毫秒"
    if timed.get("parent", {}).get("step_ms") is not None:
        findings += f"，历史父版 {timed['parent']['step_ms']:.3f} 毫秒"
    cross = doc.get("cross_rank", {})
    delta = cross.get("delta", {}).get("slowest_stage_us")
    shift = (f"共同采样步的最慢卡阶段平均变化 {delta / 1000:+.3f} 毫秒"
             if delta is not None else "缺少可比较的最慢卡阶段数据")
    # Preserve eligible revision references. Only verification can change the incumbent.
    route = {"keep": "promote", "discard": "refine"}.get(doc["decision"])
    if trial.get("reason") != "insufficient_gain" and route == "refine":
        route = None
    return dict(findings=findings, bottleneck_shift=shift, degradation=result,
                counterevidence="历史步时与采样差异均不能证明同期收益",
                next_test="初筛通过仅表示可进入双组复验" if route == "promote" else "尚未确定下一项实验",
                falsifier="整网精度、显存或双组复验任一不合格即无法晋级",
                recommendation=route if route in candidates.options(doc) else "insufficient")


def _lesson(view):
    event = view["receipt"]
    claim = _result(event)
    windows = event.get("windows", [])
    if windows and all(w.get("gain") is not None for w in windows):
        claim += "，各组步时降幅为 " + "、".join(f"{w['gain']:+.3%}" for w in windows)
    elif event.get("step_ms") is not None:
        claim += f"，稳态步时 {event['step_ms']:.3f} 毫秒"
    trace = view.get("first_mismatch_by_rank") or [event.get("mismatch")]
    if trace[0]:
        row = min(trace, key=lambda r: (r["step"], r["rank"]))
        field = {"sample": "抽样参数", "grad_norm": "梯度范数", "loss": "损失"}.get(row["field"], "数值")
        claim += (f"，回执中最早超差为第 {row['step']} 步第 {row['rank']} 卡{field}，"
                  f"误差 {row['absolute_error']:.6g}，容差 {row['tolerance']:.6g}")
    diagnostic = event.get("accuracy_diagnostic", {})
    if diagnostic.get("observed_ms") is not None:
        claim += f"，诊断步时 {diagnostic['observed_ms']:.3f} 毫秒，不计收益"
    mechanism = view.get("hypothesis", {}).get("mechanism")
    note = dict(trigger="自动归档整网" + ("复验" if event["stage"] == "verify" else "初筛") + "回执",
                mechanism="候选假设为" + mechanism if mechanism else "未记录机制",
                claim=claim, limits="仅记录本次实测，未作因果归因")
    try:
        bank._check(dict(trial_id=event["id"], **note))
    except ValueError:
        # Hypotheses can include code or source paths that do not belong in memory.
        note["mechanism"] = "候选假设见原始实验记录"
        bank._check(dict(trial_id=event["id"], **note))
    return note


def summarize(view):
    """Return only the legacy record fields. The caller binds the actual context and event IDs."""
    task = view["task"]
    if task == "diagnose":
        parent = "原图" if view.get("parent") == "" else "父版"
        target = f"稳态步时降幅门槛为 {view['min_gain']:.3%}，" if view.get("min_gain") else ""
        return dict(findings=f"自动归档当前{parent}采样，未作瓶颈归因",
                    opportunities="尚未确定优化方向", risks="采样无法替代无采样整网计时",
                    falsifier=target + "以同一父版的正式验收回执为准")
    if task in ("candidate", "diagnose_candidate"):
        return _candidate(view["evidence"])
    if task == "reflect":
        return _lesson(view)
    raise ValueError("Only observation tasks can be summarized")
