"""Deterministic Responses fixture. Decisions see only the current MCP tool result."""
import json


def decide(role, view):
    if role == "accuracy" and view.get("mode") == "accuracy":
        from graph_rsi.agents.accuracy.fixture import decide as investigate
        return investigate(view)
    if role == "profiler" and view.get("mode") == "investigate":
        from graph_rsi.agents.analysis.fixture import decide as investigate
        return investigate(view)
    if view.get("mode") == "write_pass":
        from graph_rsi.backends.simulation.synthesis import decide_pass
        return decide_pass(role, view)
    if role == "profiler":
        fraction = view["profile"]["comm_fraction"]
        if fraction and fraction > .2:
            return dict(focus="comm", finding=f"模拟通信占比 {fraction:.1%}，优先验证通信重叠。")
        return dict(focus="graph", finding="检查热点和 FX 命中位置交集。")
    if role == "planner":
        previous = view["reflection"]
        focus = previous["next_focus"] if previous else view["diagnosis"]["focus"]
        if focus == "stop" or not view["available"]:
            return dict(developer="stop", reason="没有可安全继续的候选。")
        developer = focus if focus in view["available"] else view["available"][0]
        return dict(developer=developer, reason=(previous or {}).get("lesson") or view["diagnosis"]["finding"])
    if role in ("comm", "memory", "graph"):
        action = next(iter(view["options"]))
        hypotheses = {
            "prefetch": "提前发起 AllGather 以隐藏等待，检查新增驻留显存。",
            "small_prefetch": "限制在途预取至 0.0625 GiB，验证能否保留收益并通过显存门槛。",
            "zero_prefetch": "在途预取上限设置为 0，检查通信重叠收益和显存峰值。",
            "overlap": "提前启动梯度归约，验证关键路径是否缩短。",
            "bucket": "合并通信桶，检查启动开销是否下降。",
            "capture_large": "只回放大图，检查捕获与回放次数。",
            "capture_all": "回放可捕获片段，检查捕获成本和累计耗时。",
        }
        evidence = view["plan"]["reason"]
        if action.startswith("rule_"):
            rule = view["options"][action]["rules"][-1]
            count = sum(s["count"] for s in view["sites"] if s["kind"] == rule["kind"] and s["op"] == rule["op"])
            evidence = f'{rule["kind"]} 在 {rule["op"]} 有 {count} 个可匹配位置。'
        return dict(action=action, evidence=evidence,
                    hypothesis=hypotheses.get(action, "按热点匹配 FX 规则，核对实际命中、数值和步时。"))
    if role == "reviewer":
        if view["tight"] and view["candidate"]["fsdp_allgather_prefetch"] and (
                view["candidate"]["max_in_flight_gb"] > .0625):
            return dict(verdict="reject", reason="已有显存超限记录，候选仍使用较大预取上限。")
        return dict(verdict="approve", reason="只调整已授权的图配置，交由实验框架独立验收。")
    if role == "reflection":
        observed = view["observed"]
        if observed["failure"] == "memory":
            cap = observed["spec"]["max_in_flight_gb"]
            return dict(next_focus="memory" if cap > .0625 else "graph",
                        lesson=f"显存增加 {observed['memory']['max_extra_mib']:.2f} MiB 超限，"
                               f"避免重复使用 {cap:g} GiB 的预取配置。")
        if not observed["promoted"]:
            return dict(next_focus="stop" if observed["failure"] == "invalid" else "graph",
                        lesson="本轮未晋级，保留已确认的父版，切勿采用初筛结果。")
        if observed["spec"]["fsdp_overlap_grad_reduce"]:
            return dict(next_focus="graph", lesson="通信重叠已通过复测，接下来检查 FX 热点。")
        return dict(next_focus="comm", lesson=f"复测步时下降 {observed['confirmed_gain']:.2%}，在此父版上评估通信重叠。")
    raise ValueError("未注册角色")


class Offline:
    model = "offline-fixture"

    def request(self, body):
        name = body["tool_choice"]["name"]
        stage, role = name.split("_", 1)
        args = {} if stage == "read" else decide(role, json.loads(body["input"][-1]["output"]))
        return dict(status="completed", output=[dict(
            type="function_call", name=name, call_id="mock_" + name, arguments=json.dumps(args))])
