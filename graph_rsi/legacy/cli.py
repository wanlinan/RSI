"""Compatibility commands for rule-based and file-protocol campaigns."""
import math
from pathlib import Path

from graph_rsi.backends.npu.ascend import Ascend
from graph_rsi.backends.simulation.demo import Demo
from graph_rsi.legacy.campaign import Campaign
from graph_rsi.experiment.records import load, save, source_hashes
from graph_rsi.tools.profiler.profile import analyze
from graph_rsi.experiment.contract import DEFAULT


def recheck_config(decision):
    cfg = DEFAULT.copy()
    limits = decision.get("limits")
    for name in ("memory_mib", "memory_slack", "min_gain"):
        val = limits.get(name) if isinstance(limits, dict) else None
        if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
            raise ValueError("历史方案缺少有效的验收门槛")
        cfg[name] = (max if name == "min_gain" else min)(val, cfg[name])
    if cfg["min_gain"] >= 1:
        raise ValueError("历史最低收益必须小于 1")
    return cfg


def arguments(sub):
    for name, help_text in (("inspect", "分析单卡 Ascend CSV"), ("cpu", "在真实 CPU FX 示例图上验证改写"),
                            ("demo", "模拟八卡实验，验证闭环"), ("check", "检查八卡环境"),
                            ("agent-init", "创建 Codex 实验，采样并测量两次原图基线"),
                            ("agent-step", "验证并执行一份 Codex 提案，更新下一轮上下文"),
                            ("run", "在已分配的八卡上优化 DSV4.1 联合图"),
                            ("verify", "独立复测已验收的真机方案")):
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--out", type=Path, required=True)
        if name not in ("check", "verify", "agent-step"):
            s.add_argument("--prof", type=Path, required=name == "inspect", help="单次单卡 ASCEND_PROFILER_OUTPUT")
        if name in ("run", "check", "verify"):
            s.add_argument("--repo", type=Path, required=True, help="HyperParallel checkout")
        if name == "verify":
            s.add_argument("--decision", type=Path, required=True)
        if name == "cpu":
            s.add_argument("--repeat", type=int, default=24)
            s.add_argument("--example", choices=["reuse", "inverse_transpose"], default="reuse")
        if name in ("agent-init", "agent-step"):
            s.add_argument("--repo", type=Path, help="仅在真机实验中指定 HyperParallel 仓库，省略时为离线模拟")
        if name == "agent-step":
            s.add_argument("--proposal", required=True, type=Path, help="包含本次 context_id 的 JSON 提案")
        if name == "agent-init":
            s.add_argument("--max-rounds", type=int, default=3, help="候选总数，不含初始化")
            s.add_argument("--experience", type=Path, help="旧 Agent 实验目录，只参考已记录的经验")
        if name in ("demo", "agent-init"):
            s.add_argument("--scenario", choices=["normal", "memory", "quality", "noop", "flat", "regression", "transpose"],
                           default="normal" if name == "demo" else None)
        if name in ("run", "demo"):
            s.add_argument("--cycles", type=int, default=2 if name == "demo" else 1)
            s.add_argument("--fixed", action="store_true", help="禁用反馈和跨轮记忆，使用固定次序")
            s.add_argument("--candidates", default=DEFAULT["candidates"], type=int, help="每轮初筛数量")
        if name in ("run", "demo", "agent-init"):
            for k in ("memory_slack", "memory_mib", "min_gain", "timeout_s", "budget_s"):
                s.add_argument("--" + k.replace("_", "-"), default=DEFAULT[k], type=type(DEFAULT[k]),
                               help=f"默认 {DEFAULT[k]}")


def execute(args, p):
    out = args.out.resolve()
    prof = analyze(args.prof) if getattr(args, "prof", None) else None
    if args.cmd in ("agent-init", "agent-step"):
        from graph_rsi.backends.simulation.protocol import initialize, step
        return initialize(args, out, DEFAULT, prof) if args.cmd == "agent-init" else step(args, out, DEFAULT)
    if args.cmd == "inspect":
        out.mkdir(parents=True, exist_ok=True)
        save(out / "inspection.json", prof)
        comm = prof["comm_fraction"]
        print("未覆盖通信占步时", f"{comm:.2%}" if comm is not None else "缺少步时表")
        for op in prof["ops"][:10]:
            print(f"{op['name']:<28} {op['share']:>8.2%}  {op['count']} 次")
        return 0
    if args.cmd == "cpu":
        from graph_rsi.legacy.cpu import benchmark
        r = benchmark(out, prof, args.repeat, example=args.example)
        print(r["scope"])
        print(f"{r['rule']} 命中 {r['hits']} 处，{r['baseline_ms']:.3f} → {r['candidate_ms']:.3f} ms，"
              f"降幅 {r['gain']:.2%}。损失与完整梯度一致。")
        return 0
    if args.cmd == "check":
        Ascend(args.repo, out, DEFAULT).check(DEFAULT["timeout_s"])
        print("八卡环境检查通过")
        return 0
    if args.cmd == "verify":
        from graph_rsi.legacy.policy import validate_spec
        old = load(args.decision)
        if not isinstance(old, dict) or old.get("simulation") is not False or old.get("status") != "accepted":
            raise ValueError("只允许复测已验收的真机方案")
        if "source" in old and old["source"] != source_hashes():
            raise ValueError("复测需使用原实验版本的代码和 Pass")
        spec = old.get("spec")
        validate_spec(spec)
        cfg = recheck_config(old)
        campaign = Campaign(Ascend(args.repo, out, cfg), out, cfg)
        return 0 if campaign.run(1, replay=spec)["status"] == "accepted" else 2
    cfg = {k: getattr(args, k, v) for k, v in DEFAULT.items()}
    if (not all(math.isfinite(v) and v >= 0 for v in cfg.values()) or args.cycles < 1
            or min(args.candidates, args.timeout_s, args.budget_s) < 1 or args.min_gain >= 1):
        p.error("预算、轮次和候选数须为正数，门槛为非负有限数，min-gain 小于 1")
    system = Demo(cfg, args.scenario) if args.cmd == "demo" else Ascend(args.repo, out, cfg)
    decision = Campaign(system, out, cfg, args.fixed, prof).run(args.cycles)
    return 2 if decision["status"] == "stopped" else 0
