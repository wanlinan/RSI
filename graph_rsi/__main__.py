"""Entry points for profile inspection, replayable experiments and training."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

from .ascend import Ascend
from .demo import Demo, example_profile
from .loop import Campaign, load, save
from .profile import analyze


DEFAULT = dict(world_size=8, tp_size=2, steps=30, warmup=8, atol=1e-5, rtol=1e-4,
               memory_slack=.03, memory_mib=1024., min_gain=.02, candidates=8,
               timeout_s=1800, budget_s=14400)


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


def cli(argv=None):
    p = argparse.ArgumentParser(description="HyperParallel 静态图实验与基于 prof 的 FX 改写")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, help_text in (("inspect", "分析单卡 Ascend CSV"), ("cpu", "在真实 CPU FX 示例图上验证改写"),
                            ("demo", "模拟八卡实验，验证闭环"), ("check", "检查八卡环境"),
                            ("run", "在已分配的八卡上优化 DSV4.1 联合图"),
                            ("verify", "独立复测已验收的真机方案")):
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--out", type=Path, required=True)
        if name not in ("check", "verify"):
            s.add_argument("--prof", type=Path, required=name == "inspect", help="单次单卡 ASCEND_PROFILER_OUTPUT")
        if name in ("run", "check", "verify"):
            s.add_argument("--repo", type=Path, required=True, help="HyperParallel checkout")
        if name == "verify":
            s.add_argument("--decision", type=Path, required=True)
        if name == "cpu":
            s.add_argument("--repeat", type=int, default=24)
        if name == "demo":
            s.add_argument("--scenario", choices=["normal", "memory", "quality", "noop", "flat", "regression"],
                           default="normal")
        if name in ("run", "demo"):
            s.add_argument("--cycles", type=int, default=2 if name == "demo" else 1)
            s.add_argument("--fixed", action="store_true", help="禁用反馈和跨轮记忆，使用固定次序")
            for k in ("candidates", "memory_slack", "memory_mib", "min_gain", "timeout_s", "budget_s"):
                s.add_argument("--" + k.replace("_", "-"), default=DEFAULT[k], type=type(DEFAULT[k]),
                               help=f"默认 {DEFAULT[k]}")
    args = p.parse_args(argv)
    out = args.out.resolve()
    prof = analyze(args.prof) if getattr(args, "prof", None) else None
    if args.cmd == "inspect":
        out.mkdir(parents=True, exist_ok=True)
        save(out / "inspection.json", prof)
        comm = prof["comm_fraction"]
        print("未覆盖通信占步时", f"{comm:.2%}" if comm is not None else "缺少步时表")
        for op in prof["ops"][:10]:
            print(f"{op['name']:<28} {op['share']:>8.2%}  {op['count']} 次")
        return 0
    if args.cmd == "cpu":
        from .cpu import benchmark
        r = benchmark(out, prof or example_profile(), args.repeat)
        print(r["scope"])
        print(f"{r['rule']} 命中 {r['hits']} 处，{r['baseline_ms']:.3f} → {r['candidate_ms']:.3f} ms，"
              f"降幅 {r['gain']:.2%}。损失与完整梯度一致。")
        return 0
    if args.cmd == "check":
        Ascend(args.repo, out, DEFAULT).check(DEFAULT["timeout_s"])
        print("八卡环境检查通过")
        return 0
    if args.cmd == "verify":
        from .policy import validate_spec
        old = load(args.decision)
        if not isinstance(old, dict) or old.get("simulation") is not False or old.get("status") != "accepted":
            raise ValueError("只允许复测已验收的真机方案")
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


def main():
    try:
        return cli()
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as err:
        print(f"运行失败，{err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
