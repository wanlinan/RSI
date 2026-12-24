"""Optimize HyperParallel GraphCompiler for DSV4.1 with Lead, Developer and Reviewer."""

import argparse
import subprocess
import sys
from pathlib import Path

from .experiment import clone
from .flow import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hp", type=Path, required=True, help="本地 HyperParallel Git 仓库，使用 HEAD")
    parser.add_argument("--out", type=Path, required=True, help="本次实验的新目录")
    parser.add_argument("--config", type=Path, help="DSV4.1 training-demo 的 30 步 YAML 配方")
    parser.add_argument("--evidence", type=Path, help="供 Lead 参考的性能分析或历史实验文本")
    parser.add_argument("--plan-only", action="store_true", help="只生成五项优先计划，无需 NPU")
    parser.add_argument("--attempts", type=int, default=3, help="每个方案验证失败、检视退回各自的次数上限，默认 3")
    parser.add_argument("--redesigns", type=int, default=1, help="每项自动执行的替代方案数，默认 1")
    parser.add_argument("--min-gain", type=float, default=0.003, help="最小步时降幅，默认 0.003")
    args = parser.parse_args(argv)
    if args.attempts < 1 or args.redesigns < 0 or not 0 <= args.min_gain < 1:
        parser.error("要求 attempts >= 1，redesigns >= 0，0 <= min-gain < 1")
    if not args.plan_only and not args.config:
        parser.error("实际训练需要 --config")
    try:
        args.hp = args.hp.resolve(strict=True)
        args.out = args.out.resolve()
        if args.out.is_relative_to(args.hp):
            parser.error("--out 必须位于 HyperParallel 仓库之外")
        if args.config:
            args.config = args.config.resolve(strict=True)
        args.out.mkdir(parents=True)
        best = clone(args.hp, args.out)
        if not args.config:
            args.config = best / "hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml"
        status = run(best, args)
        print(args.out / ("plan.json" if args.plan_only else "summary.json"))
        return status
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"运行中止，{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
