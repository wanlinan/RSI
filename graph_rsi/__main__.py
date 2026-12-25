"""Optimize HyperParallel GraphCompiler for DSV4.1 with Lead, Developer and Reviewer."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .experiment import clone
from .flow import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hp", type=Path, required=True, help="本地 HyperParallel Git 仓库，使用 HEAD")
    parser.add_argument("--out", type=Path, required=True, help="本次实验的新目录")
    parser.add_argument("--config", type=Path, required=True, help="DSV4.1 training-demo 的 30 步 YAML 配方")
    parser.add_argument("--rounds", type=int, default=1,
                        help="独立优化轮数，每轮重新采集八卡基线并创建独立会话，默认 1")
    parser.add_argument("--evidence", type=Path, help="额外的开发参考材料，仍会实测基线 prof")
    parser.add_argument("--history-dir", type=Path, help="跨运行共用的实验目录，默认使用本次输出下的 public")
    parser.add_argument("--attempts", type=int, default=0,
                        help="每轮提交次数上限，包含验收失败和检视返修，默认 0 表示不限")
    parser.add_argument("--min-gain", type=float, default=0.003, help="最小步时降幅，默认 0.003")
    parser.add_argument("--quick-ranks", type=int, default=4, choices=(4,),
                        help="开发自定小网使用 4 卡，基线采样及正式验收固定 8 卡")
    parser.add_argument("--developer-npu-runs", type=int,
                        help="每次开发调用的四卡实验次数上限，默认不限，0 关闭四卡实验及送验")
    parser.add_argument("--developer-npu-timeout", type=int, default=900,
                        help="单次开发实验最长秒数，默认 900，不影响正式验收")
    args = parser.parse_args(argv)
    if (args.developer_npu_runs is not None and args.developer_npu_runs < 0) or args.developer_npu_timeout <= 0:
        parser.error("开发实验次数应为非负整数，超时秒数应为正整数")
    if args.rounds < 1 or args.attempts < 0 or not 0 <= args.min_gain < 1:
        parser.error("要求 rounds >= 1，attempts >= 0，0 <= min-gain < 1")
    previous_mask = os.umask(0o077)
    try:
        args.hp = args.hp.resolve(strict=True)
        args.out = args.out.resolve()
        if args.out.is_relative_to(args.hp):
            parser.error("--out 必须位于 HyperParallel 仓库之外")
        if args.history_dir:
            args.history_dir = args.history_dir.resolve()
            if any(args.history_dir.is_relative_to(p) or p.is_relative_to(args.history_dir)
                   for p in (args.hp, args.out)):
                parser.error("--history-dir 不能与源码或本次输出目录相互包含，省略时自动创建 public")
        args.config = args.config.resolve(strict=True)
        args.evidence = args.evidence.read_text(encoding="utf-8") if args.evidence else ""
        args.out.mkdir(parents=True)
        best = clone(args.hp, args.out)
        status = run(best, args)
        print(args.out / "summary.json")
        return status
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"运行中止，{exc}", file=sys.stderr)
        return 2
    finally:
        os.umask(previous_mask)


if __name__ == "__main__":
    sys.exit(main())
