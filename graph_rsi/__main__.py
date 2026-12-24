"""Optimize HyperParallel GraphCompiler for DSV4.1 with Lead, Developer and Reviewer."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .experiment import clone
from .flow import run


def read_tasks(titles, path):
    if path:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        features = data.get("features") if isinstance(data, dict) else None
    else:
        features = [dict(title=title.strip()) for title in titles]
    if not isinstance(features, list) or not features:
        raise ValueError("需求文件需包含非空的 features 数组")
    for i, item in enumerate(features, 1):
        if not isinstance(item, dict) or not isinstance(item.get("title"), str) or not item["title"].strip():
            raise ValueError(f"第 {i} 项需求的 title 必须是非空字符串")
    return features


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hp", type=Path, required=True, help="本地 HyperParallel Git 仓库，使用 HEAD")
    parser.add_argument("--out", type=Path, required=True, help="本次实验的新目录")
    parser.add_argument("--config", type=Path, required=True, help="DSV4.1 training-demo 的 30 步 YAML 配方")
    tasks = parser.add_mutually_exclusive_group(required=True)
    tasks.add_argument("--task", action="append", help="直接指定优化需求，可重复，按输入顺序执行")
    tasks.add_argument("--tasks", type=Path, help="包含 features 数组的需求 JSON 文件")
    parser.add_argument("--evidence", type=Path, help="供开发参考的性能分析或历史实验文本")
    parser.add_argument("--attempts", type=int, default=3, help="每个方案验证失败、检视退回各自的次数上限，默认 3")
    parser.add_argument("--min-gain", type=float, default=0.003, help="最小步时降幅，默认 0.003")
    args = parser.parse_args(argv)
    if args.attempts < 1 or not 0 <= args.min_gain < 1:
        parser.error("要求 attempts >= 1，0 <= min-gain < 1")
    try:
        args.features = read_tasks(args.task, args.tasks)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    try:
        args.hp = args.hp.resolve(strict=True)
        args.out = args.out.resolve()
        if args.out.is_relative_to(args.hp):
            parser.error("--out 必须位于 HyperParallel 仓库之外")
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


if __name__ == "__main__":
    sys.exit(main())
