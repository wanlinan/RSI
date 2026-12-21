"""API roles for Graph RSI simulations and HyperParallel CPU experiments."""
import os
from pathlib import Path


def arguments(sub):
    cmd = sub.add_parser("api-multi", help="多 Agent 决策，支持本地模拟或生成 Python Pass 并做 CPU 验证")
    cmd.add_argument("--out", type=Path, required=True, help="新的实验目录")
    cmd.add_argument("--backend", choices=("offline", "openai"), default="offline",
                     help="openai 将发送角色输入并可能产生 API 费用")
    cmd.add_argument("--model", help="OpenAI 模型，默认读 OPENAI_MODEL，角色配置优先")
    cmd.add_argument("--max-rounds", type=int, default=4)
    cmd.add_argument("--scenario", default="normal",
                     choices=("normal", "memory", "quality", "noop", "flat", "regression", "transpose"))
    cmd.add_argument("--write-pass", action="store_true", help="根据当前 prof 和联合图生成新 Python Pass")
    cmd.add_argument("--trust-python", action="store_true", help="以本机用户权限执行负载和生成的 Pass，仅限可信隔离环境")
    cmd.add_argument("--hp", type=Path, help="HyperParallel 源码路径，默认 HP_ROOT")
    cmd.add_argument("--workload-py", type=Path, help="可信 CPU 训练负载，默认使用重复投影示例")
    cmd.add_argument("--prof", type=Path, help="可选单卡 Ascend CSV，默认根据实测 CPU prof 生成代码")
    cmd.add_argument("--target-speedup", type=float, help="CPU 加速比目标，默认 1.10")


def execute(args, defaults):
    from .runner import run
    if args.write_pass:
        if not args.trust_python or args.scenario != "normal":
            raise ValueError("生成和执行 Pass 需要 --trust-python，不能混用模拟场景")
        if not args.hp and not os.getenv("HP_ROOT"):
            raise ValueError("请用 --hp 或 HP_ROOT 指定 HyperParallel 源码")
        args.hp = Path(args.hp or os.environ["HP_ROOT"]).resolve(strict=True)
    elif any(x is not None for x in (args.hp, args.prof, args.workload_py, args.target_speedup)) or args.trust_python:
        raise ValueError("源码实验参数需要 --write-pass")
    return run(args, defaults)
