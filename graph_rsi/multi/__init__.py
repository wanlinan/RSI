"""API roles for Graph RSI simulations and HyperParallel CPU experiments."""
import os
from pathlib import Path


def arguments(sub):
    cmd = sub.add_parser("api-multi", help="多 Agent 决策，支持模拟、CPU 实测和显式 NPU 持续优化")
    cmd.add_argument("--out", type=Path, required=True, help="实验目录，除 --resume 外须使用新目录")
    cmd.add_argument("--backend", choices=("offline", "openai", "codex"), default="offline",
                     help="openai 直连或 codex 登录会话将发送角色证据并消耗模型额度")
    cmd.add_argument("--model", help="角色模型覆盖 --model，openai 默认读 OPENAI_MODEL，codex 默认用 CLI 设置")
    cmd.add_argument("--max-rounds", type=int, default=4)
    cmd.add_argument("--memory", type=Path, help="跨任务复用的可信经验库，CPU 和 NPU 使用不同目录")
    cmd.add_argument("--budget-s", type=int, help="含角色请求在内的时间预算，CPU 默认 1800 秒")
    cmd.add_argument("--no-inherit", action="store_true", help="CPU 只召回经验，暂不重测历史最佳链")
    from .device import arguments as device_arguments
    device_arguments(cmd)
    cmd.add_argument("--scenario", default="normal",
                     choices=("normal", "memory", "quality", "noop", "flat", "regression", "transpose"))
    cmd.add_argument("--write-pass", action="store_true", help="根据当前 prof 和联合图生成新 Python Pass")
    cmd.add_argument("--trust-python", action="store_true", help="以本机用户权限执行负载和生成的 Pass，仅限可信隔离环境")
    cmd.add_argument("--hp", type=Path, help="HyperParallel 源码路径，默认 HP_ROOT")
    cmd.add_argument("--workload-py", type=Path, help="可信 CPU 训练负载，默认使用重复投影示例")
    cmd.add_argument("--prof", type=Path, help="可选单卡 Ascend CSV，默认根据实测 CPU prof 生成代码")
    cmd.add_argument("--investigate-prof", action="store_true", help="在 CPU Pass 实验前启动多轮 Profiler 调查")
    cmd.add_argument("--prof-ranks", type=Path, help="离线多卡采样根目录，rank_0 作为实验绑定采样")
    cmd.add_argument("--analysis-skills", type=Path, help="独立的本地 Profiler 方法库，默认保存在输出目录内")
    cmd.add_argument("--analysis-steps", type=int, help="每轮 Profiler 调查上限，默认 12，范围 1–24")
    cmd.add_argument("--target-speedup", type=float, help="CPU 加速比目标，默认 1.10")


def execute(args, defaults):
    from .runner import run
    from . import device
    if args.investigate_prof:
        if device.requested(args) or not args.write_pass:
            raise ValueError("--investigate-prof 目前仅适用于 CPU --write-pass")
        if args.analysis_steps is None:
            args.analysis_steps = 12
        if not 1 <= args.analysis_steps <= 24:
            raise ValueError("--analysis-steps 需要在 1 到 24 之间")
        if args.prof_ranks and args.prof:
            raise ValueError("--prof-ranks 与 --prof 二选一")
        if args.prof_ranks and not args.prof_ranks.is_dir():
            raise ValueError("--prof-ranks 需要采样根目录")
        if args.prof_ranks or args.prof:
            from .analysis.data import exports
            folders, _ = exports(args.prof_ranks or args.prof)
            if args.prof_ranks:
                args.prof = folders[0]
            elif len(folders) > 1:
                raise ValueError("多卡数据请用 --prof-ranks")
    elif args.analysis_skills or args.prof_ranks or args.analysis_steps is not None:
        raise ValueError("分析选项需要 --investigate-prof")
    if args.budget_s is not None and not 1 <= args.budget_s <= 86400:
        raise ValueError("预算范围为 1–86400 秒")
    if device.requested(args):
        if args.no_inherit:
            raise ValueError("--no-inherit 仅适用于 CPU")
        return device.execute(args, defaults)
    if args.write_pass:
        if not args.trust_python or args.scenario != "normal":
            raise ValueError("生成和执行 Pass 需要 --trust-python，不能混用模拟场景")
        if not args.hp and not os.getenv("HP_ROOT"):
            raise ValueError("请用 --hp 或 HP_ROOT 指定 HyperParallel 源码")
        args.hp = Path(args.hp or os.environ["HP_ROOT"]).resolve(strict=True)
        if args.analysis_skills:
            skill = args.analysis_skills.resolve()
            for root in (args.out, args.hp, args.memory, args.prof_ranks or args.prof):
                if root and (skill.is_relative_to(root.resolve()) or root.resolve().is_relative_to(skill)):
                    raise ValueError("共享分析 Skill 库必须与输出、经验、源码和采样目录分开")
    elif any(x is not None for x in (args.hp, args.prof, args.workload_py, args.target_speedup, args.memory)) or args.trust_python or args.no_inherit:
        raise ValueError("源码实验参数需要 --write-pass")
    return run(args, defaults)
