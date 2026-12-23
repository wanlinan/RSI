"""Run a HyperParallel Graph RSI experiment."""
import argparse
import sys

from graph_rsi.experiment import launch
from graph_rsi.experiment.contract import DEFAULT


def parser():
    root = argparse.ArgumentParser(prog="python -m graph_rsi", description="HyperParallel DSV4.1 八卡静态图持续优化")
    commands = root.add_subparsers(dest="cmd", required=True)
    cmd = commands.add_parser("api-multi", help="运行 Lead 和 Reviewer 双 Agent 优化")
    launch.arguments(cmd)
    lead = commands.add_parser("lead", help="以 Codex 运行同一双 Agent 持续优化流程")
    launch.arguments(lead, lead=True)
    return root


def cli(argv=None):
    return launch.execute(parser().parse_args(argv), DEFAULT)


def main():
    try:
        return cli()
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as err:
        print(f"运行失败，{err}", file=sys.stderr)
        return 2
