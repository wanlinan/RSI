"""Entry points for profile inspection, replayable experiments and training."""
from __future__ import annotations

import argparse
import sys

from graph_rsi.experiment.contract import DEFAULT


def cli(argv=None):
    p = argparse.ArgumentParser(description="HyperParallel 静态图实验与基于 prof 的 FX 改写")
    sub = p.add_subparsers(dest="cmd", required=True)
    from graph_rsi.backends.cpu import campaign
    from graph_rsi.agents import lead, cli as multi
    from graph_rsi.legacy import cli as legacy
    lead.arguments(sub)
    multi.arguments(sub)
    campaign.arguments(sub)
    legacy.arguments(sub)
    args = p.parse_args(argv)
    if args.cmd == "api-multi":
        return multi.execute(args, DEFAULT)
    if args.cmd == "lead":
        return lead.execute(args)
    if args.cmd == "infra":
        return campaign.execute(args)
    return legacy.execute(args, p)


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
