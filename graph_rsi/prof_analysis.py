"""Read exported Ascend measurements, independent of the experiment controller."""
import argparse
import json
from pathlib import Path

from . import prof_fx, prof_time, prof_query


def build(folder):
    folder = Path(folder).resolve(strict=True)
    return {**prof_time.build(folder), **prof_fx.build(folder)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="one profile stage, rank directory collection or profiler export")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--query", help="bounded JSON query over the summary")
    action.add_argument("--compare", type=Path, help="reference capture, current minus reference")
    args = parser.parse_args()
    report = build(args.folder)
    if args.query is not None:
        report = prof_query.run(report, args.query)
    if args.compare is not None:
        report = prof_query.compare(report, build(args.compare))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
