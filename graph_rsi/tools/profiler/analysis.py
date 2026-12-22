"""Read exported Ascend measurements, independent of the experiment controller."""
import argparse
import json
from pathlib import Path

from graph_rsi.tools.profiler import collective as prof_collective, critical as prof_critical, fx as prof_fx, liveness as prof_liveness, time as prof_time, query as prof_query, targets as prof_targets


def build(folder):
    folder = Path(folder).resolve(strict=True)
    report = {**prof_time.build(folder), **prof_fx.build(folder)}
    report["collective_wait"] = prof_collective.build(folder)
    report["communication_path"] = prof_critical.build(folder, report["rank_imbalance"])
    report["allocation_pressure"] = prof_liveness.build(folder)
    report["target_overlap"] = prof_targets.build(folder, report["rank_imbalance"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="one profile stage, rank directory collection or profiler export")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--query", help="bounded JSON query over the summary")
    action.add_argument("--compare", type=Path, help="reference capture, current minus reference")
    action.add_argument("--causes", action="store_true", help="inspect matched upstream delay evidence and counterexamples")
    args = parser.parse_args()
    report = build(args.folder)
    if args.query is not None:
        report = prof_query.run(report, args.query)
    if args.compare is not None:
        from graph_rsi.tools.profiler.cause import compare
        reference = build(args.compare)
        report = dict(prof_query.compare(report, reference), cross_rank=compare(reference, report))
        report["available"] = report["available"] or report["cross_rank"]["available"]
    if args.causes:
        from graph_rsi.tools.profiler.cause import explain
        report = explain(report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
