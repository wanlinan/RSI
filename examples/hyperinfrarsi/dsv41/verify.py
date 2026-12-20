"""Read-only check for two DSV4.1 ABBA windows recorded by compare_worker.

Run python -m examples.hyperinfrarsi.dsv41.verify --root DIR --pass-py FILE
from the repository root. Exit 0 means accepted, 1 means measured but rejected,
and 2 means the evidence is missing, inconsistent or outside numerical bounds.
The Pass is hashed, never executed. Only aggregated diagnostics go to stdout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from statistics import harmonic_mean, median

from graph_rsi.__main__ import DEFAULT
from graph_rsi.infra import source
from graph_rsi.judge import MIB, MemoryViolation, evaluate, memory_check
from graph_rsi.loop import load, variation
from graph_rsi.policy import baseline


WINDOWS = (("A1", "B1", "B2", "A2"), ("A3", "B3", "B4", "A4"))
CONTRACT = {key: DEFAULT[key] for key in (
    "world_size", "tp_size", "steps", "warmup", "atol", "rtol", "memory_slack", "memory_mib", "min_gain")}
SHA = r"[0-9a-f]{64}"


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _read(directory, digest, reference, fingerprints):
    _require((directory / "exit.code").read_text().strip() == "0", "unsuccessful training exit")
    config = (directory / "config.sha256").read_text(encoding="utf-8").strip()
    _require(re.fullmatch(f"{SHA} [ *].+", config), "bad configuration digest")
    request = load(directory / "request.json")
    contract, spec = request["contract"], request["spec"]
    _require(request["profile"] is False and spec == baseline(), "profile or compile settings changed")
    _require(all(contract.get(k) == v and type(contract[k]) in (int, float) for k, v in CONTRACT.items()),
             "unexpected training contract")
    ranks = []
    size = CONTRACT["world_size"]
    _require({p.name for p in directory.glob("rank-*.json")} == {f"rank-{i}.json" for i in range(size)},
             "missing or extra ranks")
    variant = directory.name[0]
    for rank in range(size):
        row = load(directory / f"rank-{rank}.json")
        # Avoid retaining model graphs across eight full measurements.
        audit = row.pop("audit")["comparison"]
        before, after = audit["before"], audit["after"]
        _require(audit["variant"] == variant and audit["sha256"] == digest,
                 f"rank {rank} Pass digest or variant mismatch")
        _require(re.fullmatch(SHA, before) and re.fullmatch(SHA, after) and (before != after) == (variant == "B"),
                 f"rank {rank} unexpected graph effect")
        fingerprints["before"][rank].add(before)
        if variant == "B":
            fingerprints["after_b"][rank].add(after)
        ranks.append(row)
    stats = evaluate(ranks, baseline(), CONTRACT, reference)
    return config[:64], ranks, stats


def _errors(records):
    return {k: max(row["max_error"][k] for row in records) for k in ("loss", "grad_norm", "sample")}


def _group(records):
    # All runs have the same token stream. The harmonic mean gives combined
    # tokens divided by combined steady-state time for the two restarts.
    return dict(step_ms=median(row["step_ms"] for row in records),
                tokens_per_s=harmonic_mean(row["tokens_per_s"] for row in records),
                total_ms=sum(row["total_ms"] for row in records),
                peak_allocated_mib=max(max(row["allocated"]) for row in records) / MIB,
                peak_reserved_mib=max(max(row["reserved"]) for row in records) / MIB)


def _window(names, stats, gate, noise):
    left, first, second, right = names
    controls = [stats[left], stats[right]]
    candidates = [stats[first], stats[second]]
    memory, reasons = {}, []
    for name in (first, second):
        try:
            memory[name] = memory_check(stats[name], controls, CONTRACT)
        except MemoryViolation as exc:
            memory[name] = exc.metrics
            reasons.append(f"{name}_memory")
    a, b = _group(controls), _group(candidates)
    gain = (a["step_ms"] - b["step_ms"]) / a["step_ms"]
    total_gain = (a["total_ms"] - b["total_ms"]) / a["total_ms"]
    if gain <= gate:
        reasons.append("steady_gain")
    if total_gain <= 0:
        reasons.append("total_gain")
    return dict(runs=names, control=a, candidate=b, variation=noise, gain=gain, total_gain=total_gain,
                throughput_gain=b["tokens_per_s"] / a["tokens_per_s"] - 1,
                max_error=_errors(controls + candidates), memory=memory,
                accepted=not reasons, reasons=reasons)


def verify(root: Path, pass_py: Path):
    """Return a shareable summary. No paths, tensor samples or graph text."""
    digest = source.sha(source.read(pass_py))
    stats, reference, config = {}, None, None
    prints = {key: [set() for _ in range(CONTRACT["world_size"])] for key in ("before", "after_b")}
    for names in WINDOWS:
        for name in names:
            try:
                current, ranks, stats[name] = _read(root / name, digest, reference, prints)
                if reference is None:
                    reference, config = ranks, current
                _require(current == config, "configuration changed")
            except (OSError, KeyError, TypeError, AttributeError, ArithmeticError, UnicodeError, json.JSONDecodeError):
                return dict(status="invalid", trial=name, error="missing or malformed evidence")
            except ValueError as exc:
                return dict(status="invalid", trial=name, error=str(exc))
    noise = [variation(stats[left]["step_ms"], stats[right]["step_ms"]) for left, _, _, right in WINDOWS]
    gate = max(CONTRACT["min_gain"], *noise)
    windows = [_window(names, stats, gate, delta) for names, delta in zip(WINDOWS, noise)]
    changed = {key: [i for i, values in enumerate(ranks) if len(values) > 1] for key, ranks in prints.items()}
    return dict(status="accepted" if all(w["accepted"] for w in windows) else "rejected",
                pass_sha256=digest, config_sha256=config, contract=CONTRACT,
                gate=gate, gain=min(w["gain"] for w in windows), windows=windows,
                max_error=_errors(stats.values()), varying_graph_ranks=changed,
                measurements={name: dict(_group([row]), compile_ms=row["compile_ms"], max_error=row["max_error"])
                              for name, row in stats.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pass-py", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = verify(args.root, args.pass_py)
        output = json.dumps(report, indent=2, allow_nan=False)
    except (OSError, ValueError, ArithmeticError):
        report = dict(status="invalid", error="invalid Pass file or non-finite measurement")
        output = json.dumps(report)
    print(output)
    return {"accepted": 0, "rejected": 1, "invalid": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
