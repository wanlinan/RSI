"""Read-only check for two DSV4.1 ABBA windows recorded by the training worker.

Run python -m graph_rsi.backends.npu.verify --root DIR --pass-py FILE --min-gain 0.003
from the repository root. Exit 0 means accepted, 1 means measured but rejected,
and 2 means the evidence is missing, inconsistent or outside numerical bounds.
The Pass is hashed, never executed. Only aggregated diagnostics go to stdout.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import harmonic_mean, median

from graph_rsi.experiment.judge import DEFAULT as CONTRACT
from graph_rsi.experiment.judge import LEGACY_CONTRACT, MIB, MemoryViolation, baseline, evaluate, memory_check
from graph_rsi.experiment.records import json_sha, load, read_source, sha, variation

WINDOWS = (("A1", "B1", "B2", "A2"), ("A3", "B3", "B4", "A4"))
SHA = r"[0-9a-f]{64}"
STEADY_METRIC = "steady_step_ms"


def runtime_hit(hp):
    """For an unchanged joint FX graph require actual execution in every edited module."""
    if not isinstance(hp, dict) or not hp.get("modules") or hp.get("original") != hp.get("traced"):
        return False
    return _all_modules_hit(hp["modules"], hp.get("executed_lines"))


def _all_modules_hit(modules, hits):
    return (bool(modules) and isinstance(hits, dict) and isinstance(modules, dict) and hits.keys() == modules.keys()
            and all(isinstance(digest, str) and re.fullmatch(SHA, digest) for digest in modules.values())
            and all(isinstance(lines, list) and lines and all(type(n) is int and n > 0 for n in lines)
                    and sorted(set(lines)) == lines for lines in hits.values()))


def distinct(a, b):
    """Compare actual FX identities and, for eager execution, loaded source identities."""
    if a[1] != b[1]:
        return True
    return (runtime_hit(b[2]) and b[2]["original"] == b[0]
            and (a[2] or {}).get("modules") != b[2]["modules"])


def _incremental_hit(parent, child):
    """An inherited graph change alone cannot establish that the new layer ran."""
    a, b = parent[2], child[2]
    if not isinstance(a, dict) or not isinstance(b, dict) or parent[:2] != child[:2]:
        return False
    delta = b.get("runtime_delta")
    if (not isinstance(delta, dict) or not isinstance(delta.get("before"), dict)
            or a.get("original") != parent[0] or b.get("original") != child[0]
            or not isinstance(a.get("traced"), str) or not re.fullmatch(SHA, a["traced"])
            or a["traced"] != b.get("traced") or a["traced"] == parent[0]
            or not isinstance(a.get("modules"), dict) or not isinstance(b.get("modules"), dict)
            or not a["modules"].keys() <= b["modules"].keys()):
        return False
    changes = {k: v for k, v in b["modules"].items() if a["modules"].get(k) != v}
    before = delta["before"]
    return (before.keys() == changes.keys()
            and all(isinstance(v, str) and re.fullmatch(SHA, v) and v != changes[k]
                    and a["modules"].get(k, v) == v for k, v in before.items())
            and _all_modules_hit(changes, delta.get("lines")))


def changed_on_device(parents, candidates):
    pairs = list(zip(parents, candidates, strict=True))
    return any(a[1] != b[1] for a, b in pairs) or (
        bool(pairs) and all(distinct(a, b) or _incremental_hit(a, b) for a, b in pairs))


def _valid_timing(data):
    """Check the timing policy recorded by the verifier, including historical receipts."""
    continuous = "parent_sha256" in data
    steady = "performance_metric" in data
    if steady and (not continuous or data["performance_metric"] != STEADY_METRIC):
        return False

    def valid_total(value):
        return (type(value) in (float, int) and math.isfinite(value) and value < 1
                and (steady or value > 0))

    windows = data["windows"]
    if not all(valid_total(w["total_gain"]) for w in windows):
        return False
    if not continuous:
        return True
    return (0 < data["cumulative_gain"] == min(w["cumulative_gain"] for w in windows)
            and all(valid_total(w["cumulative_total_gain"]) for w in windows)
            and data["cumulative_total_gain"] == min(w["cumulative_total_gain"] for w in windows))


def valid_acceptance(data, digest):
    """Shared ABBA invariants for a device receipt and a persisted winner.

    The caller still binds the parent, configuration and applicable gain threshold.
    """
    windows = data["windows"]
    return (data["status"] == "accepted" and data["pass_sha256"] == digest
            and len(windows) == len(WINDOWS)
            and data["gain"] == min(w["gain"] for w in windows)
            and all(tuple(w["runs"]) == names and w["accepted"] is True and not w["reasons"]
                    and 0 <= data["gate"] < w["gain"] < 1
                    for w, names in zip(windows, WINDOWS))
            and _valid_timing(data))


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def known_contract(contract):
    return json_sha(contract) in (json_sha(CONTRACT), json_sha(LEGACY_CONTRACT))


def request_contract(directory, *, profile):
    """Existing controls may predate the policy change. Accept only exact recorded requests."""
    request = load(directory / "request.json")
    contract = request.get("contract") if isinstance(request, dict) else None
    _require(known_contract(contract), "unexpected training contract")
    expected = dict(spec=baseline(), contract=contract, profile=profile)
    _require(json_sha(request) == json_sha(expected), "profile or compile settings changed")
    return contract


def _read(directory, digest, reference, *, parent, min_gain, expected, contract):
    _require((directory / "exit.code").read_text().strip() == "0", "unsuccessful training exit")
    config = (directory / "config.sha256").read_text(encoding="utf-8").strip()
    _require(re.fullmatch(f"{SHA} [ *].+", config), "bad configuration digest")
    _require(request_contract(directory, profile=False) == contract, "mixed training contracts")
    ranks = []
    size = contract["world_size"]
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
        _require(re.fullmatch(SHA, before) and re.fullmatch(SHA, after)
                 and (before != after or runtime_hit(audit.get("hp"))) == bool(variant == "B" or parent),
                 f"rank {rank} unexpected graph effect")
        _require(audit["parent_sha256"] == parent and audit["min_gain"] == min_gain,
                 "parent or threshold changed")
        _require((before, after, audit.get("hp")) == expected[variant][rank],
                 f"rank {rank} preflight graph or HyperParallel implementation mismatch")
        ranks.append(row)
    stats = evaluate(ranks, baseline(), contract, reference)
    return config[:64], stats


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


def _window(names, stats, gate, noise, original, contract):
    left, first, second, right = names
    controls = [stats[left], stats[right]]
    candidates = [stats[first], stats[second]]
    memory, reasons = {}, []
    for name in (first, second):
        try:
            memory[name] = memory_check(stats[name], controls, contract)
        except MemoryViolation as exc:
            memory[name] = exc.metrics
            reasons.append(f"{name}_memory")
    a, b = _group(controls), _group(candidates)
    gain = (a["step_ms"] - b["step_ms"]) / a["step_ms"]
    # Total time including the first compile is diagnostic only.
    total_gain = (a["total_ms"] - b["total_ms"]) / a["total_ms"]
    if gain <= gate:
        reasons.append("steady_gain")
    initial = {}
    for name in names:
        try:
            initial[name] = memory_check(stats[name], [original], contract)
        except MemoryViolation as exc:
            initial[name] = exc.metrics
            reasons.append(f"{name}_cumulative_memory")
    # Each side of the pair contains two full launches.
    cumulative = dict(cumulative_memory=initial,
                      cumulative_gain=1 - b["step_ms"] / original["step_ms"],
                      cumulative_total_gain=1 - b["total_ms"] / (2 * original["total_ms"]))
    if cumulative["cumulative_gain"] <= 0:
        reasons.append("cumulative_gain")
    return dict(runs=names, control=a, candidate=b, variation=noise, gain=gain, total_gain=total_gain,
                throughput_gain=b["tokens_per_s"] / a["tokens_per_s"] - 1,
                max_error=_errors(controls + candidates), memory=memory,
                accepted=not reasons, reasons=reasons, **cumulative)


def _controls(root, digest, parent, min_gain):
    from graph_rsi.backends.npu.experiment import check_pass, compare, records
    _require(type(min_gain) in (int, float) and 0 < min_gain < 1, "invalid continuous threshold")
    _require(parent == "" or (re.fullmatch(SHA, parent) and parent != digest), "invalid parent")
    config = (root / "baseline/config.sha256").read_text().split()[0]
    _require(re.fullmatch(SHA, config), "invalid original digest")
    original = records(root / "baseline", config)
    # The candidate preflight fixes one policy for both ABBA windows.
    contract = request_contract(root / "preflight" / digest, profile=False)
    initial = compare(original, None, contract=contract)
    expected = {}
    for variant, key in (("B", digest), ("A", parent)):
        if not key:
            expected[variant] = [(before, before, None) for before, _, _ in expected["B"]]
            continue
        ranks = records(root / "preflight" / key, config)
        check_pass(ranks, key)
        compare(ranks, original, contract=contract)
        audits = [r["audit"]["python"] for r in ranks]
        expected[variant] = [(a["before"], a["after"], a.get("hp")) for a in audits]
    _require(all(a[0] == b[0] for a, b in zip(expected["A"], expected["B"])),
             "incompatible preflight graphs")
    _require(changed_on_device(expected["A"], expected["B"]),
             "candidate did not change parent")
    return config, original, initial, expected, contract


def verify(root: Path, pass_py: Path, *, parent_sha256="", min_gain=None):
    """Return a shareable summary. No paths, tensor samples or graph text."""
    digest = sha(read_source(pass_py))
    stats = {}
    try:
        config, reference, original, expected, contract = _controls(root, digest, parent_sha256, min_gain)
    except (OSError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError, ValueError):
        return dict(status="invalid", trial="preflight", error="missing or incompatible continuous controls")
    for names in WINDOWS:
        for name in names:
            try:
                current, stats[name] = _read(root / name, digest, reference, parent=parent_sha256,
                                             min_gain=min_gain, expected=expected, contract=contract)
                _require(current == config, "configuration changed")
            except (OSError, KeyError, TypeError, AttributeError, ArithmeticError, UnicodeError, json.JSONDecodeError):
                return dict(status="invalid", trial=name, error="missing or malformed evidence")
            except ValueError as exc:
                return dict(status="invalid", trial=name, error=str(exc))
    noise = [variation(stats[left]["step_ms"], stats[right]["step_ms"]) for left, _, _, right in WINDOWS]
    gate = max(min_gain, *noise)
    windows = [_window(names, stats, gate, delta, original, contract) for names, delta in zip(WINDOWS, noise)]
    cumulative = dict(parent_sha256=parent_sha256, min_gain=min_gain, performance_metric=STEADY_METRIC,
                      original=_group([original]),
                      cumulative_gain=min(w["cumulative_gain"] for w in windows),
                      cumulative_total_gain=min(w["cumulative_total_gain"] for w in windows))
    return dict(status="accepted" if all(w["accepted"] for w in windows) else "rejected",
                pass_sha256=digest, config_sha256=config, contract=contract,
                gate=gate, gain=min(w["gain"] for w in windows), windows=windows,
                max_error=_errors(stats.values()),
                measurements={name: dict(_group([row]), compile_ms=row["compile_ms"], max_error=row["max_error"])
                              for name, row in stats.items()}, **cumulative)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pass-py", required=True, type=Path)
    parser.add_argument("--parent-sha256", default="", help="Verified incumbent, empty for original graph")
    parser.add_argument("--min-gain", required=True, type=float, help="Threshold used by this campaign")
    args = parser.parse_args(argv)
    try:
        report = verify(args.root, args.pass_py, parent_sha256=args.parent_sha256, min_gain=args.min_gain)
        output = json.dumps(report, indent=2, allow_nan=False)
    except (OSError, ValueError, ArithmeticError):
        report = dict(status="invalid", error="invalid Pass file or non-finite measurement")
        output = json.dumps(report)
    print(output)
    return {"accepted": 0, "rejected": 1, "invalid": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
