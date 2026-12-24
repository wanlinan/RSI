"""Rebuild the human-readable round index from the controller's locked snapshot."""
import json
import re
import sys
from pathlib import Path

from graph_rsi.experiment import storage
from graph_rsi.experiment.storage import publish_bytes as publish_layer
from graph_rsi.experiment.records import proposal_report, exclusive, json_sha, load, read_source, save, sha
from graph_rsi.tools.graph.review import unpack


def _summary(event):
    metrics = event.get("metrics", {})
    reason = metrics.get("reason")
    if not reason and event.get("decision") == "rejected":
        failures = (r for w in metrics.get("windows", []) for r in w.get("reasons", []))
        reason = ", ".join(dict.fromkeys(failures)) or None
    keys = ("gain", "cumulative_gain", "max_error", "memory", "mismatch", "pass_lines", "pass_diagnostic",
            "accuracy_diagnostic")
    if "termination" in metrics:
        keys += ("termination",)
    if event["stage"] == "verify":
        keys += ("gate", "min_gain", "windows", "measurements")
    else:
        keys += ("step_ms", "tokens_per_s", "parent_max_error", "parent_memory",
                 "peak_allocated_mib", "peak_reserved_mib", "contemporary_parent")
    return dict(id=event["id"], decision=event.get("decision", "pending"), reason=reason,
                receipt=event["id"] + ".json" if "decision" in event else None,
                **{key: metrics.get(key) for key in keys})


def _submitted_turns(out, events):
    """Only the exact optimizer turn in a measured candidate's authorship can count as submitted."""
    submitted = {}
    for trial in events:
        digest = (trial.get("hypothesis") or {}).get("authorship")
        chain = trial.get("sha256", "")
        if (trial["stage"] != "preflight" or not digest or trial.get("restore")
                or not re.fullmatch("[0-9a-f]{64}", chain)):
            continue
        path = out / f"authorship-{chain}.json"
        try:
            if path.is_symlink():
                continue
            raw = path.read_bytes()
            if sha(raw) != digest:
                continue
            doc = json.loads(raw)
            if doc["role"] == "optimizer" and doc["chain"] == chain:
                file, = doc["files"]
                submitted[file["path"], file["sha256"]] = trial["id"]
        except (OSError, KeyError, TypeError, ValueError):
            # The archive validator handles invalid receipts. Never guess based on turn order.
            continue
    return submitted


def _followup(state, review, submitted):
    notes = state.get("review_followups", {}).get(json_sha(review)) if review else None
    assessments, handling = [], []
    for note in (notes or {}).values():
        if note["role"] == "lead":
            assessments.append(note)
        elif note["role"] == "optimizer":
            trial = submitted.get((note["record"], note["sha256"]))
            handling.append(dict(note, submitted_trial=trial))
    if not review or not review.get("comments"):
        status = "review_unavailable" if review else "no_review"
    elif notes is None:
        status = "not_recorded"  # Historical archive, no evidence about subsequent role calls.
    elif handling:
        status = "responded" if any(n["text"] for n in handling) else "not_reported"
    else:
        status = "no_further_turn" if state.get("closed") else "awaiting_optimizer"
    return dict(lead_assessment=assessments[-1] if assessments else None,
                optimizer_handling=handling, review_status=status)


def export(out: Path, state: dict, *, publish=None, hp=None, strict=False):
    """One entry per new candidate. Only a matching verification can record acceptance."""
    out = storage.ledger(out)
    if publish is not None and publish.resolve().is_relative_to(storage.root(out).resolve()):
        raise ValueError("Report destination must be separate from the experiment")
    events = list(state["events"])
    if state.get("pending"):
        events.append(state["pending"])
    checks = {}
    for event in events:
        if event["stage"] not in ("baseline", "preflight", "verify"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", event["id"]):
            raise ValueError("Invalid trial id")
        if event["stage"] == "verify":
            checks[event["sha256"], event.get("parent", "")] = event

    submitted = _submitted_turns(out, events)
    rows, parents = [], {}
    for trial in events:
        if trial["stage"] == "baseline":
            parents[""] = trial, []
        if trial["stage"] != "preflight":
            continue
        key, chain = trial["id"], trial["sha256"]
        layers = unpack(read_source(out / (key + ".py"), chain))
        parents[chain] = trial, layers
        if trial.get("restore"):
            continue
        parent_sha = trial.get("parent", "")
        parent, prior = parents.get(parent_sha, ({}, []))
        if (parent_sha and not parent) or layers[:-1] != prior:
            raise ValueError(f"Candidate {key} does not extend the recorded parent")
        parent_id = parent.get("id")
        parent_ms = parent.get("metrics", {}).get("step_ms")
        preflight = _summary(trial)
        step_ms = preflight["step_ms"]
        saved_ms = parent_ms - step_ms if None not in (parent_ms, step_ms) else None
        decision, reason = preflight["decision"], preflight["reason"]
        verification = None
        if decision == "keep":
            check = checks.get((chain, parent_sha))
            if check:
                verification = _summary(check)
                decision = check.get("decision", "verifying")
                reason = verification["reason"]
            elif state.get("closed"):
                decision, reason = "unverified", state.get("stop_reason")
            else:
                decision = "awaiting_verify"

        number = len(rows) + 1
        digest = sha(layers[-1])
        filename = f"round-{number:03d}-{key}.py"
        if out.name == storage.PRIVATE and digest == chain:
            filename = key + ".py"
        elif publish is None:
            publish_layer(out / filename, layers[-1])
        review = state.get("code_reviews", {}).get(chain)
        if isinstance(review, dict) and (review.get("chain_sha256", chain) != chain
                                        or review.get("layer_sha256", digest) != digest):
            review = None
        hypothesis = trial.get("hypothesis", {})
        rows.append(dict(
            round=number, id=key, decision=decision, reason=reason, direction=trial.get("direction"),
            hypothesis=dict(report=proposal_report(hypothesis)),
            source=key + ".py", sha256=chain, layer_source=filename, layer_sha256=digest,
            parent_id=parent_id, parent_sha256=parent_sha, parent_source=parent_id + ".py" if parent_sha else None,
            parent_receipt=parent_id + ".json" if parent_id else None,
            parent_step_ms=parent_ms, step_ms=step_ms, saved_ms=saved_ms, gain=preflight["gain"],
            preflight=preflight, verify=verification, review=review, **_followup(state, review, submitted)))
    screens = []
    for path in (out / "screens" / "three-layer").glob("?" * 32 + ".json"):
        if path.is_symlink() or not re.fullmatch(r"[a-f0-9]{32}", path.stem):
            continue
        record = load(path)
        review = state.get("code_reviews", {}).get(record["candidate"])
        screens.append(dict(receipt=path.relative_to(out).as_posix(),
                            review=review, **_followup(state, review, submitted),
                            **{k: record.get(k) for k in ("started", "mode", "candidate", "parent", "direction",
                                                          "layer_source", "hypothesis", "result")}))
    # Historical small-network receipts remain readable without the retired runner.
    directory = out / "screens" / "swa"
    if directory.is_symlink() or directory.parent.is_symlink():
        raise ValueError("Linked diagnostic archive")
    for path in directory.glob("?" * 32 + ".json"):
        if path.is_symlink() or not path.is_file() or not re.fullmatch("[0-9a-f]{32}", path.stem):
            raise ValueError("Invalid diagnostic receipt")
        record = load(path)
        source = path.with_suffix(".py")
        if (record.get("token") != path.stem or record.get("formal_trial") is not False
                or record.get("mode") != "swa" or record.get("layer_source") != source.relative_to(out).as_posix()
                or not re.fullmatch("[0-9a-f]{64}", record.get("layer_sha256", ""))):
            raise ValueError("Invalid diagnostic binding")
        read_source(source, record["layer_sha256"])
        screens.append(dict(record, receipt=path.relative_to(out).as_posix()))
    index = dict(rounds=rows, screens=sorted(screens, key=lambda row: row["started"]))
    if publish is None:
        save(out / "rounds.json", index)
        if out.name != storage.PRIVATE:
            return
    from graph_rsi.experiment.publication import render
    try:
        render(out, publish or storage.root(out), state, index, parents, submitted, hp)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        if strict or publish is not None:
            raise
        print(f"实验记录已保存，按轮导出失败（{exc}）。可用 graph_rsi.experiment.rounds 重建。", file=sys.stderr)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="从已保存的实验回执与源码重建 rounds.json")
    parser.add_argument("run", type=Path)
    parser.add_argument("--publish", type=Path, help="在新目录中生成按轮报告，保留原任务文件")
    parser.add_argument("--hp", type=Path, help="含任务所用提交的 HyperParallel Git 仓库")
    args = parser.parse_args()
    directory = storage.ledger(args.run.resolve(strict=True))
    with exclusive(directory):
        state = load(directory / "campaign.json")
        for event in state["events"]:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", event["id"]) or load(directory / (event["id"] + ".json")) != event:
                raise ValueError("Changed receipt")
        target = args.publish.absolute() if args.publish else None
        if target is not None:
            if target.resolve().is_relative_to(storage.root(directory)):
                parser.error("另存的报告目录必须独立于原任务")
            target.mkdir(parents=True)
        export(directory, state, publish=target, hp=args.hp, strict=True)
