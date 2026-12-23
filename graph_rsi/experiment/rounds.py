"""Rebuild the human-readable round index from the controller's locked snapshot."""
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from graph_rsi.experiment.records import exclusive, load, read_source, save, sha
from graph_rsi.tools.graph.review import unpack


def publish_layer(path, layer):
    """Publish the original bytes, including line endings, without executing the candidate."""
    if not path.is_symlink() and path.is_file() and path.read_bytes() == layer:
        return
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(layer)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _summary(event):
    metrics = event.get("metrics", {})
    reason = metrics.get("reason")
    if not reason and event.get("decision") == "rejected":
        failures = (r for w in metrics.get("windows", []) for r in w.get("reasons", []))
        reason = ", ".join(dict.fromkeys(failures)) or None
    keys = ("gain", "cumulative_gain", "max_error", "memory", "mismatch", "pass_lines", "pass_diagnostic",
            "accuracy_diagnostic")
    if event["stage"] == "verify":
        keys += ("gate", "min_gain", "windows", "measurements")
    else:
        keys += ("step_ms", "tokens_per_s", "parent_max_error", "parent_memory",
                 "peak_allocated_mib", "peak_reserved_mib", "contemporary_parent")
    return dict(id=event["id"], decision=event.get("decision", "pending"), reason=reason,
                receipt=event["id"] + ".json" if "decision" in event else None,
                **{key: metrics.get(key) for key in keys})


def export(out: Path, state: dict):
    """One entry per new candidate. Only a matching verification can record acceptance."""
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
        filename = f"round-{number:03d}-{key}.py"
        publish_layer(out / filename, layers[-1])
        digest = sha(layers[-1])
        review = state.get("code_reviews", {}).get(chain)
        if isinstance(review, dict) and (review.get("chain_sha256", chain) != chain
                                        or review.get("layer_sha256", digest) != digest):
            review = None
        hypothesis = trial.get("hypothesis", {})
        rows.append(dict(
            round=number, id=key, decision=decision, reason=reason, direction=trial.get("direction"),
            hypothesis={name: hypothesis.get(name) for name in ("observation", "mechanism", "falsifier")},
            source=key + ".py", sha256=chain, layer_source=filename, layer_sha256=digest,
            parent_id=parent_id, parent_sha256=parent_sha, parent_source=parent_id + ".py" if parent_sha else None,
            parent_receipt=parent_id + ".json" if parent_id else None,
            parent_step_ms=parent_ms, step_ms=step_ms, saved_ms=saved_ms, gain=preflight["gain"],
            preflight=preflight, verify=verification, review=review))
    screens = []
    for path in (out / "screens" / "three-layer").glob("?" * 32 + ".json"):
        if path.is_symlink() or not re.fullmatch(r"[a-f0-9]{32}", path.stem):
            continue
        record = load(path)
        screens.append(dict(receipt=path.relative_to(out).as_posix(),
                            review=state.get("code_reviews", {}).get(record["candidate"]),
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
    save(out / "rounds.json", dict(rounds=rows, screens=sorted(screens, key=lambda row: row["started"])))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="从已保存的实验回执与源码重建 rounds.json")
    parser.add_argument("run", type=Path)
    directory = parser.parse_args().run
    with exclusive(directory):
        state = load(directory / "campaign.json")
        for event in state["events"]:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", event["id"]) or load(directory / (event["id"] + ".json")) != event:
                raise ValueError("Changed receipt")
        export(directory, state)
