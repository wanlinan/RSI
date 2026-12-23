"""Disposable three-layer screens. No writes to the training ledger, bank or original job."""
from __future__ import annotations

import math
import time
from pathlib import Path
from uuid import uuid4

from graph_rsi.backends.npu import transport
from graph_rsi.experiment.records import json_sha, load, save, sha
from graph_rsi.tools.graph.review import pack


def _root(out):
    root = out / "screens"
    if root.is_symlink():
        raise ValueError("Invalid screen directory")
    if (root / "three-layer").is_symlink():
        raise ValueError("Invalid screen partition")
    return root / "three-layer"


def _device(out, spec):
    root = _root(out)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / "deployment.json"
    original = spec["device"]
    if original.get("executor") != "local" or not spec.get("continuous"):
        raise ValueError("Only the local continuous NPU controller can run a screen")
    if path.is_symlink():
        raise ValueError("Invalid screen deployment")
    if not path.exists():
        device = transport.bind(original["recipe"], original["devices"], original["host"], original["container"],
                                defer_idle=True, executor="local", screen_only=True)
        save(path, device)
    device = load(path)
    if (device["run"] == original["run"] or
            any(device[k] != original[k] for k in ("recipe", "devices", "host", "container", "executor", "identity"))):
        raise ValueError("Screen must use the same immutable inputs in a different deployment")
    binding = load(Path(transport._validate(device)) / "binding.json")
    if binding.get("screen_only") is not True or binding["identity"] != original["identity"]:
        raise ValueError("Expected an isolated screen deployment")
    return device


def _check_ticket(device, record, result):
    """New and cached screens must match the same sealed request and result."""
    ticket = Path(transport._validate(device)) / "tickets" / record["token"]
    request = load(ticket / "request.json")
    if (record["run"] != device["run"] or json_sha(request) != record["request_sha256"]
            or request["sha256"] != record["candidate"] or request["parent_sha256"] != record["parent"]
            or request["members"] != record["members"]
            or (result["decision"] != "blocked" and result != load(ticket / "result.json"))):
        raise ValueError("Stale screening record")
    return request


def _finish(out, spec, device, record):
    """Poll the saved ticket, even on recovery. Never replay a lost start response."""
    while True:
        reply = transport.rpc(device, "poll", token=record["token"])
        if reply.get("missing"):
            raise RuntimeError("Missing screen ticket. Inspect the original job before resuming.")
        if "result" in reply:
            break
        if not reply.get("pending") or time.time() > spec["deadline"] + 90:
            raise RuntimeError("Unresolved screen ticket")
        time.sleep(5)
    result = reply["result"]
    _check_ticket(device, record, result)
    receipt = dict(record, result=result, finished=time.time())
    save(_root(out) / (record["token"] + ".json"), receipt)
    (_root(out) / "active.json").unlink()
    return receipt


def recent(out, spec, parent):
    """Recover an outstanding screen at a research boundary, not as a formal trial."""
    root = _root(out)
    if not root.exists():
        return []
    if (root / "active.json").exists():
        _finish(out, spec, _device(out, spec), load(root / "active.json"))
    records = [load(f) for f in root.glob("?" * 32 + ".json")]
    return sorted((r for r in records if r["parent"] == parent), key=lambda r: r["finished"])


def run(out, spec, parent, candidate, members, direction, *, cpu_map=None, hypothesis=None):
    """Caller holds the continuous session lock and has already waited for idle devices."""
    if not parent or not candidate or spec["deadline"] <= time.time():
        raise ValueError("Missing measured parent or expired experiment")
    mode = "affinity" if cpu_map is not None else "pass"
    if mode == "affinity" and (candidate != parent or members):
        raise ValueError("CPU diagnostics cannot introduce a new Pass")
    parent_id, digest = sha(parent), sha(candidate)
    history = recent(out, spec, parent_id)
    device = _device(out, spec)
    for record in reversed(history):
        if (record["candidate"] == digest and record["mode"] == mode and record["members"] == members
                and record["result"]["decision"] != "blocked"):
            request = _check_ticket(device, record, record["result"])
            if request.get("cpu_map") != cpu_map:
                raise ValueError("Stale screening CPU mapping")
            return record
    token = uuid4().hex
    request = dict(stage="screen", deadline=spec["deadline"], wait_devices_s=spec.get("wait_devices_s", 0),
                   parent_sha256=parent_id, sha256=digest, parent_source=parent.decode(), source=candidate.decode(),
                   members=members)
    if cpu_map is not None:
        request.update(mode="affinity", cpu_map=cpu_map)
    row = dict(token=token, run=device["run"], mode=mode, parent=parent_id, candidate=digest,
               direction=direction, members=members, started=time.time(), formal_trial=False,
               request_sha256=json_sha(request))
    if hypothesis is not None:
        from graph_rsi.experiment.rounds import publish_layer
        from graph_rsi.tools.graph.review import unpack
        row.update(hypothesis=hypothesis, layer_source=f"screens/three-layer/{token}.py")
        publish_layer(out / row["layer_source"], unpack(candidate)[-1])
    save(_root(out) / "active.json", row)
    try:
        transport.rpc(device, "start", token=token, request=request)
    except transport.Disconnected:
        pass
    return _finish(out, spec, device, row)


def summary(r):
    return {k: r[k] for k in ("mode", "candidate", "parent", "direction", "formal_trial", "result")}


def positive(result):
    m = result["metrics"]
    values = [m.get(k) for k in ("gain", "parent_ms", "step_ms")]
    return (result["decision"] == "promising"
            and all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in values)
            and m.get("verified_ranks") == 8 and m.get("reason") == "positive_gain"
            and isinstance(m.get("max_error"), dict) and isinstance(m.get("memory"), dict)
            and values[2] < values[1] and math.isclose(values[0], 1 - values[2] / values[1], abs_tol=1e-8))


def screen(loop, status, author, group, chain):
    """Called after automatic source and full-graph coverage checks."""
    ctx = loop.call("inspect", {})
    if (ctx["next_action"] != "trial" or ctx["context_id"] != status["context_id"]
            or ctx["best_sha256"] != status["analysis_parent"]):
        raise ValueError("Changed parent before screen")
    layers = loop.parent_layers(status)
    parent, proposal = pack(layers), pack([*layers, author["source"]])
    if sha(parent) != status["analysis_parent"] or sha(proposal) != chain:
        raise ValueError("Changed candidate chain")
    hypothesis = {k: author[k] for k in ("observation", "mechanism", "falsifier")}
    record = run(loop.out, loop.spec, parent, proposal, (group or {}).get("targets", []),
                 author["direction"], hypothesis=hypothesis)
    loop.tools.index_rounds()
    note = summary(record)
    loop.log.setdefault("screens", []).append(note)
    loop.team.live.screen = note
    return positive(record["result"])
