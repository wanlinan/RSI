"""Time a previously audited Pass and a matched control in fresh processes."""
import os
from pathlib import Path
from unittest.mock import patch

from graph_rsi.tools.graph import passes
from graph_rsi.backends.npu import worker
from graph_rsi.tools.graph.codepass import _fingerprint, _interface
from graph_rsi.experiment.source import read, sha


def main():
    # Full transform() with FakeTensor metadata audit and idempotence is a
    # separate preflight. Do not count the audit itself on only one side.
    if os.environ.get("GRAPH_RSI_TRUST_PYTHON") != "1":
        raise ValueError("Explicit trust is required")
    expected = os.environ["GRAPH_RSI_SHA256"]
    mode = os.environ["GRAPH_RSI_VARIANT"]
    if mode not in {"A", "B"} or len(expected) != 64:
        raise ValueError("Need matched control A or candidate B and an audited digest")
    candidate = read(Path(os.environ["GRAPH_RSI_PASS"]), expected)
    continuous = "GRAPH_RSI_MIN_GAIN" in os.environ
    parent = os.environ.get("GRAPH_RSI_PARENT_SHA256", "") if continuous else ""
    control = read(Path(os.environ["GRAPH_RSI_PARENT"]), parent) if parent else None
    raw = candidate if mode == "B" else control
    layers = [raw] if raw is not None else []
    if continuous and raw is not None:
        from graph_rsi.tools.graph.chain import unpack
        layers = unpack(raw)
    original = passes.ProfilePass.run

    def apply(self, gm, config, **kwargs):
        if self.rules:
            raise ValueError("Do not combine with other rules")
        gm = original(self, gm, config, **kwargs)
        before, interface = _fingerprint(gm), _interface(gm)
        for layer in layers:
            namespace = {"__name__": "graph_pass_" + sha(layer)}
            exec(compile(layer, "frozen_pass.py", "exec", dont_inherit=True), namespace)
            namespace["rewrite"](gm)
            gm.graph.lint()
            gm.recompile()
        after = _fingerprint(gm)
        if (before != after) != (raw is not None) or _interface(gm) != interface:
            raise ValueError("Unexpected graph effect")
        audit = dict(variant=mode, sha256=expected, before=before, after=after)
        if continuous:
            audit.update(parent_sha256=parent, min_gain=float(os.environ["GRAPH_RSI_MIN_GAIN"]))
        self.audit["comparison"] = audit
        return gm

    with patch.object(passes.ProfilePass, "run", apply):
        worker.main()


if __name__ == "__main__":
    main()
