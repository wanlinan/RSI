"""Time a previously audited Pass and a matched control in fresh processes."""
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

from graph_rsi import passes, worker
from graph_rsi.infra.codepass import _fingerprint, _interface
from graph_rsi.infra.source import read


def main():
    # Full transform() with FakeTensor metadata audit and idempotence is a
    # separate preflight. Do not count the audit itself on only one side.
    if os.environ.get("GRAPH_RSI_TRUST_PYTHON") != "1":
        raise ValueError("Explicit trust is required")
    expected = os.environ["GRAPH_RSI_SHA256"]
    mode = os.environ["GRAPH_RSI_VARIANT"]
    if mode not in {"A", "B"} or len(expected) != 64:
        raise ValueError("Need matched control A or candidate B and an audited digest")
    raw = read(Path(os.environ["GRAPH_RSI_PASS"]), expected)
    original = passes.ProfilePass.run

    def apply(self, gm, config, **kwargs):
        if self.rules:
            raise ValueError("Do not combine with other rules")
        gm = original(self, gm, config, **kwargs)
        before, interface = _fingerprint(gm), _interface(gm)
        if mode == "B":
            namespace = {"__name__": "graph_pass_" + expected}
            exec(compile(raw, "frozen_pass.py", "exec", dont_inherit=True), namespace)
            namespace["rewrite"](gm)
            gm.graph.lint()
            gm.recompile()
        after = _fingerprint(gm)
        if (before != after) != (mode == "B") or _interface(gm) != interface:
            raise ValueError("Unexpected graph effect")
        self.audit["comparison"] = dict(variant=mode, sha256=hashlib.sha256(raw).hexdigest(),
                                        before=before, after=after)
        return gm

    with patch.object(passes.ProfilePass, "run", apply):
        worker.main()


if __name__ == "__main__":
    main()
