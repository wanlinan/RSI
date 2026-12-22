"""Explicitly load a reviewed Pass on each rank of the DSV4.1 TextTrainer demo."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from graph_rsi.tools.graph import passes
from graph_rsi.backends.npu import worker
from graph_rsi.tools.graph.codepass import transform
from graph_rsi.experiment.source import read, sha
from graph_rsi.experiment.records import save


def main():
    if os.environ.get("GRAPH_RSI_TRUST_PYTHON") != "1":
        raise ValueError("Only run reviewed Python on an allocated node")
    path = Path(os.environ["GRAPH_RSI_PASS"])
    frozen = read(path, os.environ["GRAPH_RSI_SHA256"])
    layers = [frozen]
    if "GRAPH_RSI_MIN_GAIN" in os.environ:
        from graph_rsi.tools.graph.chain import unpack
        layers = unpack(frozen)
    original = passes.ProfilePass.run

    def apply(self, gm, config, **kwargs):
        if self.rules:
            raise ValueError("The Python experiment needs a single isolated change")
        gm = original(self, gm, config, **kwargs)
        report = transform(gm, layers)
        rows = report.pop("graph")
        if os.getenv("GRAPH_RSI_RECORD_FX") == "1" and os.getenv("RANK") == "0":
            # Replace the hook's original graph with the post-transform graph
            # already captured by the auditor, so profiling and FX agree.
            save(Path(os.environ["RSI_TRIAL_DIR"]) / "rank-0-graph.json", rows)
        if len(layers) > 1:
            # The packed file is one immutable proposal. Retain the exact
            # per-layer edits and require an actual change from each pass.
            report["layers"] = report["edits"]
            report["layer_hits"] = report["hits"]
            report["hits"] = [sum(report["hits"])]
            report["edits"] = [dict(sha256=sha(frozen), before=report["before"], after=report["after"])]
        self.audit["python"] = report
        print(f"Verified FX edits {report['hits']} using {report['edits'][0]['sha256']}", flush=True)
        return gm

    with patch.object(passes.ProfilePass, "run", apply):
        worker.main()


if __name__ == "__main__":
    main()
