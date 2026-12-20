"""Explicitly load a reviewed Pass on each rank of the DSV4.1 TextTrainer demo."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from graph_rsi import passes, worker
from graph_rsi.infra.codepass import transform
from graph_rsi.infra.source import read


def main():
    if os.environ.get("GRAPH_RSI_TRUST_PYTHON") != "1":
        raise ValueError("Only run reviewed Python on an allocated node")
    path = Path(os.environ["GRAPH_RSI_PASS"])
    frozen = read(path, os.environ["GRAPH_RSI_SHA256"])
    original = passes.ProfilePass.run

    def apply(self, gm, config, **kwargs):
        if self.rules:
            raise ValueError("The Python experiment needs a single isolated change")
        gm = original(self, gm, config, **kwargs)
        report = transform(gm, [frozen])
        report.pop("graph")
        self.audit["python"] = report
        print(f"Verified FX edits {report['hits']} using {report['edits'][0]['sha256']}", flush=True)
        return gm

    with patch.object(passes.ProfilePass, "run", apply):
        worker.main()


if __name__ == "__main__":
    main()
