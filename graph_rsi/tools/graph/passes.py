"""Capture the joint FX graph just before HyperParallel lowers it."""
import os
from pathlib import Path

from graph_rsi.experiment.records import save
from graph_rsi.tools.graph.codepass import _fingerprint, _graph
from graph_rsi.tools.graph.evidence import graph_summary


class ProfilePass:
    """The NPU workers apply their reviewed Pass after this read-only hook."""

    name = "profile_guided_rewrite"

    def __init__(self, rules, audit):
        if rules:
            raise ValueError("Only the reviewed Python Pass may modify the joint graph")
        self.rules, self.audit = rules, audit

    def run(self, graph_module, pass_config, **kwargs):
        if os.getenv("GRAPH_RSI_RECORD_FX") == "1" and os.getenv("RANK") == "0":
            save(Path(os.environ["RSI_TRIAL_DIR"]) / "rank-0-graph.json", _graph(graph_module))
        keys = ("fsdp_prefetch", "fsdp_grad_overlap", "fsdp_ag_bucketing", "fsdp_rs_bucketing")
        digest = _fingerprint(graph_module)
        self.audit.update(before=digest, after=digest, graph=graph_summary(graph_module),
                          native={k: graph_module.meta[k] for k in keys if k in graph_module.meta})
        return graph_module
