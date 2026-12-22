"""Validate the imported upstream type and post-pass collective schedule.

This module does not select a transform, set a configuration or edit an FX graph.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path


def validate(request):
    from hyper_parallel.compile.pass_config import PassConfig
    from hyper_parallel.compile.passes.base import GraphPass

    module = request["module"]
    cls = getattr(importlib.import_module(module), request["name"])
    root = Path(os.environ["HP_ROOT"]).resolve(strict=True)
    expected = root.joinpath(*module.split(".")).with_suffix(".py")
    if (not inspect.isclass(cls) or cls is GraphPass or not issubclass(cls, GraphPass)
            or cls.__module__ != module or inspect.isabstract(cls) or cls.__name__ != request["name"]
            or Path(inspect.getfile(cls)).resolve(strict=True) != expected
            or Path(inspect.getfile(PassConfig)).resolve(strict=True) != root / "hyper_parallel/compile/pass_config.py"):
        raise ValueError("Expected the declared GraphPass from the pinned training checkout")
    inspect.signature(cls).bind()
    inspect.signature(cls.run).bind(None, None, None)
    PassConfig(**request["config"]).validate()


def _local(gm, dist):
    from torch.distributed.distributed_c10d import _resolve_process_group
    from graph_rsi.tools.graph.codepass import _graph
    from graph_rsi.tools.profiler.fx import _COMM, _WAIT

    groups = {}
    for row in _graph(gm):
        op = row["target"].removesuffix(".default")
        if not op.startswith(_COMM) or op == _WAIT:
            continue
        name = row.get("comm_group")
        if not name and row.get("args") and isinstance(row["args"][-1], str):
            name = row["args"][-1]
        if not name:
            continue  # Legacy opaque calls must stay fixed, checked separately.
        if name not in groups:
            members = tuple(dist.get_process_group_ranks(_resolve_process_group(name)))
            groups[name] = dict(members=members, sequence=[])
        groups[name]["sequence"].append((op, row.get("state_idx"), row.get("param_name"),
                                         row.get("comm_type"), row.get("fsdp_bucket_id")))
    for info in groups.values():
        info["sequence"] = hashlib.sha256(json.dumps(info["sequence"]).encode()).hexdigest()
    return groups


def check(reports):
    if any(r is None for r in reports):
        raise ValueError("Missing upstream collective report")
    for rank, groups in enumerate(reports):
        for name, item in groups.items():
            members = item["members"]
            if (rank not in members or len(set(members)) != len(members)
                    or any(not 0 <= r < len(reports) or reports[r].get(name) != item for r in members)):
                raise ValueError("Inconsistent upstream communication plan")


def verify(gm, before, after, original=None):
    """Keep opaque effects fixed and compare per-group order on the live ranks."""
    import torch.distributed as dist
    from graph_rsi.tools.profiler.fx import _COMM, _WAIT

    def opaque(records, saved=None):
        groups = []
        for n, (_, _, op, _) in records.items():
            item = json.loads(op)
            target = item["target"].removesuffix(".default")
            args = item.get("args", ())
            meta = saved[n] if saved is not None else n.meta
            if target.startswith(_COMM) and target != _WAIT and not (
                    meta.get("comm_group") or args and isinstance(args[-1], str)):
                groups.append((n, op))
        return groups

    if not dist.is_initialized() or dist.get_world_size() <= 1:
        raise ValueError("Upstream communication changes need live group verification")
    reports = [None] * dist.get_world_size()
    try:
        if opaque(before, original) != opaque(after):
            raise ValueError("Opaque communication changed")
        local = _local(gm, dist)
    except Exception:
        local = None
    dist.all_gather_object(reports, local)
    check(reports)
