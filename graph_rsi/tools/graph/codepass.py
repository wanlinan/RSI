"""Run trusted Python passes in the isolated NPU preflight worker.

Each source is the exact file content covered by the trial manifest. Execution
has full Python privileges. Structural checks here complement the worker's
independent training checks and do not sandbox the code or prove equivalence.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math


def _digest(value):
    # Preserve order, scalar types and the sign of floating-point zero.
    return hashlib.sha256(json.dumps(value, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _target(target):
    import torch

    if type(target) is str:
        return target
    if isinstance(target, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
        return str(target)
    module = getattr(target, "__module__", None)
    name = getattr(target, "__qualname__", None)
    if type(name) is str:
        return module + "." + name if type(module) is str else name
    return type(target).__qualname__


def _argument(value, ref=None):
    """Keep argument positions and nested structure without rendering tensors."""
    import torch

    if isinstance(value, torch.fx.Node):
        return {"node": value.name if ref is None else ref(value)}
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"float": value.hex()}
    if type(value) is complex:
        return {"complex": [_argument(value.real, ref), _argument(value.imag, ref)]}
    if isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format,
                          torch.SymInt, torch.SymBool, torch.SymFloat)):
        return {type(value).__name__: str(value)}
    if isinstance(value, slice):
        return {"slice": [_argument(item, ref) for item in (value.start, value.stop, value.step)]}
    if isinstance(value, tuple):
        return {type(value).__name__: [_argument(item, ref) for item in value]}
    if isinstance(value, list):
        return [_argument(item, ref) for item in value]
    if isinstance(value, dict):
        return {"dict": [[_argument(k, ref), _argument(v, ref)] for k, v in value.items()]}
    return {"opaque": type(value).__qualname__}


def _operation(node, ref=None):
    return dict(op=node.op, target=_target(node.target),
                args=[_argument(arg, ref) for arg in node.args],
                kwargs={key: _argument(arg, ref) for key, arg in node.kwargs.items()})


def _fingerprint(gm):
    # Use graph positions for edges. A cosmetic rename cannot earn a hit.
    positions = {node: i for i, node in enumerate(gm.graph.nodes)}
    return _digest([_operation(node, positions.__getitem__) for node in positions])


def _interface(gm):
    inputs = [(n.name, _operation(n, lambda _: None)) for n in gm.graph.nodes if n.op == "placeholder"]
    outputs = [n for n in gm.graph.nodes if n.op == "output"]
    if len(outputs) != 1 or len(outputs[0].args) != 1:
        raise ValueError("Expected one FX output")
    # Producers can change. Retain the trainer's nested output structure.
    return _digest([inputs, _argument(outputs[0].args[0], lambda _: None)])


def _layout(value):
    if value is None:
        return {}
    import torch
    from torch.fx.passes.shape_prop import TensorMetadata

    if isinstance(value, (torch.Tensor, TensorMetadata)):
        layout = dict(dtype=str(value.dtype), requires_grad=value.requires_grad)
        if isinstance(value, TensorMetadata):
            if value.stride is not None:
                layout["stride"] = _argument(list(value.stride))
        else:
            layout["device"] = str(value.device)
            if value.is_nested:
                return dict(layout, nested=True)
            if value.layout == torch.strided:
                layout["stride"] = _argument(list(value.stride()))
                layout["offset"] = _argument(value.storage_offset())
        layout["shape"] = _argument(list(value.shape))
        return layout
    if isinstance(value, (list, tuple)):
        return dict(outputs=[_layout(item) for item in value])
    return {}


def _metadata(node):
    meta = node.meta
    row = _layout(meta.get("val", meta.get("tensor_meta")))
    row["phase"] = "backward" if meta.get("autograd_backward") else "forward"
    row["recomputed"] = bool(meta.get("ac_recomputed"))
    # The post-sharding bucket layout takes precedence over stale pre-shard
    # placeholder sizes. Export only bounded shape and dtype metadata.
    if "fsdp_bucket_spec" in meta:
        spec = meta["fsdp_bucket_spec"]
        fields = ("input_shape", "output_shape")
        row["fsdp_bucket_spec"] = None
        if (isinstance(spec, dict) and all(isinstance(spec.get(k), (list, tuple))
                and 0 < len(spec[k]) <= 32
                and all(type(d) is int and 0 < d < 2**63 for d in spec[k]) for k in fields)):
            dtype = str(spec.get("dtype"))
            if spec.get("dtype") is not None and len(dtype) <= 48 and dtype.removeprefix("torch.").isidentifier():
                row["fsdp_bucket_spec"] = dict(input_shape=list(spec["input_shape"]),
                                               output_shape=list(spec["output_shape"]), dtype=dtype)
    for key in ("comm_type", "comm_group", "fsdp_bucket_id", "fsdp_compute_dtype",
                "fsdp_degree", "param_name", "state_idx", "is_param"):
        if key in meta:
            row[key] = _argument(meta[key])
    return row


def _graph(gm):
    import torch

    rows = []
    for node in gm.graph.nodes:
        row = dict(name=node.name, **_operation(node), **_metadata(node),
                   inputs=[n.name for n in node.all_input_nodes], users=[n.name for n in node.users])
        if isinstance(node.target, torch._ops.OpOverload):
            schema = node.target._schema
            row.update(mutable=schema.is_mutable,
                       alias_inputs=[a.name for a in schema.arguments if a.alias_info is not None],
                       aliases=any(r.alias_info is not None for r in schema.returns))
        rows.append(row)
    return rows


def _changes(before, after):
    def index(rows):
        return {row["name"]: _digest([row[k] for k in ("op", "target", "args", "kwargs")]) for row in rows}

    old, new = index(before), index(after)
    changed = {name for name in old.keys() | new.keys() if old.get(name) != new.get(name)}
    # Include pure scheduling changes without counting shifts caused by deletions.
    for left, right in zip((n for n in old if n in new), (n for n in new if n in old), strict=True):
        if left != right:
            changed.update((left, right))
    targets = {row["target"] for rows in (before, after) for row in rows if row["name"] in changed}
    return sorted(changed), sorted(targets)


def _bind_kernel(gm, targets, kernel):
    """Replace only the implementation of named pure ATen calls, atomically."""
    import torch
    from graph_rsi.tools.profiler.fx import _barrier

    nodes = {node.name: node for node in gm.graph.nodes}
    signature = inspect.signature(kernel)
    selected = []
    for name in targets:
        node = nodes.get(name)
        if node is None:
            raise ValueError(f"Missing runtime target {name}")
        op = node.target
        if _target(op) == _target(kernel):
            continue  # Immediate idempotence replay uses a fresh namespace with the same source SHA.
        if (node.op != "call_function" or not isinstance(op, torch._ops.OpOverload)
                or not op._schema.name.startswith("aten::")
                or any(arg.alias_info is not None for arg in (*op._schema.arguments, *op._schema.returns))
                or _barrier(dict(target=str(op), mutable=op._schema.is_mutable, impure=node.is_impure(),
                                 comm_type=node.meta.get("comm_type"), fsdp_bucket_id=node.meta.get("fsdp_bucket_id")))):
            raise ValueError(f"Runtime target {name} must be a pure, non-aliasing ATen call")
        try:
            signature.bind(*node.args, **node.kwargs)
        except TypeError as exc:
            raise ValueError(f"Kernel signature does not match {name}: {exc}") from exc
        selected.append(node)
    for node in selected:
        node.target = kernel


def _apply(gm, code, name):
    namespace = {"__name__": name}
    exec(code, namespace)
    if "targets" in namespace and "kernel" in namespace and "rewrite" not in namespace:
        return _bind_kernel(gm, namespace["targets"], namespace["kernel"])
    rewrite = namespace.get("rewrite")
    if not callable(rewrite):
        raise ValueError("Expected rewrite(gm) or targets and kernel")
    return rewrite(gm)


def apply_source(gm, source):
    """Execute one frozen layer with the same kernel identity as preflight."""
    name = "graph_pass_" + hashlib.sha256(source).hexdigest()
    return _apply(gm, compile(source, f"<{name}>", "exec", dont_inherit=True), name)


def _run(gm, code, name, *, native_bucket=False, native_grad=False, upstream=None):
    interface = _interface(gm)
    metadata = {n: _metadata(n) for n in gm.graph.nodes}
    if upstream is not None:
        from graph_rsi.tools.graph import upstream_guard
        upstream_guard.validate(upstream)
    from graph_rsi.tools.profiler import fx as prof_fx
    schedule = prof_fx.snapshot(gm)
    result = _apply(gm, code, name)
    if result is not None and result is not gm:
        raise ValueError("rewrite(gm) must mutate in place and return None or gm")
    gm.graph.lint()
    if _interface(gm) != interface:
        raise ValueError("Changed FX input or output interface")
    # The two literal-only primitives perform their own collective-plan checks.
    # Grad scheduling may reorder nodes but may not add, remove or edit any.
    if native_grad and schedule != prof_fx.snapshot(gm):
        raise ValueError("Gradient overlap changed node semantics")
    if upstream is not None:
        # Use the same collective check on every rank on both idempotence passes.
        upstream_guard.verify(gm, schedule, prof_fx.snapshot(gm), original=metadata)
    elif not (native_bucket or native_grad) and prof_fx.needs_check(gm, schedule):
        prof_fx.check_schedule(gm, schedule)
    for node in gm.graph.nodes:
        if node in metadata and _metadata(node) != metadata[node]:
            raise ValueError(f"Changed layout or training metadata on {node.name}")
    gm.recompile()
    return _fingerprint(gm)


def _sources(sources):
    if not isinstance(sources, list) or any(type(source) is not bytes for source in sources):
        raise ValueError("Expected an ordered list of trusted Python source bytes")
    return list(sources)


def transform(gm, sources):
    """Edit a fresh joint graph, recording the structural effect of each file.

    A pass must change the graph once and leave it stable on immediate replay.
    Discard the worker's graph on failure. Hits count changed nodes per file.
    """
    sources = _sources(sources)
    gm.graph.lint()
    before = current = _fingerprint(gm)
    rows = _graph(gm)
    edits = []
    for source in sources:
        import ast

        from graph_rsi.comm_pass import request
        from graph_rsi.tools.graph.review import hp_request
        upstream = hp_request(ast.parse(source)) if b"hyper_parallel" in source and b"PassConfig" in source else None
        native = request(ast.parse(source)) if b"optimize_communication" in source else None
        bucket = bool(native and native["mode"].startswith("bucket_"))
        grad = bool(native and native["mode"] == "grad_ready")
        sha = hashlib.sha256(source).hexdigest()
        name = "graph_pass_" + sha
        code = compile(source, f"<{name}>", "exec", dont_inherit=True)
        updated = _run(gm, code, name, native_bucket=bucket, native_grad=grad, upstream=upstream)
        if updated == current:
            raise ValueError("no_effect")
        if _run(gm, code, name, native_bucket=bucket, native_grad=grad, upstream=upstream) != updated:
            raise ValueError("Pass must be idempotent")
        result = _graph(gm)
        changed, targets = _changes(rows, result)
        edits.append(dict(sha256=sha, before=current, after=updated, changed=changed, targets=targets))
        current, rows = updated, result
    if sources and before == current:
        raise ValueError("no_effect")
    return dict(before=before, after=current, hits=[len(edit["changed"]) for edit in edits],
                edits=edits, graph=rows)
