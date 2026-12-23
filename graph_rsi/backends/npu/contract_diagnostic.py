"""Failure-only hints for a rejected HyperParallel trace. Never used to authorize training."""
from graph_rsi.experiment.records import json_sha, load

MESSAGE = "HyperParallel edit changed graph interface, layout or collective protocol"
HINTS = {
    "interface": "输入标识或输出嵌套结构变化。检查新增的张量常量和图输入。",
    "input": "输入端点元数据变化。核对占位符、尺寸、类型和布局。",
    "output": "输出端点或其生产者元数据变化。核对返回值的尺寸、步长、偏移量及类型。",
    "protocol": "有序通信签名变化。核对通信类型、组、顺序及输入输出元数据。",
}
FIELDS = ("shape", "dtype", "stride", "offset", "device", "requires_grad", "phase", "recomputed",
          "comm_type", "comm_group", "target", "args", "kwargs", "outputs", "fsdp_bucket_spec")


def _exported_contract(rows):
    from graph_rsi.tools.graph.codepass import _digest
    from graph_rsi.tools.profiler.fx import _barrier

    fields = ("op", "target", "args", "kwargs")
    skip = {*fields, "name", "inputs", "users", "mutable", "alias_inputs", "aliases"}
    metadata = {row["name"]: {k: v for k, v in row.items() if k not in skip} for row in rows}

    def refs(item, interface=False):
        if isinstance(item, list):
            return [refs(v, interface) for v in item]
        if isinstance(item, dict):
            if item.keys() == {"node"}:
                return {"node": None if interface else metadata[item["node"]]}
            return {k: refs(v, interface) for k, v in item.items()}
        return item

    inputs, endpoints, protocol = [], [], []
    output = None
    for row in rows:
        if row["op"] == "output":
            output = refs(row["args"][0], True)
        comm_type = row.get("comm_type")
        collective = comm_type or _barrier(row) in ("collective", "other_comm")
        if row["op"] not in ("placeholder", "output") and not collective:
            continue
        op = {k: row[k] for k in fields}
        meta = metadata[row["name"]]
        if row["op"] == "placeholder":
            inputs.append((row["name"], refs(op, True)))
        if row["op"] in ("placeholder", "output"):
            endpoints.append((meta, refs(op)))
        if collective:
            protocol.append((refs(op), meta, comm_type))
    return [_digest([inputs, output]), endpoints, protocol]


def _field(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in FIELDS:
            if a.get(key) != b.get(key):
                child = _field(a.get(key), b.get(key))
                return key if child == "metadata" else child
        for key in ("node", "tuple", "dict"):
            if key in a and key in b and a[key] != b[key]:
                return _field(a[key], b[key])
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        for x, y in zip(a, b):
            if x != y:
                return _field(x, y)
    return "metadata"


def difference(before, after):
    if before[0] != after[0]:
        return "interface:0:structure"
    for index in (1, 2):
        left, right = before[index], after[index]
        section = "input" if index == 1 else "protocol"
        for i, (a, b) in enumerate(zip(left, right)):
            if a != b:
                if index == 1 and a[1]["op"] == "output":
                    section = "output"
                return f"{section}:{i}:{_field(a, b)}"
        if len(left) != len(right):
            return f"{section}:{min(len(left), len(right))}:count"
    return None


def explain(gm, root, expected, actual):
    """Only report differences if both reconstructed signatures reproduce the real hashes."""
    from graph_rsi.tools.graph.codepass import _graph

    try:
        baseline = _exported_contract(load(root / "profile" / "rank-0-graph.json"))
        current = _exported_contract(_graph(gm))
        if json_sha(baseline) == expected and json_sha(current) == actual:
            return difference(baseline, current)
    except Exception:
        # Old runs may not have a rank-zero FX export. Keep the original rejection.
        return None
    return None
