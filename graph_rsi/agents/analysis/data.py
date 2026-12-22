"""Read-only, paged profiler views. Only the controller knows the capture path."""
from collections import defaultdict
import json

from graph_rsi.tools.profiler import profile, time as prof_time
from graph_rsi.backends.simulation.synthesis import _ALIASES


def kind(name):
    op = name.lower().removeprefix("aten::").removeprefix("aten.").split(".")[0]
    return _ALIASES.get(op, op)


def exports(path):
    """Limit optional local imports to one bounded snapshot of known CSV tables."""
    root = path.absolute()
    if not root.exists() or root.is_symlink() or root.resolve() != root:
        raise ValueError("请指定真实的本地采样路径")
    if root.is_file() and root.name not in (profile._OPS, profile._KERNELS):
        raise ValueError("请指定 Ascend 采样 CSV")
    folders = {0: root.parent} if root.is_file() else prof_time._exports(root)
    files, total = [], 0
    if len(folders) > 128:
        raise ValueError("采样超过 128 个 rank")
    for rank, folder in sorted(folders.items()):
        for name in (profile._OPS, profile._KERNELS, profile._STEPS):
            file = folder / name
            if root.is_file() and file != root and name != profile._STEPS:
                continue
            if not file.exists():
                continue
            if file.resolve() != file or not file.is_file():
                raise ValueError("不支持链接或特殊文件")
            total += file.stat().st_size
            if total > 64 * 1024 * 1024:
                raise ValueError("采样超过 64 MiB，请缩短采集窗口")
            files.append(dict(rank=rank, name=name, bytes=file.stat().st_size))
    return folders, files


def _nodes(graph):
    groups = defaultdict(list)
    for node in graph:
        if (node["op"].startswith("call_") and node.get("phase") == "forward"
                and not node.get("recomputed") and not node.get("mutable") and not node.get("aliases")):
            groups[kind(node["target"])].append(node)
    return groups


def _features(nodes):
    # These are opportunities only. The author and reviewer still need semantic checks.
    signatures = set()
    names = {n["name"] for n in nodes}
    chains = 0
    for n in nodes:
        signatures.add(json.dumps([n.get(k) for k in ("target", "args", "kwargs", "shape", "dtype", "stride")],
                                  sort_keys=True))
        chains += len(names.intersection(n.get("inputs", [])))
    return dict(fx_count=len(nodes), duplicates=len(nodes) - len(signatures), chains=chains)


def _kernels(file, rank, devices):
    for raw in profile._rows(file, ["Type", "Duration(us)"], devices):
        if raw.get("Accelerator Core", "").strip().upper() == "COMMUNICATION":
            continue
        step = raw.get("Step Id", "").strip()
        start = raw.get("Start Time(us)", "").strip()
        event = dict(rank=rank, us=profile._number(raw, "Duration(us)"),
                     step=None if step in ("", "N/A", "-1") else prof_time._step(step),
                     start_us=None if start in ("", "N/A") else profile._number(raw, "Start Time(us)"))
        yield raw["Type"].strip(), event


class Dataset:
    def __init__(self, ctx, path=None):
        self.graph = ctx["joint_graph"]
        self.nodes = _nodes(self.graph)
        primary = ctx["imported_profile"] or ctx["profile"]
        self.origin = primary["source"]
        self.files = [dict(rank=0, name=self.origin, rows=len(primary["ops"]))]
        self.ranks, self.timeline, self.steps = {}, defaultdict(list), {}
        if path:
            folders, self.files = exports(path)
            total = 0
            for rank, root in sorted(folders.items()):
                source = path if path.is_file() else root
                prof = profile.analyze(source)
                if rank == 0 and prof != primary:
                    raise ValueError("rank 0 与实验绑定的采样不同")
                self.ranks[rank] = {op["name"]: op for op in prof["ops"]}
                total += len(prof["ops"])
                step_file = root / profile._STEPS
                if step_file.is_file():
                    for idx, row in enumerate(profile._rows(step_file, ["Stage", profile._COMM], set())):
                        step = prof_time._step(row.get("Step", str(idx)))
                        if (rank, step) in self.steps:
                            raise ValueError("重复的 rank 和步号")
                        self.steps[rank, step] = dict(stage_us=profile._number(row, "Stage"),
                                                     exposed_us=profile._number(row, profile._COMM))
                    total += prof["steps"]
                file = root / profile._KERNELS
                if file.exists() and (path.is_dir() or path.name == profile._KERNELS):
                    devices = set()
                    if prof["source"] == profile._OPS:
                        for _ in profile._rows(root / profile._OPS, [], devices):
                            pass
                    for name, event in _kernels(file, rank, devices):
                        event.update(self.steps.get((rank, event["step"]), dict(stage_us=None, exposed_us=None)))
                        total += 1
                        if total > 150_000:
                            raise ValueError("采样超过 150000 条记录，请缩短采集窗口")
                        self.timeline[name].append(event)
                if total > 150_000:
                    raise ValueError("采样超过 150000 条记录")
        else:
            self.ranks[0] = {op["name"]: op for op in primary["ops"]}
        self.rows = []
        for op in primary["ops"]:
            name = op["name"]
            costs = [rank[name]["us"] for rank in self.ranks.values() if name in rank]
            events = self.timeline.get(name, [])
            self.rows.append(dict(**op, **_features(self.nodes[kind(name)]),
                                  rank_count=len(costs), max_rank_us=max(costs), min_rank_us=min(costs),
                                  kernel_count=len(events), peak_us=max((k["us"] for k in events), default=None),
                                  step_count=len({(e["rank"], e["step"]) for e in events if e["step"] is not None})))

    def samples(self):
        return [({k: v for k, v in row.items() if k != "name"}, self.timeline.get(row["name"], []))
                for row in self.rows]

    def query(self, action, payload):
        params = json.loads(payload)
        if not isinstance(params, dict) or params.keys() - {"name", "offset", "rank", "step", "table"}:
            raise ValueError("expected JSON parameters name/offset/rank/step/table")
        name, offset = params.get("name"), params.get("offset", 0)
        if name is not None and (not isinstance(name, str) or not name):
            raise ValueError("invalid name")
        for key in ("offset", "rank", "step"):
            if key in params and (type(params[key]) is not int or params[key] < 0):
                raise ValueError("invalid integer selector")
        if action != "query_timeline" and any(k in params for k in ("rank", "step", "table")):
            raise ValueError("rank, step, table are timeline filters")
        if action in ("inspect_schema", "list_prof_files") and name:
            raise ValueError("name is not a file path")
        if action == "inspect_schema":
            return dict(columns=list(self.rows[0]), event_fields=["rank", "us", "start_us", "step",
                                                                 "stage_us", "exposed_us"], steps=len(self.steps),
                        source=self.origin, ops=len(self.rows), ranks=len(self.ranks),
                        events=sum(map(len, self.timeline.values())))
        if action == "list_prof_files":
            rows = self.files
        elif action == "query_prof":
            rows = [row for row in self.rows if not name or row["name"] == name]
        elif action == "compare_ranks":
            if not name:
                raise ValueError("name required")
            rows = [dict(rank=r, observation=ops.get(name)) for r, ops in self.ranks.items()]
        elif action == "query_fx_graph":
            rows = [{k: n.get(k) for k in ("name", "target", "phase", "shape", "dtype", "inputs", "users")}
                    for n in self.graph if not name or kind(n["target"]) == kind(name)]
        elif action == "query_timeline":
            if params.get("table", "kernels") == "kernels":
                records = (dict(name=op, **event) for op, series in self.timeline.items()
                           if not name or name == op for event in series)
            elif params["table"] == "steps" and not name:
                records = (dict(rank=r, step=s, **fields) for (r, s), fields in self.steps.items())
            else:
                raise ValueError("use kernels or steps (without name)")
            rows = [event for event in records
                    if all(event[k] == params[k] for k in ("rank", "step") if k in params)]
        else:
            raise ValueError("unknown query")
        page = rows[offset:offset + 8]
        if action == "query_fx_graph":
            for row in page:
                for k in ("inputs", "users"):
                    if row[k] and len(row[k]) > 32:
                        row[k + "_total"] = len(row[k])
                        row[k] = row[k][:32]
        return dict(total=len(rows), items=page, next=offset + 8 if offset + 8 < len(rows) else None)
