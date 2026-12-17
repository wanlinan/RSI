"""One fresh training job per trial. The policy can propose changes but cannot score them."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import median
import time

from .judge import MemoryViolation, evaluate, memory_check
from .policy import baseline, designs, label, learn, propose, validate_spec
from .profile import analyze
from .report import render


def source_hashes():
    root = Path(__file__).parent
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.py"))}


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


@contextmanager
def lock(out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / ".running"
    try:
        path.mkdir()
    except FileExistsError as exc:
        raise RuntimeError("目录已有任务，确认没有进程后才可清理遗留的 .running 空目录") from exc
    try:
        yield
    finally:
        path.rmdir()


class NoEffect(ValueError):
    pass


def verify_edits(ranks, spec):
    """A requested pass needs independent evidence from every participating graph."""
    for rank in ranks:
        audit = rank.get("audit", {})
        if (not audit.get("before") or not audit.get("after") or not isinstance(audit.get("native"), dict)
                or not isinstance(audit.get("opportunities"), list)):
            raise ValueError("缺少编译器改图审计")
        hits = audit.get("hits")
        if not isinstance(hits, list) or len(hits) != len(spec["rules"]):
            raise ValueError("改写次数与计划不符")
        if hits and (audit["before"] == audit["after"] or any(type(n) is not int or n <= 0 for n in hits)):
            raise NoEffect(f"rank {rank['rank']} 自定义规则未全部命中")
        native = audit["native"]
        requirements = {
            "fsdp_allgather_prefetch": [("fsdp_prefetch", ("forward", "backward", "sunk"))],
            "fsdp_overlap_grad_reduce": [("fsdp_grad_overlap", ("launches_advanced", "wait_view_nodes_sunk"))],
            "fsdp_bucketing": [(f"fsdp_{k}_bucketing", ("buckets",)) for k in ("ag", "rs")],
        }
        for flag, checks in requirements.items():
            if spec[flag] and not any(native.get(k, {}).get(c, 0) > 0 for k, fields in checks for c in fields):
                raise NoEffect(f"rank {rank['rank']} 原生 {flag} 未改图")


def variation(left, right):
    return abs(left - right) / min(left, right)


class Campaign:
    def __init__(self, system, out, contract, fixed=False, prof=None):
        self.system = system
        self.out, self.cfg, self.fixed = Path(out), contract, fixed
        self.prof = prof
        self.demo = system.identity["backend"] == "simulation"

    def manifest(self, replay=None):
        return dict(contract=self.cfg, fixed=self.fixed, system=self.system.identity,
                    source=source_hashes(), profile=self.prof, replay=replay)

    def check_manifest(self, manifest):
        dst = self.out / "manifest.json"
        if dst.exists() and load(dst) != manifest:
            raise ValueError("代码、环境、外部采样或实验规则发生变化，请另选目录")
        if not dst.exists():
            if any(p.name not in (".running", "check.log") for p in self.out.iterdir()):
                raise ValueError("请使用空目录或已有实验目录")
            save(dst, manifest)

    def run(self, cycles, replay=None):
        with lock(self.out):
            self.check_manifest(self.manifest(replay))
            statefile = self.out / "state.json"
            state = load(statefile) if statefile.exists() else {}
            for _ in range(cycles):
                index = max((int(p.name[6:]) for p in self.out.glob("round-*")
                             if p.name[6:].isdigit()), default=0) + 1
                result = self.run_round(index, state, replay)
                if result["status"] == "stopped":
                    break
            return result

    def run_round(self, index, state, replay=None):
        self.folder = self.out / f"round-{index:04}"
        self.folder.mkdir()
        self.records = []
        self.deadline = time.monotonic() + self.cfg["budget_s"]
        self.profile = None
        self.reference = None
        self.bases = []
        save(self.folder / "policy-in.json", state)
        try:
            self.system.check(self.remaining())
            result = self.search(state, replay)
        except (Exception, KeyboardInterrupt) as exc:
            self.finish(dict(status="aborted", reason=str(exc) or "实验中断", spec=None))
            raise
        self.finish(result)
        save(self.folder / "policy-out.json", state)
        save(self.out / "state.json", state)
        return result

    def finish(self, result):
        result["simulation"] = self.demo
        result["source"] = source_hashes()
        result["limits"] = {k: self.cfg[k] for k in ("memory_slack", "memory_mib", "min_gain")}
        save(self.folder / "decision.json", result)
        (self.folder / "report.md").write_text(
            render(result, self.records, self.profile, self.cfg), encoding="utf-8")
        print(f"{self.folder.name} {result['status']}  {self.folder / 'report.md'}", flush=True)

    def remaining(self):
        t = min(self.cfg["timeout_s"], self.deadline - time.monotonic())
        if t <= 0:
            raise TimeoutError("本轮预算耗尽，停止并撤回本轮建议")
        return t

    def launch(self, path, spec, profiling=False):
        path.mkdir()
        if spec != baseline():
            validate_spec(spec)
        save(path / "request.json", dict(spec=spec, contract=self.cfg, profile=profiling))
        self.system.execute(path, spec, self.remaining(), profile=profiling)
        self.remaining()

    def trial(self, tag, spec, why, *, control=False):
        path = self.folder / f"{len(self.records)+1:02}-{tag}"
        record = dict(name=path.name, spec=spec, why=why, status="ok")
        print(f"  {path.name} {why}", flush=True)
        start = time.monotonic()
        try:
            self.launch(path, spec)
            ranks = [load(path / f"rank-{i}.json") for i in range(self.cfg["world_size"])]
            record["metrics"] = evaluate(ranks, spec, self.cfg, self.reference)
            verify_edits(ranks, spec)
            record["hits"] = ranks[0]["audit"]["hits"]
            record["native"] = ranks[0]["audit"]["native"]
            if control:
                if self.reference is None:
                    self.reference = ranks
            else:
                record["memory"] = memory_check(record["metrics"], self.bases, self.cfg)
                record["gain"] = 1 - record["metrics"]["step_ms"] / self.base_ms
        except (ValueError, RuntimeError, FileNotFoundError) as error:
            if isinstance(error, MemoryViolation):
                record["memory"] = error.metrics
            record["status"] = ("memory" if isinstance(error, MemoryViolation) else
                                "no_effect" if isinstance(error, NoEffect) else "invalid")
            record["reason"] = str(error)
        record["wall_s"] = time.monotonic() - start
        self.records.append(record)
        save(path / "result.json", record)
        with (self.folder / "trials.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        if control and record["status"] != "ok":
            raise RuntimeError("基线无效，" + record["reason"])
        return record

    def profile_for(self, state, target):
        return self.collect_profile(target)

    def collect_profile(self, target, name="profile-job"):
        # Never mix profiled runs with timed baseline or acceptance data.
        path = self.folder / name
        self.launch(path, target, profiling=True)
        ranks = [load(path / f"rank-{i}.json") for i in range(self.cfg["world_size"])]
        for i, rank in enumerate(ranks):
            steps = rank["steps"]
            if (rank["rank"] != i or rank["world_size"] != len(ranks) or rank["spec"] != target
                    or [s["step"] for s in steps] != list(range(1, self.cfg["warmup"] + 3))):
                raise ValueError(f"采样任务 rank {i} 的配置或训练步数不符")
            if target["aclgraph_mode"] == "static" and any(
                    s["captures"] or s["replays"] <= 0 for s in steps[-2:]):
                raise ValueError("采样时未进入稳定回放")
        verify_edits(ranks, target)
        # Some runtime versions aggregate multiple steps into one CSV
        # row. Worker completion above is the authoritative step count.
        return analyze(path / "profile" / "rank_0")

    def prepare(self, state, replay=None):
        prev = state.get("champion") if not self.fixed else None
        if replay:
            self.profile = dict(source="recheck", ops=[], steps=0, comm_fraction=None)
        elif self.prof:
            self.profile = self.prof
        elif self.demo:
            self.profile = self.system.default_profile()
        else:
            self.profile = self.profile_for(state, prev or baseline())
        save(self.folder / "profile.json", self.profile)
        for _ in range(2):
            row = self.trial("base", baseline(), "未调优的联合图", control=True)
            self.bases.append(row["metrics"])
        times = [b["step_ms"] for b in self.bases]
        self.base_ms = median(times)
        self.gate = max(self.cfg["min_gain"], variation(*times))
        if not replay:
            sites = self.reference[0]["audit"]["opportunities"]
            save(self.folder / "designs.json", dict(sites=sites, rules=designs(self.profile, sites)))

    def search(self, state, replay=None):
        self.prepare(state, replay)
        if replay:
            save(self.folder / "designs.json", dict(replaying=replay))
            return self.confirm(replay)
        sites = self.reference[0]["audit"]["opportunities"]
        best, tried, failures = None, [], 0
        for _ in range(self.cfg["candidates"]):
            plan = propose(self.profile, sites, state, tried, best and best["spec"], fixed=self.fixed)
            if plan is None:
                break
            spec, why = plan
            tried.append(spec)
            row = self.trial("screen", spec, why)
            if not self.fixed:
                learn(state, spec, row["status"], row.get("gain", 0))
            failures = failures + 1 if row["status"] == "invalid" else 0
            if failures >= 2:
                state["champion"] = None
                return dict(status="stopped", reason="连续两个无效实验，请检查失败日志", spec=None)
            if row["status"] == "ok" and row["gain"] > (best["gain"] if best else 0):
                best = row
                if not self.fixed:
                    # A previous rewrite may expose a new pattern. Only extend a
                    # measured parent, and rescan every fresh compiled graph.
                    audit = load(self.folder / row["name"] / "rank-0.json")["audit"]
                    for s in audit.get("remaining", []):
                        if not any(label(s) == label(p) for p in sites):
                            sites = [*sites, s]
        state["champion"] = None
        result = self.decide(best)
        if best and not self.fixed:
            if result["status"] == "accepted":
                state["champion"] = best["spec"]
                learn(state, best["spec"], "ok", result["gain"])
            elif "failure" in result:
                learn(state, best["spec"], result["failure"])
        return result

    def decide(self, best):
        if not best or best["gain"] <= self.gate:
            return dict(status="baseline", spec=baseline(), gate=self.gate, reason="初筛收益未超过基线波动与最低门槛")
        return self.confirm(best["spec"])

    def confirm(self, spec):
        windows = []
        failed = None
        failure_details = {}
        for n in (1, 2):
            def control():
                return self.trial(f"control-{n}", baseline(), "交错复测基线", control=True)["metrics"]

            left = control()
            candidates = []
            for _ in range(2):
                row = self.trial(f"confirm-{n}", spec, "独立重启复测初筛冠军")
                if row["status"] != "ok":
                    failed = (row["status"], row["reason"])
                    if row["status"] == "memory":
                        failure_details["failed_memory"] = row["memory"]
                    break
                candidates.append(row["metrics"])
            if failed:
                break
            right = control()
            pair = [left, right]
            self.gate = max(self.gate, variation(left["step_ms"], right["step_ms"]))
            try:
                mem = [memory_check(m, pair, self.cfg) for m in candidates]
            except MemoryViolation as err:
                failed = ("memory", str(err))
                failure_details["failed_memory"] = err.metrics
                break
            base_ms = median(m["step_ms"] for m in pair)
            step_ms = median(m["step_ms"] for m in candidates)
            gain = 1 - step_ms / base_ms
            total_gain = 1 - sum(m["total_ms"] for m in candidates) / sum(m["total_ms"] for m in pair)
            windows.append(dict(base_ms=base_ms, step_ms=step_ms, gain=gain,
                                total_gain=total_gain, max_extra_mib=max(m["max_extra_mib"] for m in mem)))
            if min(w["gain"] for w in windows) <= self.gate or min(w["total_gain"] for w in windows) <= 0:
                failed = ("regression", "交错复测收益不足或含预热的累计耗时退化")
                break
        if failed:
            return dict(status="baseline", spec=baseline(), gate=self.gate, windows=windows,
                        failure=failed[0], reason=failed[1], **failure_details)
        return dict(status="accepted", spec=deepcopy(spec), gate=self.gate, windows=windows,
                    gain=min(w["gain"] for w in windows), reason="两组复测均通过，取较小的步时降幅")
