"""Route isolated roles through the authoritative continuous DSV4.1 controller."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import re
import time
from uuid import uuid4

from .. import lead, npu_bank, npu_chain, npu_lead, npu_memory, prof_lead
from ..infra.source import sha
from ..instrument import STR, tool
from ..loop import load, save
from .server import DEVELOPERS


_OPTIONS = dict(container=str, devices=str, recipe=str, inherit_run=Path, profile_run=Path,
                measured_trials=int, wait_devices_s=int, min_gain=float, patience=int, direction_limit=int)


def arguments(cmd):
    group = cmd.add_argument_group("DSV4.1 持续优化，显式 --npu 才会使用远端")
    group.add_argument("--npu", metavar="SSH_ALIAS", help="指定已获授权的 SSH 主机和八卡环境")
    group.add_argument("--resume", action="store_true", help="继续原目录的 NPU 任务，保留原截止时间")
    group.add_argument("--autonomous-pass", dest="autonomous", action="store_true", default=None,
                       help="自主读源码、调用 HyperParallel 上游 Pass 或独立编写，禁止复用 RSI 的 Pass，自动采集候选 Prof")
    group.add_argument("--profile-candidates", action="store_true", default=None,
                       help="每轮分析候选与实际父版，给可验证的计时追加独立八卡采样，保留显存否决")
    group.add_argument("--profile-memory", action="store_true", default=None,
                       help="仅对独立采样启用显存跟踪")
    for option, kind in _OPTIONS.items():
        group.add_argument("--" + option.replace("_", "-"), type=kind)


def requested(args):
    return any((args.npu, args.resume, args.profile_memory, getattr(args, "autonomous", None),
                getattr(args, "profile_candidates", None))) or any(
        getattr(args, k) is not None for k in _OPTIONS)


def catalog(role, view):
    """Provision one decision, never the credentialed device tools themselves."""
    def choice(*values):
        return dict(type="string", enum=list(values))

    if role == "profiler":
        if view.get("task") == "candidate":
            from . import candidate_review
            fields = dict.fromkeys(candidate_review.FIELDS, STR)
            fields["recommendation"] = choice(*candidate_review.options(view["evidence"]))
        else:
            fields = dict.fromkeys(prof_lead.NOTES, STR)
    elif role == "planner":
        fields = dict(developer=choice(*DEVELOPERS, "stop"), reason=STR, query=STR)
        if view.get("overlap_goal"):
            fields["purpose"] = choice("improve", "probe")
        if view.get("refinement"):
            fields["strategy"] = choice("refine", "new")
    elif role in DEVELOPERS:
        if view.get("task") == "research":
            options = ("query", "ready") if view.get("can_finish") else ("query",)
            fields = dict(action=choice(*options), requests=STR)
        else:
            fields = dict(action=choice("propose", "stop"), kind=choice(*view["kinds"], ""),
                          **dict.fromkeys(prof_lead.PLAN, STR))
    elif role == "reviewer":
        fields = dict(verdict=choice("approve", "reject"), reason=STR)
    elif role == "reflection":
        fields = dict.fromkeys(("trigger", "mechanism", "claim", "limits"), STR)
    else:
        raise ValueError("未知角色")
    return [tool("read_" + role, "读取本轮授权的 DSV4.1 证据。", {}),
            tool("submit_" + role, "仅提交角色结论，除源码外为中文单行或要求的标识符。", fields, fields)]


def _check(args):
    if not args.npu or not args.write_pass or not args.trust_python or args.backend not in ("openai", "codex"):
        raise ValueError("设备模式须显式指定 --npu、--write-pass、--trust-python 与 openai 或 codex 后端")
    if args.hp or args.workload_py or args.prof or args.scenario != "normal":
        raise ValueError("设备模式使用固定 DSV4.1 负载，不接受 CPU 或模拟参数")
    if getattr(args, "autonomous", False):
        if args.resume or args.profile_run:
            raise ValueError("自主模式由新任务开启，续跑沿用原任务设置，必须采集当前父版")
        args.profile_candidates = True
    if args.resume:
        frozen = (*_OPTIONS, "memory", "budget_s", "target_speedup", "profile_memory", "profile_candidates")
        if args.max_rounds != 4 or any(getattr(args, k) is not None for k in frozen):
            raise ValueError("续跑只使用原任务的设备、预算与经验库")
        return
    if not (args.container and args.devices and args.recipe) or not 1 <= args.max_rounds <= 100:
        raise ValueError("需要 --container、--devices、--recipe，且最大候选数为 1 至 100")
    memory = args.memory or args.out.resolve().parent / "device-memory"
    if memory.is_symlink() or (memory.exists() and not memory.is_dir()):
        raise ValueError("--memory 需要可信的 NPU 经验库目录")
    # Check device-only path constraints before deploying; the live scope is bound by lead.prepare.
    npu_memory._file(memory, "0" * 64)
    for path, continuous in ((args.inherit_run, False), (args.profile_run, True)):
        if path is None:
            continue
        if not all((path / f"{name}.json").is_file() for name in ("mission", "campaign", "summary")):
            raise ValueError("继承与采样需要完整的已关闭设备任务")
        mission, state = load(path / "mission.json"), load(path / "campaign.json")
        if (not state.get("closed") or state.get("pending") or not mission.get("device")
                or bool(mission.get("continuous")) != continuous):
            raise ValueError("--inherit-run 只导入旧版单轮结果，--profile-run 只复用已关闭的持续任务")
        device = mission["device"]
        if (device.get("host") != args.npu or device.get("container") != args.container
                or device.get("devices") != args.devices):
            raise ValueError("历史任务与设备配置不匹配")
        if not continuous:
            if not npu_memory.history(memory, device["scope"]):
                raise ValueError("--inherit-run 还需通过 --memory 指向含原验收经验的设备库")
        elif not args.inherit_run:
            best = npu_bank.load_best(memory, device["scope"])
            prof_lead.archive(path, dict(device, recipe=args.recipe.rstrip("/")), best["sha256"] if best else "")


def _sample(value, key=""):
    """Keep every rank of an eight-device group and full shapes in the ranked evidence."""
    if isinstance(value, list):
        limit = 16 if key in ("shape", "stride", "by_op", "ranks", "by_rank", "steps",
                              "hccl_by_rank", "examples", "members", "windows") else 8
        return [_sample(row) for row in value[:limit]]
    if isinstance(value, dict):
        return {k: _sample(v, k) for k, v in value.items()}
    return value


class _DeviceLoop:
    def __init__(self, team, tools, log, defaults):
        self.team, self.call, self.log = team, tools.call, log
        self.limits = {k: defaults[k] for k in ("memory_slack", "memory_mib", "atol", "rtol")}
        self.turn = 0
        self.refusals = []
        self.out = getattr(tools, "out", None)
        self.spec = getattr(tools, "spec", {})
        self.tools = tools
        self.autonomous = bool(self.spec.get("autonomous"))
        self.revision = self.spec["device"]["identity"]["hp"] if self.autonomous else None
        self.directory = []
        self.last_proposal = None
        self.seen = set()
        self.measured_goal = False
        self.graph_pages = {}
        self.replayed = {}
        self.sample_cache = {}
        self.prior_rejections = []
        if hasattr(tools, "out"):
            summaries = sorted(tools.out.glob("api-*/summary.json"), key=lambda p: p.stat().st_mtime)
            for path in summaries[-2:]:
                previous = load(path)
                self.prior_rejections.extend(previous.get("rejections", [])[-3:])
                self.replayed.update(previous.get("replayed", {}))

    def ask(self, role, **evidence):
        attempts = 3 if self.autonomous else 2
        for attempt in range(attempts):
            self.turn += 1
            try:
                return self.team.ask(role, self.turn, dict(mode="npu", limits=self.limits,
                                                           autonomous=self.autonomous, **evidence))
            except RuntimeError as exc:
                if attempt == attempts-1:
                    raise
                if self.autonomous and str(exc).startswith(("Codex 角色请求失败", "Codex 角色请求超时")):
                    time.sleep(3)
                    continue
                if not str(exc).startswith("MCP 拒绝了 " + role):
                    raise
                if evidence.get("task") == "research":
                    evidence["format_correction"] = "仅提交 action=query 与 requests 数组序列化后的单行 JSON 字符串。"
                else:
                    evidence["format_correction"] = ("上次输出未满足结构限制。请重新提交简短单行字段，每项不超过350字。"
                                                     "只有源码可以多行。stop 时除 action 和 observation 外填写空字符串。")

    def graph(self, **filters):
        key = tuple(sorted(filters.items()))
        if key not in self.graph_pages:
            self.graph_pages[key] = self.call("inspect", dict(view="graph", **filters))
        return self.graph_pages[key]

    def neighborhood(self, pos):
        start = max(0, pos - 16)
        rows = []
        for _ in range(3):
            page = self.graph(offset=start)
            rows.extend(page["items"])
            start = page.get("next_offset")
            if start is None or start > pos + 9:
                break
        return [{k: v for k, v in row.items() if k not in ("inputs_count", "users_count", "stride")}
                for row in rows[:26]]

    def diagnose(self, status):
        self.graph_pages.clear()
        reports = {key: _sample(self.call(name, {})) for name, key in prof_lead.READ.items()}
        reports["upstream"] = _sample(self.call("inspect_upstream", {}))
        reports["wait_causes"] = _sample(self.call("inspect_wait_causes", {}))
        if status.get("profile_candidates") and status["analysis_id"] != "archive":
            overview = self.call("inspect_communication_windows", {})
            if not self.autonomous:
                reports["comm_extensions"] = overview.get("capabilities", {})
            reports["overlap_opportunities"] = overview.get("overlap_opportunities", {})
        if status["analysis_id"] != "archive" and (
                status["draft_sha256"] or sum(row["stage"].startswith("profile") for row in status["history"]) > 1):
            reports["comparison"] = _sample(self.call("compare_profiles", {}))
        profile = self.call("inspect", dict(view="profile"))
        sites = reports["fx_dependency"].get("examples", [])
        launch = sites[0].get("launch") if sites else None
        graph = self.graph(offset=max(launch - 6, 0)) if type(launch) is int else self.graph()
        if not graph.get("items"):
            raise ValueError("缺少当前父版的有效 FX 图")
        note = self.ask("profiler", reports=reports, profile=profile, graph=graph,
                        profile_id=status["analysis_id"], parent=status["analysis_parent"])
        self.call("diagnose", dict(context_id=status["context_id"], **note))

    def diagnose_candidate(self, status):
        key = status["candidate_due"]
        doc = self.call("inspect_candidate_evidence", dict(trial_id=key))
        change = self.call("inspect", dict(view="source", trial_id=key))
        prior = change["hypothesis"].get("revision_of")
        predecessor = next((r for r in status["candidate_analyses"] if r["trial_id"] == prior), None)
        note = self.ask("profiler", task="candidate", evidence=doc, hypothesis=change["hypothesis"],
                        changed_layer=change["layers"][-1], parent_diagnosis=status["diagnosis"],
                        preceding_revision=predecessor, min_gain=status["min_gain"])
        self.call("diagnose_candidate", dict(context_id=status["context_id"], trial_id=key, **note))

    def reject(self, reason, digest=None):
        item = dict(turn=self.turn, layer_sha256=digest, reason=reason)
        self.refusals.append(item)
        self.log["rejections"].append(item)
        if self.autonomous and getattr(self.team, "directory", None):
            save(self.team.directory.parent / "rejections.json", self.log["rejections"])
        # With an explicit measurement goal, give other directions a bounded chance
        # to recover from a local static veto without counting it as training.
        if self.measured_goal and len(self.refusals) < 12:
            return None
        return "rejections_limit" if len(self.refusals) >= 3 else None

    def wait_for_slot(self):
        if self.spec.get("candidate_analysis") and self.spec.get("wait_devices_s"):
            from ..npu_transport import wait_idle
            return wait_idle(self.spec["device"], self.spec["wait_devices_s"], self.spec["deadline"])
        return True

    def comparison(self, trial_id):
        if trial_id not in self.sample_cache:
            self.sample_cache[trial_id] = self.call("compare_candidate_profiles", dict(trial_id=trial_id))
        return self.sample_cache[trial_id]

    def propose(self, status):
        action = status["next_action"]
        self.measured_goal = bool(status.get("measured_left"))
        history = status["history"]
        ctx = dict(context_id=status["context_id"])
        evidence = dict(diagnosis=status["diagnosis"], parent=status["analysis_parent"],
                        lessons=self.call("inspect_experience", {})["items"], recent=history[-5:],
                        remaining=status["attempts_left"], missed=status["missed_directions"],
                        target_speedup=status["target_speedup"], measured=status["measured"],
                        min_gain=status["min_gain"], rejected=list(self.refusals[-4:]), phase=action)
        evidence["measured_left"] = status.get("measured_left")
        if status.get("profile_candidates"):
            contrasts = []
            for row in reversed(history):
                if (row.get("candidate_profile") and row["parent"] == status["analysis_parent"]
                        and row["stage"] == "preflight"):
                    outcome = self.comparison(row["id"])
                    cross = outcome.get("cross_rank", {})
                    contrasts.append(dict(direction=row["direction"], id=row["id"], gain=row.get("gain"),
                                          available=outcome["available"], complete=cross.get("complete"),
                                          reason=outcome.get("reason") or cross.get("reason"),
                                          delta=cross.get("delta"), signals=cross.get("signals")))
                    if len(contrasts) >= 10:
                        break
            evidence["candidate_deltas"] = contrasts
            evidence["wait_causes"] = self.call("inspect_wait_causes", {})["rows"][:3]
        evidence["prior_rejections"] = self.prior_rejections
        if self.prior_rejections:
            evidence["revision"] = "此前提案连续未通过。依据当前证据选择不同安全窗口或其他优化机制，禁止照搬。"
        notes = {r["trial_id"] for r in evidence["lessons"]}
        for word in (() if self.autonomous else ("validated",)):
            for row in self.call("inspect_experience", dict(query=word))["items"][:3]:
                if row["trial_id"] not in notes:
                    evidence["lessons"].append(row)
                    notes.add(row["trial_id"])
        evidence["windows"] = _sample(self.call("inspect_fx_dependency", {}))
        evidence["path_steps"] = _sample(self.call("inspect_communication_path", {}).get("steps", []))
        evidence["tried"] = [{k: row.get(k) for k in ("direction", "decision", "reason", "gain")}
                             for row in history if row["stage"] in ("preflight", "verify") and not row.get("restore")]
        from . import window_index
        index = window_index.fetch(self.out, status) if self.out else None
        if index:
            evidence["all_windows"] = index["summary"]
            if not self.autonomous:
                evidence["comm_extensions"] = index["capabilities"]
            if status.get("candidate_analysis") and status.get("window_sha256") and index.get("sites"):
                from . import opportunities
                from . import research
                evidence["overlap_opportunities"] = research.overview(index) if self.autonomous else opportunities.build(index)
                parent = next((row for row in history if row["id"] == status["best_id"]), history[0])
                step_ms = parent.get("step_ms")
                evidence["overlap_goal"] = dict(
                    parent_step_ms=step_ms, required_ms=step_ms * status["min_gain"] if step_ms else None,
                    parent_profile=status["analysis_id"], trials_left=status.get("measured_left"),
                    unit="ms", priority="unprofiled_slowest_rank_step",
                    caution="Union per rank. No summing across ranks. Node distances are not elapsed time.")
        reference = None
        if status.get("candidate_analysis") and action == "trial":
            from . import refinement
            analyses = status["candidate_analyses"]
            evidence["candidate_analyses"] = analyses[-3:]
            if self.out:
                reference = (refinement.select(self.out, status, analyses) if analyses
                             else None if self.autonomous else refinement.seed(self.out, status))
            if reference:
                evidence["refinement"] = {k: v for k, v in reference.items() if k != "source"}
        if self.autonomous:
            if not index or not evidence.get("overlap_goal"):
                raise ValueError("自主设计需要本轮父版的图索引与 Prof")
            # Preserve the authenticated parent and past outcomes. Prior scripts,
            # mechanism recommendations and cookbook entries are not prompts.
            scoped = npu_memory.history(self.tools.memory, self.tools.scope)
            evidence["lessons"] = research.outcomes(self.out, self.tools.scope, status["analysis_parent"], scoped)
        plan = self.ask("planner", **evidence)
        if plan["developer"] == "stop":
            if self.measured_goal and len(self.refusals) < 4:
                return self.reject(dict(planner_stop=plan["reason"], action="复查未探索的安全机制"))
            return "planner_stop"
        revising = plan.get("strategy") == "refine" and reference is not None
        if revising:
            evidence["revision_source"] = reference["source"]
        query = plan["query"][:100]
        if index:
            region = window_index.neighborhood(index, query, any_node=self.autonomous)
            if region:
                evidence["exact_window"] = region
            elif evidence.get("overlap_goal"):
                return self.reject(dict(reason="unknown_target_anchor", query=query,
                                        expected="只填一个已观测的精确 FX 节点名"))
        graph = self.graph(query=query)
        if not graph.get("items") and evidence.get("overlap_goal"):
            return self.reject(dict(reason="missing_bound_graph_node", query=query))
        if not graph.get("items"):
            graph = self.graph(query="fsdp_all_gather")
        if not graph.get("items"):
            graph = self.graph()
        if not graph.get("items"):
            raise ValueError("无法定位有效 FX 节点")
        pos = graph["items"][0].get("position")
        if isinstance(pos, int):
            evidence["nearby"] = self.graph(offset=max(pos - 5, 0))
        count = graph.get("matches", 0)
        if count > 25 and graph.get("next_offset"):
            evidence["other_sites"] = [self.graph(query=query, offset=start)["items"][:5]
                                       for start in (count // 2, count - 6)]
            evidence["other_windows"] = [self.neighborhood(items[0]["position"])
                                         for items in evidence["other_sites"]
                                         if items and type(items[0].get("position")) is int]
        layers = []
        if status["analysis_id"] == "archive":
            layers = self.call("inspect", dict(view="source"))["layers"]
        elif status["best_id"]:
            layers = self.call("inspect", dict(view="source", trial_id=status["best_id"]))["layers"]
        if status["draft_sha256"] and status["analysis_parent"] == status["inherited"]:
            evidence["archived_draft"] = self.call("inspect_draft", {})
        if history and history[-1]["rolled_back"]:
            key = history[-1]["id"]
            trial = self.call("inspect_trial_pressure", dict(trial_id=key))["trial_id"]
            failed = self.call("inspect", dict(view="source", trial_id=trial))
            evidence["failed_layer"] = dict(trial_id=trial, hypothesis=failed["hypothesis"],
                                            source=failed["layers"][-1])
        evidence.update(plan=plan, graph=graph, layer_count=len(layers), last_layer=layers[-1:],
                        related=self.call("inspect_experience", dict(query=query))["items"])
        from .. import npu_review
        evidence["python_api"] = npu_review.python_api()
        if self.autonomous:
            from . import research
            evidence.pop("last_layer", None)
            evidence.pop("related", None)
            if (self.last_proposal and self.last_proposal["parent"] == status["analysis_parent"]
                    and self.last_proposal["query"] == query and self.refusals):
                evidence["previous_rejected"] = self.last_proposal["proposal"]
            try:
                evidence["research_history"] = research.investigate(self, plan["developer"], evidence, index)
            except ValueError as exc:
                return self.reject(str(exc)[:260])
        author = self.ask(plan["developer"], **evidence,
                          kinds=["schedule"] if action == "draft" else ["schedule", "rewrite"])
        author_turn = self.turn
        if author["action"] == "stop":
            if status.get("measured_left"):
                return self.reject(dict(unsupported_query=query, evidence=author["observation"][:420]))
            return "developer_stop"
        if not author["kind"]:
            return self.reject("需要选择与实现一致的优化类型")
        source = author["source"]
        if self.autonomous:
            self.last_proposal = dict(parent=status["analysis_parent"], query=query, proposal=author)
        digest = sha(source.encode())
        if revising and source.strip() == reference["source"].strip():
            return self.reject("需要修改所引用的候选层", digest)
        key = (action, status["analysis_parent"], digest)
        if key in self.seen or source in layers:
            return self.reject("不得重复已有层或已驳回的源码", digest)
        self.seen.add(key)
        if not re.fullmatch("[a-z][a-z0-9_]{1,47}", author["direction"]):
            return self.reject("direction 需为小写英文开头的 2 至 48 位小写英文、数字或下划线", digest)
        try:
            if self.autonomous:
                research.check_layer(source.encode())
                research.origin(author, evidence["research_history"], self.revision)
            chain = sha(npu_chain.pack([*layers, source]))
        except ValueError as exc:
            return self.reject(str(exc)[:300], digest)
        if any(row["sha256"] == chain for row in history):
            return self.reject("本父版上已实测过相同源码", digest)
        review = self.ask("reviewer", **evidence, proposal=author, layer_sha256=digest, chain_sha256=chain)
        review_turn = self.turn
        if review["verdict"] != "approve":
            return self.reject(review["reason"], digest)
        if self.call("inspect", {})["next_action"] == "finish":
            return None
        fields = {k: author[k] for k in prof_lead.PLAN}
        if action == "draft":
            reply = self.call("draft", dict(**ctx, **fields))
            if "replay" in reply:
                return self.reject(_sample(reply["replay"]), digest)
        else:
            replay_key = None
            gradient = False
            if not self.autonomous:
                import ast
                from ..comm_pass import request
                native = request(ast.parse(source.removeprefix("\ufeff")))
                gradient = native and native["mode"] == "grad_ready"
            if evidence.get("overlap_goal"):
                fields.update(overlap_anchor=query, overlap_purpose=plan["purpose"])
            if gradient and author["kind"] != "rewrite":
                return self.reject("梯度准备链调度需要按受审结构改写提交", digest)
            if author["kind"] == "schedule" or gradient:
                replay_args = dict(**ctx, source=source)
                if self.autonomous:
                    replay_args["target_node"] = query
                replay = self.call("replay_schedule", replay_args)["replay"]
                if replay.get("valid") is not True or replay.get("available") is not True:
                    return self.reject(dict(reason=replay.get("reason"), query=query, direction=author["direction"],
                                        mechanism=author["mechanism"], examples=replay.get("examples", [])[:2]), digest)
                if self.call("inspect", {})["next_action"] == "finish":
                    return None
                if self.autonomous and not region.get("site"):
                    if not replay.get("target_changed"):
                        return self.reject(dict(reason="unchanged_target", query=query), digest)
                elif evidence.get("overlap_goal") and (self.autonomous or gradient or plan["developer"] == "comm"
                                                       or replay.get("affected_launches")):
                    from .overlap import validate_hit
                    mismatch = validate_hit(index, query, replay)
                    if mismatch:
                        return self.reject(mismatch, digest)
                    self.log.setdefault("overlap_replays", []).append(dict(
                        parent=status["analysis_parent"], chain=chain, anchor=query, purpose=plan["purpose"],
                        affected=replay.get("affected_launches", replay.get("planned_launches"))))
                if replay.get("order_sha256"):
                    replay_key = status["analysis_parent"] + ":" + replay["order_sha256"]
                    if replay_key in self.replayed:
                        return self.reject(dict(reason="duplicate_schedule_on_parent",
                                                previous=self.replayed[replay_key], direction=author["direction"]), digest)
            # Wait without submitting, holding a device lock, or consuming a trial.
            if not self.wait_for_slot():
                return "waiting_for_devices"
            if self.spec.get("wait_devices_s") and self.call("inspect", {})["next_action"] == "finish":
                return None
            # Never retry this call on transport failure. The controller may have persisted pending.
            if self.autonomous:
                fields["authorship"] = research.receipt(self, plan["developer"], author_turn, digest, chain,
                                                        evidence, author, review_turn)
            if revising:
                fields["revision_of"] = reference["trial_id"]
            self.call("trial", dict(**ctx, mode="new", **fields))
            if replay_key:
                self.replayed[replay_key] = author["direction"]
                self.log.setdefault("replayed", {})[replay_key] = author["direction"]
        self.refusals.clear()
        self.prior_rejections.clear()
        self.last_proposal = None
        return None

    def reflect(self, status):
        key = status["lesson_ids_due"][0]
        event = next(row for row in status["history"] if row["id"] == key)
        pressure = self.call("inspect_trial_pressure", dict(trial_id=key))
        proposal = self.call("inspect", dict(view="source", trial_id=pressure["trial_id"]))
        evidence = dict(receipt=event, pressure=_sample(pressure), hypothesis=proposal["hypothesis"])
        if status.get("candidate_analysis"):
            evidence["candidate_diagnosis"] = self.call("inspect_candidate_diagnosis",
                                                       dict(trial_id=pressure["trial_id"]))
        if status.get("profile_candidates"):
            pair = self.comparison(pressure["trial_id"])
            evidence["profile_comparison"] = _sample({k: v for k, v in pair.items() if k != "rank_zero"})
        if event["stage"] == "verify":
            verification = self.call("inspect", dict(view="verification", trial_id=key))
            keys = ("control", "candidate", "memory", "cumulative_memory", "variation", "max_error")
            evidence["windows"] = [_sample({k: row[k] for k in keys if k in row})
                                   for row in verification.get("windows", [])]
        for attempt in range(2):
            note = dict(trial_id=key, **self.ask("reflection", **evidence))
            try:
                npu_memory._check(note)
            except ValueError as exc:
                if attempt:
                    raise
                evidence["correction"] = str(exc)
                continue
            self.call("reflect", dict(context_id=status["context_id"], lessons=[note]))
            return

    def run(self):
        from .client import BudgetExpired

        while True:
            status = self.call("inspect", {})
            action = status["next_action"]
            ctx = dict(context_id=status["context_id"])
            if action == "closed":
                return status
            if action == "wait":
                self.call("wait", {})
            elif action in ("baseline", "restore", "profile"):
                self.call(action, ctx)
            elif action == "confirm":
                self.call(action, dict(**ctx, trial_id=status["confirm_id"]))
            elif action == "finish":
                # An expired job can leave one unreflected receipt. No post-deadline API calls.
                notes = [dict(trial_id=e["id"], trigger="任务收尾时仍有待归档结果",
                              mechanism="未进行模型归因", claim=f'实验 {e["id"]} 的实测结论为 {e["decision"]}',
                              limits="仅记录本次回执，需结合原始指标复查")
                         for e in status["history"] if e["id"] in status["lesson_ids_due"]]
                return self.call("finish", dict(**ctx, lessons=notes, reason=status["stop_reason"]))
            elif action == "inspect_graph":
                if not self.graph().get("items"):
                    raise ValueError("缺少有效的当前图")
            else:
                try:
                    if action == "diagnose":
                        self.diagnose(status)
                    elif action == "diagnose_candidate":
                        self.diagnose_candidate(status)
                    elif action == "reflect":
                        self.reflect(status)
                    elif action in ("draft", "trial"):
                        pause = self.propose(status)
                        if pause:
                            return dict(status, stop_reason=pause)
                    else:
                        raise ValueError("设备控制器返回未知状态")
                except BudgetExpired:
                    if self.call("inspect", {})["next_action"] != "finish":
                        raise


def _exit_status(status):
    if not status["learning_complete"] or not status["measured"] or status["stop_reason"] in (
            "blocked", "profile_failed", "restore_failed", "baseline_failed"):
        return 2
    return 0 if status["target_confirmed"] else 1


def execute(args, defaults):
    from .runner import Team

    _check(args)
    out = args.out.resolve()
    if args.resume:
        _, spec = lead.prepare(Namespace(out=out, resume=True, trust_python=True))
        if (not spec.get("continuous") or not spec.get("analyze_prof")
                or spec.get("device", {}).get("host") != args.npu):
            raise ValueError("需要相同主机上的持续采样任务")
        args.budget_s = max(1, spec["deadline"] - time.time())
    else:
        args.budget_s = args.budget_s or 43200
    folder = out / ("api-" + uuid4().hex)
    team = Team(Namespace(**{**vars(args), "out": folder}))
    if not args.resume:
        _, spec = lead.prepare(Namespace(**vars(args), continuous=True, analyze_prof=True,
                                         seed_pass=None, max_trials=args.max_rounds,
                                         candidate_analysis=bool(getattr(args, "profile_candidates", False))))
    with npu_lead._exclusive(out, ".lead-session.lock"):
        tools = npu_lead.DeviceTools(out)
        if tools.spec != spec:
            raise ValueError("设备任务配置已更改")
        if spec.get("autonomous") and spec["continuous"].get("inherited"):
            from . import research
            research.check_parent((out / "inherited.py").read_bytes())
        if args.resume:
            state = load(out / "campaign.json")
            tools._check_archive(state)
            if state["closed"]:
                path = out / "summary.json"
                status = tools._status(state)
                if path.exists():
                    if load(path)["context_id"] != status["context_id"]:
                        raise ValueError("归档摘要与当前实验不匹配")
                    if spec.get("candidate_analysis") and not (out / "overlap-report.md").exists():
                        from .overlap_report import export
                        export(tools, state)
                else:
                    tools._summary(state)
                return _exit_status(status)
        folder.mkdir()
        team.deadline = min(team.deadline, time.monotonic() + spec["deadline"] - time.time())
        team.start()
        log = dict(backend=args.backend, status="interrupted", rejections=[])
        try:
            status = _DeviceLoop(team, tools, log, defaults).run()
            log.update({k: status[k] for k in ("stop_reason", "measured", "promotions", "target_confirmed",
                                               "best_sha256", "next_action", "learning_complete")})
            log["status"] = "closed" if status["learning_complete"] else "paused"
        finally:
            save(folder / "summary.json", log)
    print(f"设备实验{log['status']}，{status['stop_reason']}，详见 {folder / 'summary.json'}")
    return _exit_status(status)
