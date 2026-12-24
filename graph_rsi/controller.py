"""Lead steers, optimizer researches and authors, reviewer comments on submitted code."""
from __future__ import annotations

import re
import time
from contextlib import nullcontext

from graph_rsi.experiment import profiling as prof_lead
from graph_rsi.experiment.judge import DSV41_PARALLELISM
from graph_rsi.experiment.records import load, save, sha
from graph_rsi.memory import bank
from graph_rsi.tools import research
from graph_rsi.tools.graph import parallel_strategy, window_index
from graph_rsi.tools.graph.review import check_rewrite_contract, pack, runtime_targets


def _sample(value, key=""):
    """Keep every rank of an eight-device group and full shapes in the ranked evidence."""
    if isinstance(value, list):
        limit = 16 if key in ("shape", "stride", "by_op", "ranks", "by_rank", "steps",
                              "hccl_by_rank", "examples", "members", "windows") else 8
        return [_sample(row) for row in value[:limit]]
    if isinstance(value, dict):
        return {k: _sample(v, k) for k, v in value.items()}
    return value


def _lead_recent(events):
    """Label inherited work separately from the latest layer in the Lead's brief."""
    recent = []
    for event in events[-8:]:
        # The latest report is handed off in proposal, never repeat it in receipts.
        row = _sample({k: v for k, v in event.items() if k != "hypothesis"})
        if "hits" in row:
            row["chain_hits_by_rank"] = row.pop("hits")
        layers = event.get("layer_hits")
        if (event.get("stage") == "preflight" and isinstance(layers, list) and layers
                and all(isinstance(rank, list) and rank for rank in layers)):
            # Read from the complete chain, not the first eight entries in _sample.
            row["added_layer_hits_by_rank"] = [rank[-1] for rank in layers]
            del row["layer_hits"]
        recent.append(row)
    return recent


class Controller:
    def __init__(self, team, tools, log, defaults):
        self.team, self.call, self.log = team, tools.call, log
        self.limits = {k: defaults[k] for k in ("memory_slack", "memory_mib", "atol", "rtol")}
        self.turn = 0
        self.profile_id = None
        self.refusals = []
        self.out = getattr(tools, "out", None)
        self.spec = getattr(tools, "spec", {})
        self.tools = tools
        self.autonomous = bool(self.spec.get("autonomous"))
        self.revision = self.spec["device"]["identity"]["hp"] if self.autonomous else None
        self.directory = []
        self.last_proposal = None
        self.guidance = self.guidance_key = self.review = self.review_assessment = None
        self.current_objective = None
        self.seen = set()
        self.measured_goal = False
        self.graph_pages = {}
        self.replayed = {}
        self.strategy_runs = []
        self.sample_cache = {}
        self.operator_cache = {}
        self.rank_context = {}
        self.prior_rejections = []
        self.pause_request = None
        if hasattr(tools, "out"):
            summaries = sorted(tools.out.glob("api-*/summary.json"), key=lambda p: p.stat().st_mtime)
            for path in summaries:
                self.strategy_runs.extend(load(path).get("strategy_runs", []))
            for path in summaries[-2:]:
                previous = load(path)
                self.prior_rejections.extend(previous.get("rejections", [])[-3:])
                self.replayed.update(previous.get("replayed", {}))

    def run(self):
        from graph_rsi.agents.client import BudgetExpired

        while True:
            status = self.call("inspect", {})
            self.profile_id = status.get("analysis_id")
            self.current_objective = self.objective(status)
            action = status["next_action"]
            ctx = dict(context_id=status["context_id"])
            if self.review is None and action in ("diagnose_candidate", "reflect", "trial", "diagnose", "finish"):
                last = next((r for r in reversed(status["history"]) if r["stage"] == "preflight"
                             and not r.get("restore")), None)
                if last and self.out:
                    self.review = load(self.out / "campaign.json").get("code_reviews", {}).get(last["sha256"])
                    if getattr(self.team, "live", None):
                        self.team.live.review = self.review
            if action == "closed":
                return status
            archive = getattr(getattr(self.team, "live", None), "archive", None)
            if archive and action in ("diagnose", "diagnose_candidate", "reflect"):
                archive(status)
                continue
            if action == "wait":
                self.call("wait", {})
            elif action in ("baseline", "restore", "profile"):
                self.call(action, ctx)
            elif action == "confirm":
                self.call(action, dict(**ctx, trial_id=status["confirm_id"]))
            elif action == "finish":
                # A direct campaign can end right after verification, without another proposal.
                if ((self.review or {}).get("comments") and not self.review_assessment
                        and status.get("seconds_left", 0) >= 60 and "analysis_parent" in status):
                    try:
                        self.steer(status)
                    except (RuntimeError, OSError, ValueError, KeyError) as exc:
                        self.log["final_advice_error"] = type(exc).__name__
                # An expired job can leave one unreflected receipt. No post-deadline API calls.
                notes = [dict(trial_id=e["id"], trigger="任务收尾时仍有待归档结果",
                              claim=f'实验 {e["id"]} 的实测结论为 {e["decision"]}',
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

    def ask(self, role, **evidence):
        if role == "optimizer" and "brief" not in evidence:
            evidence["objective"] = self.current_objective
            if evidence.get("task") in ("candidate", "reflect") and evidence.get("trial_id"):
                costs = self.operator_costs(evidence["trial_id"])
                if costs.get("available"):
                    evidence["operator_deltas"] = costs
            evidence.setdefault("profile_id", self.profile_id)
            evidence.setdefault("parallelism", DSV41_PARALLELISM)
            if self.guidance:
                evidence["guidance"] = self.guidance
            if self.review_assessment:
                evidence["review_assessment"] = self.review_assessment
            if self.review and not getattr(self.team, "live", None):
                evidence["code_review"] = self.review
        advisory = role == "reviewer" or (role == "lead" and (self.review or {}).get("comments"))
        attempts = 1 if advisory else (3 if self.autonomous else 2)
        for attempt in range(attempts):
            self.turn += 1
            try:
                view = dict(mode="npu", limits=self.limits, autonomous=self.autonomous, **evidence)
                result = self.team.ask(role, self.turn, view)
                if (role == "optimizer" and evidence.get("task") in ("submit_pass", "propose")
                        and (self.review or {}).get("comments")):
                    response = result.get("review_response")
                    if not response:
                        response = result.get("report", "").partition("[检视处理]")[2].strip()
                    self._review_note(role, response or None)
                return result
            except RuntimeError as exc:
                if role == "optimizer" and getattr(self.team, "live", None):
                    raise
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
                    evidence["format_correction"] = "按当前接口提交。report 可多行，stop 时除 action 和 report 外填写空字符串。"

    def _review_note(self, role, text):
        """The controller binds a public response to the reviewed chain, never to the next row."""
        if not self.out or not hasattr(self.tools, "record_review_note"):
            return
        path = self.team.directory / role / f"{self.turn:04}.json"
        try:
            self.tools.record_review_note(self.review, role, path, text)
        except (OSError, ValueError, RuntimeError) as exc:
            # A missing annotation must not cause a model retry or prevent device validation.
            self.log.setdefault("review_note_errors", []).append(dict(turn=self.turn, error=type(exc).__name__))

    def operator_costs(self, trial_id):
        """Use only the paired exports for this trial. Missing data never gates a run."""
        if not self.out or not self.spec.get("profile_candidates") or self.spec["device"].get("executor") != "local":
            return {}
        if trial_id not in self.operator_cache:
            from graph_rsi.experiment import operator_deltas
            self.operator_cache[trial_id] = operator_deltas.compare(self.out, trial_id)
        return self.operator_cache[trial_id]

    @staticmethod
    def optimization_goal(status):
        if status.get("until_deadline"):
            return dict(goal="在剩余时间内持续降低当前最优父版的稳态步时，不设累计收益上限。兼容性修正可随性能改动一同验证。")
        return dict(target_speedup=status["target_speedup"])

    @staticmethod
    def preflight_reference(status):
        """Show the measured scale of an incremental win without setting a research gate."""
        best, digest = status.get("best_id"), status.get("best_sha256", status.get("analysis_parent", ""))
        if bool(best) != bool(digest) or status.get("analysis_parent", digest) != digest:
            return {}
        for row in status.get("history", ()):
            if best:
                if (row.get("id") != best or row.get("sha256") != digest
                        or row.get("stage") != "preflight" or row.get("decision") != "keep"):
                    continue
            elif row.get("stage") != "baseline" or row.get("decision") != "ok":
                continue
            ms = row.get("step_ms")
            if type(ms) in (int, float) and 0 < ms < 1e12:
                return dict(parent_id=row["id"], parent_step_ms=ms, required_ms=ms * status["min_gain"])
        return {}

    def objective(self, status):
        goal = self.optimization_goal(status)
        reference = self.preflight_reference(status)
        if reference:
            goal["preflight_reference"] = dict(**reference, criterion="初筛整步节省须严格大于 required_ms")
        return dict(metric="DSV4.1 八卡最慢卡决定的整网无 Prof 稳态步时，越低越好",
                    **goal, min_gain=status["min_gain"],
                    memory=(f"逐卡已分配与预留显存峰值相对原图和父版的增幅均不得超过 {self.limits['memory_slack']:.0%}，"
                            "绝对增量仅作诊断。历史实验按各自验收规则解读。"),
                    timing="初筛相对历史父版。一次性编译耗时不计入稳态。同期差异看 contemporary_parent 与双组 ABBA，"
                           "漂移大或进程中断时避免归因。",
                    promotion="训练数值与显存合规，累计收益为正。两组 ABBA 共用同一门槛，取 min_gain、"
                              "第一组父版波动、第二组父版波动三者的最大值，两组稳态收益都须严格超过它。")

    def steer(self, status):
        """Re-anchor each iteration in measured outcomes, with no approval or code handoff."""
        recent = [r for r in status["history"] if r["stage"] in ("preflight", "verify") and not r.get("restore")]
        # Send packaging errors to the developer without another steering request.
        failures = 0 if getattr(getattr(self.team, "live", None), "workspace", None) else len(self.refusals)
        objective = self.objective(status)
        reference = objective.get("preflight_reference", {})
        key = (status["analysis_parent"], reference.get("parent_id"), len(recent), failures,
               len(self.log.get("screens", [])), (self.review or {}).get("chain_sha256"))
        if key == self.guidance_key:
            return
        progress = {k: status.get(k) for k in ("measured", "measured_left", "attempts_left", "promotions",
                                               "consecutive_misses", "cumulative_verified_gain")}
        if status.get("until_deadline"):
            progress.update(seconds_left=status["seconds_left"], goal="方向不限，连续未晋级时分析实测与框架限制")
        progress["baseline_step_ms"] = next((r.get("step_ms") for r in status["history"]
                                             if r["stage"] == "baseline"), None)
        progress["parent_step_ms"] = reference.get("parent_step_ms")
        last = self.last_proposal
        proposal = {k: last["proposal"][k] for k in ("direction", "report")} if last else {}
        feedback = dict(validation=self.refusals[-2:], screens=self.log.get("screens", [])[-1:])
        if getattr(getattr(self.team, "live", None), "workspace", None):
            from graph_rsi.agents.portfolio import effects, proposal_index
            feedback["same_parent_ms"] = effects(status, proposal_index(self.out))
        if self.pause_request:
            feedback["pause_request"] = self.pause_request
            feedback["question"] = ("是否有新证据或未探索的可行方向？若没有，说明阻碍，允许暂停。"
                                    "不为凑轮次重复送测。")
        if status.get("candidate_analyses"):
            note = status["candidate_analyses"][-1]
            feedback["last_diagnosis"] = {k: note.get(k) for k in ("trial_id", "findings", "next_test")}
            if self.out and self.spec.get("profile_candidates"):
                from graph_rsi.experiment import critical_path
                brief = critical_path.brief(self.out, note["trial_id"])
                if brief.get("available"):
                    feedback["profile_only"] = {k: brief[k] for k in ("trial_id", "mean_delta_ms", "slowest", "signals")}
                    costs = self.operator_costs(note["trial_id"])
                    if costs.get("available"):
                        feedback["profile_only"]["operator_deltas"] = costs
                    if (getattr(getattr(self.team, "live", None), "workspace", None)
                            and self.spec["device"].get("executor") == "local"):
                        key_id = note["trial_id"]
                        if key_id not in self.rank_context:
                            self.rank_context[key_id] = critical_path.rank_context(self.out, key_id)
                        if self.rank_context[key_id]:
                            feedback["profile_only"]["rank_context"] = self.rank_context[key_id]
        reviewed = (self.review or {}).get("comments")
        try:
            result = self.ask("lead", task="steer", objective=objective, parent=status["analysis_parent"],
                              progress=progress, recent=_lead_recent(recent), diagnosis=status.get("diagnosis"),
                              proposal=proposal, feedback=feedback, review=self.review)
        except (RuntimeError, ValueError, OSError) as exc:
            if not reviewed or isinstance(exc, TimeoutError):
                raise
            self.log.setdefault("advice_errors", []).append(dict(turn=self.turn, error=type(exc).__name__))
            result = {"guidance": None}
        self.guidance = result["guidance"]
        self.review_assessment = result.get("review_assessment") if reviewed else None
        if self.review_assessment:
            self._review_note("lead", self.review_assessment)
        self.guidance_key = key

    def revision_context(self, status):
        """Recover the exact failed layer even after a restart or an unsuccessful ABBA."""
        feedback = {}
        view = dict(feedback=feedback)
        if self.refusals:
            feedback["validation"] = self.refusals[-1]
            if (self.last_proposal and self.refusals[-1].get("layer_sha256") ==
                    sha(self.last_proposal["proposal"]["source"].encode())):
                view["failed_layer"] = self.last_proposal["proposal"]["source"]
            return view
        if self.log.get("screens"):
            feedback["screen"] = self.log["screens"][-1]
        last = next((r for r in reversed(status["history"]) if r["stage"] in ("preflight", "verify")
                     and not r.get("restore")), None)
        if last and last.get("rolled_back") and last["parent"] == status["analysis_parent"]:
            trial = next(r for r in status["history"] if r["stage"] == "preflight" and r["sha256"] == last["sha256"])
            change = self.call("inspect", dict(view="source", trial_id=trial["id"]))
            feedback.update(receipt=last, trial_id=trial["id"], hypothesis=change["hypothesis"])
            view["failed_layer"] = change["layers"][-1]
        return view

    def code_review(self, author, digest, chain):
        """Only look at code once validation is under way. Never gate or retry a trial here."""
        review = dict(layer_sha256=digest, chain_sha256=chain)
        try:
            context = getattr(getattr(self.team, "live", None), "review_context", None)
            snippets = context(author["kind"], author["source"]) if context else {}
            response = self.ask("reviewer", task="review", source=author["source"], kind=author["kind"],
                                **review, **({"report": author["report"]} if "report" in author else {}),
                                **({"code_context": snippets} if snippets else {}))
            review["comments"] = response["comments"]
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            # A model/transport failure must not lose a pending device ticket or become a veto.
            review["unavailable"] = type(exc).__name__
        self.review = review
        self.review_assessment = None
        self.log.setdefault("code_reviews", []).append(review)
        self.tools.index_rounds(review)
        if getattr(self.team, "live", None):
            self.team.live.review = review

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
        live = getattr(self.team, "live", None)
        if live:
            return live.diagnose(status)
        reports = {key: _sample(self.call(name, {})) for name, key in prof_lead.READ.items()}
        reports["upstream"] = _sample(self.call("inspect_upstream", {}))
        reports["wait_causes"] = _sample(self.call("inspect_wait_causes", {}))
        if status.get("profile_candidates") and status["analysis_id"] != "archive":
            overview = self.call("inspect_communication_windows", {})
            if "collective_windows" in overview:
                reports["collective_windows"] = overview["collective_windows"]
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
        note = self.ask("optimizer", task="diagnose", reports=reports, profile=profile, graph=graph,
                        profile_id=status["analysis_id"], parent=status["analysis_parent"],
                        min_gain=status["min_gain"], **self.experience(status))
        self.call("diagnose", dict(context_id=status["context_id"], **note))

    def diagnose_candidate(self, status):
        key = status["candidate_due"]
        doc = self.call("inspect_candidate_evidence", dict(trial_id=key))
        change = self.call("inspect", dict(view="source", trial_id=key))
        prior = change["hypothesis"].get("revision_of")
        predecessor = next((r for r in status["candidate_analyses"] if r["trial_id"] == prior), None)
        note = self.ask("optimizer", task="candidate", trial_id=key, evidence=doc, hypothesis=change["hypothesis"],
                        changed_layer=change["layers"][-1], parent_diagnosis=status["diagnosis"],
                        preceding_revision=predecessor, min_gain=status["min_gain"])
        self.call("diagnose_candidate", dict(context_id=status["context_id"], trial_id=key, **note))

    def reject(self, reason, digest=None):
        item = dict(turn=self.turn, layer_sha256=digest, reason=reason)
        self.refusals.append(item)
        self.log["rejections"].append(item)
        if self.autonomous and getattr(self.team, "directory", None):
            save(self.team.directory.parent / "rejections.json", self.log["rejections"])
        # Bound repeated automatic failures without counting them as training.
        if self.spec.get("continuous", {}).get("until_deadline"):
            return None
        if self.measured_goal and len(self.refusals) < 12:
            return None
        return "rejections_limit" if len(self.refusals) >= 3 else None

    def wait_for_slot(self, window=None):
        if self.spec.get("candidate_analysis") and self.spec.get("wait_devices_s"):
            from graph_rsi.backends.npu.transport import wait_idle
            wait = self.spec["wait_devices_s"]
            deadline = self.spec["deadline"]
            while True:
                if wait_idle(self.spec["device"], wait, deadline, window=window):
                    return True
                window = None
                # Keep this exact candidate source in memory while the shared host is busy.
                # No device lock, extra model requests, or ticket until the slot is clear.
                if not self.autonomous or deadline - time.time() < wait + 150:
                    return False
        return True

    def comparison(self, trial_id):
        if trial_id not in self.sample_cache:
            self.sample_cache[trial_id] = self.call("compare_candidate_profiles", dict(trial_id=trial_id))
        return self.sample_cache[trial_id]

    def experience(self, status):
        """Refresh lessons at each decision, even when several trials share a single Prof."""
        parent = status["analysis_parent"]
        if self.autonomous:
            # Autonomous authoring consumes measured outcomes, never historical recipes.
            lessons = research.outcomes(self.out, self.tools.scope, parent, status["lessons"])
        else:
            lessons = []
            seen = set()
            for quality in ("validated", "negative"):
                items = self.call("inspect_experience", dict(query=quality))["items"]
                for row in items:
                    key = row["trial_id"], row["pass_sha256"]
                    if row["qualification"] == quality and key not in seen:
                        lessons.append(row)
                        seen.add(key)
        misses = []
        if self.out and status.get("analysis_id") not in (None, "archive"):
            from graph_rsi.memory import refinement
            misses = refinement.performance_misses(self.out, status)
        return dict(lessons=lessons, performance_misses=misses)

    def planning_evidence(self, status):
        """Bind planning to the measured parent and compatible experience."""
        action, history = status["next_action"], status["history"]
        evidence = dict(diagnosis=status["diagnosis"], parent=status["analysis_parent"],
                        **self.experience(status), recent=history[-5:],
                        remaining=status["attempts_left"], missed=status["missed_directions"],
                        **self.optimization_goal(status), measured=status["measured"],
                        min_gain=status["min_gain"], rejected=list(self.refusals[-4:]), phase=action)
        evidence["measured_left"] = status.get("measured_left")
        accuracy = getattr(self.team, "accuracy", None)
        if accuracy and accuracy.last:
            evidence["accuracy"] = accuracy.last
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
        evidence.update(self.revision_context(status))
        kernel = self.call("inspect_kernel_hardware", {})
        if "operator_signals" in kernel:
            evidence["operator_signals"] = _sample(kernel["operator_signals"])
        evidence["windows"] = _sample(self.call("inspect_fx_dependency", {}))
        evidence["path_steps"] = _sample(self.call("inspect_communication_path", {}).get("steps", []))
        evidence["tried"] = [{k: row.get(k) for k in ("direction", "decision", "reason", "gain")}
                             for row in history if row["stage"] in ("preflight", "verify") and not row.get("restore")]
        index = window_index.fetch(self.out, status) if self.out else None
        if index:
            evidence["all_windows"] = index["summary"]
            evidence["collective_windows"] = window_index.collective_windows(index)
            if not self.autonomous:
                evidence["comm_extensions"] = index["capabilities"]
            if (status.get("candidate_analysis") and status.get("window_sha256")
                    and (index.get("sites") or any(r.get("op") == "call_function" for r in index.get("rows", [])))):
                evidence["overlap_opportunities"] = research.overview(index) if self.autonomous else window_index.opportunities(index)
                evidence["overlap_goal"] = dict(
                    **self.preflight_reference(status),
                    parent_profile=status["analysis_id"], trials_left=status.get("measured_left"),
                    unit="ms", priority="unprofiled_slowest_rank_step",
                    caution="Union per rank. No summing across ranks. Node distances are not elapsed time.")
        reference = None
        if status.get("candidate_analysis") and action == "trial":
            from graph_rsi.memory import refinement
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
        return evidence, index, reference

    def parent_layers(self, status):
        if status["analysis_id"] == "archive":
            return self.call("inspect", dict(view="source"))["layers"]
        if status["best_id"]:
            return self.call("inspect", dict(view="source", trial_id=status["best_id"]))["layers"]
        return []

    def developer_evidence(self, status, evidence, plan, query, graph):
        """Bind the selected graph region and failed layer after planning."""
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
        layers = self.parent_layers(status)
        if status["draft_sha256"] and status["analysis_parent"] == status["inherited"]:
            evidence["archived_draft"] = self.call("inspect_draft", {})
        evidence.update(plan=plan, graph=graph, layer_count=len(layers))
        if not self.autonomous:
            evidence.update(last_layer=layers[-1:], related=self.call("inspect_experience", dict(query=query))["items"])
        from graph_rsi.tools.graph import review as npu_review
        evidence["python_api"] = npu_review.python_api()
        return layers

    def propose(self, status):
        self.measured_goal = bool(status.get("measured_left"))
        live = getattr(self.team, "live", None)
        if not live:
            self.steer(status)
            return self.staged_proposal(status)
        observation = nullcontext()
        if (self.spec.get("candidate_analysis") and self.spec.get("wait_devices_s")
                and self.spec["device"].get("executor") == "local" and status["next_action"] == "trial"):
            from graph_rsi.agents.direct import Direct
            from graph_rsi.backends.npu.transport import IdleWindow
            if isinstance(live, Direct):
                observation = IdleWindow(self.spec["device"]).watch(self.spec["deadline"])
        with observation as window:
            self.steer(status)
            try:
                candidate = live.submission(status)
            except (ValueError, SyntaxError) as exc:
                return self.reject(str(exc)[:300])
        if candidate is None:
            reason = getattr(live, "pause_reason", None)
            if reason:
                self.log.setdefault("pauses", []).append(dict(turn=self.turn, reason=reason,
                                                               measured=status.get("measured")))
            # Share a single explicit request with Lead, never auto-submit a trial.
            if self.measured_goal and reason and not self.pause_request:
                self.pause_request = reason
                self.guidance_key = None
                return None
            return "optimizer_paused"
        return self.validate_candidate(status, window=window, **candidate)

    def staged_proposal(self, status):
        """Compatibility path for backends without a live Codex conversation."""
        action = status["next_action"]
        evidence, index, reference = self.planning_evidence(status)
        if action == "trial" and index and evidence.get("overlap_goal"):
            menu, bindings = parallel_strategy.catalog(index, self.autonomous)
            if bindings or menu["ep"]["groups"] or menu["fsdp"]["total"] > 1:
                evidence["parallel_strategies"] = menu
                evidence["previous_strategies"] = [
                    dict(group=r["group"], direction=r["direction"], count=len(r["positions"]))
                    for r in self.strategy_runs if r["parent"] == status["analysis_parent"]]
        plan = self.ask("optimizer", task="plan", **evidence)
        if plan["developer"] == "stop":
            if self.measured_goal and len(self.refusals) < 4:
                return self.reject(dict(planner_stop=plan["reason"], action="复查未探索的安全机制"))
            return "planner_stop"
        revising = plan.get("strategy") == "refine" and reference is not None
        if revising:
            evidence["revision_source"] = reference["source"]
        query = plan["query"][:100]
        group = None
        if "parallel_strategies" in evidence:
            try:
                group = parallel_strategy.select(index, menu, bindings, plan)
            except ValueError as exc:
                return self.reject(str(exc))
            if group:
                evidence["joint_strategy"] = group
        if index:
            region = window_index.neighborhood(index, query, any_node=self.autonomous)
            if not region and not self.autonomous and plan.get("focus") in ("graph", "memory"):
                region = window_index.operator_window(index, query)
            if region:
                evidence["exact_window"] = region
            elif evidence.get("overlap_goal"):
                return self.reject(dict(reason="unknown_target_anchor", query=query,
                                        expected="只填一个已观测的精确 FX 节点名"))
        graph = self.graph(query=query)
        if not graph.get("items") and evidence.get("overlap_goal"):
            return self.reject(dict(reason="missing_bound_graph_node", query=query))
        layers = self.developer_evidence(status, evidence, plan, query, graph)
        if self.autonomous:
            if (self.last_proposal and self.last_proposal["parent"] == status["analysis_parent"]
                    and self.last_proposal["query"] == query and self.refusals):
                evidence["previous_rejected"] = self.last_proposal["proposal"]
            try:
                if getattr(self.team, "direct_research", False):
                    evidence["research_catalog"] = research.directory(self)
                else:
                    evidence["research_history"] = research.investigate(self, "optimizer", evidence, index)
            except ValueError as exc:
                return self.reject(str(exc)[:260])
        author = self.ask("optimizer", task="propose", **evidence,
                          kinds=["schedule"] if action == "draft" else ["schedule", "rewrite", "runtime", "hp_patch"])
        if "research_catalog" in evidence:
            del evidence["research_catalog"]
            evidence["research_history"] = self.team.source_reads
        return self.validate_candidate(status, evidence, index, author, layers, reference if revising else None)

    def validate_candidate(self, status, evidence, index, author, layers, reference, window=None):
        """Run mandatory automatic checks before sending the exact candidate to the device."""
        action, history = status["next_action"], status["history"]
        live = getattr(self.team, "live", None)
        query = author["scope"]["anchor"] if live else evidence["plan"]["query"][:100]
        group = evidence.get("joint_strategy")
        author_turn = self.turn
        if author["action"] == "stop":
            if status.get("measured_left"):
                return self.reject(dict(unsupported_query=query, report=author["report"]))
            return "developer_stop"
        if not author["kind"]:
            return self.reject("需要选择与实现一致的优化类型")
        source = author["source"]
        self.last_proposal = dict(parent=status["analysis_parent"], query=query, proposal=author)
        digest = sha(source.encode())
        if reference and source.strip() == reference["source"].strip():
            return self.reject("需要修改所引用的候选层", digest)
        if not re.fullmatch("[a-z][a-z0-9_]{1,47}", author["direction"]):
            return self.reject("direction 需为小写英文开头的 2 至 48 位小写英文、数字或下划线", digest)
        key = (action, status["analysis_parent"], digest)
        if key in self.seen or source in layers:
            return self.reject("不得重复已有层或已驳回的源码", digest)
        self.seen.add(key)
        try:
            from graph_rsi.tools.graph import hp_patch
            if hp_patch.source_only(source.encode()) != (author["kind"] == "hp_patch"):
                raise ValueError("HyperParallel 源码修改须按 hp_patch 提交 hp_edits")
            targets = runtime_targets(source.encode())
            if bool(targets) != (author["kind"] == "runtime") or (targets and query not in targets):
                raise ValueError("runtime 须提供 targets 及 kernel，且锚点必须是其中一个计算节点")
            if group:
                parallel_strategy.check_source(group, author)
            elif "parallel_strategies" in evidence and author["kind"] == "schedule":
                raise ValueError("单算子路径不接受通信调度，请选择整组通信目标")
            if self.autonomous:
                research.check_layer(source.encode())
                research.origin(author, evidence["research_history"], self.revision,
                                direct=bool(evidence.get("brief", {}).get("workspace")))
            if author["kind"] in ("schedule", "rewrite"):
                check_rewrite_contract(source.encode(), schedule=author["kind"] == "schedule")
            chain = sha(pack([*layers, source]))
        except (ValueError, SyntaxError) as exc:
            return self.reject(str(exc)[:300], digest)
        if any(row["sha256"] == chain for row in history):
            return self.reject("本父版上已实测过相同源码", digest)
        if self.call("inspect", {})["next_action"] == "finish":
            return None
        return self.submit(status, evidence, index, author, author_turn, digest, chain,
                           reference["trial_id"] if reference else None, window=window)

    def submit(self, status, evidence, index, author, author_turn, digest, chain, revision_of, window=None):
        """Replay submitted schedules before spending a trial. Never resubmit on disconnect."""
        ctx = dict(context_id=status["context_id"])
        live = "scope" in author
        binding = author["scope"] if live else evidence["plan"]
        query = binding["anchor"] if live else binding["query"][:100]
        source = author["source"]
        fields = {k: author[k] for k in prof_lead.PLAN}
        if status["next_action"] == "draft":
            reply = self.call("draft", dict(**ctx, **fields))
            if "replay" in reply:
                return self.reject(_sample(reply["replay"]), digest)
        else:
            replay_key = None
            gradient = False
            if not self.autonomous:
                import ast

                from graph_rsi.comm_pass import request
                native = request(ast.parse(source.removeprefix("\ufeff")))
                gradient = native and native["mode"] == "grad_ready"
            if not self.autonomous and evidence.get("exact_window", {}).get("node"):
                if author["kind"] not in ("rewrite", "runtime", "hp_patch") or native:
                    return self.reject("纯调度和通信改写必须绑定通信发起节点", digest)
                if status.get("candidate_analysis"):
                    fields["operator_anchor"] = query
            elif evidence.get("overlap_goal"):
                fields.update(overlap_anchor=query, overlap_purpose=binding["purpose"])
            if gradient and author["kind"] != "rewrite":
                return self.reject("梯度准备链调度需要按受审结构改写提交", digest)
            if author["kind"] == "schedule" or gradient:
                replay_args = dict(**ctx, source=source)
                if self.autonomous:
                    replay_args["target_node"] = query
                replay = self.call("replay_schedule", replay_args)["replay"]
                if replay.get("valid") is not True or replay.get("available") is not True:
                    failure = dict(reason=replay.get("reason"), query=query, direction=author["direction"],
                                   examples=replay.get("examples", [])[:2])
                    if "diagnostic" in replay:
                        failure["diagnostic"] = replay["diagnostic"]
                    return self.reject(failure, digest)
                if evidence.get("joint_strategy"):
                    mismatch = parallel_strategy.check_hits(evidence["joint_strategy"], replay)
                    if mismatch:
                        return self.reject(mismatch, digest)
                if self.call("inspect", {})["next_action"] == "finish":
                    return None
                if self.autonomous and not evidence.get("exact_window", {}).get("site"):
                    if live and replay.get("affected_launches") != []:
                        return self.reject(dict(reason="undeclared_launches", anchor=query), digest)
                    if not replay.get("target_changed"):
                        return self.reject(dict(reason="unchanged_target", query=query), digest)
                elif evidence.get("overlap_goal") and (self.autonomous or gradient or binding.get("focus") == "comm"
                                                       or replay.get("affected_launches")):
                    from graph_rsi.tools.graph.overlap import validate_hit
                    mismatch = validate_hit(index, query, replay)
                    if mismatch:
                        return self.reject(mismatch, digest)
                    self.log.setdefault("overlap_replays", []).append(dict(
                        parent=status["analysis_parent"], chain=chain, anchor=query, purpose=binding["purpose"],
                        affected=replay.get("affected_launches", replay.get("planned_launches"))))
                if replay.get("order_sha256"):
                    replay_key = status["analysis_parent"] + ":" + replay["order_sha256"]
                    if replay_key in self.replayed:
                        return self.reject(dict(reason="duplicate_schedule_on_parent",
                                                previous=self.replayed[replay_key], direction=author["direction"]), digest)
            # Wait without submitting, holding a device lock, or consuming a trial.
            if not self.wait_for_slot(window):
                return "waiting_for_devices"
            if self.spec.get("wait_devices_s") and self.call("inspect", {})["next_action"] == "finish":
                return None
            if live and binding.get("screen") == "three_layer":
                from graph_rsi.backends.npu import screening
                # Same immutable chain. A screen has no DeviceTools ticket and cannot promote a parent.
                if not screening.screen(self, status, author, evidence.get("joint_strategy"), chain):
                    self.code_review(author, digest, chain)
                    return None
                if not self.wait_for_slot():
                    return "waiting_for_devices"
                current = self.call("inspect", {})
                if (current["next_action"] != "trial" or current["context_id"] != ctx["context_id"]
                        or current["best_sha256"] != status["analysis_parent"]):
                    return None
            # Never retry this call on transport failure. The controller may have persisted pending.
            if self.autonomous:
                fields["authorship"] = research.receipt(self, "optimizer", author_turn, digest, chain,
                                                        evidence, author)
            if revision_of is not None:
                fields["revision_of"] = revision_of
            self.call("trial", dict(**ctx, mode="new", **fields))
            if evidence.get("joint_strategy"):
                group = evidence["joint_strategy"]
                run = dict(parent=status["analysis_parent"], chain=chain, direction=author["direction"],
                           group=group["id"], anchor=query, positions=group["positions"], targets=group["targets"])
                self.log.setdefault("strategy_runs", []).append(run)
                self.strategy_runs.append(run)
            if replay_key:
                self.replayed[replay_key] = author["direction"]
                self.log.setdefault("replayed", {})[replay_key] = author["direction"]
        self.code_review(author, digest, chain)
        self.refusals.clear()
        self.prior_rejections.clear()
        self.pause_request = None
        return None

    def reflect(self, status):
        key = status["lesson_ids_due"][0]
        event = next(row for row in status["history"] if row["id"] == key)
        pressure = self.call("inspect_trial_pressure", dict(trial_id=key))
        proposal = self.call("inspect", dict(view="source", trial_id=pressure["trial_id"]))
        evidence = dict(receipt=event, pressure=_sample(pressure), hypothesis=proposal["hypothesis"])
        previous = next((r for r in reversed(self.strategy_runs) if r["chain"] == event.get("sha256")), None)
        if previous:
            evidence["strategy_replay"] = previous
        if status.get("candidate_analysis"):
            evidence["candidate_diagnosis"] = self.call("inspect_candidate_diagnosis",
                                                       dict(trial_id=pressure["trial_id"]))
        if status.get("profile_candidates"):
            pair = self.comparison(pressure["trial_id"])
            evidence["profile_comparison"] = _sample({k: v for k, v in pair.items() if k != "rank_zero"})
        verification = {}
        if event["stage"] == "verify":
            verification = self.call("inspect", dict(view="verification", trial_id=key))
            keys = ("control", "candidate", "memory", "cumulative_memory", "variation", "max_error")
            evidence["windows"] = [_sample({k: row[k] for k in keys if k in row})
                                   for row in verification.get("windows", [])]
        failure = {}
        if event.get("failure") == "numerical_mismatch":
            failure = self.call("inspect", dict(view="failure", trial_id=key))
            # The worker checks ranks in rank order. Find the earliest affected step across ranks.
            first = {}
            for row in sorted(failure.get("accuracy_trace", []), key=lambda r: (r["step"], r["rank"])):
                first.setdefault(row["rank"], row)
            if first:
                evidence["first_mismatch_by_rank"] = list(first.values())
        accuracy = getattr(self.team, "accuracy", None)
        if accuracy:
            target = proposal["hypothesis"].get("operator_anchor") or proposal["hypothesis"].get("overlap_anchor")
            report = accuracy.device(self.team, event, target,
                                     failure, verification)
            if report:
                evidence["accuracy"] = report
                self.log.setdefault("accuracy", {})[key] = report
        for attempt in range(2):
            note = dict(trial_id=key, **self.ask("optimizer", task="reflect", trial_id=pressure["trial_id"], **evidence))
            try:
                bank._check(note)
            except ValueError as exc:
                if attempt:
                    raise
                evidence["correction"] = str(exc)
                continue
            updated = self.call("reflect", dict(context_id=status["context_id"], lessons=[note]))
            if updated.get("next_action") == "finish" and updated.get("seconds_left", 0) >= 60:
                self.steer(updated)
            return
