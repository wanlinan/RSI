"""Bridge Codex data-only plans and the pinned mfu-riser trial schema."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from uuid import uuid4

from graph_rsi.experiment.records import load, save
from graph_rsi.backends.cpu import adapter, learning
from graph_rsi.experiment import source
from graph_rsi.backends.cpu.fx import validate_rule

FIELDS = ("observation", "mechanism", "expected_effect", "falsifier", "compatibility")


def _receipts(ctl, run, state, workload=None):
    rows, best = [], None
    for name in state["attempts"]:
        folder = run / "trials" / name
        if folder.resolve().parent != run / "trials" or ctl.hash_file(folder / "result.json") != state["result_hashes"][name]:
            raise ValueError("实验结果发生变化")
        result = load(folder / "result.json")
        if result.get("simulation") is not True or result["id"] != name:
            raise ValueError("不接受外部或真机实验")
        hashes = result["graph_evidence"]
        for filename, checksum in hashes.items():
            if (Path(filename).name != filename or (folder / filename).is_symlink()
                    or ctl.hash_file(folder / filename) != checksum):
                raise ValueError(f"实验凭据发生变化 {filename}")
        audit = load(folder / "audit.json") if "audit.json" in hashes else {}
        failure = load(folder / "failure.json") if "failure.json" in hashes else {}
        memory = load(folder / "memory.json") if "memory.json" in hashes else failure
        plan = result["plan"]
        metrics = result.get("metrics") or {}
        rows.append(dict(id=name, kind=plan["kind"], parent=plan["parent"], decision=result["decision"],
                         actions=plan["actions"], failure=failure.get("reason"), detail=failure.get("detail"),
                         memory=memory.get("metrics"), nodes=audit.get("work_units"), native=audit.get("native"),
                         trainer=audit.get("trainer"),
                         hits=audit.get("audit", {}).get("hits"), parity=audit.get("numerics"),
                         simulated_mfu=metrics.get("mfu_percent"), observation=plan.get("observation")))
        if workload:
            source.prior_files(run, result, workload)
            if ctl.digest_json(ctl.source_manifest(Path(plan["workspace"]), plan["source_paths"])) != result["source_digest"]:
                raise ValueError("试验源码与验收摘要不同")
            entries = plan["candidate"]["rules"]
            last = entries[-1] if entries else {}
            rows[-1].pop("simulated_mfu")
            # Keep the raw exception in the local failure receipt. Neither author
            # nor planner needs file paths or arbitrary exception text.
            if failure:
                rows[-1]["detail"] = failure["reason"]
            if "mismatch" in failure:
                rows[-1]["mismatch"] = failure["mismatch"]
                if "accuracy_trace" in failure:
                    rows[-1]["accuracy_trace"] = failure["accuracy_trace"]
            if last.get("node"):
                rows[-1]["target_node"] = last["node"]
            calibration = audit.get("calibration") or failure.get("calibration")
            if calibration:
                rows[-1]["calibration"] = calibration
            rows[-1].update(pass_name=last.get("name"), pass_sha256=last.get("sha256"),
                            workspace=plan["workspace"], paired_cpu=source.measures(audit) if audit else None,
                            edits=audit.get("audit", {}).get("edits", []),
                            profile=audit.get("profile"), mechanism=plan.get("mechanism"))
        if name == state["best"]:
            best = audit
    return rows, best


def context(ctl, run):
    config, state = ctl.load_run(run)
    status = ctl.status(run)
    workload = config.get("workload_sha256")
    rows, audit = _receipts(ctl, run, state, workload)
    retained = ctl.best_result(run, state)
    candidate = retained["plan"]["candidate"] if retained else None
    rules = candidate["rules"] if candidate else []
    prior = config["graph_profile"]
    knowledge = learning.history(Path(config["learning_repository"]))
    tight = (any(row["failure"] == "memory_limit" for row in rows)
             or any(row["id"] == "graph-memory-veto" and row["qualification"] == "negative" for row in knowledge))
    designs, sites, measured = [], [], None
    if audit:
        designs, sites, measured = audit["designs"], audit["sites"], audit["profile"]
    tried = [r["actions"] for r in rows if r["parent"] == state["best"] and r["kind"] == "candidate"]
    remaining = [rule for rule in designs
                 if adapter.actions(dict(rules=rules + [rule], scope="bounded")) not in tried]
    action = status["next_action"]
    if state["pending"]:
        action = "recover"
    elif (run / "rsi/applied.json").exists():
        action = "closed"
    elif status["stop_reason"]:
        action = "finalize"
    elif action == "baseline" and rows:
        action = "inspect_failure"
    elif action.startswith("plan_"):
        action = "write_pass" if workload else ("propose" if remaining else "no_match")
    scope = "wide" if config["graph_stress"] and not tight and not tried and not rules else "bounded"
    # A learned pattern is a tie-breaker, never a substitute for a new profile.
    prior_ids = {row["id"] for row in knowledge if row["qualification"] == "validated"}
    if not prior:
        def priority(rule):
            return (len(rule["pattern"]) - len(rule["replacement"]), "graph-" + rule["id"] in prior_ids)
        remaining.sort(key=priority, reverse=True)
    if workload and action == "confirm_best" and sum(
            r["kind"] == "confirm" and r["parent"] == state["best"] for r in rows) >= 2:
        # Never keep retrying a noisy result in order to cross a threshold.
        action, status["stop_reason"] = "finalize", "confirmation_limit"
    data = dict(schema="graph-rsi/infra-context/v1", simulation=True, parent=state["best"],
                config_digest=state["config_digest"], graph=config["graph"], trainer=config["trainer"],
                rules=rules, history=rows, lessons=knowledge,
                designs=remaining, sites=sites, profile=measured, imported_profile=prior,
                target_mfu_percent=config["target_mfu_percent"], target_confirmed=state["target_confirmed"],
                attempts_left=config["max_trials"] + 1 - len(rows), stop_reason=status["stop_reason"],
                upstream_action=status["next_action"], next_action=action, suggested_scope=scope,
                required_step_savings_seconds=status["required_step_savings_seconds"],
                learning=status["rsi_learning"], pending=state["pending"])
    if workload:
        data.update(workload_sha256=workload, joint_graph=audit["audit"]["graph"] if audit else [],
                    target_speedup=config["target_speedup"], score="paired_cpu_speedup",
                    noise_fraction=config["noise_fraction"])
        for key in ("target_mfu_percent", "required_step_savings_seconds", "suggested_scope"):
            data.pop(key)
    data["context_id"] = ctl.digest_json(data)
    data["seconds_left"] = status["seconds_left"]  # Wall clock is deliberately outside the proposal token.
    return data


def suggestion(ctx):
    """An executable offline policy. A Codex proposal can choose another proved site."""
    if ctx["next_action"] != "propose":
        return None
    rule = ctx["designs"][0]
    site = next(s for s in ctx["sites"] if s["id"] == rule["id"])
    scope = ctx["suggested_scope"]
    why = "目标算子存在可删调用"
    if any(r["failure"] == "memory_limit" for r in ctx["history"]):
        why = "之前的模拟工作区超限，保留已验收的父图并缩小工作区"
    elif any(item["id"] == "graph-memory-veto" for item in ctx["lessons"]):
        why = "以往同一离线负载的宽工作区超限，优先试小工作区"
    if any(item["id"] == "graph-" + rule["id"] for item in ctx["lessons"]):
        why += "。历史记录包含相同模式，本轮重新检验"
    return dict(context_id=ctx["context_id"], parent=ctx["parent"], rule=rule, scope=scope,
                observation=f"{site['first']} 至 {site['last']} 匹配采样算子 {site['matched_ops']}。{why}",
                mechanism=f"等价缩短 {rule['pattern']} 为 {rule['replacement']}，模拟工作区 {scope}",
                expected_effect="联合图调用节点减少，预测模拟步时下降",
                falsifier="规则未命中、数值不一致、逐卡越界或模拟性能未超过噪声",
                compatibility="仅限单消费者、同阶段、已知布局的有限浮点值，CPU 验证")


def _candidate(ctx, proposal, raw=None):
    code = ctx.get("workload_sha256")
    keys = source.CODE_FIELDS if code else ("rule", "scope")
    if not isinstance(proposal, dict) or set(proposal) != {"context_id", "parent", *keys, *FIELDS}:
        raise ValueError("提案字段与当前实验类型不符")
    if proposal["context_id"] != ctx["context_id"] or proposal["parent"] != ctx["parent"]:
        raise ValueError("提案已过期，请重读 graph_context.json")
    if not all(isinstance(proposal[k], str) and proposal[k].strip() and proposal[k].isprintable()
               and len(proposal[k]) <= 600 for k in FIELDS):
        raise ValueError("提案说明需要 1 至 600 个可打印字符")
    if code:
        return source.propose(ctx, proposal, raw)
    rule = validate_rule(proposal["rule"], allow_unsigned=True)
    # Codex can propose its own shorter chain instead of the planner's shortest
    # one. At least one removed call must still match the measured hotspot.
    def counts(ops):
        return Counter(name.partition(":")[0] for name in ops)
    removed = counts(rule["pattern"]) - counts(rule["replacement"])
    eligible = {item["id"] for item in ctx["designs"] if item["pattern"] == rule["pattern"]}
    if (not any(site["id"] in eligible and removed.keys() & set(site["matched_ops"]) for site in ctx["sites"])
            or proposal["scope"] not in ("bounded", "wide")):
        raise ValueError("当前采样和图没有支持该规则，或工作区范围无效")
    data = dict(simulation=True, prior=ctx["imported_profile"], scope=proposal["scope"], rules=ctx["rules"] + [rule])
    if any(r["kind"] == "candidate" and r["actions"] == adapter.actions(data) for r in ctx["history"]):
        raise ValueError("重复的改写组合")
    return data


def plan(ctl, run, ctx, proposal=None, raw=None):
    action = ctx["next_action"]
    if raw is not None and action != "write_pass":
        raise ValueError("当前阶段不接受 Python 源码")
    if proposal is not None and action not in ("propose", "write_pass"):
        raise ValueError("当前阶段不接受候选提案")
    if action == "baseline":
        kind = "baseline"
        candidate = dict(simulation=True, rules=[], scope="python" if ctx.get("workload_sha256") else "bounded",
                         prior=ctx["imported_profile"])
    elif action == "confirm_best":
        kind = "confirm"
        candidate = ctl.best_result(run, ctl.load_run(run)[1])["plan"]["candidate"]
    elif action in ("propose", "write_pass"):
        kind = "candidate"
        candidate = _candidate(ctx, proposal, raw)
    else:
        raise ValueError(f"无法继续实验，下一步为 {action}")
    folder = run / "candidates" / uuid4().hex
    folder.mkdir(parents=True)
    save(folder / "candidate.json", candidate)
    data = dict(kind=kind, parent=ctx["parent"], candidate=candidate,
                workspace=str(folder), source_paths=["candidate.json"],
                actions=adapter.actions(candidate), operator_scope="equivalent_implementation")
    if ctx.get("workload_sha256"):
        data["source_paths"] = source.stage(ctl, run, ctx, folder, candidate, raw)
    if kind == "candidate":
        parent = run / "trials" / ctx["parent"]
        memory = Path(ctl.load_run(run)[0]["learning_repository"])
        save(folder / "proposal.json", proposal)
        data.update({key: proposal[key] for key in FIELDS},
                    evidence=[str(parent / "audit.json"), str(parent / "profile.json")],
                    knowledge=[str(memory / ".agent/skills/graph-rsi/SKILL.md")])
    save(folder / "plan.json", data)
    return data
