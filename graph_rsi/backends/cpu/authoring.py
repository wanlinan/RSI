"""Route Graph Agent source into HyperParallel's existing Python Pass campaign."""
from __future__ import annotations

import ast
import math
import re
import time
from pathlib import Path
from types import SimpleNamespace

from graph_rsi.backends.cpu import adapter, campaign, planner, upstream
from graph_rsi.experiment import source
from graph_rsi.experiment.records import load, save


def _guard_worker(ctl, *, accuracy=False):
    """Drop credentials from the inherited worker environment. This is not a sandbox."""
    inherited = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME",
                 "USERPROFILE", "USERNAME", "USER", "LOCALAPPDATA", "APPDATA", "COMSPEC", "LANG", "LC_ALL",
                 "PYTHONPATH", "PYTHONUTF8", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX"}
    build = ctl.command_env

    def environment(context, folder):
        env = {k: v for k, v in build(context, folder).items()
               if k.upper() in inherited or k in {"RISER_TRIAL_DIR", "RISER_TRIAL_TOKEN", "RISER_CONTEXT",
                                                   "RISER_SOURCE_DIGEST", "RISER_WORKSPACE"}}
        if accuracy:
            env["GRAPH_RSI_ACCURACY_REPLAY"] = "1"
        return dict(env, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    ctl.command_env = environment


def check_source(raw):
    """Reject common authoring errors before execution. Trusted Python only."""
    text = raw.decode("utf-8")
    if any(re.match(r"^\s*#.*?coding[:=]", line) for line in text.splitlines()[:2]):
        raise ValueError("源码请直接使用 UTF-8，不要添加编码声明")
    try:
        tree = ast.parse(text)
        compile(tree, "<graph-agent>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(f"源码语法错误，第 {getattr(exc, 'lineno', '?')} 行") from None
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if (len(funcs) != 1 or funcs[0].name != "rewrite" or ast.unparse(funcs[0].args) != "gm"
            or funcs[0].decorator_list or funcs[0].returns or getattr(funcs[0], "type_params", ())
            or any(not isinstance(n, (ast.Import, ast.FunctionDef)) for n in tree.body)):
        raise ValueError("顶层只能导入允许的模块并定义一个 rewrite(gm)")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(item.name not in ("torch", "operator", "math") for item in node.names):
            raise ValueError("只能 import torch、operator 或 math")
        if isinstance(node, (ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef)):
            raise ValueError("不支持的 Python 语句")
        name = node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")
        if name.startswith("__") or name in {
                "open", "eval", "exec", "compile", "globals", "locals", "input", "print", "breakpoint",
                "getattr", "setattr", "delattr", "vars", "system", "load", "save", "hub", "distributed"}:
            raise ValueError("不允许访问系统、读写文件、反射或动态执行")


def _profile(prof):
    return {**{k: prof.get(k) for k in ("source", "comm_fraction", "steps")}, "ops": prof["ops"][:32]}


def _facts(row):
    fields = ("id", "kind", "decision", "failure", "pass_name", "pass_sha256",
              "hits", "edits", "memory", "parity", "paired_cpu")
    data = {k: row.get(k) for k in fields}
    # Raw exceptions may include user data or machine paths. Keep them local to the trial.
    data["detail"] = row.get("failure") or ""
    for key in ("mismatch", "calibration"):
        if row.get(key):
            data[key] = row[key]
    if row["profile"]:
        data["hotspots"] = row["profile"]["ops"][:8]
    return data


def _prepare(ctx, answer, *, restoring=False, diagnosis=None):
    raw = answer["source"].encode("utf-8")
    proposal = {k: answer[k] for k in (*source.CODE_FIELDS, *planner.FIELDS)}
    proposal.update(parent=ctx["parent"], context_id=ctx["context_id"])
    check_source(raw)
    visible = _profile(ctx["imported_profile"] or ctx["profile"])
    if diagnosis:
        if proposal["hotspot"] != diagnosis["hotspot"] or proposal["node"] not in diagnosis["nodes"]:
            raise ValueError("提案与本轮 Profiler 验证过的热点或节点不一致")
    elif not restoring and proposal["hotspot"] not in {item["name"] for item in visible["ops"]}:
        raise ValueError("提案引用的热点不在本轮提供的采样摘要中")
    planner._candidate(ctx, proposal, raw)
    return proposal, raw


def _round(ctl, run, ctx, team, index, folder, previous, reflection, attempted, remaining, *, lessons=None):
    profile = _profile(ctx["imported_profile"] or ctx["profile"])
    graph = ctx["joint_graph"]
    common = dict(mode="write_pass", profile=profile, cpu_profile=_profile(ctx["profile"]), joint_graph=graph,
                  experience=lessons or [])
    limits = dict(target_speedup=ctx["target_speedup"], noise_fraction=ctx["noise_fraction"],
                  allocation_slack=adapter.LIMITS["memory_slack"], allocation_mib=adapter.LIMITS["memory_mib"])
    analysis = getattr(team, "analysis", None)
    if analysis:
        diagnosis = analysis.diagnose(team, index, ctx)
        if diagnosis["status"] != "ready":
            return ctx, None, diagnosis["status"]
        if not any(op["name"] == diagnosis["hotspot"] for op in profile["ops"]):
            profile["ops"].append(next(op for op in (ctx["imported_profile"] or ctx["profile"])["ops"]
                                       if op["name"] == diagnosis["hotspot"]))
    else:
        diagnosis = team.ask("profiler", index, common)
    plan = team.ask("planner", index, dict(mode="write_pass", diagnosis=diagnosis, available=["graph"],
                                           previous=previous, reflection=reflection, limits=limits,
                                           remaining=remaining, experience=lessons or []))
    if plan["developer"] == "stop":
        return ctx, None, "planner_stop"
    view = dict(**common, plan=plan, diagnosis=diagnosis, limits=limits, previous=previous, reflection=reflection,
                parent=ctx["parent"], applied=ctx["rules"], attempted=sorted(attempted))
    answer = team.ask("graph", index, view)
    if answer["action"] == "stop":
        save(run / "author_stop.json", dict(context_id=ctx["context_id"], reason=answer["observation"]))
        return ctx, None, "graph_stop"
    folder.mkdir()
    raw = answer["source"].encode("utf-8")
    digest = source.sha(raw)
    (folder / "draft.py").write_bytes(raw)
    receipt = dict(context_id=ctx["context_id"], parent=ctx["parent"], sha256=digest,
                   name=answer["name"], hotspot=answer["hotspot"], node=answer["node"])
    save(folder / "binding.json", receipt)
    try:
        if digest in attempted:
            raise ValueError("同一父版已提交过此草稿，请根据复盘修改实现")
        proposal, raw = _prepare(ctx, answer, diagnosis=diagnosis if analysis else None)
        attempted.add(digest)
    except ValueError as exc:
        return ctx, dict(decision="blocked", failure="proposal_invalid", detail=str(exc)[:600],
                         pass_sha256=digest), None
    save(folder / "proposal.json", proposal)
    review = team.ask("reviewer", index, dict(**common, limits=limits, proposal=proposal,
                                              source=answer["source"], sha256=digest, applied=ctx["rules"]))
    if review["verdict"] != "approve":
        return ctx, dict(decision="blocked", failure="review_rejected", detail=review["reason"],
                         pass_sha256=digest), None
    # Do not let a file edit after review replace the approved bytes.
    source.read(folder / "draft.py", digest)
    return _submit(ctl, run, ctx, proposal, raw)


def _trial(ctl, run, ctx, *args):
    """Recognize an upstream worker deadline only with a clean, matching receipt."""
    try:
        return campaign._trial(ctl, run, ctx, *args)
    except (RuntimeError, ValueError) as exc:
        after = planner.context(ctl, run)
        if after["pending"] or after.get("stop_reason") != "time_budget_exhausted":
            raise
        rows = after["history"]
        if len(rows) == len(ctx["history"]) and str(exc) == "Run stopped: time_budget_exhausted":
            return after
        if len(rows) != len(ctx["history"]) + 1 or rows[-1]["decision"] != "crash":
            raise
        result = load(run / "trials" / rows[-1]["id"] / "result.json")
        if result.get("cleanup") != "PASS" or not result["reason"].startswith(
                ("TimeoutExpired:", "ValueError: Time budget exhausted during trial")):
            raise
        rows[-1]["failure"] = "time_budget_exhausted"
        return after


def _submit(ctl, run, ctx, proposal, raw):
    fresh = planner.context(ctl, run)
    if fresh["next_action"] == "finalize":
        return fresh, None, "expired"
    if fresh["context_id"] != ctx["context_id"] or fresh["next_action"] != "write_pass":
        raise ValueError("审查期间父版或证据已改变")
    ctx = _trial(ctl, run, fresh, proposal, raw)
    if len(ctx["history"]) == len(fresh["history"]):
        return ctx, None, "time_budget_exhausted"
    row = ctx["history"][-1]
    if row["pass_sha256"] != source.sha(raw):
        raise ValueError("审查与送测的源码摘要不一致")
    result = _facts(row)
    result["confirmations"] = []
    while ctx["next_action"] == "confirm_best":
        n = len(ctx["history"])
        ctx = _trial(ctl, run, ctx)
        if len(ctx["history"]) > n:
            result["confirmations"].append(_facts(ctx["history"][-1]))
    result.update(target_confirmed=ctx["target_confirmed"], retained_parent=ctx["parent"],
                  stop_reason=ctx["stop_reason"])
    return ctx, result, None


def _restore(ctl, run, ctx, layers, attempted, summary):
    """Revalidate trusted bank bytes on the current workload. No prior timing is reused."""
    for index, (plan, raw) in enumerate(layers):
        if ctx["next_action"] != "write_pass":
            break
        item = dict(layer=index, sha256=source.sha(raw), parent=ctx["parent"], pass_name=plan["name"],
                    pass_sha256=source.sha(raw))
        summary["restoration"].append(item)
        try:
            proposal, raw = _prepare(ctx, dict(plan, source=raw.decode("utf8")), restoring=True)
        except ValueError:
            item.update(decision="incompatible", failure="history_incompatible")
            break
        attempted.setdefault(ctx["parent"], set()).add(item["sha256"])
        ctx, result, stop = _submit(ctl, run, ctx, proposal, raw)
        item.update(result or {"decision": stop, "failure": stop})
        if not result or result["decision"] != "keep":
            break
    return ctx


def _summary(ctx, summary):
    summary.update(best_trial=ctx["parent"], target_confirmed=ctx["target_confirmed"],
                   confirmed_best=ctx["parent"] if ctx["target_confirmed"] else None,
                   measured_trials=sum(bool(r["observed"].get("paired_cpu")) for r in summary["rounds"]),
                   executed_trials=sum(bool(r["observed"].get("id")) for r in summary["rounds"]))


def experiment(args, team, out, summary):
    from graph_rsi.memory.cpu_bank import Bank
    from graph_rsi.agents.client import BudgetExpired
    run = out / "experiment"
    workload = args.workload_py or Path(__file__).resolve().parents[3] / "examples/hyperinfrarsi/python/workload.py"
    memory = getattr(args, "memory", None)
    if memory and (memory.resolve().is_relative_to(args.hp) or memory.resolve().is_relative_to(out)
                   or out.is_relative_to(memory.resolve())):
        raise ValueError("共享经验库必须与本次输出及 HyperParallel 检出目录分开")
    bank = Bank(memory, source.sha(source.read(workload)))
    lessons = bank.recall()
    layers = [] if getattr(args, "no_inherit", False) else bank.layers()
    summary.update(memory_scope=bank.scope, recalled=lessons, saved_lessons=0, restoration=[],
                   inherited_layers=len(layers), published=False, decision_source=args.backend,
                   measurement="CPU TextTrainer.train_step", target_confirmed=False)
    cfg = SimpleNamespace(operation="init", trust_python=args.trust_python, workload_py=workload,
                          graph=None, trainer=True, memory=None, target_mfu=None, stress_memory=False,
                          prof=args.prof, target_speedup=args.target_speedup,
                          max_trials=args.max_rounds + len(layers) + 2, budget_s=getattr(args, "budget_s", None) or 1800)
    ctl = upstream.controller(args.hp)
    accuracy = getattr(team, "accuracy", None)
    _guard_worker(ctl, accuracy=bool(accuracy))
    if hasattr(team, "deadline"):
        remaining = team.deadline - time.monotonic()
        if remaining <= 0:
            return "time_budget_exhausted"
        cfg.budget_s = min(cfg.budget_s, math.ceil(remaining))
    campaign._initialize(ctl, run, args.hp, cfg)
    campaign._check(ctl, run, args.hp)
    with ctl.exclusive(run / "rsi"):
        try:
            ctx = _trial(ctl, run, campaign._refresh(ctl, run))
            if ctx.get("stop_reason") == "time_budget_exhausted":
                summary.update(baseline=_facts(ctx["history"][0]) if ctx["history"] else None,
                               measured_trials=0, executed_trials=0)
                return "time_budget_exhausted"
        except RuntimeError:
            history = planner.context(ctl, run)["history"]
            if not history or history[-1].get("failure") != "baseline_noise":
                raise
            summary.update(baseline=_facts(history[-1]), measured_trials=0, executed_trials=0)
            return "baseline_noise"
        if ctx["workload_sha256"] != bank.workload:
            raise ValueError("准备期间负载已改变")
        summary.update(baseline=_facts(ctx["history"][0]), target_speedup=ctx["target_speedup"],
                       workload_sha256=ctx["workload_sha256"], revision=upstream.REVISION)
        attempted = {}
        ctx = _restore(ctl, run, ctx, layers, attempted, summary)
        _summary(ctx, summary)
        save(out / "summary.json", summary)
        previous = summary["restoration"][-1] if summary["restoration"] else None
        for restored in summary["restoration"]:
            if restored.get("id") and bank.record(dict(observed=restored)):
                summary["saved_lessons"] += 1
        reflection = None
        reflection_error = None
        status = "budget"
        try:
            for index in range(1, args.max_rounds + 1):
                if ctx["next_action"] != "write_pass":
                    break
                ctx = planner.context(ctl, run)
                if ctx["next_action"] != "write_pass":
                    break
                folder = out / f"draft-{index:04}"
                parent_ctx = ctx
                ctx, previous, stop = _round(ctl, run, ctx, team, index, folder, previous, reflection,
                                             attempted.setdefault(ctx["parent"], set()), args.max_rounds - index + 1,
                                             lessons=lessons)
                if stop:
                    status = stop
                    break
                record = dict(index=index, developer="graph", action="write_pass",
                              draft=folder.name + "/draft.py", observed=previous, reflection=None)
                summary["rounds"].append(record)
                if getattr(team, "analysis", None):
                    record["analysis"] = team.analysis.feedback(parent_ctx, previous, ctx["history"])
                if accuracy:
                    accuracy.cpu(team, previous, ctx)
                _summary(ctx, summary)
                save(folder / "feedback.json", previous)
                save(out / "summary.json", summary)
                try:
                    reflection = team.ask("reflection", index, dict(mode="write_pass", observed=previous,
                                                                    target_speedup=ctx["target_speedup"]))
                    record["reflection"] = reflection
                except BudgetExpired:
                    raise
                except (RuntimeError, ValueError, OSError) as exc:
                    # Preserve verified receipts even if the optional explanation was interrupted.
                    summary["reflection_failed_at"] = index
                    reflection_error = exc
                    break
                finally:
                    if bank.record(record, folder):
                        summary["saved_lessons"] += 1
                    save(out / "summary.json", summary)
                if reflection["next_focus"] == "stop":
                    status = "reflection_stop"
                    break
        except BudgetExpired:
            status = "time_budget_exhausted"
        if ctx["next_action"] not in ("write_pass", "finalize"):
            raise RuntimeError(f"实验异常，下一步为 {ctx['next_action']}")
        campaign._finish(ctl, run, ctx)
        # A fast partial replay must never displace a longer confirmed chain.
        if ctx["target_confirmed"] and any(r["observed"].get("id") == ctx["parent"]
                                           and r["observed"]["decision"] == "keep" for r in summary["rounds"]):
            summary["published"] = bank.promote(ctl, run)
        if reflection_error is not None:
            raise reflection_error
        if status == "time_budget_exhausted" or ctx.get("stop_reason") == "time_budget_exhausted":
            return "time_budget_exhausted"
        if not summary["measured_trials"] and not any(x.get("paired_cpu") for x in summary["restoration"]):
            summary["termination"] = ctx.get("stop_reason") or status
            return "no_valid_trial"
        return ctx["stop_reason"] or status
