"""Route Graph Agent source into HyperParallel's existing Python Pass campaign."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

from ..infra import adapter, campaign, planner, source, upstream
from ..loop import save


def _guard_worker(ctl):
    """Drop credentials from the inherited worker environment. This is not a sandbox."""
    inherited = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME",
                 "USERPROFILE", "USERNAME", "USER", "LOCALAPPDATA", "APPDATA", "COMSPEC", "LANG", "LC_ALL",
                 "PYTHONPATH", "PYTHONUTF8", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX"}
    build = ctl.command_env

    def environment(context, folder):
        env = {k: v for k, v in build(context, folder).items()
               if k.upper() in inherited or k in {"RISER_TRIAL_DIR", "RISER_TRIAL_TOKEN", "RISER_CONTEXT",
                                                   "RISER_SOURCE_DIGEST", "RISER_WORKSPACE"}}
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
    data["detail"] = row.get("failure") or ""
    if row["profile"]:
        data["hotspots"] = row["profile"]["ops"][:8]
    return data


def _prepare(ctx, answer):
    raw = answer["source"].encode("utf-8")
    proposal = {k: answer[k] for k in (*source.CODE_FIELDS, *planner.FIELDS)}
    proposal.update(parent=ctx["parent"], context_id=ctx["context_id"])
    check_source(raw)
    visible = _profile(ctx["imported_profile"] or ctx["profile"])
    if proposal["hotspot"] not in {item["name"] for item in visible["ops"]}:
        raise ValueError("提案引用的热点不在本轮提供的采样摘要中")
    planner._candidate(ctx, proposal, raw)
    return proposal, raw


def _round(ctl, run, ctx, team, index, folder, previous, reflection, attempted, remaining):
    profile = _profile(ctx["imported_profile"] or ctx["profile"])
    graph = ctx["joint_graph"]
    common = dict(mode="write_pass", profile=profile, cpu_profile=_profile(ctx["profile"]), joint_graph=graph)
    limits = dict(target_speedup=ctx["target_speedup"], noise_fraction=ctx["noise_fraction"],
                  allocation_slack=adapter.LIMITS["memory_slack"], allocation_mib=adapter.LIMITS["memory_mib"])
    diagnosis = team.ask("profiler", index, common)
    plan = team.ask("planner", index, dict(mode="write_pass", diagnosis=diagnosis, available=["graph"],
                                           previous=previous, reflection=reflection, limits=limits,
                                           remaining=remaining))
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
        attempted.add(digest)
        proposal, raw = _prepare(ctx, answer)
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
    fresh = planner.context(ctl, run)
    if fresh["next_action"] == "finalize":
        return fresh, None, "expired"
    if fresh["context_id"] != ctx["context_id"] or fresh["next_action"] != "write_pass":
        raise ValueError("审查期间父版或证据已改变")
    ctx = campaign._trial(ctl, run, fresh, proposal, raw)
    row = ctx["history"][-1]
    if row["pass_sha256"] != source.sha(raw):
        raise ValueError("审查与送测的源码摘要不一致")
    result = _facts(row)
    result["confirmations"] = []
    while ctx["next_action"] == "confirm_best":
        ctx = campaign._trial(ctl, run, ctx)
        result["confirmations"].append(_facts(ctx["history"][-1]))
    result.update(target_confirmed=ctx["target_confirmed"], retained_parent=ctx["parent"],
                  stop_reason=ctx["stop_reason"])
    return ctx, result, None


def experiment(args, team, out, summary):
    run = out / "experiment"
    workload = args.workload_py or Path(__file__).resolve().parents[2] / "examples/hyperinfrarsi/python/workload.py"
    cfg = SimpleNamespace(operation="init", trust_python=args.trust_python, workload_py=workload,
                          graph=None, trainer=True, memory=None, target_mfu=None, stress_memory=False,
                          prof=args.prof, target_speedup=args.target_speedup, max_trials=args.max_rounds + 2,
                          budget_s=1800)
    ctl = upstream.controller(args.hp)
    _guard_worker(ctl)
    campaign._initialize(ctl, run, args.hp, cfg)
    campaign._check(ctl, run, args.hp)
    with ctl.exclusive(run / "rsi"):
        ctx = campaign._trial(ctl, run, campaign._refresh(ctl, run))
        summary.update(baseline=_facts(ctx["history"][0]), best_trial=ctx["parent"],
                       target_speedup=ctx["target_speedup"], decision_source=args.backend,
                       workload_sha256=ctx["workload_sha256"], revision=upstream.REVISION,
                       measurement="CPU TextTrainer.train_step", target_confirmed=False)
        save(out / "summary.json", summary)
        previous = reflection = None
        attempted = {}
        status = "budget"
        for index in range(1, args.max_rounds + 1):
            if ctx["next_action"] != "write_pass":
                break
            folder = out / f"draft-{index:04}"
            ctx, previous, stop = _round(ctl, run, ctx, team, index, folder, previous, reflection,
                                         attempted.setdefault(ctx["parent"], set()), args.max_rounds - index + 1)
            if stop:
                status = stop
                break
            record = dict(index=index, developer="graph", action="write_pass",
                          draft=folder.name + "/draft.py", observed=previous, reflection=None)
            summary["rounds"].append(record)
            summary.update(target_confirmed=ctx["target_confirmed"], best_trial=ctx["parent"])
            save(folder / "feedback.json", previous)
            save(out / "summary.json", summary)
            reflection = team.ask("reflection", index, dict(mode="write_pass", observed=previous,
                                                            target_speedup=ctx["target_speedup"]))
            record["reflection"] = reflection
            save(out / "summary.json", summary)
            if reflection["next_focus"] == "stop":
                status = "reflection_stop"
                break
        if ctx["next_action"] not in ("write_pass", "finalize"):
            raise RuntimeError(f"实验异常，下一步为 {ctx['next_action']}")
        campaign._finish(ctl, run, ctx)
        return ctx["stop_reason"] or status
