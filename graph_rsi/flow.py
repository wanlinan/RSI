"""Manage isolated sessions, verify developer experiments and run formal acceptance."""
import fcntl
import hashlib
import json

from .agents import ACTIONS, ask, save
from .devices import lease
from .experiment import benchmark, git, head, promote, scope_error, snapshot
from .metrics import MAX_PEAK_BYTES, MAX_PEAK_PERCENT, RANKS
from .profiling import profile_baseline
from .quick import screen
from .report import Report

GOAL = "降低 DSV4.1 八卡 GraphCompiler 稳态步时"


def required_fixes(findings, decisions):
    ids = [d["id"] for d in decisions]
    if len(ids) != len(findings) or set(ids) != {item["id"] for item in findings}:
        raise ValueError("Lead 必须恰好裁决每条检视意见一次")
    reasons = {d["id"]: d["reason"] for d in decisions if d["required"]}
    return [dict(item, lead_reason=reasons[item["id"]]) for item in findings if item["id"] in reasons]


def record_experiment(ledger, trial, feature, base, recipe_hash, patch, result, status, **extra):
    """Publish measurements and references, never a role's transcript or prompt."""
    entry = dict(feature=feature["title"], base=base, recipe_sha256=recipe_hash,
                 patch_sha256=hashlib.sha256(patch).hexdigest(), directory=str(trial),
                 status=status, result=result, **extra)
    save(trial / "experiment.json", entry)
    append_record(ledger, entry)
    return entry


def append_record(ledger, entry):
    if ledger.resolve(strict=True) != ledger or not ledger.is_file():
        raise ValueError("实验记录必须为独立的常规文件")
    with ledger.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def run_round(best, slot, directory, args, context, previous, measured):
    base = head(best)
    name = f"feature-{slot}"
    directory.mkdir()
    src = args.out / "work" / name
    git(best, "worktree", "add", "--detach", "-q", str(src), base)
    profile_dir = directory / "baseline"
    profile = profile_baseline(best, args.config, profile_dir)
    if head(best) != base or git(best, "status", "--porcelain"):
        raise RuntimeError("基线采样改变了工作树，已停止")
    save(profile_dir / "base.json", dict(commit=base, recipe_sha256=args.recipe_hash,
                                         profile_recipe_sha256=args.recipe_hash, ranks=RANKS))
    shared = dict(**context, round_number=slot, base=base, profile_dir=str(profile_dir),
                  experiment_log=str(args.ledger))
    resources = dict(ranks=args.quick_ranks, timeout=args.developer_npu_timeout,
                     runs=args.developer_npu_runs, enabled=args.developer_npu_runs != 0)
    sessions = {}
    history, fixes = [], []
    winner = None

    def finish(**outcome):
        # Fresh threads discover prior decisions without replaying another round's prompts.
        private = args.out / "private" / "developer"
        record = dict(round_number=slot, base=base, scenario=winner or dev["scenario"], winner=winner,
                      analysis_dir=str(private / name / "analysis"), limitations=dev["limitations"],
                      measurements=str(directory), earlier_attempts=history, **outcome)
        append_record(private / "knowledge/history.jsonl", record)
        return dict(feature=dict(title=record["scenario"]), **outcome)

    def call(stage, **inputs):
        role = ACTIONS[stage][0]
        private = args.out / "private" / role / name / trial.name
        return ask(stage, src, private, sessions=sessions, **shared, **inputs)

    def publish(status, **extra):
        # Experimental commands, candidates and logs are private, including unsuccessful probes.
        probes = args.out / "developer-npu" / name / trial.name
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(probes.glob("run-*/result.json"))]
        if screening is not None:
            extra["quick"] = screening
        entry = record_experiment(args.ledger, trial, feature, base, args.recipe_hash,
                                  patch, result, status, **extra)
        args.report.add(dict(entry, developer_experiments=runs), dev, review, findings, decisions)

    while True:
        number = len(history) + 1
        trial = directory / f"try-{number}"
        trial.mkdir()
        review, findings, decisions = None, [], []
        screening = None
        dev = call("develop", feature=dict(title=GOAL), profile=profile, evidence=args.evidence,
                   baseline_dir=str(best), winner=winner,
                   developer_npu=resources, previous_rounds=previous[-8:], history=history[-8:],
                   required_fixes=fixes)
        if not dev["ready"] or not resources["enabled"]:
            feature = dict(title=winner or GOAL)
            patch = b""
            reason = "开发尚未就绪，原因保存在开发私有输出" if not dev["ready"] else "开发四卡权限已关闭，无法送验"
            result = dict(passed=False, reason=reason)
            save(trial / "result.json", result)
            status = "not_ready"
            publish(status)
            break

        feature = dict(title=winner or dev["scenario"])
        patch = snapshot(src, base)
        error = scope_error(src)
        if winner is not None and dev["scenario"] != winner:
            error = "本轮已选定送验方向，仅可返工该方向或说明无法继续的原因"
            patch = b""
        implementation = git(src, "diff", "--cached", "--binary", "--no-ext-diff", "HEAD", "--",
                             "hyper_parallel/compile/")
        key = (base, hashlib.sha256(implementation).digest())
        digest = hashlib.sha256(patch).digest()
        if not error and key in measured and (not fixes or digest in measured[key]):
            error = "同一基线已验收过相同实现，跳过重复送测"
        if not error:
            screening = screen(args.out, src, trial, patch, base, resources["ranks"], dev["require_fx"])
            if not screening["passed"]:
                error = "四卡验证未通过，" + screening["reason"]
        if error:
            result = dict(passed=False, reason=error)
        else:
            winner = feature["title"]
            measured.setdefault(key, set()).add(digest)
            (trial / "change.patch").write_bytes(patch)
            try:
                with lease():
                    result = benchmark(best, src, args.config, trial, args.min_gain)
                if snapshot(src, base) != patch:
                    raise RuntimeError("训练过程中候选发生变化，测量作废")
                if result["passed"] and dev["require_fx"] and not result.get("fx_changed_ranks"):
                    result.update(passed=False, reason="开发声明要求改图，八卡验收未检测到稳定的 FX 变化")
            except (OSError, RuntimeError, ValueError) as exc:
                result = dict(passed=False, reason=str(exc))
                save(trial / "result.json", result)
                publish("aborted")
                raise
        save(trial / "result.json", result)
        if not result["passed"]:
            status = "failed"
            if error:
                status = "quick_failed" if screening else "not_ready"
            publish(status)
        else:
            evidence = dict(feature=feature, result=result, measurements=str(trial), required_fixes=fixes,
                            require_fx=dev["require_fx"], implementation=dev["change"],
                            checks=dev["checks"], limitations=dev["limitations"])
            try:
                review = call("review", **evidence)
                findings = fixes + [dict(id=f"R{number}-{i}", **item)
                                    for i, item in enumerate(review["findings"], 1)]
                if findings:
                    verdict = call("adjudicate", **evidence, inspection=review["inspection"],
                                   findings=findings)
                    fixes = required_fixes(findings, verdict["decisions"])
                    decisions = verdict["decisions"]
                if not fixes:
                    commit = promote(best, src, base, patch, feature["title"])
            except (OSError, RuntimeError, ValueError):
                publish("review_incomplete")
                raise
            if not fixes:
                publish("accepted", commit=commit)
                return finish(accepted=True, status="accepted", commit=commit, trial=number, result=result)
            status = "revision_required"
            publish(status, required_ids=[item["id"] for item in fixes])

        if args.attempts and number >= args.attempts:
            break
        history.append(dict(attempt=number, scenario=feature["title"], status=status, result=result,
                            quick=screening, measurements=str(trial)))

    return finish(accepted=False, status=status, result=result, trial=number,
                  required_fixes=[fix["id"] for fix in fixes])


def run(best, args):
    out = args.out
    args.report = Report(out)
    context = dict(recipe=args.config.read_text(encoding="utf-8"), min_gain=args.min_gain,
                   memory_limits=dict(max_peak_increase_percent=MAX_PEAK_PERCENT,
                                      max_peak_increase_bytes=MAX_PEAK_BYTES))
    args.config = out / "recipe.yaml"
    args.config.write_text(context["recipe"], encoding="utf-8")
    args.recipe_hash = hashlib.sha256(args.config.read_bytes()).hexdigest()
    if args.quick_ranks != 4:
        raise ValueError("本流程仅接受四卡小网验证")
    root = args.history_dir or out / "public"
    root.mkdir(exist_ok=True, parents=True)
    args.ledger = root / "history.jsonl"
    args.ledger.touch(exist_ok=True)
    public = root
    if args.history_dir:
        public = root / "runs" / out.name
        public.mkdir(parents=True)
    (out / "work").mkdir()
    for role in ("developer", "reviewer", "lead"):
        (out / "private" / role).mkdir(parents=True, mode=0o700)
    knowledge = out / "private/developer/knowledge"
    knowledge.mkdir(mode=0o700)
    (knowledge / "history.jsonl").touch(mode=0o600)
    save(out / "tasks.json", dict(goal=GOAL, rounds=args.rounds))
    summary = dict(original=head(best), best=head(best), accepted=[], pending=[],
                   history=str(args.ledger), experiments=str(public))
    previous, measured = [], {}
    for slot in range(1, args.rounds + 1):
        print(f"[第 {slot}/{args.rounds} 轮] {GOAL}", flush=True)
        folder = public / f"feature-{slot}"
        outcome = run_round(best, slot, folder, args, context, previous, measured)
        entry = dict(slot=slot, **outcome)
        previous.append(dict(round_number=slot, scenario=entry["feature"]["title"],
                             status=entry["status"], result=entry["result"],
                             measurements=str(folder)))
        if outcome["accepted"]:
            summary["best"] = outcome["commit"]
            summary["accepted"].append(entry)
            (out / "accepted.patch").write_bytes(git(best, "diff", "--binary", summary["original"], "HEAD"))
        else:
            summary["pending"].append(entry)
        save(out / "summary.json", summary)
    return 1 if summary["pending"] else 0
