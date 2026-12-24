"""Normal Codex development turns. Only finished files enter the experiment controller."""
from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from uuid import uuid4

from graph_rsi.agents import codex_backend as cb, portfolio, worktree, role_terminal
from graph_rsi.agents.client import seconds_left
from graph_rsi.agents.observations import summarize
from graph_rsi.backends.npu import transport
from graph_rsi.experiment import critical_path, storage
from graph_rsi.experiment.records import load, save
from graph_rsi.memory import bank
from graph_rsi.tools.graph import hp_patch, parallel_strategy, window_index
from graph_rsi.tools.graph.review import runtime_targets


def develop(backend, root, logs, prompt, usage):
    """Resume only a role-isolated optimizer from this campaign."""
    if not getattr(backend, "terminal", None):
        raise RuntimeError("Optimizer requires an isolated Linux terminal")
    previous = sorted(logs.parents[2].glob("api-*/sessions/optimizer/linux-*.jsonl"),
                      key=lambda p: p.stat().st_mtime_ns, reverse=True)
    thread = next((tid for p in previous if (tid := cb._thread(p))), None)
    log = logs / ("linux-" + uuid4().hex + ".jsonl")
    answer = log.with_suffix(".md")
    cmd = [backend.executable, "exec", "--ignore-user-config", "--skip-git-repo-check",
           "--sandbox", "read-only", "-c", 'approval_policy="never"',
           "--disable", "shell_tool", "--disable", "unified_exec", "-c", 'web_search="disabled"',
           "--disable", "apps", "--disable", "plugins", "--disable", "multi_agent",
           "--json", "--output-last-message", str(answer)]
    if backend.model != "codex-default":
        cmd.extend(["--model", backend.model])
    env = cb.cli_env()
    prompt = role_terminal.BASE + "\n" + prompt
    with role_terminal.connect(backend, cmd, env), log.open("xb") as events, log.with_suffix(".log").open("xb") as err:
        if thread:
            cmd.extend(["resume", thread])
        done = subprocess.run([*cmd, "-"], input=prompt.encode(), env=env, cwd=logs,
                              stdout=events, stderr=err, timeout=seconds_left())
    completed = False
    with log.open("rb") as events:
        for line in events:
            if line.startswith(b"{"):
                completed |= cb._record_completion(usage, json.loads(line))
    if done.returncode or not completed or not answer.is_file():
        raise RuntimeError(f"Codex 开发会话未正常结束，未送测。详见 {log}")
    usage["thread_id"] = cb._thread(log) or thread
    return answer.read_text(encoding="utf8")


def checkout(loop, workspace):
    """Resume a dedicated clone, separate from the measured sources and experiment archive."""
    device = loop.spec["device"]
    worker = Path(transport._validate(device))
    pinned = subprocess.check_output(["bash", "--noprofile", "--norc", "-c",
                                      transport._SETUP + 'printf "%s" "$HP_ROOT"', "rsi", device["devices"]],
                                     cwd=worker, text=True).strip()
    original = Path(pinned).resolve(strict=True)
    root = (workspace or storage.workspace(loop.out)).absolute()
    if root.resolve() != root or any(root.is_relative_to(p) or p.is_relative_to(root)
                                     for p in (original, storage.root(loop.out), worker)):
        raise ValueError("开发目录必须独立于正式源码、验收器和实验记录")
    root.mkdir(parents=True, exist_ok=True)
    clone = root / "hyper-parallel"
    if not clone.exists():
        subprocess.run(["git", "clone", "-q", "--no-hardlinks", "--", str(original), str(clone)], check=True)
        subprocess.run(["git", "-C", str(clone), "checkout", "-q", "--detach", loop.revision], check=True)
        status = loop.call("inspect", {})
        for layer in loop.parent_layers(status) if status.get("analysis_id") else []:
            for path, old, new in hp_patch.parse(layer.encode()):
                target = clone / path
                text = target.read_bytes().decode()
                if target.resolve() != target or text.count(old) != 1:
                    raise ValueError("父版与开发副本不匹配")
                target.write_bytes(text.replace(old, new, 1).encode())
    if clone.resolve(strict=True) != clone or not (clone / ".git").is_dir():
        raise ValueError("需要独立的 HyperParallel Git 副本")
    return root, worker / "job"


def freeze(root, revision, layers, message, *, draft=None):
    """Freeze source changes, a graph program, or an explicitly combined candidate."""
    scope = dict(anchor="__whole_model__", strategy="new", purpose="improve")
    file = (draft or root) / "pass.py"
    if file.is_symlink():
        raise ValueError("pass.py 不可使用符号链接")
    if file.exists():
        if not file.is_file() or file.stat().st_nlink != 1:
            raise ValueError("pass.py 需要是普通文件")
        source = file.read_bytes().decode("utf-8-sig")
        if hp_patch.joint(source.encode()):
            raise ValueError("pass.py 仅放图代码，用 # include-hp 同时提交开发副本的改动")
        targets = runtime_targets(source.encode())
        launches = re.search(r"(?m)^# launches:[ \t]*(.+)$", source)
        anchor = re.search(r"(?m)^# anchor:[ \t]*(\w+)", source)
        if targets:
            kind, scope["anchor"] = "runtime", targets[0]
        elif launches:
            names = launches[1].replace(",", " ").split()
            if not names:
                raise ValueError("缺少调度涉及的通信节点")
            kind = "schedule"
            scope.update(anchor=names[0], member_names=names)
        else:
            kind = "rewrite"
            if anchor:
                scope["anchor"] = anchor[1]
        direction = kind + "_" + scope["anchor"]
        if source.partition("\n")[0].rstrip() == "# include-hp":
            overlay = worktree.snapshot(root / "hyper-parallel", revision, layers, validate=True)
            source = hp_patch.combine(source, overlay)
            direction = "joint_" + direction
    else:
        source = worktree.snapshot(root / "hyper-parallel", revision, layers, validate=True)
        kind = "hp_patch"
        # A small compatibility guard can precede the actual optimization in path order.
        # Ignore unchanged context in each hunk. Only the short display label uses this ranking.
        changes = Counter()
        for path, before, after in hp_patch.parse(source.encode()):
            old, new = Counter(before.splitlines()), Counter(after.splitlines())
            changes[path] += (old - new).total() + (new - old).total()
        direction = "hp_" + Path(max(changes, key=changes.get)).stem
    if not isinstance(message, str) or not message.strip() or "\0" in message:
        raise ValueError("缺少有效的优化报告")
    return dict(action="propose", kind=kind, scope=scope, source=source,
                direction=re.sub("[^a-z0-9_]", "_", direction.lower())[:48],
                report=message)


def same_parent_results(out, status, misses):
    """Join validated performance misses to this run's measurements, without ranking or retry rules."""
    events = {e["id"]: e for e in status["history"]}
    rows = []
    for miss in misses:
        key = miss["trial_id"]
        trial = events.get(key)
        if (not trial or trial["stage"] != "preflight" or trial.get("restore")
                or trial.get("parent") != status["analysis_parent"] or miss["parent"] != trial["parent"]):
            continue
        row = dict(trial_id=key, direction=trial.get("direction"), historical_gain=trial.get("gain"))
        control = trial.get("contemporary_parent") or {}
        if control.get("available"):
            row.update(contemporary_gain=control.get("gain"), drift=control.get("drift"),
                       uncertain=control.get("uncertain"))
        check = events.get(miss.get("verification_id"))
        if check and check.get("stage") == "verify" and check["sha256"] == trial["sha256"]:
            row.update(abba_gains=[w.get("gain") for w in (check.get("windows") or [])], gate=check.get("gate"))
        try:
            info = critical_path.brief(out, key)
            if info.get("available") and info.get("candidate") == trial["sha256"]:
                delta = info["mean_delta_ms"]
                row["prof_candidate_minus_parent_ms"] = {k: delta.get(k) for k in ("compute", "exposed", "wait")}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass  # Optional evidence must not prevent development.
        rows.append(row)
    return rows


class Direct:
    def __init__(self, loop, workspace):
        from graph_rsi.agents.role_space import RoleSpace
        self.loop = loop
        self.workspace, self.job = checkout(loop, workspace)
        self.space = RoleSpace(self.workspace, self.job, loop.out, Path(loop.spec["memory"]))
        for role, session in loop.team.sessions.items():
            session["backend"].terminal = role_terminal.Terminal(self.command_for(role))
        self.reads = []
        self.review = None

    def command_for(self, role):
        from time import monotonic
        def execute(command):
            remaining = self.loop.team.deadline - monotonic()
            if remaining <= 1:
                raise ValueError("实验窗口已结束")
            return self.space.execute(role, command, min(120, remaining))
        return execute

    def review_context(self, kind, source):
        """Only code crosses into a fresh reviewer turn. Never gate an experiment on context."""
        try:
            context = {}
            if kind == "hp_patch" or hp_patch.joint(source.encode()):
                context.update(worktree.review_context(self.workspace / "hyper-parallel", self.loop.revision,
                                                       self.layers, source))
            if kind in ("schedule", "rewrite"):
                import inspect
                from graph_rsi.tools.graph import codepass
                context["codepass._run"] = inspect.getsource(codepass._run)
            return context
        except (KeyError, OSError, ValueError, SyntaxError, RecursionError, subprocess.SubprocessError):
            pass
        return {}

    def archive(self, status):
        """Save real measurements without an optimizer turn or a separate research task."""
        call, action = self.loop.call, status["next_action"]
        ctx = dict(context_id=status["context_id"])
        if action == "diagnose":
            note = summarize(dict(task=action, parent=status["analysis_parent"], min_gain=status["min_gain"]))
            call(action, dict(**ctx, **note))
        elif action == "diagnose_candidate":
            key = status["candidate_due"]
            doc = call("inspect_candidate_evidence", dict(trial_id=key))
            call(action, dict(**ctx, trial_id=key, **summarize(dict(task=action, evidence=doc))))
        else:
            key = status["lesson_ids_due"][0]
            event = next(e for e in status["history"] if e["id"] == key)
            info = dict(task="reflect", receipt=event)
            if event.get("failure") == "numerical_mismatch":
                info["first_mismatch_by_rank"] = call("inspect", dict(view="failure", trial_id=key)).get("accuracy_trace")
            call(action, dict(**ctx, lessons=[dict(trial_id=key, **summarize(info))]))

    def exchange(self, view):
        session = self.loop.team.sessions["optimizer"]
        logs = self.loop.team.directory / "optimizer"
        prompt = (session["instructions"] + "\n" + json.dumps(view["brief"], ensure_ascii=False) +
                  "\n可同时改多处计算源码、算法和编译 Pass。研究脚本放在 /scratch。"
                  "也可单独写 /pass/pass.py（rewrite(gm)，"
                  "通信调度 # launches: 全部发起节点名，以空格分隔，或写 targets 和 kernel）。"
                  "有 pass.py 时默认只送该文件。首行写 # include-hp 可同时送测本轮 HyperParallel 改动。"
                  "回复后系统自动送测。")
        answer = develop(session["backend"], self.workspace, logs, prompt, session["log"])
        author = freeze(self.workspace, self.loop.revision, self.layers, answer, draft=self.space.draft)
        return dict(result=author)

    def profile_paths(self, status):
        """Point directly to the incumbent and most recent measured candidate when available."""
        parent = status["analysis_parent"]
        root = self.job / "profiles" / parent / "profile-pass" if parent else self.job / "profile"
        paths = dict(parent_profile=str(root)) if root.is_dir() else {}
        trial = next((r for r in reversed(status["history"]) if r.get("stage") == "preflight"), None)
        if trial and trial.get("candidate_profile", {}).get("available"):
            sample = self.job / "candidate-profiles" / trial["sha256"] / "profile-pass"
            if sample.is_dir():
                paths["last_candidate_profile"] = dict(id=trial["id"], path=str(sample))
                # Reuse the measured contrast already available to Lead, without another CSV scan.
                contrast = self.loop.operator_cache.get(trial["id"], {})
                if contrast.get("available"):
                    paths["last_candidate_profile"]["contrast"] = contrast
                ranks = getattr(self.loop, "rank_context", {}).get(trial["id"], {})
                if ranks.get("candidate") == trial["sha256"]:
                    paths["last_candidate_profile"]["rank_context"] = ranks
        return paths

    def submission(self, status):
        loop = self.loop
        self.layers = loop.parent_layers(status)
        current = dict(parent=status["analysis_parent"], layers=self.layers,
                       history=status["history"], **loop.experience(status))
        outcomes = same_parent_results(loop.out, status, current.get("performance_misses", []))
        refs = portfolio.references(self.workspace, loop.out, status, loop.revision, self.layers)
        if hasattr(self, "space"):
            refs = self.space.paths(refs)
        local = bank.campaign_notes(loop.tools.memory, loop.tools.scope, load(loop.out / "campaign.json")["events"])
        current["lessons"] = local + current["lessons"]
        current["references"] = refs
        save(self.workspace / "results.json", current)
        brief = dict(objective=loop.current_objective, measured=status["measured"],
                     remaining=status.get("measured_left"), parent=status["analysis_parent"],
                     advice=loop.guidance, review=loop.review, review_assessment=loop.review_assessment,
                     feedback=loop.refusals[-1:],
                     recent=status["history"][-2:], workspace="/hp", profile="/prof",
                     devices=loop.spec["device"]["devices"], records="/records/rounds.json",
                     context="/results.json", **self.profile_paths(status))
        last = next((e for e in reversed(status["history"]) if e["stage"] == "preflight"
                     and not e.get("restore")), None)
        brief["references"] = {}
        if last:
            brief["references"]["last_report"] = dict(candidate_id=last["id"], field="hypothesis.report")
        if hasattr(self, "space"):
            brief = self.space.paths(brief)
        brief["references"]["lessons"] = dict(path="/results.json → lessons", current_run=len(local))
        brief["references"]["history"] = "/results.json → references 可查同父版对照、源码、补丁及上游 Pass。"
        if outcomes:
            brief["same_parent_results"] = outcomes
        if status.get("until_deadline"):
            brief["seconds_left"] = status["seconds_left"]
        evidence = dict(phase=status["next_action"], parent=status["analysis_parent"], brief=brief)
        author = loop.ask("optimizer", task="submit_pass", **evidence)
        now = loop.call("inspect", {})
        if (now["context_id"], now["analysis_id"]) != (status["context_id"], status["analysis_id"]):
            raise ValueError("父版或试验上下文已变化")
        scope = author["scope"]
        index = None
        if scope["anchor"] != "__whole_model__":
            if not now.get("window_sha256"):
                loop.call("inspect_communication_windows", {})
                now = loop.call("inspect", {})
            index = window_index.fetch(loop.out, now)
            if not index:
                raise ValueError("缺少当前父版的已验证 FX 索引")
            group = parallel_strategy.bind(index, True, {k: scope[k] for k in ("anchor", "member_names") if k in scope})
            if group:
                evidence["joint_strategy"] = group
            evidence["exact_window"] = window_index.neighborhood(index, scope["anchor"], any_node=True)
        evidence.update(overlap_goal=True, scope=scope, layer_count=len(self.layers), research_history=[])
        return dict(evidence=evidence, index=index, author=author, layers=self.layers, reference=None)


def run(loop, workspace=None):
    loop.team.live = Direct(loop, workspace)
    try:
        return loop.run()
    finally:
        loop.team.live = None
