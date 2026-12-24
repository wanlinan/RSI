"""Rebuildable experiment reports. No file produced here is an input to acceptance."""
import json
import os
import re
import subprocess
from pathlib import Path
from uuid import uuid4

from graph_rsi.agents import portfolio
from graph_rsi.backends.npu import transport
from graph_rsi.experiment import scheduler, storage
from graph_rsi.experiment.records import load, read_source, sha
from graph_rsi.experiment.storage import publish_bytes
from graph_rsi.tools.graph import hp_patch


def _folder(parent, name):
    path = parent / name
    if path.is_symlink():
        raise ValueError(f"Refusing linked output directory {path}")
    path.mkdir(exist_ok=True)
    return path


def _text(path, text):
    publish_bytes(path, (text.rstrip() + "\n").encode())


def _json(path, obj):
    _text(path, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))


def _link(path, target):
    """Optional directory shortcut. The JSON index also works on systems without symlinks."""
    if not target.is_dir():
        return False
    relative = os.path.relpath(target, path.parent)
    if path.is_symlink() and os.readlink(path) == relative:
        return True
    tmp = path.with_name("." + uuid4().hex)
    try:
        tmp.symlink_to(relative, target_is_directory=True)
        tmp.replace(path)
        return True
    except OSError:
        return False
    finally:
        if tmp.is_symlink():
            tmp.unlink()


def _training(root, device):
    if device.get("executor") != "local" or os.name != "posix":
        return None
    try:
        job = Path(transport._validate(device)) / "job"
    except (ValueError, KeyError):
        return None
    recipe = Path(device["recipe"]) / "config.yaml"
    hashes = device.get("identity", {}).get("resources")
    if hashes and recipe.is_file():
        try:
            raw = recipe.read_bytes()
        except OSError:
            return job
        if sha(raw) == hashes[0]:
            publish_bytes(root / "config.yaml", raw)
    return job


def _artifacts(folder, job, chain):
    if not job:
        return
    if not chain:
        _link(folder / "logs", job / "baseline")
        _link(folder / "prof", job / "profile")
        return
    if not re.fullmatch("[0-9a-f]{64}", chain):
        raise ValueError("Invalid artifact digest")
    for name, kind in (("preflight", "preflight"), ("verify", "comparisons")):
        target = job / kind / chain
        if target.is_dir():
            _link(_folder(folder, "logs") / name, target)
    prof = job / "profiles" / chain / "profile-pass"
    if not prof.is_dir():
        prof = job / "candidate-profiles" / chain / "profile-pass"
    _link(folder / "prof", prof)


def _turn(out, binding, row):
    """Read only the exact submitted optimizer turn. Invocation numbers are not rounds."""
    if binding:
        name, digest = binding
        if re.fullmatch(r"api-[a-f0-9]{32}/sessions/optimizer/[0-9]{4,8}\.json", name):
            path = out / name
            try:
                if path.resolve() == path.absolute():
                    raw = path.read_bytes()
                    if sha(raw) == digest:
                        doc = json.loads(raw)
                        if sha(doc["result"]["source"].encode()) == row["layer_sha256"]:
                            return doc
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
    return {}


def _agents(folder, turn, row):
    agents = _folder(folder, "agents")
    view = turn.get("view", {})
    advice = view.get("guidance") or view.get("brief", {}).get("advice")
    assessment = (row["lead_assessment"] or {}).get("text")
    review = (row["review"] or {}).get("comments")
    hypothesis = row["hypothesis"]
    report = turn.get("result", {}).get("report") or turn.get("report") or hypothesis.get("report")
    missing = "无可核对的记录。"
    _text(agents / "lead.md", f"# 送测前的方向建议\n\n{advice or missing}\n\n"
          f"## 对本轮检视的后续评价\n\n{assessment or missing}")
    _text(agents / "reviewer.md", f"# 本轮代码检视\n\n{review or missing}")
    notes = [f"# 本轮改动\n\n{report or missing}"]
    for note in row["optimizer_handling"]:
        trial = note["submitted_trial"] or "未关联正式送测"
        notes.append(f"## 对本轮检视的后续处理（{trial}）\n\n{note['text'] or missing}")
    _text(agents / "optimizer.md", "\n\n".join(notes))


def _sources(out, hp, revision, parents):
    if not hp:
        hint = out / "workspace"
        workspace = (Path(hint.read_text(encoding="utf8")) if hint.is_file() and not hint.is_symlink()
                     else storage.workspace(out))
        hp = workspace / "hyper-parallel"
    try:
        paths = {name for _, layers in parents.values() if layers
                 for name, _, _ in hp_patch.parse(layers[-1])}
        if paths and revision and hp.is_dir():
            return portfolio.pinned_sources(hp.absolute(), revision, sorted(paths))
    except (OSError, KeyError, ValueError, SyntaxError, subprocess.SubprocessError):
        pass
    return {}


def _diff(folder, base, layers):
    # A joint layer includes FX code as well. Never present a partial HP patch as the whole change.
    if base and not hp_patch.joint(layers[-1]):
        try:
            patch = portfolio.layer_patch(base, layers)
            if patch:
                publish_bytes(folder / "changes.diff", patch)
                return "hyperparallel"
        except (KeyError, ValueError, SyntaxError):
            pass
    text = layers[-1].decode()
    lines = text.splitlines(keepends=True)
    diff = f"--- /dev/null\n+++ b/layer.py\n@@ -0,0 +1,{len(lines)} @@\n"
    diff += "".join("+" + line for line in lines)
    if not diff.endswith("\n"):
        diff += "\n\\ No newline at end of file\n"
    publish_bytes(folder / "changes.diff", diff.encode())
    return "layer"


def _gain(value):
    return "—" if value is None else f"{value:+.3%}"


def _ms(value):
    return "—" if value is None else f"{value:.3f}"


def _report(folder, row):
    verify = row["verify"] or {}
    kind = "相对父版的 HyperParallel 差异" if row["diff_kind"] == "hyperparallel" else "新增的冻结代码层"
    lines = [f"# 第 {row['round']} 轮 · {row['direction'] or row['id']}",
             f"结论 **{row['decision']}**　{row['reason'] or ''}".rstrip(),
             f"初筛参考步时 {_ms(row['parent_step_ms'])} ms，候选 {_ms(row['step_ms'])} ms，"
             f"初筛收益 {_gain(row['gain'])}，复验收益 {_gain(verify.get('gain'))}。",
             f"[{kind}](changes.diff) · [完整方案](solution.py) · [验收结果](result.json)",
             "[优化说明](agents/optimizer.md) · [代码检视](agents/reviewer.md) · [方向与评价](agents/lead.md)"]
    for i, w in enumerate(verify.get("windows") or [], 1):
        control = (w.get("control") or {}).get("step_ms", w.get("control_ms"))
        candidate = (w.get("candidate") or {}).get("step_ms", w.get("candidate_ms"))
        lines.append(f"复验组 {i}　同期父版 {_ms(control)} ms，候选 {_ms(candidate)} ms，收益 {_gain(w.get('gain'))}。")
    _text(folder / "report.md", "\n\n".join(lines))


def _paths(item, prefix):
    """Rebase references to evidence, including delayed replies and small-network trials."""
    item = item.copy()
    for name in ("receipt", "record", "layer_source"):
        if item.get(name):
            item[name] = prefix + item[name]
    if item.get("lead_assessment"):
        item["lead_assessment"] = _paths(item["lead_assessment"], prefix)
    if item.get("optimizer_handling"):
        item["optimizer_handling"] = [_paths(n, prefix) for n in item["optimizer_handling"]]
    return item


def render(out, root, state, index, parents, submitted, hp=None):
    """Publish from one locked snapshot. Only publish the index after its files exist."""
    spec = load(out / "mission.json")
    device = spec["device"]
    revision = device.get("identity", {}).get("hp")
    job = _training(root, device)
    prefix = Path(os.path.relpath(out, root)).as_posix() + "/"
    authors = {trial: pair for pair, trial in submitted.items()}
    base = _sources(out, hp, revision, parents)
    sources = {}
    for chain, (event, _) in parents.items():
        if chain and not event.get("restore"):
            continue
        folder = _folder(root, "inherited" if chain else "baseline")
        _json(folder / "result.json", event)
        _artifacts(folder, job, chain)
        if chain:
            publish_bytes(folder / "solution.py", read_source(out / (event["id"] + ".py"), chain))
            sources[chain] = "inherited/solution.py"

    rows = []
    rounds = _folder(root, "rounds")
    for entry in index["rounds"]:
        row = _paths(entry, prefix)
        name = f"{row['round']:03d}"
        folder = _folder(rounds, name)
        chain = row["sha256"]
        trial, layers = parents[chain]
        source = read_source(out / entry["source"], chain)
        publish_bytes(folder / "solution.py", source)
        if len(layers) > 1:
            publish_bytes(folder / "layer.py", layers[-1])
        rel = f"rounds/{name}/"
        sources[chain] = rel + "solution.py"
        row.update(source=sources[chain], layer_source=rel + ("layer.py" if len(layers) > 1 else "solution.py"),
                   parent_source=sources.get(row["parent_sha256"]), report=rel + "report.md",
                   result=rel + "result.json", diff=rel + "changes.diff", diff_kind=_diff(folder, base, layers))
        if row["parent_receipt"]:
            row["parent_receipt"] = prefix + row["parent_receipt"]
        for key in ("preflight", "verify"):
            if row[key]:
                row[key] = _paths(row[key], prefix)
        _agents(folder, _turn(out, authors.get(trial["id"]), row), row)
        _artifacts(folder, job, chain)
        _json(folder / "result.json", {k: row[k] for k in (
            "round", "id", "sha256", "parent_sha256", "decision", "reason", "parent_step_ms",
            "step_ms", "saved_ms", "gain", "preflight", "verify")})
        _report(folder, row)
        # Keep per-window measurements and diagnostics in result.json only.
        for stage in ("preflight", "verify"):
            if row[stage]:
                row[stage] = {key: row[stage][key] for key in (
                    "id", "receipt", "decision", "reason", "gain", "cumulative_gain", "step_ms", "gate")
                    if key in row[stage]}
        rows.append(row)

    winner = scheduler.winner(state["events"])
    best = sources[winner["sha256"]].rsplit("/", 1)[0] if winner else None
    if best:
        _link(root / "best", root / best)
    elif (root / "best").is_symlink():
        (root / "best").unlink()
    status = state.get("stop_reason") or ("closed" if state.get("closed") else "open")
    lead = [f"# {storage.root(out).name}", "", f"状态 **{status}**　实验 {len(rows)} 轮　"
            + (f"当前最优 [{best}]({best}/result.json)" if best else "暂无通过验收的方案"),
            "", f"HyperParallel `{revision or '—'}`　设备 `{device.get('devices', '—')}`", ""]
    if "" in parents:
        ms = parents[""][0].get("metrics", {}).get("step_ms")
        lead.extend([f"[原图基线](baseline/result.json)　{_ms(ms)} ms", ""])
    lead.extend(["| 轮次 | 优化方向 | 初筛步时 (ms) | 初筛收益 | 复验收益 | 结论 |",
                 "| --- | --- | ---: | ---: | ---: | --- |"])
    for row in rows:
        direction = " ".join((row["direction"] or row["id"]).split()).replace("|", r"\|")
        lead.append(f"| [{row['round']:03d}]({row['report']}) | {direction} | {_ms(row['step_ms'])} | "
                    f"{_gain(row['gain'])} | {_gain((row['verify'] or {}).get('gain'))} | {row['decision']} |")
    lead.extend(["", "点击轮次查看改动、三方意见和验收结果。正值表示加速，缺测显示为 —。"])
    _text(root / "README.md", "\n".join(lead))
    _json(root / "rounds.json", dict(version=2, best=best, status=status, rounds=rows,
                                    screens=[_paths(s, prefix) for s in index["screens"]]))
