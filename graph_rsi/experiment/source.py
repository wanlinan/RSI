"""Trusted Python source snapshots. Only the precheck worker executes these files."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
from statistics import median

from graph_rsi.experiment.records import load

BASE_SCORE = 30.0  # Normalized for the upstream score contract, never measured MFU.
CODE_FIELDS = ("hotspot", "node", "name")


def sha(source):
    return hashlib.sha256(source).hexdigest()


def read(path: Path, expected=None):
    if path.is_symlink() or not path.is_file() or path.suffix != ".py":
        raise ValueError("需要独立的可信 Python 源文件")
    raw = path.read_bytes()
    if not raw.strip() or len(raw) > 256 * 1024 or (expected is not None and sha(raw) != expected):
        raise ValueError("源码为空、超过 256 KiB 或摘要与快照不符")
    raw.decode("utf-8-sig")
    return raw


def filename(index):
    return f"rewrite_{index:03d}.py"


def paths(items):
    return ["candidate.json", "workload.py", *(filename(i) for i in range(len(items)))]


def snapshot(folder, workload, items):
    model = read(folder / "workload.py", workload)
    passes = [read(folder / filename(i), item["sha256"]) for i, item in enumerate(items)]
    return model, passes


def prior_files(run, result, workload):
    plan = result["plan"]
    items = plan["candidate"]["rules"]
    folder = Path(plan["workspace"])
    if (folder.resolve().parent != run / "candidates" or folder.is_symlink()
            or plan["source_paths"] != paths(items) or load(folder / "candidate.json") != plan["candidate"]):
        raise ValueError("实验源码目录或候选记录不符")
    return snapshot(folder, workload, items)


def stage(ctl, run, ctx, folder, candidate, raw):
    """Extend the accepted parent. For confirmation copy all sources without edits."""
    files = []
    digest = ctx["workload_sha256"]
    if ctx["parent"]:
        best = ctl.best_result(run, ctl.load_run(run)[1])
        workload, files = prior_files(run, best, digest)
    else:
        workload = read(run / "workload.py", digest)
    if raw is not None:
        files.append(raw)
    items = candidate["rules"]
    if [sha(b) for b in files] != [entry["sha256"] for entry in items]:
        raise ValueError("Pass 摘要与父版不一致")
    (folder / "workload.py").write_bytes(workload)
    for i, content in enumerate(files):
        (folder / filename(i)).write_bytes(content)
    return paths(items)


def propose(ctx, proposal, raw):
    if not isinstance(raw, bytes):
        raise ValueError("需要 --pass-py 提交可信源码，复测时省略")
    hotspot, node, name = (proposal[k] for k in CODE_FIELDS)
    if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]{2,48}", name):
        raise ValueError("Pass 名称应为 3 至 49 位英文小写字母、数字或下划线")
    profile = ctx["imported_profile"] or ctx["profile"]
    if not any(op["name"] == hotspot for op in profile["ops"]):
        raise ValueError("提案必须引用本轮采样实际出现的热点")
    if not any(row["name"] == node and row["op"].startswith("call_") for row in ctx["joint_graph"]):
        raise ValueError("提案必须引用当前父图中的计算节点")
    digest = sha(raw)
    if (any(entry["sha256"] == digest for entry in ctx["rules"])
            or any(t["parent"] == ctx["parent"] and t.get("pass_sha256") == digest for t in ctx["history"])):
        raise ValueError("同一父版已试过这份源码，请根据反馈修改")
    item = dict(name=name, sha256=digest, hotspot=hotspot, node=node)
    return dict(simulation=True, prior=ctx["imported_profile"], scope="python", rules=ctx["rules"] + [item])


def measures(data):
    """Use paired wall times for decisions. Do not reward node count changes."""
    def check(key):
        samples = data[key + "_us"]
        if (len(samples) != 20 or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in samples)
                or median(samples) != data[key + "_median_us"]):
            raise ValueError("CPU 步时证据不完整")
        return median(samples)
    original, edited = check("reference_step"), check("cpu_step")
    allocations = [data[k + "_allocation_bytes"] for k in ("reference", "cpu")]
    if not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in allocations):
        raise ValueError("CPU 分配量证据不完整")
    return dict(original_us=original, edited_us=edited, speedup=original / edited,
                original_bytes=allocations[0], edited_bytes=allocations[1])


def export(ctl, run, ctx, cfg):
    best = ctl.best_result(run, ctl.load_run(run)[1])
    _, sources = prior_files(run, best, cfg["workload_sha256"])
    for i, raw in enumerate(sources):
        file = run / filename(i)
        if file.exists() or file.is_symlink():
            read(file, sha(raw))
        else:
            with file.open("xb") as handle:
                handle.write(raw)
    return dict(schema="graph-rsi/python-pass/v1", simulation=True, revision=cfg["revision"],
                workload_sha256=cfg["workload_sha256"], trial=ctx["parent"],
                source_digest=best["source_digest"], target_confirmed=ctx["target_confirmed"],
                passes=[dict(rule, file=filename(i)) for i, rule in enumerate(ctx["rules"])])


def summary(ctx, cfg, decision):
    lines = ["# Python Pass 离线实验", "",
             "原图与候选交替执行 TextTrainer.train_step，各预热 6 步，再测各 20 步。"
             "加速比为同一轮两组中位步时之比。基线不参与自身加速比比较。", "",
             f"CPU 加速比目标 {cfg['target_speedup']}×，{decision}。"
             "分配量为 profiler 正自分配字节数之和的每步均值，不能代表峰值显存或真机加速。", "",
             "| 实验 | 判定 | 新增或复测的 Pass | 原图 μs | 候选 μs | 加速比 | CPU 分配量变化 | 图调用数 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in ctx["history"]:
        m = item["paired_cpu"]
        row = f"| [{item['id']}](trials/{item['id']}/result.json) | {item['failure'] or item['decision']} | "
        row += (item.get("pass_name") or "基线") + " | "
        if m:
            ratio = f"{m['speedup']:.3f}×" if item["pass_sha256"] else "—"
            growth = f"{m['edited_bytes'] / m['original_bytes'] - 1:+.1%}" if item["pass_sha256"] else "—"
            row += f"{m['original_us']:.1f} | {m['edited_us']:.1f} | {ratio} | {growth} | {item['nodes']} |"
        else:
            row += "— | — | — | — | — |"
        lines.append(row)
    for item in ctx["history"]:
        check = item.get("calibration")
        if check:
            gaps = "、".join(f"{t['spread']:.2%}" for t in check["attempts"])
            state = "通过" if check["accepted"] else "超限，停止实验"
            lines += ["", f"原图 A/A 校准{state}。两组中位步时之差除以较小值，各次为 {gaps}。"
                      f"允许的波动上限为 {check['limit']:.1%}。"]
        issue = item.get("mismatch")
        if issue:
            detail = f"`{issue['comparison']}` 的 `{issue['field']}` 检查失败（`{issue['reason']}`）。"
            if issue["mismatch_count"] is not None:
                detail += f"差异数量为 {issue['mismatch_count']}，首个位置为 `{issue['first_index']}`。"
            if issue["max_absolute_error"] is not None:
                detail += f"最大绝对误差为 {issue['max_absolute_error']:.6g}。"
            lines += ["", f"[{item['id']}](trials/{item['id']}/failure.json) 在种子 {issue['seed']} "
                      f"的 `{issue['stage']}` 第 {issue['step']} 步，{detail}"]
    title = "已复测达标的方案" if ctx["target_confirmed"] else "保留供复查的候选（未确认达标）"
    lines.extend(["", "## " + title, ""])
    if ctx["rules"]:
        for i, rule in enumerate(ctx["rules"]):
            lines.append(f"- [{rule['name']}]({filename(i)})，SHA-256 `{rule['sha256']}`")
        lines.extend(["", "按[源码清单](pass.json)中的顺序重新验证。导出仅供复查。"])
    else:
        lines.append("没有通过验收的 Python Pass。")
    return lines
