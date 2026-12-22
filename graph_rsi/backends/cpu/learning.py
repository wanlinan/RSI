"""Review CPU experiments through HyperInfraRSI's native learning protocol.

Only an isolated offline skill repository receives notes. A proposal may
describe an observation, but cannot supply a command, patch or evidence path.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

MARKER = ".graph-rsi-offline"
_VERSION = "graph-rsi/offline-memory/v1"
_SKILL = ".agent/skills/graph-rsi/SKILL.md"
_REGISTRY = ".agent/learning/registry.json"
_TEXT = {"title", "trigger", "mechanism", "claim", "applicability", "limits"}
_MEMORY = dict(
    id="graph-memory-veto", title="逐卡显存超限时缩小候选范围", keywords=["allocated", "reserved"],
    trigger="离线候选通过计算检查，但逐卡显存验证失败。",
    mechanism="即使改图减少了计算节点，临时工作区也可能让单卡峰值超限。",
    claim="逐卡比较 allocated 和 reserved 与原图峰值。任一项超限就保留原最佳版本，优先试更小的工作区。",
    applicability="本离线模拟器的宽工作区压力测试。",
    limits="显存为模拟数据。换设备或训练负载后要重新测量，不能继承峰值或收益。")
_FX = dict(
    id="graph-fx-equivalence", title="用联合图复核算子链改写", keywords=["gradient", "parity"],
    trigger="性能采样指向可以缩短的计算或类型转换链。",
    mechanism="图指纹和命中数能证明发生过改写，输出与完整梯度对照才能检查数值偏差。",
    claim="在同一组输入上比较原始计算与改写后的损失、完整梯度、参数更新，并核对改图命中。",
    applicability="离线 CPU 联合图的有限输入等价性检查。",
    limits="用例未覆盖所有形状、精度和后端。CPU 验证不支持硬件提速结论。")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _check_repo(repo):
    marker = repo / MARKER
    _require(not repo.is_symlink() and not marker.is_symlink() and marker.is_file()
             and marker.read_text(encoding="utf-8") == _VERSION, "需要独立的离线经验目录")
    for relative in (_SKILL, _REGISTRY):
        path = repo / relative
        _require(path.resolve().is_relative_to(repo.resolve()) and not path.is_symlink(), "经验路径无效")
    _require((repo / _SKILL).is_file(), "缺少离线经验 Skill")


def prepare(repo: Path):
    """Bootstrap only an empty, dedicated memory. Never adopt an existing checkout."""
    repo.mkdir(parents=True, exist_ok=True)
    if not repo.is_symlink() and not any(repo.iterdir()):
        owner = repo / _SKILL
        owner.parent.mkdir(parents=True)
        owner.write_text("# Graph RSI 离线经验\n\n仅供规划参考。任何候选都需重新测量并验收。\n", encoding="utf-8")
        (repo / MARKER).write_text(_VERSION, encoding="utf-8")
    _check_repo(repo)


def history(repo: Path) -> list[dict]:
    """Expose short notes to the planner, never commands or trial configurations."""
    _check_repo(repo)
    path = repo / _REGISTRY
    if not path.exists():
        return []
    registry = json.loads(path.read_text(encoding="utf-8"))
    _require(registry.get("schema") == "hp-rsi-experience/v1", "未知经验格式")
    rows = []
    for key, item in registry["lessons"].items():
        if item["owner"] == "graph-rsi" and item["qualification"] in ("validated", "negative"):
            fields = ("title", "claim", "owner", "qualification", "revision")
            row = {"id": key, **{k: item[k] for k in fields}}
            if not key.startswith("graph-"):
                row.update(_reflection(repo, key, item))
            rows.append(row)
    return rows


def _reflection(repo, key, item):
    """Read an Agent's reasoning and limits from the native Skill document.

    The native registry only stores title and claim. Do not follow arbitrary
    paths from the registry or copy an unbounded Markdown file into prompts.
    """
    _require(re.fullmatch("[a-z][a-z0-9-]{2,79}", key), "经验 ID 无效")
    relative = f".agent/skills/graph-rsi/references/experience/{key}.md"
    path = repo / relative
    _require(relative in item["files"] and not path.is_symlink() and path.is_file()
             and path.resolve().is_relative_to(repo.resolve()) and path.stat().st_size <= 16384,
             "经验正文缺失或路径无效")
    sections = path.read_text(encoding="utf-8").split("\n## ")
    _require(sections[0] == f"# {item['title']}\n\nEvidence qualification: {item['qualification']}\n"
             and len(sections) == 6, "经验正文与索引不符")
    fields = {}
    for section in sections[1:]:
        label, _, text = section.partition("\n\n")
        value = text.rstrip("\n")
        _require(value and value.isprintable() and len(value) <= 600
                 and not re.search(r"[<>\[\]`|]|://", value), "经验正文无效")
        fields[label] = value
    _require(fields.get("Reusable rule") == item["claim"]
             and set(fields) == {"Trigger", "Mechanism", "Applicability", "Limits and counterexamples", "Reusable rule"},
             "经验规则与索引不符")
    return dict(trigger=fields["Trigger"], mechanism=fields["Mechanism"], applicability=fields["Applicability"],
                limits=fields["Limits and counterexamples"], evidence_sha256=item["evidence_sha256"])


def _classify(hp, run, event):
    result = hp.read(run / event["path"])
    root = f"trials/{event['id']}"
    hashes = result["graph_evidence"]
    _require(result["simulation"] is True and result["id"] == event["id"]
             and "context.json" in hashes, "缺少离线实验凭据")
    for name, sha in hashes.items():
        file = hp.contained(run, f"{root}/{name}")
        _require(sha and hp.file_hash(file) == sha, f"已验收的实验文件被改动 {name}")
    context = hp.read(run / root / "context.json")

    def receipt(name):
        record = hp.read(run / root / name)
        _require(record["simulation"] is True and record["trial_token"] == context["trial_token"]
                 and record["source_digest"] == context["source_digest"] == result["source_digest"],
                 "审查证据不属于当前实验")
        return record

    evidence = [dict(path=event["path"], sha256=event["sha256"])]
    if event["decision"] == "crash" and "failure.json" in hashes:
        failure = receipt("failure.json")
        if (result.get("plan", {}).get("candidate", {}).get("scope") == "python"
                and failure.get("reason") in ("no_effect", "numerical_mismatch", "memory_limit")):
            evidence.append(dict(path=f"{root}/failure.json", sha256=hashes["failure.json"]))
            return "rejected_code", evidence
        if (failure.get("reason") == "memory_limit" and failure.get("stage") == "validate"
                and failure.get("metrics", {}).get("violations")):
            evidence.append(dict(path=f"{root}/failure.json", sha256=hashes["failure.json"]))
            return "negative", evidence
    plan = result.get("plan", {})
    discarded = (event["decision"] == "discard" and plan.get("kind") == "candidate"
                 and plan.get("candidate", {}).get("scope") == "python")
    if (event["decision"] in ("keep", "confirmed") or discarded) and "audit.json" in hashes:
        data = receipt("audit.json")
        audit, numerics = data["audit"], data["numerics"]
        checks = ("passed", "loss_equal", "grad_equal", "input_grad_equal", "update_equal")
        if (all(numerics.get(k) is True for k in checks) and numerics.get("checked_seeds")
                and audit["before"] != audit["after"] and audit["hits"]
                and all(type(n) is int and n > 0 for n in audit["hits"])):
            evidence.append(dict(path=f"{root}/audit.json", sha256=hashes["audit.json"]))
            if discarded:
                if "benchmark.json" not in hashes:
                    return None, evidence
                benchmark = receipt("benchmark.json")
                if (benchmark.get("audit_sha256") != hashes["audit.json"] or not benchmark.get("paired_cpu")
                        or benchmark.get("profiler_during_benchmark") is not False):
                    return None, evidence
                evidence.append(dict(path=f"{root}/benchmark.json", sha256=hashes["benchmark.json"]))
                return "discarded_code", evidence
            return "validated", evidence
    return None, evidence


def _fingerprint(hp, lesson):
    # Match the native registry's normalized claim, including non-ASCII words.
    return hp.digest(" ".join(re.findall(r"\w+", lesson["claim"].lower())))


def _check_drafts(hp, drafts, facts):
    _require(isinstance(drafts, list) and len(drafts) <= 8, "最多提交八条离线审查意见")
    used = set()
    claims = {_fingerprint(hp, rule) for rule in (_FX, _MEMORY)}
    for item in drafts:
        _require(isinstance(item, dict) and set(item) == _TEXT | {"id", "keywords", "event_ids"},
                 "经验只接收正文、标识、关键词和实验 ID")
        key, words, ids = item["id"], item["keywords"], item["event_ids"]
        _require(isinstance(key, str) and re.fullmatch("[a-z][a-z0-9-]{2,79}", key)
                 and not key.startswith("graph-") and key not in used, "经验 ID 无效、重复或为系统保留")
        used.add(key)
        _require(isinstance(ids, list) and ids and all(isinstance(i, str) and i in facts for i in ids)
                 and len(set(ids)) == len(ids), "经验引用了不存在或重复的实验 ID")
        _require(isinstance(words, list) and len(words) <= 12
                 and all(isinstance(w, str) and re.fullmatch("[a-z][a-z0-9_]{2,39}", w) for w in words)
                 and len(set(words)) >= 2, "经验需要至少两个英文关键词")
        for field in _TEXT:
            text = item[field]
            _require(isinstance(text, str) and text.strip() and text.isprintable() and len(text) <= 500
                     and not re.search(r"[<>\[\]`|]|://", text), "审查意见必须是单行纯文本")
            hp._portable(text)
        digest = _fingerprint(hp, item)
        _require(digest not in claims, "重复的审查意见，请合并并列出所有证据")
        claims.add(digest)


def _compose(hp, repo, run, current, facts, drafts):
    lessons, links = [], {key: [] for key in facts}
    registry = hp.read(repo / _REGISTRY)["lessons"] if (repo / _REGISTRY).exists() else {}
    fingerprints = {row["fingerprint"] for row in registry.values()}

    def add(note, ids, qualification, reason):
        # The upstream duplicate branch precedes lexical review. Other possible
        # overlaps require a real Agent's semantic judgment, so leave them local.
        duplicate = _fingerprint(hp, note) in fingerprints
        if (qualification and not duplicate and
                (note["id"] in registry or hp.related(repo, current, note))):
            qualification, reason = None, "与已有经验可能重叠，待语义复核"
        row = dict(note, owner="graph-rsi", decision="new" if qualification else "defer",
                   reason=reason, evidence=[r for key in ids for r in facts[key][1]])
        if qualification:
            row["qualification"] = qualification
        lessons.append(row)
        for key in ids:
            links[key].append(note["id"])

    for rule, kind in ((_MEMORY, "negative"), (_FX, "validated")):
        ids = [key for key, (status, _) in facts.items() if status == kind]
        if ids:
            add(rule, ids, kind, "仅归纳离线验证流程，设备性能需要实测")
    _code_lessons(hp, run, facts, add)
    # Promote an observed pattern only after an independent confirmation.
    # Store a diagnostic procedure, not the estimated cost or a deployable patch.
    from graph_rsi.backends.cpu.fx import validate_rule
    for key, (status, _) in facts.items():
        if status != "validated":
            continue
        result = hp.read(run / f"trials/{key}/result.json")
        if result["decision"] != "confirmed" or not result.get("target_met"):
            continue
        candidate = result["plan"]["candidate"]
        if candidate.get("scope") == "python":
            continue
        for raw in candidate["rules"]:
            rule = validate_rule(raw)
            before = " → ".join(rule["pattern"])
            after = " → ".join(rule["replacement"]) or "原输入"
            linked = [i for i, (tag, _) in facts.items() if tag == "validated" and
                      rule in hp.read(run / f"trials/{i}/result.json")["plan"]["candidate"]["rules"]]
            note = dict(id="graph-" + rule["id"], title="重新检验 " + before,
                        trigger="采样与单消费者联合图同时出现该模式。",
                        mechanism="删除等价的中间调用，复测改写前后的梯度与参数。",
                        claim=f"遇到 {before}，可在单独的候选中验证 {after}。先核对阶段、精度和布局。",
                        keywords=["rewrite", rule["id"].replace("-", "_")],
                        applicability="CPU 小图有限浮点输入，已做独立复测。",
                        limits="只复用匹配线索。新图须重新证明等价并检查实际命中。")
            add(note, linked, "validated", "原生联合图和独立对照均命中，记录可复查的具体模式")
    for item in drafts:
        note = item.copy()
        ids = note.pop("event_ids")
        valid = all(facts[key][0] == "validated" for key in ids)
        negative = all(facts[key][0] in ("rejected_code", "discarded_code") for key in ids)
        performance = r"NPU|GPU|MFU|TFLOPS|tokens/s|吞吐|提速|加速|步时|耗时|收益|更快|speedup|faster|%|％"
        unsupported = re.search(performance, " ".join(note[k] for k in _TEXT - {"limits"}), re.I)
        # Keep the original caveat in the sealed draft. Do not promote any
        # performance language (including claims disguised as limitations).
        if re.search(performance, note["limits"], re.I):
            note["limits"] = "仅记录离线验证方法。换图后要重新验证，设备性能须独立测量。"
        note["applicability"] = "仅限当前离线 CPU 用例。" + note["applicability"]
        if valid and not unsupported:
            add(note, ids, "validated", "Agent 的离线方法复盘，附联合图和参数更新对照记录")
        elif negative and not unsupported:
            reasons = sorted({hp.read(run / "trials" / key / "failure.json")["reason"]
                              if facts[key][0] == "rejected_code" else "discard" for key in ids})
            note["applicability"] = "失败记录 " + ", ".join(reasons) + "。仅供排查。" + note["applicability"]
            add(note, ids, "negative", "Agent 的候选失败复盘，凭据仅证明本轮结果，原因仍需复验")
        elif unsupported:
            add(note, ids, None, "正文涉及设备或性能结论，离线实验只支持验证方法")
        else:
            add(note, ids, None, "离线证据不足，保留在本次复盘中")
    return lessons, links


def _code_lessons(hp, run, facts, add):
    """Archive concrete diagnostics. Never inject prior executable Python into a trial."""
    rejected = {
        "no_effect": "先检查实际图中的输入边和阶段，避免无命中的修改。",
        "numerical_mismatch": "核对所有消费者和反向依赖，逐项对比输入梯度、参数和损失。",
        "memory_limit": "逐步核对 CPU 分配量，检查新增的中间张量和拷贝。",
    }
    groups = {}
    introductions = {}
    for key, (status, _) in facts.items():
        if status not in ("validated", "rejected_code"):
            continue
        root = run / "trials" / key
        result = hp.read(root / "result.json")
        candidate = result.get("plan", {}).get("candidate", {})
        if candidate.get("scope") != "python":
            continue
        if status == "rejected_code":
            reason = hp.read(root / "failure.json")["reason"]
            rule = candidate["rules"][-1]
            groups.setdefault((reason, rule["name"]), []).append(key)
        elif result["decision"] == "keep":
            introductions[candidate["rules"][-1]["sha256"]] = (key, result["plan"]["mechanism"])
        elif result["decision"] == "confirmed" and result.get("target_met"):
            for item in candidate["rules"]:
                name = item["name"]
                if not re.fullmatch(r"[A-Za-z0-9_.:]{1,72}", item["hotspot"]):
                    continue
                title = f"复查 {item['hotspot']} 上的 {name}"
                targets = hp.read(root / "audit.json")["audit"]["edits"]
                edit = next(e for e in targets if e["sha256"] == item["sha256"])
                ops = [op for op in edit["targets"] if re.fullmatch(r"aten\.[a-zA-Z0-9_.]{1,80}", op)]
                # Only propagate the method from the trial that introduced this
                # particular file. Keep measurements and deployment details local.
                introduced, explanation = introductions.get(item["sha256"], (None, ""))
                method = ""
                if introduced:
                    try:
                        hp._portable(explanation)
                    except ValueError:
                        explanation = ""
                    if not re.search(r"[<>\[\]`|%％]|://|MFU|NPU|GPU|加速比|步时|提速|耗时|吞吐", explanation, re.I):
                        method = explanation.rstrip("。") + "。" if explanation else ""
                note = dict(id="graph-python-" + item["sha256"][:16], title=title,
                            keywords=["pythonpass", "fx_" + name], trigger=title,
                            mechanism="核对候选源码和图的实际变化，检查相同输入在当前图中是否仍然等价。",
                            claim=f"{title}。已验证组合涉及 {', '.join(ops[:6]) or '联合图节点'}。"
                                  f"{method}重新核对边、布局和梯度，再用交替测量比较完整训练步。",
                            applicability="单进程 CPU 训练器的小模型，已独立复测。",
                            limits="组合结论不能归因给单个文件，不能直接复用源码或推断设备性能。")
                add(note, [introduced, key] if introduced else [key], "validated", "源码复测与数值对照通过，留下再次定位的线索")
    for (reason, name), ids in groups.items():
        note = dict(id="graph-reject-" + hp.digest([name, reason])[:16], title=f"排查 {name} 的 {reason}",
                    trigger="出现同类 Python Pass 的验证失败。",
                    mechanism="验证失败的方案不能成为后续试验的父版。",
                    keywords=["rejectedpass", "check_" + name], claim=f"{name} 触发 {reason}。{rejected[reason]}",
                    applicability="仅适用于离线 CPU 验证。",
                    limits="检查修订版实际证据，不按名称否决整个优化方向。")
        add(note, ids, "negative", "按失败凭据保留验证方法")


def review(learning, repo: Path, run: Path, lessons=None) -> dict:
    """Rebuild a data-only review from sealed trial records, including failures."""
    _check_repo(repo)
    hp = learning
    config = hp.read(run / "config.json")
    state = hp.read(run / "controller.json")
    _require(config.get("simulation") is True and hp.digest(config) == state["config_digest"],
             "仅允许复盘配置未改变的离线实验")
    events = hp.events(run)
    facts = {row["id"]: _classify(hp, run, row) for row in events}
    _require(len(facts) == len(events), "重复的实验 ID")
    current = hp.inventory(repo)
    path = hp.contained(run, "rsi/review.json")
    receipt = hp.contained(run, "rsi/applied.json")
    previous = hp.read(path) if path.exists() else {}
    if receipt.exists():
        _require(previous and hp.digest(previous) == hp.read(receipt)["review_digest"],
                 "已归档的经验审查被修改")
        if lessons is None:
            lessons = previous.get("drafts")
    drafts = [] if lessons is None else lessons
    _check_drafts(hp, drafts, facts)
    rows, links = _compose(hp, repo, run, current, facts, drafts)
    coverage = [dict(event_id=e["id"], sha256=e["sha256"], lesson_ids=links[e["id"]],
                     reason=f"离线实验 {e['decision']}，保留原始判断和失败证据") for e in events]
    payload = dict(schema="hp-rsi-learning-review/v1", simulation=True, drafts=drafts,
                   inventory_digest=previous["inventory_digest"] if receipt.exists() else current["digest"],
                   evidence_digest=hp.digest(events), coverage=coverage, lessons=rows)
    # Never pass a caller-written review to synchronize. Its native protocol
    # supports executable validation commands that are outside this adapter.
    if path.exists():
        _require(previous == payload, "存在外部审查或复盘输入改变，拒绝执行")
    elif events:
        hp.save(path, payload)
    return hp.synchronize(repo, run, phase="acceptance", mode="acceptance")
