"""Controller-mediated evidence queries. No generated code runs in the broker."""
from __future__ import annotations

import ast
import json
import re
from collections import Counter
from pathlib import PurePosixPath

from graph_rsi.experiment.records import load, save, sha

MAX_ROUNDS = 3

# Normalized rewrite(gm) sources from examples/ at f06607f. Keep the
# no-copy check independent of repository layout and device deployment.
_ARCHIVED_PASSES = frozenset({
    "039842f51574bf0842b971e129cc00900e96acbe3e0c9b8e488dd5edd359baf2",
    "0fdae1d9ba2be9756d50ce0287aa40aa9f7b0899d51526b267f5c8729b3fa5c1",
    "20c812feeb1d5b197675cdabed9da8d2a636e6a96244c0dfb486f8d7aa8b3421",
    "2232b03fda8e09f9a252f0628098a8d7b62b3c151ad8c78dc0c110764e51b8d2",
    "22c064d36a75bfd0f5eeee146739fdbc48e38ad54390c84c2f8a852de6842d77",
    "2833099248b67b45b389283a31cfc65bf726a2da26c33d2f9533af7cc73a0fec",
    "40dc9cac4429ec016f3e2392236e3ea1b56c7c6d4fb92179a00916ae2f538d02",
    "4a9df3d648ae6a08c46bbfff27450d341012039a97f7215abee2517af2cc83cb",
    "5246d8abc99e96b0f81fe4ff37e8c534c6e007f63f9b5d05a4b6d1ceaff6f410",
    "6e9759c1d852c90afeb99f875a054160149852d947e4e7fb3704ba8340478106",
    "7375b911ea84b6c554c91813041d9bcfad0d779408533b0a123eb9e5da40c4f2",
    "899abb95a5b8ed963040ebdda28a11e79b8e9b7883d17eba117660a5b764796c",
    "962f52d7c46fcf7e9576d82b2875f326973aff5debba486a36a58bf11a7f4938",
    "9b75c3a7a1ab104e10392b25b7aef3b5ac4b4945dc4b2314f2686fe792ee3998",
    "a24738b1fa590b660207cae7efa67ae1d04a451c6ea7062dcee40d2fac2b812c",
    "d217847255435e9df0405e7663b2dabfaa17ef6c340d2650e41efa1ddf94f4aa",
    "f0027424eb0d0f01bff6bbd58e6c805ae6a22e4cc267834ddca5895fce71e398",
    "ffd9599974ccdb1d3b42c62fd207b1fe540411c6ace34a2ba0d0aead4f884b31",
})


def _fingerprint(raw):
    """Ignore formatting, comments, docstrings and renamed local variables."""
    tree = ast.parse(raw.decode("utf-8-sig"))
    local = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef)) and ast.get_docstring(node) is not None:
            del node.body[0]
        if isinstance(node, ast.arg):
            local.setdefault(node.arg, len(local))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            local.setdefault(node.id, len(local))
        elif isinstance(node, ast.FunctionDef):
            local.setdefault(node.name, len(local))
    for node in ast.walk(tree):
        field = "arg" if isinstance(node, ast.arg) else "id" if isinstance(node, ast.Name) else "name"
        name = getattr(node, field, None)
        if name in local:
            setattr(node, field, f"local_{local[name]}")

    # ast.dump includes different empty fields across Python releases.
    def canonical(value):
        if isinstance(value, ast.AST):
            fields = [(k, canonical(v)) for k, v in ast.iter_fields(value) if v is not None and v != []]
            return type(value).__name__, fields
        if isinstance(value, list):
            return [canonical(item) for item in value]
        return value

    return sha(repr(canonical(tree)).encode())


def check_layer(raw):
    """Check independent implementations and upstream requests, including on restore."""
    from graph_rsi.tools.graph.review import review_authored
    review_authored(raw)
    if _fingerprint(raw) in _ARCHIVED_PASSES:
        raise ValueError("自主模式禁止复用 RSI 仓库已有 Pass，请使用独立经验库或提交独立实现")


def check_parent(raw):
    from graph_rsi.tools.graph.review import unpack
    for stage in unpack(raw):
        check_layer(stage)


def query_batch(text):
    if not isinstance(text, str) or not text.isprintable() or len(text.encode()) > 4096:
        raise ValueError("Expected a printable JSON array")
    queries = json.loads(text)
    if not isinstance(queries, list) or not 1 <= len(queries) <= 6:
        raise ValueError("Expected one to six queries")
    for q in queries:
        if not isinstance(q, dict) or q.get("operation") not in ("tree", "search", "read", "fx"):
            raise ValueError("Unknown query")
        fx = q["operation"] == "fx"
        if (set(q) != {"operation", "query", "offset", "limit"} | (set() if fx else {"path"})
                or type(q["offset"]) is not int or not 0 <= q["offset"] <= 10_000_000
                or type(q["limit"]) is not int or not 1 <= q["limit"] <= (30 if fx else 120)
                or not isinstance(q["query"], str) or len(q["query"]) > 100
                or not q["query"].isprintable() and q["query"] != ""
                or (not fx and not isinstance(q["path"], str))):
            raise ValueError("Unexpected query fields")
    return queries


def overview(index):
    """Measurements, identities and graph topology only. No scoring or recipe ranking."""
    target = index.get("target_overlap") or {}
    rows = index["rows"]
    counts = Counter(r["target"] for r in rows if r["op"] == "call_function")
    examples = {}
    for r in rows:
        examples.setdefault(r["target"], r["name"])
    return dict(coverage={k: target.get(k) for k in ("available", "confidence", "rank_steps", "reason")},
                phases=target.get("phases", []), records=target.get("records", [])[:40],
                family_count=len(target.get("records", [])),
                operations=[dict(target=t, count=c, example=examples[t]) for t, c in counts.most_common(48)])


def fx_page(index, q):
    rows = index["rows"]
    text, offset, limit = q["query"], q["offset"], q["limit"]
    exact = next((r for r in rows if text == r["name"]), None)
    if exact:
        start = max(0, exact["position"] - limit // 2) + offset
        hits = rows[start:start + limit]
    else:
        matches = [r for r in rows if text in r["target"] or text in r["name"]]
        hits = matches[offset:offset + limit]
    return dict(operation="fx", available=bool(hits), items=hits, query=text, offset=offset)


def execute(tools, index, queries):
    remote = [q for q in queries if q["operation"] != "fx"]
    results = tools._rpc("hp_source", requests=remote)["results"] if remote else []
    if not isinstance(results, list) or len(results) != len(remote):
        raise ValueError("Source page count mismatch")
    answers = iter(results)
    pages = []
    for q in queries:
        if q["operation"] == "fx":
            pages.append(fx_page(index, q))
            continue
        page = next(answers)
        if page["available"]:
            if (page["revision"] != tools.device["identity"]["hp"] or page["operation"] != q["operation"]
                    or page["path"] != (q["path"] or "hyper_parallel") or page["offset"] != q["offset"]):
                raise ValueError("Unbound HyperParallel source")
            if q["operation"] == "read":
                page = dict(page, items=[dict(line=r["line"], text=r["text"]) for r in page["items"]])
        pages.append(page)
    return pages


def reads(history):
    for batch in history:
        for page in batch.get("pages", []):
            if (page.get("operation") == "read" and page.get("available")
                    and any(row["text"].strip() not in ("", "[redacted]") for row in page.get("items", []))):
                yield page


def citations(history, observation, revision, *, required=True):
    """Legacy receipts required one match. New receipts authenticate every explicit reference."""
    checked = []
    references = {(path, int(line)) for path, line in re.findall(
        r"([A-Za-z0-9_./-]+\.py):([0-9]+)", observation)} if not required else set()
    for page in reads(history):
        name = PurePosixPath(page["path"]).name
        if page["revision"] != revision or not re.fullmatch("[0-9a-f]{64}", page["sha256"]):
            raise ValueError("Source identity changed")
        names = {p["path"] for p in reads(history) if PurePosixPath(p["path"]).name == name}
        paths = [page["path"]] + ([name] if len(names) == 1 else [])
        matches = {int(v) for path in paths for v in re.findall(
            r"(?<![A-Za-z0-9_./-])" + re.escape(path) + r":([0-9]{1,8})(?![0-9])", observation)}
        for r in page["items"]:
            if r["line"] in matches and r["text"].strip() not in ("", "[redacted]"):
                checked.append(dict(path=page["path"], line=r["line"], sha256=page["sha256"]))
                for path in paths:
                    references.discard((path, r["line"]))
    if references:
        path, line = min(references)
        raise ValueError(f"无法核实源码引用 {path}:{line}，请读取对应源码行或移除引用")
    if required and not checked:
        raise ValueError("需要在 observation 中引用已实际 read 的非空源码行，格式为文件名.py:行号")
    return checked


def outcomes(out, scope, parent, lessons):
    """Recover measurements from same-parent history, without prescribing past solutions."""
    active = {r["trial_id"]: r for r in lessons}
    if not active:
        return []
    rows = []
    for root in sorted(out.parent.glob("*/campaign.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:120]:
        folder = root.parent
        if folder == out or folder.is_symlink() or root.is_symlink():
            continue
        try:
            mission = folder / "mission.json"
            if (not mission.is_file() or mission.is_symlink()
                    or load(mission).get("device", {}).get("scope") != scope):
                continue
            state = load(root)
            if not state.get("closed"):
                continue
            for e in reversed(state["events"]):
                ident = e["id"]
                if (ident not in active or e.get("parent") != parent or e["stage"] != "preflight"
                        or e["sha256"] != active[ident]["pass_sha256"]):
                    continue
                from graph_rsi.memory.bank import _digest
                if _digest(e) != active[ident]["evidence_sha256"]:
                    continue
                k = e["metrics"]
                row = dict(id=ident, gain=k.get("gain"), decision=e["decision"], reason=k.get("reason"))
                doc = folder / f"candidate-evidence-{ident}.json"
                if (doc.is_file() and not doc.is_symlink()
                        and state.get("candidate_reads", {}).get(ident) == sha(doc.read_bytes())):
                    data = load(doc)
                    changes = data.get("cross_rank", {}).get("delta", {})
                    row.update(overlap_pp=changes.get("overlap_pp"),
                               exposed_delta_us=changes.get("mean_exposed_us"),
                               family=data.get("target_comparison", {}).get("family"))
                rows.append(row)
                del active[ident]
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
        if not active:
            break
    return rows


def directory(loop):
    """Load the training revision's source listing once per controller."""
    if not loop.directory:
        initial = loop.tools._rpc("hp_source", requests=[dict(operation="tree", path="hyper_parallel",
                                                             query="", offset=i*120, limit=120)
                                                        for i in range(6)])["results"]
        pages = list(initial)
        while pages[-1].get("next_offset") is not None and len(pages) < 72:
            start = pages[-1]["next_offset"]
            pages.extend(loop.tools._rpc("hp_source", requests=[
                dict(operation="tree", path="hyper_parallel", query="", offset=start + i*120, limit=120)
                for i in range(6)])["results"])
        if any(not r["available"] or r["revision"] != loop.revision for r in pages):
            raise ValueError("无法核验本次训练所用的 HyperParallel 源码")
        loop.directory = [item["path"] for r in pages for item in r["items"]]
    return loop.directory


def investigate(loop, role, evidence, index):
    """Fallback for adapters without native tools."""
    directory(loop)
    history = []
    for i in range(MAX_ROUNDS):
        has_source = any(reads(history))
        ready = role == "optimizer" or has_source
        result = loop.ask(role, task="research", research_catalog=[] if has_source else loop.directory,
                          can_finish=ready, research_history=history,
                          rounds_left=MAX_ROUNDS-i, revision=loop.revision,
                          **{k: evidence[k] for k in ("parent", "plan", "diagnosis", "exact_window",
                                                       "candidate_analyses", "rejected") if k in evidence})
        if ready and result["action"] == "ready":
            return history
        requests = query_batch(result["requests"])
        pages = execute(loop.tools, index, requests)
        history.append(dict(requests=requests, pages=pages))
        if (ready or any(reads(history))) and i == MAX_ROUNDS - 1:
            return history
    raise ValueError("源码查询没有返回可引用的正文，请从目录选择真实文件并读取有效行")


def _read_method(lines, method, end):
    """Require a contiguous read through real method code, not just its docstring."""
    from textwrap import dedent

    chunk = []
    for i in range(method, end):
        if i not in lines or lines[i].strip() == "[redacted]":
            break
        chunk.append(lines[i])
        if len(chunk) > 240:
            break
        try:
            tree = ast.parse(dedent("\n".join(chunk)))
        except (SyntaxError, ValueError):
            continue
        if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
            return False
        for stmt in tree.body[0].body:
            if isinstance(stmt, ast.Pass) or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)):
                continue
            return True
        if len(tree.body) > 1:
            return False
    return False


def origin(author, history, revision):
    """Distinguish direct upstream invocations from independent graph changes."""
    claims = citations(history, author["observation"], revision, required=False)
    return _origin(author, history, claims)


def _origin(author, history, claims):
    from graph_rsi.tools.graph import hp_patch
    from graph_rsi.tools.graph.review import hp_request

    source = author["source"]
    if bool(hp_patch.parse(source.encode())) != (author["kind"] == "hp_patch"):
        raise ValueError("HyperParallel edits require kind=hp_patch and literal hp_edits")
    if author["kind"] in ("runtime", "hp_patch"):
        return dict(mode="authored")
    native = hp_request(ast.parse(source.removeprefix("\ufeff"))) if "hyper_parallel" in source else None
    if native is None:
        return dict(mode="authored")
    if author["kind"] != "rewrite":
        raise ValueError("直接调用上游 Pass 需按 rewrite 审查")
    path = native["module"].replace(".", "/") + ".py"
    lines = {r["line"]: r["text"] for page in reads(history) if page["path"] == path for r in page["items"]}
    starts = [i for i, s in lines.items() if re.match(r"^class " + native["name"] + r"\s*\(", s)]
    if len(starts) != 1 or not any(c["path"] == path for c in claims):
        raise ValueError("须读到上游类的真实定义并在 observation 引用定义文件")
    start, = starts
    end = min((i for i, s in lines.items() if i > start and s.startswith("class ")), default=max(lines)+1)
    methods = [i for i, s in lines.items() if start < i < end and re.match(r"^    def run\s*\(", s)]
    if len(methods) != 1:
        raise ValueError("缺少该上游类 run 的源码，请按声明位置继续读取")
    method, = methods
    if not any(start <= c["line"] < end and c["path"] == path for c in claims):
        raise ValueError("请引用目标类的已读源码行")
    if not _read_method(lines, method, end):
        raise ValueError("必须 read 上游 run 的方法体，不能仅读取声明")
    return dict(mode="hyperparallel", **native)


def receipt(loop, role, turn, layer, chain, evidence, author, review_turn=None):
    """Bind the optimizer's submitted bytes and evidence before starting validation."""
    out = loop.out
    root = loop.team.directory
    paths = [root / role / f"{turn:04}.json"]
    if role != "optimizer":
        if review_turn is None:
            raise ValueError("Legacy submissions require an approval record")
        paths.append(root / "reviewer" / f"{review_turn:04}.json")
    files = [{"path": f.relative_to(out).as_posix(), "sha256": sha(f.read_bytes())} for f in paths]
    history = evidence.get("research_history", [])
    claims = citations(history, author["observation"], loop.revision, required=role != "optimizer")
    obj = dict(role=role, parent=evidence["parent"], layer=layer, chain=chain, revision=loop.revision,
               anchor=author["scope"]["anchor"] if "scope" in author else evidence["plan"]["query"],
               kind=author["kind"], files=files, origin=_origin(author, history, claims), citations=claims)
    if role == "optimizer":
        obj.update(scope=author["scope"] if "scope" in author else evidence["plan"], direction=author["direction"])
    path = out / ("authorship-" + chain + ".json")
    save(path, obj)
    return sha(path.read_bytes())


def verify(tools, parent, chain, source, anchor, digest, *, direction=None):
    if not re.fullmatch("[a-f0-9]{64}", chain):
        raise ValueError("Invalid chain")
    out = tools.out
    path = out / ("authorship-" + chain + ".json")
    if path.is_symlink() or sha(path.read_bytes()) != digest:
        raise ValueError("Missing or changed authorship receipt")
    doc = load(path)
    revision = tools.device["identity"]["hp"]
    role = doc["role"]
    if (role not in ("optimizer", "lead", "comm", "graph", "memory") or doc["chain"] != chain or doc["parent"] != parent
            or doc["revision"] != revision or doc["layer"] != sha(source.encode()) or doc["anchor"] != anchor):
        raise ValueError("Wrong parent, revision or authored source")
    turns = []
    roles = (role,) if role == "optimizer" else (role, "reviewer")
    for file, name in zip(doc["files"], roles, strict=True):
        if not re.fullmatch(r"api-[a-f0-9]{32}/sessions/" + name + r"/[0-9]{4,8}\.json", file["path"]):
            raise ValueError("Invalid role receipt")
        path = out / file["path"]
        if (path.is_symlink() or not path.resolve().is_relative_to(out.resolve())
                or sha(path.read_bytes()) != file["sha256"]):
            raise ValueError("Changed role record")
        turns.append(load(path))
    developer = turns[0]
    proposal, view = developer["result"], developer["view"]
    history = view.get("research_history", [])
    claims = citations(history, proposal["observation"], revision, required=role != "optimizer")
    if (proposal.get("action") != "propose" or proposal["source"] != source or proposal["kind"] != doc["kind"]
            or (direction is not None and proposal.get("direction") != direction)
            or view["parent"] != parent or claims != doc["citations"]
            or _origin(proposal, history, claims) != doc["origin"]):
        raise ValueError("Candidate does not match the submitted model output")
    if role == "optimizer":
        from graph_rsi.tools.graph.review import runtime_targets
        live = view.get("task") == "submit_pass"
        scope = proposal.get("scope") if live else view.get("plan")
        targets = runtime_targets(source.encode())
        if (not developer.get("session_id") or view.get("task") not in ("propose", "submit_pass")
                or not isinstance(scope, dict) or scope != doc.get("scope")
                or scope.get("anchor" if live else "query") != anchor
                or (not live and (scope.get("developer") != role or "scope" in proposal))
                or proposal["direction"] != doc.get("direction")
                or proposal["kind"] not in ("schedule", "rewrite", "runtime", "hp_patch")
                or bool(targets) != (proposal["kind"] == "runtime") or (targets and anchor not in targets)):
            raise ValueError("Invalid optimizer submission or scope")
        return doc

    # Historical campaigns retain their original two-record authorization.
    reviewer = turns[1]
    review = reviewer["view"]
    live = role == "lead" and view.get("task") == "submit_pass"
    if live:
        scope = proposal.get("scope")
        if not isinstance(scope, dict) or scope.get("anchor") != anchor or review.get("scope") != scope:
            raise ValueError("Changed reviewed submission scope")
    elif view["plan"]["query"] != anchor or view["plan"]["developer"] != role:
        raise ValueError("Changed proposal target")
    if role == "lead" and (
            view.get("task") not in ("propose", "submit_pass") or not developer.get("session_id") or not reviewer.get("session_id")
            or developer["session_id"] == reviewer["session_id"] or review.get("layer_sha256") != doc["layer"]
            or len({file["path"].split("/")[0] for file in doc["files"]}) != 1):
        raise ValueError("Expected separate lead and reviewer sessions from the same run")
    if (proposal["kind"] not in ("schedule", "rewrite") or review["parent"] != parent
            or review["proposal"] != proposal or review["chain_sha256"] != chain
            or reviewer["result"]["verdict"] != "approve"):
        raise ValueError("Candidate does not match the reviewed model output")
    return doc
