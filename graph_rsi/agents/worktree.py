"""Freeze edits in an independent HyperParallel checkout, without running repository code."""
from __future__ import annotations

import ast
import hashlib
import os
import re
import stat
import subprocess
from difflib import SequenceMatcher
from pathlib import Path

from graph_rsi.tools.graph import hp_patch
from graph_rsi.tools.hp_reader import PAGE_BYTES, _git, _lines, _sources


def _inventory(root, revision):
    git = root / ".git"
    if (root.resolve(strict=True) != root or not git.is_dir() or git.is_symlink()
            or not re.fullmatch("[0-9a-f]{40}", revision)):
        raise ValueError("Expected an independent local checkout and a pinned commit")
    files = {}
    for row in _git(root, "ls-tree", "-r", "-z", "-l", revision, "--", "hyper_parallel/").split(b"\0"):
        if not row:
            continue
        info, name = row.split(b"\t", 1)
        mode, kind, oid, size = info.split()
        path = name.decode()
        if (kind != b"blob" or mode not in (b"100644", b"100755") or not path.startswith("hyper_parallel/")
                or "\\" in path or ":" in path or any(p in ("", ".", "..") for p in path.split("/"))):
            raise ValueError("Unsupported entry in pinned HyperParallel source")
        files[path] = (oid, int(size), mode == b"100755")
    if not files:
        raise ValueError("No pinned HyperParallel sources")
    return files


def _changed(root, files, parents):
    # Derive every input path from a walk, never from a patch or an untrusted Git index.
    # Ignore HEAD, staged content, .gitignore and assume-unchanged flags.
    remaining = set(files)
    changed = {}
    directories = [root / "hyper_parallel"]
    while directories:
        folder = directories.pop()
        if folder.is_symlink() or folder.resolve(strict=True) != folder:
            raise ValueError("Linked HyperParallel directory")
        for path in folder.iterdir():
            meta = path.lstat()
            if stat.S_ISDIR(meta.st_mode):
                directories.append(path)
                continue
            if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
                raise ValueError("Linked or non-regular HyperParallel file")
            name = path.relative_to(root).as_posix()
            if name not in remaining:
                if path.parent.name == "__pycache__" and path.suffix == ".pyc":
                    continue
                raise ValueError(f"New files cannot be submitted: {name}")
            remaining.remove(name)
            oid, size, executable = files[name]
            if os.name == "posix" and bool(meta.st_mode & stat.S_IXUSR) != executable:
                raise ValueError(f"Unsupported mode change: {name}")
            if meta.st_size > max(size + 256 * 1024, 64 * 1024**2):
                raise ValueError("HyperParallel edit too large")
            with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                                   | getattr(os, "O_BINARY", 0)), "rb") as stream:
                raw = stream.read()
            # Git blob IDs cover exact repository bytes, including CRLF and UTF-8 BOM.
            digest = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest().encode()
            if digest != oid or name in parents:
                if path.suffix != ".py" or b"\0" in raw:
                    raise ValueError(f"Unsupported HyperParallel modification: {name}")
                changed[name] = raw
    if remaining or not parents.keys() <= changed.keys():
        raise ValueError("Missing tracked HyperParallel file or unknown parent edit")
    return changed


def _edits(path, old, new):
    """Work backwards so line indices remain valid as each unique span is replaced."""
    lines, target = old.splitlines(keepends=True), new.splitlines(keepends=True)
    groups = list(SequenceMatcher(None, lines, target).get_grouped_opcodes(1))
    for group in reversed(groups):
        first, end = group[0], group[-1]
        i, j = first[1], end[2]
        text = "".join(lines)
        left, right, radius = i, j, 1
        while True:
            before = "".join(lines[left:right])
            if before.strip() and text.find(before) == text.rfind(before):
                break
            if left == 0 and right == len(lines):
                raise ValueError(f"No unique nonempty source span: {path}")
            left, right = max(0, i - radius), min(len(lines), j + radius)
            radius *= 2
        replacement = target[first[3]:end[4]]
        after = "".join(lines[left:i] + replacement + lines[j:right])
        lines[i:j] = replacement
        yield path, before, after


def snapshot(root: Path, revision: str, prior: list[str], *, validate=False) -> str:
    """Encode the working tree relative to the pinned revision plus accepted parent layers."""
    root = Path(root).absolute()
    parents = {}
    for layer in prior:
        for name, old, new in hp_patch.parse(layer.encode()):
            parents.setdefault(name, []).append((old, new))
    edits = []
    try:
        files = _inventory(root, revision)
        changed = _changed(root, files, parents)
        needed = {name: files[name][:2] for name in sorted(changed)}
        for name, original in _sources(root, needed):
            raw = changed[name]
            if original.startswith(b"\xef\xbb\xbf") != raw.startswith(b"\xef\xbb\xbf"):
                raise ValueError("Changing the UTF-8 BOM is unsupported")
            text = original.decode("utf-8-sig")
            for old, new in parents.get(name, ()):
                if text.count(old) != 1:
                    raise ValueError(f"Parent no longer matches {name}")
                text = text.replace(old, new, 1)
            candidate = raw.decode("utf-8-sig")
            if validate and candidate != text:
                # Match the worker's whole-chain check before spending a parent training run.
                try:
                    hp_patch._check_change(original.decode("utf-8-sig"), candidate)
                except SyntaxError as exc:
                    raise ValueError(f"{name}:{exc.lineno}: {exc.msg}") from exc
                except ValueError as exc:
                    raise ValueError(f"{name}: {exc}") from exc
            edits.extend(_edits(name, text, candidate))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Could not read pinned HyperParallel working tree") from exc
    if not edits:
        raise ValueError("No HyperParallel changes relative to the parent")
    # One hunk per line keeps the review readable and binds the runtime-aware delivery format.
    source = "hp_edits = (\n" + "".join(f"    {edit!r},\n" for edit in edits) + ")\n"
    hp_patch.parse(source.encode())
    return source


def review_context(root, revision, prior, layer):
    """Show changed functions, direct helpers and call sites from frozen code only."""
    edits = hp_patch.parse(layer.encode())
    files = _inventory(root, revision)
    needed = {path: files[path][:2] for path, _, _ in edits}
    sources = {path: raw.decode("utf-8-sig") for path, raw in _sources(root, needed)}

    def apply(changes):
        for path, old, new in changes:
            if path in sources:
                if sources[path].count(old) != 1:
                    raise ValueError("Frozen layer does not match its parent")
                sources[path] = sources[path].replace(old, new, 1)

    prior_paths = set()
    for parent in prior:
        parent_edits = hp_patch.parse(parent.encode())
        prior_paths.update(path for path, _, _ in parent_edits)
        apply(parent_edits)
    before = sources.copy()
    apply(edits)
    snippets, remaining = {}, PAGE_BYTES
    public, helpers = {}, {}

    def include(path, lines, start, end):
        nonlocal remaining
        key = f"{path}#L{start}"
        snippet = "\n".join(lines[start - 1:end])
        size = len(key.encode()) + len(snippet.encode())
        if key not in snippets and size <= remaining:
            snippets[key] = snippet
            remaining -= size

    for path, text in sources.items():
        original = {ast.dump(n) for n in ast.walk(ast.parse(before[path])) if isinstance(n, ast.FunctionDef)}
        tree = ast.parse(text)
        functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        changed = [n for n in functions if ast.dump(n) not in original]
        public[path[:-3].replace("/", ".")] = {n.name for n in changed if not n.name.startswith("_")}
        references = {n.id if isinstance(n, ast.Name) else n.attr for fn in changed for n in ast.walk(fn)
                      if isinstance(n, (ast.Name, ast.Attribute)) and isinstance(n.ctx, ast.Load)}
        lines = [line for _, line in _lines(text.encode())]
        for fn in changed + [n for n in functions if n not in changed and n.name in references]:
            start = min([fn.lineno, *(d.lineno for d in fn.decorator_list)])
            include(path, lines, start, fn.end_lineno)
        # Direct callers in this module are not covered by the import search.
        # Include consumers of the result, e.g. combine(dispatch.order, ...).
        targets = {fn.name for fn in changed}
        # A wrapper can forward the record unchanged to its caller.
        wrappers = [fn for fn in functions if fn not in changed and any(
            isinstance(n, ast.Return) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name) and n.value.func.id in targets for n in ast.walk(fn))]
        for fn in wrappers:
            include(path, lines, fn.lineno, fn.end_lineno)
        targets.update(fn.name for fn in wrappers)
        consumers = set()
        for fn in functions:
            if fn in changed:
                continue
            bindings = {n.targets[0].id for n in ast.walk(fn)
                        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                        and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                        and n.value.func.id in targets}
            if not bindings:
                continue
            include(path, lines, fn.lineno, fn.end_lineno)
            for call in ast.walk(fn):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and any(
                        isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name) and a.value.id in bindings
                        for a in [*call.args, *(k.value for k in call.keywords)]):
                    consumers.add(call.func.id)
        for fn in functions:
            if fn.name in consumers and fn not in changed:
                include(path, lines, fn.lineno, fn.end_lineno)
        calls = {n.func.id for fn in changed for n in ast.walk(fn)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        for stmt in tree.body:
            if not isinstance(stmt, ast.ImportFrom) or stmt.level or not stmt.module:
                continue
            dep = stmt.module.replace(".", "/") + ".py"
            if dep not in files or dep in sources or dep in prior_paths or files[dep][1] > 1024 * 1024:
                continue
            for alias in stmt.names:
                if (alias.asname or alias.name) in calls:
                    helpers.setdefault(dep, set()).add(alias.name)
    # Only direct imports from unmodified, pinned HP modules. Never execute an import.
    for path in list(helpers)[:8]:
        if remaining < 256:
            break
        try:
            _, raw = next(_sources(root, {path: files[path][:2]}))
            body = ast.parse(raw.decode("utf-8-sig")).body
        except (ValueError, SyntaxError, subprocess.SubprocessError):
            continue
        lines = [line for _, line in _lines(raw)]
        for fn in body:
            if isinstance(fn, ast.FunctionDef) and fn.name in helpers[path]:
                include(path, lines, min([fn.lineno, *(d.lineno for d in fn.decorator_list)]), fn.end_lineno)
                names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id.isupper()}
                for stmt in body:
                    if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                            and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id in names
                            and isinstance(stmt.value, (ast.Constant, ast.BinOp))):
                        include(path, lines, stmt.lineno, stmt.end_lineno)
    # Small call-site excerpts let reviewers check argument preparation. Skip
    # callers modified by earlier layers rather than showing obsolete code.
    for module, names in list(public.items())[:4]:
        if not names or remaining < 256:
            continue
        try:
            hits = _git(root, "grep", "--threads=1", "-l", "-z", "-F", "-e", f"from {module} import", revision,
                        "--", "hyper_parallel/*.py")
        except subprocess.CalledProcessError:
            continue
        paths = [s.decode().removeprefix(revision + ":") for s in hits.split(b"\0") if s]
        callers = {p: files[p][:2] for p in paths[:16] if p in files and p not in prior_paths
                   and p not in sources and p.endswith(".py") and files[p][1] <= 1024 * 1024}
        for path, raw in _sources(root, callers):
            try:
                tree = ast.parse(raw.decode("utf-8-sig"))
            except (UnicodeError, SyntaxError):
                continue
            imported = {a.asname or a.name for stmt in tree.body if isinstance(stmt, ast.ImportFrom)
                        and stmt.module == module and not stmt.level for a in stmt.names if a.name in names}
            lines = [line for _, line in _lines(raw)]
            for call in ast.walk(tree):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in imported:
                    start = max(1, call.lineno - 6)
                    include(path, lines, start, call.end_lineno)
                    break
    return snippets
