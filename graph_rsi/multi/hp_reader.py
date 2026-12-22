"""Read only tracked Python blobs in the HyperParallel revision bound to a job."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import subprocess


SCHEMA = dict(type="object", additionalProperties=False,
              required=["operation", "path", "query", "offset", "limit"],
              properties=dict(operation=dict(type="string", enum=["tree", "search", "read"]),
                              path=dict(type="string", description="Relative path under hyper_parallel"),
                              query=dict(type="string", description="Literal search text, otherwise empty"),
                              offset=dict(type="integer", minimum=0, description="Zero based result offset"),
                              limit=dict(type="integer", minimum=1, maximum=120)))
_PATH = re.compile(r"hyper_parallel(?:/[A-Za-z_0-9][A-Za-z_0-9-]*)*(?:\.py)?")
_SECRET = re.compile(r"(?i)\b(?:sk-|gh[pousr]_|github_pat_|AKIA|hf_)[a-z0-9_-]{10,}|"
                     r"\bbearer\s+\S+|://[^/\s]+:[^/\s]+@|"
                     r"(?:password|passwd|token|secret|api_?key|authorization|credential)[\x22']?\s*[:=]\s*[\x22']")
PAGE_BYTES = 24 * 1024


def _git(root, *args, data=b""):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "--no-optional-locks", "-C", str(root), *args],
        input=data, stderr=subprocess.DEVNULL, timeout=15)


def _inventory(root, revision):
    if (not re.fullmatch("[0-9a-f]{40}", revision)
            or _git(root, "rev-parse", "HEAD").decode().strip() != revision
            or _git(root, "status", "--porcelain", "--", "hyper_parallel/*.py")):
        raise ValueError("Changed checkout")
    rows = _git(root, "ls-tree", "-r", "-z", "-l", revision, "--", "hyper_parallel/")
    files = {}
    for row in rows.split(b"\0"):
        if not row:
            continue
        info, path = row.split(b"\t", 1)
        mode, kind, oid, size = info.split()
        path = path.decode("utf8", "replace")
        if (mode in (b"100644", b"100755") and kind == b"blob" and path.endswith(".py")
                and _PATH.fullmatch(path) and len(path) <= 240):
            files[path] = (oid, int(size))
    if len(files) > 8192 or sum(size for _, size in files.values()) > 64 * 1024**2:
        raise ValueError("Source collection too large")
    return files


def _sources(root, files):
    # Resolve by object ID only. Never dereference a path supplied by a role.
    ids = b"".join(oid + b"\n" for oid, _ in files.values())
    stream = io.BytesIO(_git(root, "cat-file", "--batch", data=ids))
    for path, (oid, size) in files.items():
        if stream.readline().split() != [oid, b"blob", str(size).encode()]:
            raise ValueError("Wrong tracked blob")
        raw = stream.read(size)
        if stream.read(1) != b"\n" or b"\0" in raw:
            raise ValueError("Invalid source")
        yield path, raw


def _lines(raw):
    private = False
    for number, text in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if "-----BEGIN " in text and "PRIVATE KEY-----" in text:
            private = True
        if private or _SECRET.search(text):
            if "-----END " in text and "PRIVATE KEY-----" in text:
                private = False
            yield number, "[redacted]"
            continue
        yield number, text


def _browse(root, revision, files, *, operation, path="hyper_parallel", query="", offset=0, limit=60):
    if path == "":
        path = "hyper_parallel"
    if (operation not in ("tree", "search", "read") or not isinstance(path, str) or len(path) > 240
            or not _PATH.fullmatch(path) or type(offset) is not int or not 0 <= offset <= 10_000_000
            or type(limit) is not int or not 1 <= limit <= 120 or not isinstance(query, str)
            or (operation == "search" and (not 2 <= len(query) <= 100 or not query.isprintable()))
            or (operation != "search" and query)):
        return dict(available=False, reason="invalid_source_request")
    matching = {k: v for k, v in files.items() if k == path or k.startswith(path + "/")}
    if not matching or operation == "read" and path not in matching:
        return dict(available=False, reason="unknown_python_source")
    page = dict(available=True, revision=revision, operation=operation, path=path, offset=offset, items=[])

    def rows():
        if operation == "tree":
            for name in sorted(matching):
                yield dict(path=name)
            return
        for name, raw in _sources(root, matching):
            if operation == "read":
                page["sha256"] = hashlib.sha256(raw).hexdigest()
            for line, text in _lines(raw):
                if operation == "read" or query in text:
                    yield dict(path=name, line=line, text=text[:640])

    budget = PAGE_BYTES - 1024
    total = 0
    for row in rows():
        total += 1
        if offset < total and len(page["items"]) < limit and budget > 0:
            budget -= len(json.dumps(row)) + 2
            if budget >= 0:
                page["items"].append(row)
    end = offset + len(page["items"])
    page.update(total=total, next_offset=end if end < total else None)
    return page


def batch(root: Path, revision: str, requests):
    if not isinstance(requests, list) or not 1 <= len(requests) <= 6:
        raise ValueError("Expected one to six source queries")
    try:
        files = _inventory(root, revision)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return [dict(available=False, reason="source_checkout_unverified") for _ in requests]
    pages = []
    for request in requests:
        try:
            page = _browse(root, revision, files, **request)
        except (OSError, TypeError, ValueError, subprocess.SubprocessError):
            page = dict(available=False, reason="invalid_source_request")
        pages.append(page)
    return pages


def browse(root: Path, revision: str, **request):
    return batch(root, revision, [request])[0]
