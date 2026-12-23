"""Run Lead-authored Python against file descriptors for specific recorded local Prof tables."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryFile

from graph_rsi.agents import lead_raw
from graph_rsi.agents.client import python_env
from graph_rsi.experiment.records import save
from graph_rsi.experiment.source import sha
from graph_rsi.tools.instrument import tool


def descriptor():
    entry = dict(type="object", additionalProperties=False, required=["sample", "rank", "file"],
                 properties=dict(sample=dict(type="string", enum=["parent", "candidate"]),
                                 rank=dict(type="integer", minimum=0, maximum=7), file=dict(type="string")))
    return tool("prof_python", "Write and run Python on 1..32 files listed by prof_files, including multiple ranks. "
                "inputs is a list of {sample,rank,file}. For zero-based input i use rows(i) for CSV dicts of strings, "
                "events(i) for streaming trace_view.json, or json.load(stream(i)) for smaller JSONs. "
                "Use print for results. csv, math, statistics, collections, itertools, heapq, json, re and bisect "
                "are preloaded. No filesystem paths, network or subprocesses. 45 CPU seconds, 512 MiB, 32 KiB output. "
                "Example: print(sum(float(r['Duration(us)']) for r in rows(0)))",
                dict(inputs=dict(type="array", minItems=1, maxItems=32, items=entry),
                     source=dict(type="string", maxLength=32768)), ["inputs", "source"])


def _select(out, inputs, trial_id):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 32:
        raise ValueError("Select 1..32 Prof files")
    captures = lead_raw._captures(out, trial_id)
    for item in inputs:
        if not isinstance(item, dict) or set(item) != {"sample", "rank", "file"}:
            raise ValueError("Use sample, rank and file")
        rank, name, sample = item["rank"], item["file"], item["sample"]
        if (type(rank) is not int or not 0 <= rank <= 7 or not isinstance(name, str)
                or not isinstance(sample, str) or sample not in captures):
            raise ValueError("Invalid sample or rank")
        key, root = captures[sample]
        path = lead_raw._files(root, rank, include_json=True).get(name)
        if path is None:
            raise ValueError("Expected exact basename from prof_files")
        yield item, key, path


def _execute(source, fds, folder):
    # Neither paths nor caller credentials enter the interpreter. Only requested
    # files are inherited; no fallback to unsandboxed execution.
    with TemporaryFile(dir=folder) as output:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-S", str(Path(__file__).with_name("prof_worker.py"))],
                input=json.dumps(dict(source=source, fds=fds)).encode(), env=python_env(), cwd=folder,
                pass_fds=tuple(fds), timeout=60, stdout=output, stderr=subprocess.STDOUT)
        except subprocess.TimeoutExpired:
            return dict(ok=False, error="60s analysis timeout")
        output.seek(0)
        data = output.read(32769)
    if len(data) > 32768:
        return dict(ok=False, error="Output exceeds 32 KiB. Print a smaller summary.")
    return dict(ok=proc.returncode == 0, exit_code=proc.returncode, output=data.decode("utf8", "replace"))


def analyze(out, folder, args, *, trial_id=None):
    if not sys.platform.startswith("linux"):
        raise ValueError("prof_python requires the Linux training container")
    source = args["source"]
    if not isinstance(source, str) or not source.strip() or len(source.encode()) > 32768 or "\0" in source:
        raise ValueError("Expected a Python script up to 32 KiB")
    with ExitStack() as stack:
        fds, inputs = [], []
        for item, key, path in _select(out, args["inputs"], trial_id):
            before = path.stat(follow_symlinks=False)
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            if (not os.path.samestat(before, info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or path.resolve(strict=True) != path):
                raise ValueError("Profile file changed")
            fds.append(fd)
            inputs.append(dict(item, profile_id=key, size=info.st_size, mtime_ns=info.st_mtime_ns))
        root = folder / "analysis"
        root.mkdir(exist_ok=True)
        ident = f"{len(list(root.glob('*.py.txt'))) + 1:04}"
        with (root / f"{ident}.py.txt").open("xb") as stream:
            stream.write(source.encode())
        result = dict(analysis=ident, diagnostic_only=True, **_execute(source, fds, root))
        save(root / f"{ident}.json", dict(inputs=inputs, trial_id=trial_id, script_sha256=sha(source.encode()), **result))
        return result
