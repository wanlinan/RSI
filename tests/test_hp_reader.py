"""Role source browsing uses immutable repository blobs, never worktree paths."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from graph_rsi.experiment.records import save
from graph_rsi.tools import hp_reader


@unittest.skipUnless(shutil.which("git"), "Git is needed for HyperParallel source evidence")
class SourceBrowserTest(unittest.TestCase):
    def git(self, *args, data=b""):
        return subprocess.check_output(["git", "-C", str(self.hp), *args], input=data,
                                       stderr=subprocess.DEVNULL, timeout=10).decode().strip()

    def setUp(self):
        self.enterContext(patch.dict(os.environ, GIT_CONFIG_COUNT="0", GIT_CONFIG_NOSYSTEM="1",
                                     GIT_CONFIG_GLOBAL=os.devnull))
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.hp = base / "hp"
        self.here = base / "deployment"
        self.here.mkdir()
        self.file = "hyper_parallel/sub/example.py"
        src = self.hp / self.file
        src.parent.mkdir(parents=True)
        self.raw = b'# safe\napi_key="never-send"\nclass Example:\n    pass\n'
        src.write_bytes(self.raw)
        (src.parent / "other.py").write_text("class Example2:\n    pass\n")
        (src.parent / "env.sh").write_text("never-send")
        (self.hp / "outside.py").write_text("never-send")
        self.git("init", "-q")
        self.git("add", ".")
        # A committed symlink must never grant access to anything outside the package.
        oid = self.git("hash-object", "-w", "--stdin", data=b"../outside.py")
        self.git("update-index", "--add", "--cacheinfo", "120000," + oid + ",hyper_parallel/link.py")
        self.git("-c", "user.name=Local Test", "-c", "user.email=test@example.invalid",
                 "commit", "-qm", "fixture")
        self.git("checkout-index", "-f", "hyper_parallel/link.py")
        self.rev = self.git("rev-parse", "HEAD")

    def test_literal_search_read_lines_and_offset_match(self):
        tree, search, read = hp_reader.batch(self.hp, self.rev, [
            dict(operation="tree", limit=1),
            dict(operation="search", query="class Example", path="hyper_parallel/sub", offset=1),
            dict(operation="read", path=self.file, offset=2, limit=1)])
        self.assertEqual(tree["total"], 2)
        self.assertEqual(tree["next_offset"], 1)
        self.assertEqual(tree["items"][0]["path"], self.file)
        self.assertEqual(search["items"], [dict(path="hyper_parallel/sub/other.py", line=1,
                                               text="class Example2:")])
        self.assertEqual(read["sha256"], hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(read["items"], [dict(path=self.file, line=3, text="class Example:")])
        self.assertEqual(read["next_offset"], 3)
        self.assertEqual(read["revision"], self.rev)
        self.assertEqual(hp_reader.browse(self.hp, self.rev, operation="search", query=".*")["total"], 0)

    def test_traversal_non_python_links_and_secrets(self):
        pages = hp_reader.batch(self.hp, self.rev, [
            dict(operation="read", path=path) for path in ("hyper_parallel/../outside.py", "outside.py",
                                                         "/etc/example.py", "hyper_parallel/link.py",
                                                         "hyper_parallel/sub/env.sh", "hyper_parallel//sub")])
        self.assertTrue(all(not page["available"] for page in pages))
        for kwargs in (dict(operation="read", path=self.file), dict(operation="search", query="never-send")):
            result = hp_reader.browse(self.hp, self.rev, **kwargs)
            self.assertTrue(result["available"])
            self.assertNotIn("never-send", json.dumps(result))
        self.assertEqual(result["total"], 0)

    def test_bad_offsets_extra_arguments_and_invalid_revision(self):
        bad = [dict(operation="tree", limit=False), dict(operation="tree", limit=121),
               dict(operation="search", query=""), dict(operation="tree", offset=-1),
               dict(operation="read", path=self.file, arbitrary=2), dict(operation="shell")]
        self.assertTrue(all(not p["available"] for p in hp_reader.batch(self.hp, self.rev, bad)))
        with self.assertRaises(ValueError):
            hp_reader.batch(self.hp, self.rev, bad * 2)
        for rev in ("HEAD", "a" * 40, "--help"):
            self.assertFalse(hp_reader.browse(self.hp, rev, operation="tree")["available"])
        (self.hp / self.file).write_text("# changed\n")
        self.assertFalse(hp_reader.browse(self.hp, self.rev, operation="tree")["available"])

    def test_page_size_never_breaks_continuation(self):
        raw = (("头" * 640 + "\n") * 120).encode()
        with patch.object(hp_reader, "_sources", return_value=[(self.file, raw)]):
            page = hp_reader.browse(self.hp, self.rev, operation="read", path=self.file, limit=120)
            cursor = page["next_offset"]
            self.assertGreater(cursor, 0)
            self.assertLess(cursor, 120)
            self.assertLess(len(json.dumps(page)), hp_reader.PAGE_BYTES)
            second = hp_reader.browse(self.hp, self.rev, operation="read", path=self.file, offset=cursor)
            self.assertEqual(second["items"][0]["line"], cursor + 1)

    def test_rpc_reads_only_bound_revision_and_checks_seal(self):
        if sys.platform == "win32":
            self.enterContext(patch.dict(sys.modules, {"fcntl": Mock()}))
        remote = importlib.import_module("graph_rsi.backends.npu.remote")
        self.enterContext(patch.object(remote, "HERE", self.here))
        self.enterContext(patch.dict(os.environ, HP_ROOT=str(self.hp)))
        save(self.here / "binding.json", dict(sources={}, identity=dict(hp=self.rev)))
        req = dict(operation="read", path=self.file, offset=0, limit=20, query="")
        page = remote.rpc(dict(action="hp_source", **req))
        self.assertTrue(page["available"])
        self.assertEqual(remote.rpc(dict(action="hp_source", requests=[req])), dict(results=[page]))
        save(self.here / "binding.json", dict(sources={}, identity=dict(hp="0" * 40)))
        self.assertFalse(remote.rpc(dict(action="hp_source", **req))["available"])
        save(self.here / "binding.json", dict(sources={"wrong": "hash"}, identity=dict(hp=self.rev)))
        with self.assertRaises(ValueError):
            remote.rpc(dict(action="hp_source", **req))
