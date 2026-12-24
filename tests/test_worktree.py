"""Snapshot independent HP checkouts using only temporary, local Git repositories."""
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.agents.worktree import review_context, snapshot
from graph_rsi.tools.graph.hp_patch import parse


class WorktreeTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.base = self.root / "hyper_parallel/components/functional"
        self.base.mkdir(parents=True)
        self.a, self.b = self.base / "a.py", self.base / "b.py"
        self.original = ("def f(x):\r\n    # 重复\r\n    x = x + 1\r\n    return x\r\n"
                         "def g(x):\r\n    # 重复\r\n    x = x + 1\r\n    return x\r\n").encode()
        self.a.write_bytes(self.original)
        self.b.write_bytes(b"def h(x):\n    return x\n")
        (self.base / "data.txt").write_bytes(b"fixed\n")
        self.git("init", "-q")
        self.git("add", ".")
        self.git("commit", "-qm", "pinned")
        self.rev = self.git("rev-parse", "HEAD").decode().strip()

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), "-c", "core.autocrlf=false",
                                        "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                                        "-c", "commit.gpgsign=false", *args])

    def replay(self, *layers):
        for path in (self.a, self.b):
            name = path.relative_to(self.root).as_posix()
            text = self.git("show", self.rev + ":" + name).decode()
            for layer in layers:
                for target, old, new in parse(layer.encode()):
                    if target == name:
                        self.assertEqual(text.count(old), 1)
                        text = text.replace(old, new, 1)
            self.assertEqual(text.encode(), path.read_bytes())

    def test_compares_pinned_blobs_to_disk_not_head_or_index(self):
        self.a.write_bytes(self.original.replace(b"x + 1", b"x + 2", 1))
        self.git("commit", "-am", "local", "-q")
        self.b.write_bytes(b"def h(x):\n    return x + 2\n")
        self.git("add", ".")
        self.b.write_bytes(b"def h(x):\n    y = x + 3\n    return y")
        (self.root / "experiment.py").write_bytes(b"local research")
        cache = self.base / "__pycache__"
        cache.mkdir()
        (cache / "a.pyc").write_bytes(b"not source")
        source = snapshot(self.root, self.rev, [])
        self.assertEqual(len(parse(source.encode())), 2)
        self.replay(source)
        self.assertNotIn("local research", source)
        self.assertEqual(source, snapshot(self.root, self.rev, []))

    def test_review_uses_only_frozen_functions_and_referenced_helpers(self):
        self.a.write_bytes(self.original.replace(b"x + 1", b'x + 7  # token="test-redact"', 1))
        parent = snapshot(self.root, self.rev, [])
        self.a.write_bytes(self.a.read_bytes().replace(b"x + 1", b"f(x) + 2") +
                           b"def unrelated(): return 'omit me'\n")
        # Put the unrelated function in the parent rather than the candidate.
        prior = snapshot(self.root, self.rev, [parent])
        self.a.write_bytes(self.a.read_bytes().replace(b"f(x) + 2", b"f(x) + 4"))
        patch = snapshot(self.root, self.rev, [parent, prior])
        self.a.write_bytes(b"def newer(): return 'private workspace'\n")
        ctx = review_context(self.root, self.rev, [parent, prior], patch)
        joined = "\n".join(ctx.values())
        self.assertEqual(len(ctx), 2)
        self.assertIn("def f(", joined)
        self.assertIn("[redacted]", joined)
        self.assertNotIn("test-redact", joined)
        self.assertIn("f(x) + 4", joined)
        self.assertNotIn("omit me", joined)
        self.assertNotIn("private workspace", joined)

    def test_frozen_review_shows_only_relevant_call_site(self):
        self.b.write_bytes(b"from hyper_parallel.components.functional.a import f as apply_f\n"
                           b"def caller(ids):\n    ids = ids.long()\n    return apply_f(ids)\n"
                           b"def unrelated(): return 'omit me'\n")
        self.git("commit", "-qam", "caller")
        rev = self.git("rev-parse", "HEAD").decode().strip()
        self.a.write_bytes(self.original.replace(b"x + 1", b"x + 2", 1))
        patch = snapshot(self.root, rev, [])
        self.b.write_bytes(b"only in workspace\n")
        ctx = review_context(self.root, rev, [], patch)
        joined = "\n".join(ctx.values())
        self.assertIn("ids.long()", joined)
        self.assertNotIn("omit me", joined)
        self.assertNotIn("workspace", joined)

    def test_review_recovers_pinned_imported_helper_without_importing_it(self):
        self.a.write_bytes(b'LIMIT = 1 << 24\nraise RuntimeError("no import")\n'
                           b'def f(x):\n    token = "test-redact"\n    return x <= LIMIT\n'
                           b'def g(x): return "unrelated"\n')
        self.b.write_bytes(b'from hyper_parallel.components.functional.a import f as fits, g\n'
                           b'def use(x): return x\n')
        self.git("commit", "-qam", "helpers")
        rev = self.git("rev-parse", "HEAD").decode().strip()
        self.b.write_bytes(self.b.read_bytes().replace(b"return x", b"return fits(x)"))
        layer = snapshot(self.root, rev, [])
        self.a.write_bytes(b'only in private workspace\n')
        ctx = review_context(self.root, rev, [], layer)
        joined = "\n".join(ctx.values())
        self.assertIn("return fits(x)", joined)
        self.assertIn("return x <= LIMIT", joined)
        self.assertIn("LIMIT = 1 << 24", joined)
        self.assertIn("[redacted]", joined)
        for value in ("test-redact", "workspace", "unrelated", "no import"):
            self.assertNotIn(value, joined)
        self.assertLessEqual(sum(len(k.encode()) + len(v.encode()) for k, v in ctx.items()), 24 * 1024)

    def test_review_does_not_show_stale_import_from_prior_layer(self):
        self.b.write_bytes(b"from hyper_parallel.components.functional.a import f\ndef use(x): return x\n")
        self.git("commit", "-qam", "caller")
        rev = self.git("rev-parse", "HEAD").decode().strip()
        self.a.write_bytes(self.original.replace(b"x + 1", b"x + 2"))
        parent = snapshot(self.root, rev, [])
        self.b.write_bytes(self.b.read_bytes().replace(b"return x", b"return f(x)"))
        layer = snapshot(self.root, rev, [parent])
        joined = "\n".join(review_context(self.root, rev, [parent], layer).values())
        self.assertIn("return f(x)", joined)
        self.assertNotIn("x + 1", joined)

    def test_replays_parent_before_forming_new_hunks(self):
        self.a.write_bytes(self.original.replace(b"x + 1", b"x + 2", 1))
        parent = snapshot(self.root, self.rev, [])
        prior = ["def rewrite(gm):\n    return gm\n", parent]
        with self.assertRaises(ValueError):
            snapshot(self.root, self.rev, prior)
        self.a.write_bytes(self.a.read_bytes().replace(b"x + 2", b"x + 7"))
        self.b.write_bytes(b"def h(x):\n    return x + 1\n")
        child = snapshot(self.root, self.rev, prior)
        self.replay(*prior, child)
        self.assertIn("x + 2", child)
        self.a.write_bytes(self.original)
        self.replay(*prior, snapshot(self.root, self.rev, prior))

    def test_distant_changes_keep_small_unique_spans(self):
        middle = b"".join(b"    x += %d\n" % n for n in range(500))
        self.a.write_bytes(b"def f(x):\n    x -= 3\n" + middle + b"    return x\n")
        self.git("commit", "-am", "large", "-q")
        self.rev = self.git("rev-parse", "HEAD").decode().strip()
        self.a.write_bytes(b"def f(x):\n" + middle + b"    x *= 2\n    return x\n")
        source = snapshot(self.root, self.rev, [])
        self.replay(source)
        self.assertLess(len(source), 1024)

    def test_rejects_untracked_missing_and_unsupported_edits(self):
        with self.assertRaises(ValueError):
            snapshot(self.root, "HEAD", [])
        for file in (self.base / "new.py", self.base / "data.txt", self.a):
            previous = file.read_bytes() if file.exists() else None
            if file == self.a:
                file.unlink()
            else:
                file.write_bytes(b"changed")
            with self.subTest(file=file.name), self.assertRaises(ValueError):
                snapshot(self.root, self.rev, [])
            if previous is not None:
                file.write_bytes(previous)
            else:
                file.unlink()

    def test_preflight_tensor_record_and_review_consumers(self):
        old = ("from dataclasses import dataclass\nfrom typing import Optional\nimport torch\n"
               "@dataclass(frozen=True)\nclass _State:\n"
               "    order: torch.Tensor\n    slots: Optional[torch.Tensor] = None\n"
               "def _prepare(x): return _State(x)\n"
               "def plan(x): return _prepare(x)\n"
               "def route(x):\n    state = plan(x)\n    return _combine(state.order, state.slots)\n"
               "def _combine(order, slots): return slots if slots is not None else order\n"
               "def unrelated(): return 'omit me'\n")
        self.a.write_bytes(old.encode())
        self.git("commit", "-qam", "record")
        rev = self.git("rev-parse", "HEAD").decode().strip()
        new = old.replace("order: torch.Tensor", "order: Optional[torch.Tensor]").replace("_State(x)", "_State(None, x)")
        self.a.write_bytes(new.encode())
        layer = snapshot(self.root, rev, [], validate=True)
        joined = "\n".join(review_context(self.root, rev, [], layer).values())
        self.assertIn("def plan(", joined)
        self.assertIn("def route(", joined)
        self.assertIn("def _combine(", joined)
        self.assertNotIn("omit me", joined)
        for bad in ("other: Optional[torch.Tensor]", "order: Optional[func()]", "order: Optional[torch.Tensor] = None",
                    "order: int"):
            self.a.write_bytes(new.replace("order: Optional[torch.Tensor]", bad).encode())
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "a.py: Preserve"):
                snapshot(self.root, rev, [], validate=True)
        self.a.write_bytes(new.replace("return _State(None, x)", "return (").encode())
        with self.assertRaisesRegex(ValueError, "a.py:"):
            snapshot(self.root, rev, [], validate=True)

    def test_rejects_linked_source(self):
        self.a.unlink()
        try:
            self.a.symlink_to(self.b)
        except OSError:
            os.link(self.b, self.a)
        with self.assertRaises(ValueError):
            snapshot(self.root, self.rev, [])
