"""Source-layer provenance and deterministic storage, with no HP checkout or device."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from graph_rsi.experiment.records import save, sha
from graph_rsi.memory import refinement
from graph_rsi.tools import research
from graph_rsi.tools.graph import review


PATH = "hyper_parallel/models/deepseek_v41/modeling_deepseek_v41.py"
PATCH = f'hp_edits = (("{PATH}", "return x + x", "return x * 2"),)\n'
REWRITE = "def rewrite(gm):\n    gm.graph.eliminate_dead_code()\n"
RUNTIME = ("import torch\ntargets = ('relu_default',)\ndef kernel(x):\n"
           "    return torch.ops.aten.clamp_min.default(x, 0)\n")


class HyperParallelContract(unittest.TestCase):
    def test_old_bytes_and_mixed_chain(self):
        self.assertEqual(sha(review.pack([REWRITE, RUNTIME])),
                         "c89224e7bbb5d164f186590c0308b20f2ba9358232288dfb2877e02211ad4bb9")
        self.assertEqual(review.python_api()["hp_patch"]["kind"], "hp_patch")
        authored = ("import torch\ndef rewrite(gm):\n    for n in gm.graph.nodes:\n"
                    "        if n.name == 'first':\n            n.target = torch.ops.aten.neg.default\n")
        for layers in ([PATCH], [PATCH, authored], [authored, PATCH, RUNTIME]):
            raw = review.pack(layers)
            self.assertEqual(review.unpack(raw), [layer.encode() for layer in layers])
            research.check_parent(raw)
            if len(layers) > 1:
                namespace = {}
                exec(raw, namespace)
                with self.assertRaisesRegex(RuntimeError, "worker"):
                    namespace["rewrite"](object())
                with self.assertRaises(ValueError):
                    review.unpack(raw.replace(b"training worker", b"incorrect worker"))

    def test_literal_only_and_source_kind(self):
        for text in (PATCH + REWRITE, PATCH + "print('bad')", PATCH.replace(PATH, "../trainer.py"),
                     "hp_edits = values()"):
            with self.assertRaises(ValueError):
                review.review_authored(text.encode())
        for kind, text in (("rewrite", PATCH), ("runtime", PATCH), ("schedule", PATCH),
                           ("hp_patch", REWRITE), ("hp_patch", RUNTIME)):
            with self.assertRaises(ValueError):
                research.origin(dict(kind=kind, source=text, observation="Prof"), [], "hp")

    def test_authored_and_recovered_source_layer(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            sessions = out / ("api-" + "1" * 32) / "sessions"
            (sessions / "optimizer").mkdir(parents=True)
            loop = SimpleNamespace(out=out, revision="hp", team=SimpleNamespace(directory=sessions))
            tools = SimpleNamespace(out=out, device={"identity": {"hp": "hp"}}, spec={"autonomous": True})
            parent = sha(REWRITE.encode())
            chain = sha(review.pack([REWRITE, PATCH]))
            view = dict(parent=parent, task="submit_pass", autonomous=True)
            author = dict(action="propose", kind="hp_patch", source=PATCH, direction="shortcut",
                          observation="Profiler evidence", scope=dict(anchor="add", purpose="improve"))
            record = sessions / "optimizer/0001.json"
            save(record, dict(view=view, result=author, session_id="optimizer"))
            digest = research.receipt(loop, "optimizer", 1, sha(PATCH.encode()), chain, view, author)
            doc = research.verify(tools, parent, chain, PATCH, "add", digest)
            self.assertEqual((doc["origin"], doc["citations"]), (dict(mode="authored"), []))
            event = dict(parent=parent, sha256=chain, direction="shortcut",
                         hypothesis=dict(authorship=digest, overlap_anchor="add"))
            self.assertEqual(refinement._submission(tools, event, PATCH), ("hp_patch", "add"))
            with self.assertRaises(ValueError):
                research.verify(tools, parent, chain, PATCH.replace("* 2", "* 4"), "add", digest)
            tools.spec["autonomous"] = view["autonomous"] = False
            event["hypothesis"].pop("authorship")
            save(record, dict(view=view, result=author, session_id="optimizer"))
            self.assertEqual(refinement._submission(tools, event, PATCH), ("hp_patch", "add"))
            save(record, dict(view=view, result=dict(author, kind="rewrite"), session_id="optimizer"))
            with self.assertRaises(ValueError):
                refinement._submission(tools, event, PATCH)
