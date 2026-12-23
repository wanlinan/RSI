"""Isolated Python analysis cannot select another job or use the experiment filesystem."""
import io
import json
import sys
from unittest import TestCase, skipUnless
from unittest.mock import patch

from graph_rsi.agents import prof_python
from graph_rsi.experiment.records import load

if __package__:
    from . import test_lead_raw as raw
else:
    import test_lead_raw as raw


class ScriptTest(TestCase):
    setUp = raw.LeadRawTest.setUp
    record = raw.LeadRawTest.record
    export = raw.LeadRawTest.export

    def files(self):
        return [dict(sample="parent", rank=7, file="kernel_details.csv")]

    def test_bound_inputs_reject_arbitrary_paths(self):
        entry = self.files()[0]
        for item in [dict(entry, file="../mission.json"), dict(entry, file="other.json"),
                     dict(entry, rank=True), dict(entry, sample="candidate"), dict(entry, path="/tmp")]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                list(prof_python._select(self.out, [item], None))
        self.assertEqual(list(prof_python._select(self.out, [entry], None))[0][2].name, "kernel_details.csv")

    def test_json_array_crossing_multiple_chunks(self):
        if not sys.platform.startswith("linux"):
            # No user code runs here. Only test the platform-independent streaming decoder.
            with patch.dict("sys.modules", resource=object()):
                from graph_rsi.agents.prof_worker import _events
        else:
            from graph_rsi.agents.prof_worker import _events
        items = [dict(i=i, payload="x" * (100000 if i == 500 else 50)) for i in range(2000)]
        self.assertEqual(list(_events(io.StringIO(json.dumps(items)))), items)
        with self.assertRaises(ValueError):
            list(_events(io.StringIO('[{"bad":1}')))

    @skipUnless(sys.platform.startswith("linux"), "Linux seccomp worker")
    def test_real_python_and_trace_under_seccomp(self):
        (self.folder / "trace_view.json").write_text('[{"dur":5},{"dur":11}]')
        inputs = self.files() + [dict(self.files()[0], file="trace_view.json")]
        code = ('import statistics\nprint(sum(float(r["Duration(us)"]) for r in rows(0)), '
                'statistics.median(e["dur"] for e in events(1)))')
        result = prof_python.analyze(self.out, self.out, dict(source=code, inputs=inputs))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["output"].strip(), "15.0 8.0")
        saved = load(self.out / "analysis/0001.json")
        self.assertEqual(saved["inputs"][0]["profile_id"], self.original)
        self.assertEqual((self.out / "analysis/0001.py.txt").read_text(), code)
        for code in ('print(open("/etc/hostname").read())', 'import os; os.fork()', 'import os; os.listdir("/")',
                     'import os; os.kill(os.getpid(), 0)', 'print("x"*40000)'):
            with self.subTest(code=code):
                self.assertFalse(prof_python.analyze(self.out, self.out, dict(source=code, inputs=inputs))["ok"])
