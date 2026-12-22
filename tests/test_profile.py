import json
import tempfile
import unittest
from pathlib import Path

from graph_rsi.tools.profiler.profile import analyze


OPS = "Device_id,OP Type,Core Type,Count,Total Time(us)\n"
STEPS = "Device_id,Step,Communication(Not Overlapped),Stage\n"


class ProfileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "rank0" / "ASCEND_PROFILER_OUTPUT"
        self.folder.mkdir(parents=True)
        self.ops = self.folder / "op_statistic.csv"
        self.kernel = self.folder / "kernel_details.csv"
        self.steps = self.folder / "step_trace_time.csv"
        self.ops.write_text(OPS + "0,Cast,AI_CORE,4,3\n0,Mul,AI_CORE,8,5\n"
                            "0,Cast,AI_VECTOR_CORE,2,4\n", encoding="utf-8-sig")

    def test_summary_once_and_weighted_communication(self):
        self.kernel.write_text("Type,Duration(us)\nBad,1024\n")
        self.steps.write_text(STEPS + "0,10,3,10\n0,11,17,30\n")
        result = analyze(self.root)
        self.assertEqual(result, analyze(str(self.ops)))
        self.assertEqual(result, analyze(self.folder))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), {
            "source": "op_statistic.csv", "steps": 2, "comm_fraction": .5,
            "ops": [{"name": "Cast", "us": 7, "count": 6, "share": 7/12},
                    {"name": "Mul", "us": 5, "count": 8, "share": 5/12}]})

    def test_kernel_fallback_filters_communication(self):
        self.ops.unlink()
        self.kernel.write_text("Device_id,Type,Accelerator Core,Duration(us)\n"
                               "1,AllGather,COMMUNICATION,150\n"
                               "1,Cast,AI_CORE,22\n1,Cast,AI_CORE,3\n")
        result = analyze(self.folder.parent)
        self.assertEqual(result["source"], self.kernel.name)
        self.assertEqual(result["ops"], [dict(name="Cast", us=25, count=2, share=1)])
        self.assertIsNone(result["comm_fraction"])
        self.assertEqual(result["steps"], 0)

    def test_ambiguous(self):
        sibling = self.root / "rank1" / self.folder.name
        sibling.mkdir(parents=True)
        (sibling / self.ops.name).write_text(OPS)
        with self.assertRaisesRegex(ValueError, "多份"):
            analyze(self.root)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            analyze(self.folder / "absent")
        for content in ("", "Type,Count\n", OPS, OPS + "0,X,Y,2\n",
                        OPS + "0,X,Y,0,2\n", OPS + "0,X,Y,1,0\n",
                        OPS + "0,X,Y,1,-2\n", OPS + "0,X,Y,1,nan\n",
                        OPS + "0,X,Y,1,inf\n", OPS + "0,X,Y,1,2\n1,X,Y,2,5\n"):
            self.ops.write_text(content)
            with self.subTest(csv=content), self.assertRaises(ValueError):
                analyze(self.ops)

    def test_bad_step_time(self):
        for values in ("", "0,1,0,0\n", "0,1,2,1\n", "0,1,1,2\n0,1,1,2\n",
                       "1,1,1,2\n", "0,1,inf,2\n", "0,1,1,inf\n"):
            self.steps.write_text(STEPS + values)
            with self.subTest(steps=values), self.assertRaises(ValueError):
                analyze(self.root)
