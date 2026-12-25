"""Exercise real same-UID mounts with Python in place of Codex and training."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from graph_rsi import sandbox
from graph_rsi.agents import ACTIONS
from graph_rsi.npu import _read
from graph_rsi.experiment import git


PROBE = """
import json, subprocess, sys
from pathlib import Path
rw, ro, hidden = json.loads(sys.argv[1])
for path in map(Path, rw):
    with path.open("a") as f:
        f.write("ok")
for path in map(Path, ro):
    path.read_bytes()
    try:
        path.open("a").close()
    except PermissionError:
        pass
    except OSError as exc:
        import errno
        assert exc.errno == errno.EROFS, (path, exc)
    else:
        raise AssertionError(f"unexpected write permission: {path}")
for path in map(Path, hidden):
    assert not path.exists(), f"unexpected visibility: {path}"
if Path(".git").is_file() and "agent" in sys.argv:
    subprocess.run(["git", "diff", "HEAD"], check=True)
"""


class SandboxTest(unittest.TestCase):
    def test_invalid_experiment_requests_are_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "request"
            valid = dict(argv=["python", "-V"], timeout=10, base=False, script="")
            for override in (dict(cwd="/"), dict(script=None), dict(argv=["cmd\x00"]),
                             dict(argv=[]), dict(timeout=11), dict(timeout=True), dict(base=1)):
                path.write_text(json.dumps(valid | override))
                with self.assertRaises(ValueError):
                    _read(path, 10)
            path.write_text("x" * (96 * 1024 + 1))
            with self.assertRaises(ValueError):
                _read(path, 10)
            path.unlink()
            os.mkfifo(path)
            with self.assertRaises(ValueError):
                _read(path, 10)
            path.unlink()
            path.symlink_to(__file__)
            with self.assertRaises(OSError):
                _read(path, 10)

    def test_no_unsandboxed_fallback(self):
        with (patch("shutil.which", side_effect=["/missing/bin/codex", None]),
              self.assertRaisesRegex(RuntimeError, "bwrap")):
            sandbox._tools()

    def test_shared_mount_cannot_point_to_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            private = root / "private"
            private.mkdir()
            alias = root / "public"
            alias.symlink_to(private)
            with self.assertRaisesRegex(ValueError, "重叠"):
                sandbox._box("bwrap", private, [alias], [])


class MountTest(unittest.TestCase):
    def setUp(self):
        bwrap = shutil.which("bwrap")
        if not bwrap:
            try:
                _, bwrap = sandbox._tools()
            except RuntimeError as exc:
                self.skipTest(str(exc))
        cli = patch.object(sandbox, "_tools", return_value=(Path(sys.executable).resolve(), bwrap))
        cli.start()
        self.addCleanup(cli.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name).resolve()
        (self.out / "README.md").write_text("controller-only report")
        self.roles = {r: self.out / "private" / r for r in ("developer", "reviewer", "lead")}
        for role in self.roles.values():
            (role / "codex").mkdir(parents=True)
            (role / "secret").write_text("private")
        self.ledger = self.out / "public/history.jsonl"
        self.ledger.parent.mkdir()
        self.ledger.write_text("history")
        self.best = self.out / "best"
        self.best.mkdir()
        (self.best / "code.py").write_text("# base")
        git(self.best, "init", "-q")
        git(self.best, "add", ".")
        git(self.best, "-c", "user.name=Test", "-c", "user.email=test@localhost", "commit", "-qm", "base")
        self.src = self.out / "work/feature-1"
        git(self.best, "worktree", "add", "--detach", "-q", str(self.src))
        (self.src.parent / "feature-2").mkdir()

    def test_all_stages(self):
        skills = {r: sandbox.SKILLS / f"rsi-{r}/SKILL.md" for r in self.roles}
        analysis = self.roles["developer"] / self.src.name / "analysis"
        files = [analysis / "scripts/analyze.py", analysis / "results/trace.txt"]
        for file in files:
            file.parent.mkdir(parents=True)
            file.write_text("private")
        opportunities = analysis / "opportunities.json"
        history = self.roles["developer"] / "knowledge/history.jsonl"
        history.parent.mkdir()
        history.write_text("prior decision")
        trace = self.ledger.parent / "feature-1/baseline/profile/rank_0/trace.bin"
        trace.parent.mkdir(parents=True)
        trace.write_bytes(b"raw")
        for stage, (role, _) in ACTIONS.items():
            with self.subTest(stage=stage):
                home = self.roles[role] / "codex"
                rw = [home / "session"]
                ro = [self.ledger, trace, self.best / "code.py", skills[role], self.src / ".git"]
                (rw if stage == "develop" else ro).append(self.src / "code.py")
                hidden = [self.src.parent / "feature-2", self.out / "README.md"]
                for other in self.roles.keys() - {role}:
                    hidden.extend([self.roles[other], skills[other]])
                if stage == "develop":
                    ro.append(history)
                    rw.extend([opportunities, *files])
                else:
                    hidden.extend([analysis, opportunities, history, *files])
                alias = self.src / "alias"
                alias.unlink(missing_ok=True)
                alias.symlink_to(hidden[2] / "secret")
                data = json.dumps([rw, ro, hidden + [alias]], default=str)
                result = sandbox.agent(["codex", "-I", "-c", PROBE, data, "agent"], cwd=self.src,
                                       env=os.environ, home=home, stage=stage,
                                       analysis_dir=analysis if role == "developer" else None,
                                       ledger=self.ledger, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue((home / "session").exists())
        self.assertEqual((self.src / "code.py").read_text(), "# baseok")
        self.assertEqual(opportunities.read_text(), "ok")
        self.assertEqual([f.read_text() for f in files], ["privateok", "privateok"])
        self.assertEqual(trace.read_bytes(), b"raw")

    def test_analysis_mount_must_belong_to_current_developer_round(self):
        for stage, feature in (("develop", "feature-2"), ("review", "feature-1"), ("adjudicate", "feature-1")):
            analysis = self.roles["developer"] / feature / "analysis"
            analysis.mkdir(parents=True, exist_ok=True)
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "分析目录"):
                sandbox.agent(["codex", "-V"], cwd=self.src, env=os.environ,
                              home=self.roles[ACTIONS[stage][0]] / "codex", stage=stage,
                              analysis_dir=analysis, ledger=self.ledger)

    def test_developer_experiments_and_role_boundaries(self):
        analysis = self.roles["developer"] / self.src.name / "analysis"
        for name in ("scripts", "results"):
            (analysis / name).mkdir(parents=True)
        config = self.out / "recipe.yaml"
        assets = self.out / "assets"
        assets.mkdir()
        data = assets / "data"
        data.write_text("dataset")
        config.write_text(json.dumps({"model": {}, "dataset": {
            "data_path": str(data), "model_assets": {"tokenizer": {"pretrained_model_name_or_path": str(assets)}}
        }}))
        (self.src / "code.py").write_text("# candidate")
        probe = """
from pathlib import Path
import os, subprocess, sys
secret, config, data, ledger = map(Path, sys.argv[1:5])
assert not secret.exists() and not ledger.exists()
assert 'CODEX_HOME' not in os.environ
assert os.environ['RSI_RECIPE'] == str(config) and data.read_text() == 'dataset'
assert Path('code.py').read_text() == '# candidate'
Path(os.environ['RSI_OUTPUT'], 'ok').write_text(sys.argv[5])
print('in worker')
"""
        client = """
import os, sys, subprocess
from pathlib import Path
assert not Path('/dev/davinci8').exists()
def run(*args, code=0, script=None):
    r = subprocess.run(['rsi-npu', *args], input=script, capture_output=True, text=True)
    assert r.returncode == code, (r.returncode, r.stdout, r.stderr)
    return r.stdout
assert 'in worker' in run("python", "-", *sys.argv[2:], "a b", script=sys.argv[1])
d = Path('/rsi/results/try-1/run-001')
assert (d/'output/ok').read_text() == "a b"
try:
    (d/'train.log').write_text("bad")
except OSError:
    pass
else:
    raise AssertionError("training logs must stay read-only")
assert '# base' in run('--base', 'cat', 'code.py')
run('bash','-c','exit 7',code=7)
run('--timeout','1','sleep','10',code=124)
assert 'again' in run('echo', 'again')
run('true',code=125)
"""
        with (patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="", RSI_TRAIN_BACKEND="bwrap"),
              patch("graph_rsi.npu.quick_devices", return_value=None)):
            for stage in ("develop", "review", "adjudicate", "disabled"):
                enabled = stage != "disabled"
                if not enabled:
                    stage = "develop"
                role = ACTIONS[stage][0]
                program = client if stage == "develop" and enabled else (
                    "from pathlib import Path; assert not Path('/rsi/bin/rsi-npu').exists(); "
                    "assert not Path('/tmp/rsi-npu').exists(); "
                    f"assert Path('/rsi/results/try-1/run-001').exists() == {role == 'developer'}"
                )
                res = sandbox.agent(
                    ["codex", "-I", "-c", program, probe, str(self.roles["developer"] / "secret"),
                     str(config), str(data), str(self.ledger)], cwd=self.src, env=os.environ,
                    home=self.roles[role] / "codex", stage=stage, ledger=self.ledger,
                    analysis_dir=analysis if stage == "develop" else None,
                    developer_npu=dict(enabled=enabled, ranks=4, runs=5, timeout=10), attempt="try-1",
                    capture_output=True, timeout=35)
                self.assertEqual(res.returncode, 0, res.stderr.decode())
        folder = self.out / "developer-npu/feature-1/try-1"
        self.assertEqual(len(list(folder.iterdir())), 5)
        self.assertEqual(self.ledger.read_text(), "history")
        self.assertFalse(list(self.out.glob(".npu-*")))

    def test_training_sees_only_inputs_and_own_output(self):
        config = self.out / "recipe.yaml"
        assets = self.out / "assets"
        assets.mkdir()
        data = assets / "data"
        data.write_text("data")
        config.write_text(json.dumps({"model": {}, "dataset": {
            "data_path": str(data), "model_assets": {"tokenizer": {"pretrained_model_name_or_path": str(assets)}}
        }}))
        script = self.out / "measure.py"
        script.write_text(PROBE)
        output = self.ledger.parent / "B1"
        output.mkdir()
        checks = [[output / "result"], [config, data, self.src / "code.py", script],
                  [self.ledger, self.best, self.out / "private", self.out / "README.md", sandbox.SKILLS]]
        with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="", RSI_TRAIN_BACKEND="bwrap"):
            result = sandbox.train([sys.executable, str(script), json.dumps(checks, default=str)],
                                   cwd=self.src, config=config, output=output, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((output / "result").read_text(), "ok")
        script.write_text("import sys, pathlib\npathlib.Path(sys.argv[1]).symlink_to(sys.argv[2])")
        with (patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="", RSI_TRAIN_BACKEND="bwrap"),
              self.assertRaisesRegex(ValueError, "输出链接")):
            sandbox.train([sys.executable, str(script), str(output / "train.log"), str(self.ledger)],
                          cwd=self.src, config=config, output=output, capture_output=True)
