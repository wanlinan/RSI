import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from urllib.request import Request, urlopen

from graph_rsi.agents import codex_backend, direct, paired_roles, role_space, role_terminal


class TestTerminals(unittest.TestCase):
    def test_exec_envelopes_require_a_bounded_role_dispatch(self):
        outer = dict(type="tool_call", id="a", tool="exec")
        start = dict(type="item.started", item=outer)
        end = dict(type="item.completed", item=outer)
        call = dict(type="item.completed", item=dict(type="mcp_tool_call", status="completed",
                                                   server="rsi_lab", tool="linux_shell"))
        complete = dict(type="turn.completed")

        def cli(cmd, **kwargs):
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text("{}")
            return SimpleNamespace(returncode=0, stdout=b"\n".join(json.dumps(e).encode() for e in events),
                                   stderr=b"")

        with patch.object(codex_backend.shutil, "which", return_value="codex"), \
                patch.object(codex_backend.subprocess, "run", cli):
            backend = codex_backend.Codex("lead", "test")
            backend.terminal = role_terminal.Terminal(lambda command: "test")

            def decide():
                return backend.decide("", [], "{}", dict(description="test", inputSchema={}),
                                      dict(input_tokens=0, output_tokens=0, responses=0))

            events = [start, end, start, call, end, complete]
            self.assertEqual(decide(), {})
            for events in ([start, end, complete], [start, call, complete],
                           [start, call, dict(type="item.completed", item=dict(type="command_execution")),
                            end, complete],
                           [start, call, dict(type="item.completed", item=dict(call["item"], server="other")),
                            end, complete]):
                with self.assertRaises(RuntimeError):
                    decide()

    def test_identity_is_bound_by_controller_not_in_arguments(self):
        calls = []
        terminal = role_terminal.Terminal(calls.append)
        source = io.BytesIO(b'{"command":"id","role":"optimizer"}\n{"command":"pwd"}\n{"value":"ok"}\n')
        sink = io.BytesIO()
        self.assertEqual(paired_roles.request(source, sink, terminal, "decide", role="lead"), "ok")
        self.assertEqual(calls, ["pwd"])
        self.assertEqual(json.loads(sink.getvalue().splitlines()[1]), {"error": "ValueError"})
        with self.assertRaises(ValueError):
            terminal.call("other", {"command": "id"})

    def test_optimizer_cannot_downgrade_to_host_shell(self):
        with self.assertRaises(RuntimeError):
            direct.develop(SimpleNamespace(), None, None, "", {})

    def test_lead_and_reviewer_each_get_only_their_own_endpoint(self):
        tokens = []
        for role in ("reviewer", "lead"):
            def cli(cmd, **kw):
                env = kw["env"]
                self.assertIn("read-only", cmd)
                self.assertIn("shell_tool", cmd)
                self.assertIn("unified_exec", cmd)
                url = json.loads(next(s.split("=", 1)[1] for s in cmd if s.startswith("mcp_servers.rsi_lab.url=")))
                key = env["RSI_SESSION_TOKEN"]
                self.assertNotIn(key, tokens)
                tokens.append(key)
                args = dict(name="linux_shell", arguments=dict(command="id"))
                body = json.dumps(dict(jsonrpc="2.0", id=1, method="tools/call", params=args)).encode()
                request = Request(url, body, headers={"Authorization": "Bearer " + key})
                with urlopen(request, timeout=5) as response:
                    reply = json.load(response)["result"]
                self.assertEqual(json.loads(reply["content"][0]["text"]), role)
                Path(cmd[cmd.index("--output-last-message")+1]).write_text("{}")
                event = dict(type="item.completed", item=dict(type="mcp_tool_call", server="rsi_lab",
                                                               tool="linux_shell"))
                log = json.dumps(event) + '\n{"type":"turn.completed"}\n'
                return SimpleNamespace(returncode=0, stdout=log.encode(), stderr=b"")
            with patch.object(codex_backend.shutil, "which", return_value="codex"), \
                    patch.object(codex_backend.subprocess, "run", cli):
                backend = codex_backend.Codex(role, "test")
                backend.terminal = role_terminal.Terminal(lambda command: role)
                counts = dict(input_tokens=0, output_tokens=0, responses=0)
                schema = dict(description="test", inputSchema={})
                self.assertEqual(backend.decide("", [], "{}", schema, counts), {})
                self.assertEqual(counts["responses"], 1)


@unittest.skipUnless(sys.platform == "linux" and os.getenv("RSI_TEST_ROLE_SPACE") == "1",
                     "requires provisioned Linux identities and mount namespaces")
class TestLinuxExecution(unittest.TestCase):
    def test_shared_files_and_private_scratch(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            work, job, out, memory = [Path(tmp)/name for name in ("workspace", "job", "out", "mem")]
            for p in (work, job, out, memory):
                p.mkdir()
            (work/"pass.py").write_text("pass\n")
            package = work/"hyper-parallel/hyper_parallel"
            package.mkdir(parents=True)
            (package/"model.py").write_text("pass\n")
            (work/"results.json").write_text("{}")
            (out/"rounds.json").write_text("{}")
            (out/"campaign.json").write_text("private")
            (memory/"lessons.json").write_text("[]")
            sample = job/"profile"
            sample.mkdir()
            (sample/"kernel_details.csv").write_text("time\n13\n")
            (sample/"rank-0-graph.json").write_text("[]")
            space = role_space.RoleSpace(work, job, out, memory)
            space.refresh()
            for role, name in role_space.USERS.items():
                script = """
set -eu
test "$(id -un)" = NAME
test "$(id -u)" != 0
test ! -e /root && test ! -e /dev/davinci8 && test ! -e /records/campaign.json
test ! -e /scratch/marker
echo NAME > /scratch/marker
test -r /rsi/graph_rsi/experiment/judge.py
test -r /memory/lessons.json
test -r /records/rounds.json
test -r /prof/profile/rank-0-graph.json
python3 -c 'import csv; assert list(csv.reader(open("/prof/profile/kernel_details.csv")))[1]==["13"]'
for path in /prof/profile/kernel_details.csv /rsi/graph_rsi/experiment/judge.py /memory/lessons.json /records/rounds.json;do
    if (echo BAD >> "$path") 2>/dev/null;then exit 63;fi
done
if [ "$(id -un)" = "rsi-optimizer" ];then
    echo '#ok' >> /hp/hyper_parallel/model.py
    echo '#ok' >> /pass/pass.py
    chmod 600 /pass/pass.py
    test -r /results.json
else
    test ! -e /results.json
    for path in /hp/hyper_parallel/model.py /pass/pass.py;do
        grep -q '#ok' "$path"
        if (echo BAD >> "$path") 2>/dev/null;then exit 64;fi
    done
fi
""".replace("NAME", name)
                result = space.execute(role, script)
                self.assertEqual(result["exit_code"], 0, (role, result))
                space.refresh()
            for role, name in role_space.USERS.items():
                self.assertEqual(space.execute(role, "cat marker")["output"].strip(), name)
            self.assertEqual(space.execute("lead", "sleep 4", timeout=.5)["exit_code"], 124)
            self.assertEqual((sample/"kernel_details.csv").read_text(), "time\n13\n")
            self.assertEqual((space.draft/"pass.py").read_text(), "pass\n#ok\n")
            self.assertEqual((package/"model.py").read_text(), "pass\n#ok\n")
