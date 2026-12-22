"""Exercise real role and transport logic with an offline HTTP connection."""
from contextlib import nullcontext
from email.utils import formatdate
import json
from unittest import TestCase
from unittest.mock import Mock, call, patch

from graph_rsi.agents import client


def reply(status, code=None, after=None, category=None, raw=None):
    response = Mock(status=status)
    response.getheader.return_value = after
    data = {} if status == 200 else dict(error=dict(code=code, type=category, message="private-detail"))
    response.read.return_value = json.dumps(data).encode() if raw is None else raw
    return response


class RateLimitTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {"GRAPH_RSI_PROFILER_API_KEY": "test-private-key"}))
        self.connection = self.enterContext(patch.object(client, "_connection")).return_value
        self.sleep = self.enterContext(patch.object(client.time, "sleep"))
        self.backend = client.Responses("profiler", "example")

    def test_post_is_single_shot_and_redacted(self):
        self.connection.getresponse.return_value = reply(429, "rate_limit_exceeded", "9")
        with self.assertRaisesRegex(RuntimeError, "^Responses API 返回 HTTP 429 rate_limit_exceeded$"):
            client.post("test-private-key", {"input": "private"})
        self.connection.request.assert_called_once()
        self.connection.close.assert_called_once()
        self.sleep.assert_not_called()

    def test_ambiguous_429_is_bounded(self):
        self.connection.getresponse.return_value = reply(429, raw=b"private-text", after="invalid-private-header")
        with self.assertRaisesRegex(RuntimeError, "^Responses API 返回 HTTP 429$"):
            self.backend.request({})
        self.assertEqual(self.sleep.call_args_list, [call(20), call(60), call(120)])
        self.assertEqual(self.connection.request.call_count, 4)
        self.assertEqual(self.connection.close.call_count, 4)

    def test_retry_after_seconds_and_date(self):
        self.connection.getresponse.side_effect = [
            reply(429, "rate_limit_exceeded", "235", "tokens"),
            reply(429, after=formatdate(1068, usegmt=True)),
            reply(200),
        ]
        with patch.object(client.time, "time", return_value=1000):
            self.assertEqual(self.backend.request({"input": "private"}), {})
        self.assertEqual(self.sleep.call_args_list, [call(235), call(68)])
        self.assertEqual(self.connection.request.call_count, 3)

    def test_no_retry_on_quota_bad_credentials_or_other_http_errors(self):
        for response in [reply(429, "insufficient_quota", "2"), reply(429, category="insufficient_quota"),
                         reply(429, "billing_hard_limit_reached"), reply(429, "invalid_api_key"),
                         reply(429, category="invalid_api_key"), reply(429, "unknown-private-code"),
                         reply(401), reply(500), reply(503)]:
            with self.subTest(response=response.status):
                self.connection.reset_mock()
                self.connection.getresponse.return_value = response
                with self.assertRaises(RuntimeError) as err:
                    self.backend.request({})
                self.assertNotIn("private", str(err.exception))
                self.connection.request.assert_called_once()
                self.connection.close.assert_called_once()
                self.sleep.assert_not_called()

    def test_no_retry_when_response_is_uncertain(self):
        self.connection.getresponse.side_effect = TimeoutError("private-detail HTTP 429")
        with self.assertRaisesRegex(RuntimeError, "^Responses API 网络或 JSON 错误 \\(TimeoutError\\)$"):
            self.backend.request({})
        self.connection.request.assert_called_once()
        self.sleep.assert_not_called()

    def test_deadline_checked_before_sleep_and_before_retry(self):
        self.connection.getresponse.return_value = reply(429, after="30")
        with patch.object(client.time, "monotonic", return_value=100), client.until(130):
            with self.assertRaises(client.BudgetExpired):
                self.backend.request({})
        self.connection.request.assert_called_once()
        self.sleep.assert_not_called()
        self.connection.reset_mock()
        with patch.object(client.time, "monotonic", side_effect=[100, 100, 132]), client.until(131):
            with self.assertRaises(client.BudgetExpired):
                self.backend.request({})
        self.connection.request.assert_called_once()
        self.sleep.assert_called_once_with(30)

    def test_role_tool_calls_are_never_replayed(self):
        names = ["read_profiler", "submit_profiler"]
        tools = [dict(name=k, description=k, inputSchema={}) for k in names]
        rpc = Mock(side_effect=[dict(tools=tools)] + [dict(content=[dict(text="{}")], isError=False)] * 2)

        def model(name):
            item = dict(type="function_call", name=name, call_id="id-" + name, arguments="{}")
            return reply(200, raw=json.dumps(dict(status="completed", output=[item])).encode())

        self.connection.getresponse.side_effect = [model(names[0]), reply(429), model(names[1])]
        usage = dict(responses=0, input_tokens=0, output_tokens=0)
        with patch.object(client, "channel", return_value=nullcontext(rpc)):
            result = client.turn(self.backend, "profiler", "instructions", [], {}, usage)
        self.assertEqual(result["tools"], names)
        self.assertEqual(usage["responses"], 2)
        self.assertEqual(rpc.call_count, 3)
        self.assertEqual([r.kwargs["name"] for r in rpc.call_args_list[1:]], names)
        first, second, retry = self.connection.request.call_args_list
        self.assertNotEqual(first, second)
        self.assertEqual(retry, second)
        self.sleep.assert_called_once_with(20)
