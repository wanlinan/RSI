"""Single-role, single-turn MCP service. No path, credential or experiment handle."""
from __future__ import annotations

import json
import sys

from graph_rsi.backends.cpu import author
from graph_rsi.tools.instrument import STR, serve, tool


DEVELOPERS = ("comm", "memory", "graph")
ROLES = ("profiler", "planner", *DEVELOPERS, "reviewer", "reflection")
ALL_ROLES = (*ROLES, "accuracy")
ACCURACY = ("inspect_mismatch", "query_trace", "run_locator", "save_accuracy_skill", "finish")
VERSION = "2025-06-18"
SOURCE_BYTES = 24 * 1024
INVESTIGATION = ("list_prof_files", "inspect_schema", "query_prof", "compare_ranks", "query_timeline",
                 "query_fx_graph", "run_analysis_script", "save_analysis_skill", "finish")


def _choice(items):
    return dict(type="string", enum=list(items))


def device_catalog(role, view):
    """Provision one decision, never the credentialed device tools themselves."""
    from graph_rsi.experiment import profiling as prof_lead

    if role == "profiler":
        if view.get("task") == "candidate":
            from graph_rsi.experiment import candidate_review
            fields = dict.fromkeys(candidate_review.FIELDS, STR)
            fields["recommendation"] = _choice(candidate_review.options(view["evidence"]))
        else:
            fields = dict.fromkeys(prof_lead.NOTES, STR)
    elif role == "planner":
        fields = dict(developer=_choice([*DEVELOPERS, "stop"]), reason=STR, query=STR)
        if view.get("overlap_goal"):
            fields["purpose"] = _choice(["improve", "probe"])
        if view.get("refinement"):
            fields["strategy"] = _choice(["refine", "new"])
    elif role in DEVELOPERS:
        if view.get("task") == "research":
            options = ("query", "ready") if view.get("can_finish") else ("query",)
            fields = dict(action=_choice(options), requests=STR)
        else:
            fields = dict(action=_choice(["propose", "stop"]), kind=_choice([*view["kinds"], ""]),
                          **dict.fromkeys(prof_lead.PLAN, STR))
    elif role == "reviewer":
        fields = dict(verdict=_choice(["approve", "reject"]), reason=STR)
    elif role == "reflection":
        fields = dict.fromkeys(("trigger", "mechanism", "claim", "limits"), STR)
    else:
        raise ValueError("未知角色")
    return [tool("read_" + role, "读取本轮授权的 DSV4.1 证据。", {}),
            tool("submit_" + role, "仅提交角色结论，除源码外为中文单行或要求的标识符。", fields, fields)]


def catalog(role, view):
    """All fields are required. Constrain decisions to this turn's available options."""
    if role == "accuracy" or view.get("mode") == "accuracy":
        if role != "accuracy" or view.get("mode") != "accuracy":
            raise ValueError("精度调查仅允许独立 Accuracy 会话")
        fields = dict(action=_choice(ACCURACY), payload=dict(type="string"))
        return [tool("read_accuracy", "读取已授权的数值摘要与调查进度。", {}),
                tool("submit_accuracy", "提交一项调查操作。payload 为单行 JSON 或受限的定位脚本。", fields, fields)]
    if view.get("mode") == "npu":
        return device_catalog(role, view)
    line = dict(type="string")
    writing = view.get("mode") == "write_pass"
    if view.get("mode") == "investigate":
        if role != "profiler":
            raise ValueError("仅 Profiler 可以发起调查")
        fields = dict(action=_choice(INVESTIGATION), payload=line)
    elif role == "graph" and writing:
        fields = author.schema()["properties"]
    elif role == "profiler":
        fields = dict(focus=_choice(["comm", "graph"]), finding=line)
    elif role == "planner":
        fields = dict(developer=_choice([*view["available"], "stop"]), reason=line)
    elif role in DEVELOPERS:
        fields = dict(action=_choice(view["options"]), evidence=line, hypothesis=line)
    elif role == "reviewer":
        fields = dict(verdict=_choice(["approve", "reject"]), reason=line)
    elif role == "reflection":
        fields = dict(next_focus=_choice(["graph", "stop"] if writing else [*DEVELOPERS, "stop"]), lesson=line)
    else:
        raise ValueError("未知角色")
    submit = "提交本轮结果。除源码外每项为 1 至 600 个可打印字符的单行文本。"
    if view.get("mode") == "investigate":
        submit = "提交一项调查操作。payload 为单行 JSON 字符串，run_analysis_script 也可提交最多 4096 字节的多行 Python 源码。"
    if "source" in fields:
        submit += "propose 时 source 为完整 Python 源码，最多 24 KiB。stop 时只填写 action、observation，其余填空串。"
    return [tool("read_" + role, "读取本角色获准查看的本轮证据。", {}),
            tool("submit_" + role, submit, fields, fields)]


class RoleServer:
    def __init__(self, role):
        if role not in ALL_ROLES:
            raise ValueError("未知角色")
        self.role = role
        self.view = None
        self.index = 0

    def dispatch(self, method, params):
        if method == "ping":
            return {}
        if method == "initialize" and self.view is None:
            if params.get("protocolVersion") != VERSION:
                raise ValueError("MCP 协议版本不匹配")
            # Only the controller owns stdin. The model can never supply initialize params.
            self.view = params["_meta"]["graph-rsi/view"]
            self.tools = catalog(self.role, self.view)
            return dict(protocolVersion=VERSION, capabilities={"tools": {}},
                        serverInfo=dict(name="graph_rsi_" + self.role, version="1"))
        if self.view is None:
            raise ValueError("MCP 未初始化")
        if method == "tools/list":
            return dict(tools=self.tools)
        if method != "tools/call":
            raise KeyError(method)
        try:
            payload = self.call(params)
        except ValueError:
            return dict(isError=True, content=[dict(type="text", text="角色、调用顺序或参数越权")])
        return dict(isError=False, content=[dict(type="text", text=json.dumps(payload, ensure_ascii=False))])

    def call(self, params):
        if self.index >= len(self.tools) or set(params) != {"name", "arguments"}:
            raise ValueError
        expected = self.tools[self.index]
        fields = expected["inputSchema"]["properties"]
        args = params["arguments"]
        if (params["name"] != expected["name"] or not isinstance(args, dict) or set(args) != set(fields)):
            raise ValueError
        for key, value in args.items():
            if key == "requests" and self.view.get("task") == "research":
                from graph_rsi.tools.research import query_batch
                if args.get("action") == "ready":
                    if value != "[]":
                        raise ValueError
                else:
                    query_batch(value)
                continue
            if key == "payload" and args.get("action") in ("run_analysis_script", "run_locator"):
                if not isinstance(value, str) or not value.strip() or "\0" in value or len(value.encode()) > 4096:
                    raise ValueError
                continue
            if "source" in fields:
                if args.get("action") == "stop" and key not in ("action", "observation"):
                    if value != "":
                        raise ValueError
                    continue
                if key == "source":
                    if (not isinstance(value, str) or not value.strip() or "\x00" in value
                            or len(value.encode("utf-8")) > SOURCE_BYTES):
                        raise ValueError
                    continue
            if (not isinstance(value, str) or not value.strip() or len(value) > 600 or not value.isprintable()
                    or ("enum" in fields[key] and value not in fields[key]["enum"])):
                raise ValueError
        self.index += 1
        return self.view if self.index == 1 else args


if __name__ == "__main__":
    serve(RoleServer(sys.argv[1]))
