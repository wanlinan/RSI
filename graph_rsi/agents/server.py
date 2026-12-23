"""Single-role, single-turn MCP service. No path, credential or experiment handle."""
from __future__ import annotations

import json
import sys

from graph_rsi.backends.cpu import author
from graph_rsi.tools.instrument import STR, serve, tool


DEVELOPERS = ("comm", "memory", "graph")
ROLES = ("profiler", "planner", *DEVELOPERS, "reviewer", "reflection")
NPU_ROLES = ("lead", "reviewer")
ALL_ROLES = (*ROLES, "accuracy", "lead")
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

    if role not in NPU_ROLES:
        raise ValueError("设备任务仅允许 lead 和 reviewer")
    task = view.get("task")
    if role == "reviewer":
        fields = dict(verdict=_choice(["approve", "reject"]), reason=STR)
        hint = "给出独立送测裁决和依据。"
    elif task == "diagnose":
        fields = dict.fromkeys(prof_lead.NOTES, STR)
        hint = "归档对父版的实测发现、可验证的优化机会、风险和否证条件。自行选择研究范围和取证方法。"
    elif task == "candidate":
        from graph_rsi.experiment import candidate_review
        fields = dict.fromkeys(candidate_review.FIELDS, STR)
        fields["recommendation"] = _choice(candidate_review.options(view["evidence"]))
        hint = "对照真实父版、无采样计时和共同卡步，指出反证、瓶颈转移与下一次验证。"
    elif task == "plan":
        fields = dict(developer=_choice(["lead", "stop"]), reason=STR, query=STR)
        hint = ("自己实现选 lead，query 复制一个已观察到的精确 FX 节点名（最多100字符）。"
                "在 reason 说明算子排查结论、所用经验编号及适用性、整步假设与否证条件。无安全假设选 stop，query 填无。")
        if view.get("overlap_goal"):
            fields["purpose"] = _choice(["improve", "probe"])
            if not view.get("autonomous"):
                fields["focus"] = _choice(DEVELOPERS)
                hint += "算子改写选 graph 并绑定计算节点，通信调度选 comm 并绑定发起节点，显存选 memory。"
        if view.get("refinement"):
            fields["strategy"] = _choice(["refine", "new"])
        if "parallel_strategies" in view:
            options = list(view["parallel_strategies"]["choices"])
            fields["strategy_group"] = _choice([*options, "custom", "operator", "stop"])
            fields["member_names"] = STR
            hint += ("从 parallel_strategies.choices 选整组，query 填该组的主发起名。"
                     "自定义多点用 custom，member_names 用英文逗号分隔所有发起名，至少两处并包含 query。"
                     "独立计算改写用 operator，停止用 stop。除 custom 外 member_names 填 -。")
    elif task == "research":
        options = ("query", "ready") if view.get("can_finish") else ("query",)
        fields = dict(action=_choice(options), requests=STR)
        hint = ("requests 为1至6项的单行 JSON 数组字符串。每项含 operation (tree/search/read/fx)、"
                "path (hyper_parallel 下，fx 省略)、query、零起 offset、limit (1..120，fx 至多30)。"
                "取得 read 正文后可选 ready，requests 填 []。")
    elif task == "propose":
        fields = dict(action=_choice(["propose", "stop"]), kind=_choice([*view["kinds"], ""]),
                      **dict.fromkeys(prof_lead.PLAN, STR))
        hint = ("按 python_api 写一层完整幂等的 rewrite(gm)，最多24KiB，纯调度选 schedule。"
                "direction 匹配 [a-z][a-z0-9_]{1,47}。")
        if not view.get("combined_submission"):
            hint += "stop 只写 action 与 observation，其余空串。"
        if view.get("autonomous"):
            hint += ("查阅 HyperParallel 正文，observation 必须引用实际 read 的 文件名.py:行号。"
                     "可自写或经核实调用上游 Pass，后者选 rewrite 并阅读类定义及 run，引用类定义行。禁止复用 RSI Pass。")
    elif task == "reflect":
        fields = dict.fromkeys(("trigger", "mechanism", "claim", "limits"), STR)
        hint = ("按实测区分局部与整步收益、精度或显存失败。记录适用边界及与其他改动互补或冲突的证据。"
                "超差时按回执说明最早异常的步、卡、指标及容差。每项中文不超过400字符，不含路径或代码。")
    else:
        raise ValueError("未知角色")
    return [tool("read_" + role, "读取本轮授权的 DSV4.1 证据。", {}),
            tool("submit_" + role, hint, fields, fields)]


def catalog(role, view):
    """All fields are required. Constrain decisions to this turn's available options."""
    if role == "accuracy" or view.get("mode") == "accuracy":
        if role not in ("accuracy", "lead") or view.get("mode") != "accuracy":
            raise ValueError("精度调查角色不匹配")
        fields = dict(action=_choice(ACCURACY), payload=dict(type="string"))
        hint = "提交一项调查操作。payload 为单行 JSON 或受限的定位脚本。"
        if role == "lead":
            hint += ('inspect_mismatch 用 {}，query_trace 用 {"offset":0}。'
                     'run_locator 传 def score(row, events) 脚本或 {"skill":"名称"}，可疑行返回正分，正常行返回零。'
                     'save_accuracy_skill 用 {}。finish 用 {"next_test":"collect_evidence"}，'
                     '有依据可改为 preserve_accumulation、narrow_forward、check_update 或 check_collective。')
        return [tool("read_" + role, "读取已授权的数值摘要与调查进度。", {}),
                tool("submit_" + role, hint, fields, fields)]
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


def check_lead(view, answer):
    """Use the same submission validator for an in-process Lead tool call."""
    service = RoleServer("lead")
    service.dispatch("initialize", {"protocolVersion": VERSION, "_meta": {"graph-rsi/view": view}})
    service.call(dict(name="read_lead", arguments={}))
    return service.call(dict(name="submit_lead", arguments=answer))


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
