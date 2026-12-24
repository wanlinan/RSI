"""Single-role, single-turn MCP service. No path, credential or experiment handle."""
from __future__ import annotations

import json
import sys

from graph_rsi.tools.instrument import STR, serve, tool

ROLES = ("optimizer", "reviewer", "lead")
FOCUSES = ("comm", "memory", "graph")
ACCURACY = ("inspect_mismatch", "query_trace", "run_locator", "save_accuracy_skill", "finish")
VERSION = "2025-06-18"
SOURCE_BYTES = 24 * 1024


def _choice(items):
    return dict(type="string", enum=list(items))


def device_catalog(role, view):
    """Provision one decision, never the credentialed device tools themselves."""
    from graph_rsi.experiment import profiling

    task = view.get("task")
    if role == "reviewer" and task == "review":
        fields = dict(comments=STR)
        hint = "只给出具体的代码检视意见，未发现问题时如实说明。最多 4 KiB。"
    elif role == "lead" and task == "steer":
        fields = dict(guidance=STR)
        hint = "根据全局目标和已有结果指出方向，必要时纠偏。最多 4 KiB。"
        if (view.get("review") or {}).get("comments"):
            fields["review_assessment"] = STR
            hint += "在 review_assessment 中简述检视意见对当前配方的价值、证据及优先级，限 4 KiB。无需裁决。"
    elif role != "optimizer":
        raise ValueError("角色与任务不匹配")
    elif task == "diagnose":
        fields = dict.fromkeys(profiling.NOTES, STR)
        hint = "归档对父版的实测发现、可验证的优化机会和风险。自行选择研究范围和取证方法。"
    elif task == "candidate":
        from graph_rsi.experiment import candidates
        fields = dict.fromkeys(candidates.FIELDS, STR)
        fields["recommendation"] = _choice(candidates.options(view["evidence"]))
        hint = "对照真实父版、无采样计时和共同卡步，指出反证、瓶颈转移与下一次验证。"
    elif task == "plan":
        fields = dict(developer=_choice(["optimizer", "stop"]), reason=STR, query=STR)
        hint = ("继续开发选 optimizer，query 用一个精确 FX 节点名定位上下文（最多100字符），"
                "reason 简述理由。停止选 stop，query 填无。")
        if view.get("overlap_goal"):
            fields["purpose"] = _choice(["improve", "probe"])
            if not view.get("autonomous"):
                fields["focus"] = _choice(FOCUSES)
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
                "证据充分时选 ready，requests 填 []。")
    elif task == "propose":
        fields = dict(action=_choice(["propose", "stop"]), kind=_choice([*view["kinds"], ""]),
                      **dict.fromkeys(profiling.PLAN, STR))
        hint = ("按 python_api 提交完整源码，最多24KiB。schedule 和 rewrite 使用幂等的 rewrite(gm)。"
                "direction 匹配 [a-z][a-z0-9_]{1,47}。report 为完整的多行优化说明。")
        if "runtime" in view["kinds"]:
            hint += "runtime 用顶层 targets = ('FX名', ...) 和 def kernel(...) 替换纯计算 ATen 节点，锚点须在其中。"
        if "hp_patch" in view["kinds"]:
            hint += "hp_patch 使用 python_api.hp_patch 中的 hp_edits 格式替换 HyperParallel 计算函数，锚点选受影响的计算节点。"
        if not view.get("combined_submission"):
            hint += "stop 只写 action 与 report，其余空串。"
        if view.get("autonomous"):
            hint += ("调用上游 Pass 时选 rewrite，阅读类定义及 run，在 report 引用已读类内行（文件名.py:行号）。"
                     "可按需查阅源码，复用或修改已有 RSI Pass。")
    elif task == "reflect":
        fields = dict.fromkeys(("trigger", "claim", "limits"), STR)
        hint = ("按实测区分局部与整步收益、精度或显存失败。记录适用边界及与其他改动互补或冲突的证据。"
                "超差时按回执说明最早异常的步、卡、指标及容差。每项中文不超过400字符，不含路径或代码。")
    else:
        raise ValueError("未知优化任务")
    return [tool("read_" + role, "读取本轮授权的 DSV4.1 证据。", {}),
            tool("submit_" + role, hint, fields, fields)]


def catalog(role, view):
    """All fields are required. Constrain decisions to this turn's available options."""
    if view.get("mode") == "npu":
        return device_catalog(role, view)
    if view.get("mode") != "accuracy" or role != "optimizer":
        raise ValueError("只有性能优化 Agent 可以调查精度")
    fields = dict(action=_choice(ACCURACY), payload=STR)
    hint = ('提交一项调查操作。payload 为单行 JSON 或受限的定位脚本。'
            'inspect_mismatch 用 {}，query_trace 用 {"offset":0}。'
            'run_locator 传 def score(row, events) 脚本或 {"skill":"名称"}，可疑行返回正分，正常行返回零。'
            'save_accuracy_skill 用 {}。finish 用 {"next_test":"collect_evidence"}，'
            '有依据可改为 preserve_accumulation、narrow_forward、check_update 或 check_collective。')
    return [tool("read_optimizer", "读取已授权的数值摘要与调查进度。", {}),
            tool("submit_optimizer", hint, fields, fields)]


def _validate(view, fields, args):
    """The persistent optimizer and isolated clients submit the same typed fields."""
    if not isinstance(args, dict) or set(args) != set(fields):
        raise ValueError
    for key, value in args.items():
        if key == "requests" and view.get("task") == "research":
            from graph_rsi.tools.research import query_batch
            if args.get("action") == "ready":
                if value != "[]":
                    raise ValueError
            else:
                query_batch(value)
            continue
        if "source" in fields and args.get("action") == "stop" and key not in ("action", "report"):
            if value != "":
                raise ValueError
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError
        if key == "report":
            if "\0" in value:
                raise ValueError
        elif key in ("comments", "guidance", "review_assessment"):
            if len(value.encode()) > 4096 or not value.replace("\n", "").replace("\r", "").isprintable():
                raise ValueError
        elif key == "source" or (key == "payload" and args.get("action") == "run_locator"):
            if "\0" in value or len(value.encode()) > (SOURCE_BYTES if key == "source" else 4096):
                raise ValueError
        elif (len(value) > 600 or not value.isprintable()
              or ("enum" in fields[key] and value not in fields[key]["enum"])):
            raise ValueError


def check_optimizer(view, answer):
    _validate(view, catalog("optimizer", view)[-1]["inputSchema"]["properties"], answer)
    return answer


class RoleServer:
    def __init__(self, role):
        if role not in ROLES:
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
            view = params["_meta"]["graph-rsi/view"]
            self.tools = catalog(self.role, view)
            self.view = view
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
        if params["name"] != expected["name"]:
            raise ValueError
        _validate(self.view, fields, args)
        self.index += 1
        return self.view if self.index == 1 else args


if __name__ == "__main__":
    serve(RoleServer(sys.argv[1]))
