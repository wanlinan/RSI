# 单次实验提案

写 UTF-8 JSON 文件，最多 16 KiB。以下内容演示如何根据未覆盖通信提出假设，请替换为实际证据和最新的 `context_id`。

```json
{
  "context_id": "从当前 context.json 原样复制",
  "parent": "baseline",
  "evidence": "模拟采样中未覆盖通信占 Stage 时间的 38%",
  "hypothesis": "提前启动梯度归约，让后续反向计算覆盖部分通信",
  "changes": {"fsdp_overlap_grad_reduce": true}
}
```

`parent` 可为 `baseline` 或已有的 `best`。可增加可选字段 `reflection` 说明如何根据上轮实测修正判断。三项文本各限 1 到 600 个可打印字符。省略的配置继承父方案。`rules` 整个列表替换，叠加时带上仍要保留的规则。

| changes 中的字段 | 可用值 |
| --- | --- |
| `fsdp_overlap_grad_reduce`、`fsdp_bucketing`、`fsdp_allgather_prefetch` | 布尔值 |
| `max_in_flight_gb` | 预取开启可选 0.25、0.0625、0.0，关闭时恢复 0.25 |
| `aclgraph_mode`、`aclgraph_min_capture_nodes` | `"static"` 可配 0 或 32，`"off"` 时用 0 |
| `rules` | 从 `suggested_rules` 选择或根据 `sites` 构造。仅用 `kind`、`op`、`span`，`chain` 还需要 `pattern`。不要复制 `count` |

例如，只有在图中找到对应机会时，才能提交下面的 `changes`。

```json
{"rules": [{"kind": "reuse", "op": "aten.index_select.default", "span": 10}]}
```

匹配范围 `span` 必须是 1 到 64 的整数。每个改写和开启的原生开关各算一项，最多四项，不重复同一变换或整套已测配置。提案不含脚本、模块路径、训练步数或验收参数。

初筛 `screen=ok` 表明指标有效。只有 `status=accepted` 才通过两组交错复测。`promoted=true` 表示两组复测中较小的步时降幅刷新了本实验的记录。`history` 显示最近 12 项，`state.json` 保留本实验的完整历史。
