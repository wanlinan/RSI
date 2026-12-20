# continuous 持续优化流程

仅用于 inspect 返回 continuous=true 的已授权真机任务。本页覆盖 NPU lead 的执行顺序、目标和归档规则。不要调用其他工具，不要询问用户。需要真实测量，禁止构造失败。每次 inspect 取最新 context_id，按 next_action 操作直至 closed。pending 时只调用 wait，即使要连续等待十多次。任何工具报错就检查状态并自行修正，避免重复提交。

如果有 inspect_communication 工具，按 [ascend-prof-analysis](../../ascend-prof-analysis/SKILL.md) 执行 diagnose、draft、replay_schedule 及跨版本对比。历史诊断与草稿先于 baseline。每份新采样独立诊断，读取草稿后按当前证据选用或改进。排队等待设备期间同样只调用 wait。

1. baseline 测量原图。若下一动作为 restore，调用同名工具重测历史最优组合。若为 profile，调用 profile 省略 trial_id，采集当前最优图。inspect 的 profile、graph 省略 trial_id 默认读取最新最优版本的采样。inspect_graph 表示调用 inspect(view="graph")。有 best_id 时用 inspect(view="source",trial_id=best_id) 查看已生效的层，避免重复改写。
2. 分析当前 prof 的主要热点，查看 FX 节点和形状，关注能在整步兑现的独立瓶颈。提出有依据的假设与反例。trial(mode="new",direction=方向名,source=完整新层代码,...) 只提交新增的一层 rewrite(gm)，工具自动在最优组合后追加。不要包含旧层。direction 用简短稳定的小写英文名称，同一机制的修复沿用，切换瓶颈再改名。每层必须独立命中、幂等、保留元数据和训练语义。检查类型转换时查看 cast_options 和 extra_options，核对布局、设备和其他转换参数，避免只根据 dtype 猜测全部参数。遵守 npu-lead 第 4 条接口规则。
3. gain 为相对最优父版本的步时下降，cumulative_gain 相对本次原图。初筛 keep 后按 confirm_id 调用 confirm(trial_id=...)，两组 ABBA 的 A 是父版本，B 是父版本叠加新层。使用 inspect 的 verification 检查增量及累计收益。仅 accepted 晋级。失败或 discard、rejected 自动回退，查看 failure 和本次 preflight 的 source，分析代码报错、性能和新增开销，结合当前采样修复或更换方向。若遇 symbolic_shape_guard，先按目标算子筛选，再确认每一维 shape 和 stride 都是普通 int，跳过动态尺寸后再比较具体值。读到其他历史经验时也要以当前证据为准。
4. 每次 next_action=reflect 就调 reflect(context_id=...,lessons=[一条经验])，trial_id 取 lesson_ids_due 首项，格式和文本限制同 npu-lead 第 7 条。复测 failed、discard 也按队列中的复测 ID 记录。restore_failed 时保留历史最优并结束，无须为恢复写负面经验。按实测总结可迁移经验。晋级后必须重新 profile，找新瓶颈；未晋级时可重查已有采样，继续下一层尝试。到达 target_speedup 仅是里程碑。继续使用剩余预算，禁止提前退出。时间不足、连续无收益、方向或候选预算耗尽、资源冲突时工具会给出 finish。
5. 只在 next_action=finish 时用 finish(reason=停止依据,lessons=[]) 归档，若仍有 lesson_ids_due 仅补齐这些 ID。核对 next_action 为 closed、learning_complete 为 true、best_id、promotions 和 stop_reason，报告真实收益与限制。未晋级也要如实报告保留了哪一版。
