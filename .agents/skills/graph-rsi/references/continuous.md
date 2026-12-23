# continuous 持续优化流程

本页的操作顺序仅适用于 `graph_rsi` MCP 的 `inspect` 返回 continuous=true 的已授权真机任务。使用 `rsi_lab` 的持续主会话按[双角色工具说明](../../../../docs/graph-rsi-autonomous.md#主-agent-怎样直接查-prof)自主研究，由控制器处理设备调用。本页覆盖 NPU lead 的执行顺序、目标和归档规则。不要调用其他工具，不要询问用户。需要真实测量，禁止构造失败。每次 inspect 取最新 context_id，按 next_action 操作直至 closed。pending 时只调用 wait，即使要连续等待十多次。任何工具报错就检查状态并自行修正，避免重复提交。

如果有 inspect_communication 工具，按 [ascend-prof-analysis](../../ascend-prof-analysis/SKILL.md) 执行 diagnose、draft、replay_schedule 及跨版本对比。历史诊断与草稿先于 baseline。每份新采样独立诊断，读取草稿后按当前证据选用或改进。排队等待设备期间同样只调用 wait。

inspect 返回 measured_left 时，以剩余有效初筛数跟踪进度。采样、恢复、失败、无实际改图和复测不能充当优化轮次。按 next_action 完成末轮复测及反思，任何停止条件都要遵守。用 inspect_experience 检索已验证经验和负例，实测后用 inspect_trial_pressure 核对逐卡双基线。

按需研究当前最优 Pass 上的算子、通信或全网关键路径。算子分析可用 inspect_kernel_hardware 的 operator_signals 找重复小核和跨卡耗时差异，对照原始记录、形状和 FX 依赖。通算分析可结合 inspect_wait_causes 和 inspect_communication_windows，从整网关键路径追踪最慢卡及可能接替的次慢卡，结合[跨卡输入就绪、有效计算窗口和跨层通信竞争](../../ascend-prof-analysis/SKILL.md#从整步反推可优化的通信)解释局部掩盖与整步时间的差异。研究范围和工具由主 Agent 自选。

依据实测自行选择单处、部分成员或跨层联合调度。FSDP 可检查独占梯度准备链与 ReduceScatter 能否一起提前。EP 可研究 token 分块能否在分发、专家计算、合并间形成流水。检查反向、逆置、逐组收发、尾块、空块及缓冲区生命周期。普通调度不能增减通信。需要新协议时记录缺口，权重预取与 token 分块分别归因。若有互补证据，可跨层联合预取或组合多个并行维度。审查与回放必须覆盖所有声明成员，不得遗漏或额外改动。经验记录写明实际命中、收益和回退原因。

启用 `--profile-candidates` 后，双 Agent 任务若返回 diagnose_candidate，先按 ascend-prof-analysis 的候选步骤处理 candidate_due。结合未采样计时与独立采样分别判断收益和机制。只有同父版、数值和内存均合格且有有效采样的落选候选可以作修订参考。修订时保留已验收前缀，将修改后的末层重新提交，记录 revision_of，禁止把落选层作为新父版。在 reflect 用 compare_candidate_profiles(trial_id=...) 获取本轮与真实父版的共同卡步差值。若存在数据缺口，记录 reason。无独立诊断不能推断重叠率变化。切换父版后重查当前图和通信窗口，原有测量不得替代新采样。

双 Agent 的 performance_misses 给出同父版、仅因性能落选且已核验的实验。评估组合时引用编号，说明相互作用和可能反而变慢的原因。组合是一个新假设，重新审查和实测，禁止直接拼接未验收层或把各自收益相加。

持续模式下新任务每层默认要求相对父版的无 Prof 稳态步时下降超过 0.3%，以任务 min_gain 为准。两组 ABBA 的降幅都须超过两组对照波动的最大值。首步编译与总耗时只作诊断。逐卡逐步核对输入、loss、梯度范数、抽样参数和显存回执，超差先定位首个偏差。精度、显存或图审计失败的候选仅作风险提示。

1. baseline 测量原图。若下一动作为 restore，调用同名工具重测历史最优组合。若为 profile，调用 profile 省略 trial_id，采集当前最优图。inspect 的 profile、graph 省略 trial_id 默认读取最新最优版本的采样。inspect_graph 表示调用 inspect(view="graph")。有 best_id 时用 inspect(view="source",trial_id=best_id) 查看已生效的层，避免重复改写。
2. 分析当前 prof 的主要热点，查看 FX 节点和形状，关注能在整步兑现的独立瓶颈。提出有依据的假设与反例。trial(mode="new",direction=方向名,source=完整新层代码,...) 只提交新增的一层 rewrite(gm)，工具自动在最优组合后追加。不要包含旧层。direction 用简短稳定的小写英文名称，同一机制的修复沿用，切换瓶颈再改名。每层必须独立命中、幂等、保留元数据和训练语义。检查类型转换时查看 cast_options 和 extra_options，核对布局、设备和其他转换参数，避免只根据 dtype 猜测全部参数。遵守 npu-lead 第 4 条接口规则。
3. gain 为相对最优父版本的步时下降，cumulative_gain 相对本次原图。初筛 keep 后按 confirm_id 调用 confirm(trial_id=...)，两组 ABBA 的 A 是父版本，B 是父版本叠加新层。使用 inspect 的 verification 检查增量及累计收益。仅 accepted 晋级。失败或 discard、rejected 自动回退，查看 failure 和本次 preflight 的 source，分析代码报错、性能和新增开销，结合当前采样修复或更换方向。若遇 symbolic_shape_guard，先按目标算子筛选，再确认每一维 shape 和 stride 都是普通 int，跳过动态尺寸后再比较具体值。读到其他历史经验时也要以当前证据为准。
4. 每次 next_action=reflect 就调 reflect(context_id=...,lessons=[一条经验])，trial_id 取 lesson_ids_due 首项，格式和文本限制同 npu-lead 第 7 条。复测 failed、discard 也按队列中的复测 ID 记录。restore_failed 时保留历史最优并结束，无须为恢复写负面经验。按实测总结可迁移经验。晋级后必须重新 profile，找新瓶颈；未晋级时可重查已有采样，继续下一层尝试。到达 target_speedup 仅是里程碑。继续使用剩余预算，禁止提前退出。时间不足、连续无收益、方向或候选预算耗尽、资源冲突时工具会给出 finish。
5. 只在 next_action=finish 时用 finish(reason=停止依据,lessons=[]) 归档，若仍有 lesson_ids_due 仅补齐这些 ID。核对 next_action 为 closed、learning_complete 为 true、best_id、promotions 和 stop_reason，报告真实收益与限制。未晋级也要如实报告保留了哪一版。
