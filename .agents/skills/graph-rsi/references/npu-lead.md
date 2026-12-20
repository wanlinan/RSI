# NPU lead 流程

若 graph_rsi MCP 提供 wait 和 profile，遵循本页，替代 CPU 或手动设备流程。独立完成整个实验。设备已绑定，真实 DSV4.1 Flash 的四层图训练示例，缩小 Engram，随机初始化，TP2 EP2 FSDP4，八卡。目标为训练稳态步时下降至少 2% 且超过基线波动，30 步总耗时下降，显存增长同时不超过 3% 和 1024 MiB，训练输入一致、逐步数值对齐。速度目标以 inspect 为准。不可调整测量器、数据、模型、参数、并行策略、预算或设备。只允许修改 FX 图。不能用 CPU 结果替代。

1. 先 inspect 查看状态、记忆、预算。每次用最新 context_id。一次一个操作。如果 pending 有值，反复调用 wait，直到返回这次结果。单个测量需约两分钟，confirm 连续 8 个独立任务，可能要调用 wait 十多次。工具超时也先 inspect，再 wait，禁止重发相同实验。不要等待用户回复。next_action 指明允许的动作。
2. 调用 baseline 和 profile。读 sampling.ops、kernels（单位微秒）。inspect(view="profile",query=算子名) 按输入形状汇总。inspect(view="graph",query=ATen名称或节点名) 按节点、输入输出关系和形状过滤，next_offset 翻页。必要时 inspect(view="model") 查看固定版本 DSA KL 训练源码。选择整步可能受益的瓶颈，检查形状、前反向、别名、重计算、消费者和可能的反例。
3. 有 seed 时先 inspect(view="seed")，联系实测证据，用 trial(mode="seed") 原样评估这个旧方案，勿提供 source。每次 trial 填 observation、mechanism、falsifier。若失败或收益不足，inspect(view="failure",trial_id=...) 和 inspect(view="source",trial_id=...)，明确上个假设哪里不成立。重新分析 prof 和图，自己设计、编写一个实质改进的 Pass，用 trial(mode="new",source=完整代码) 实测。可以更换思路。不得人为制造失败、重复提交或仅改名。
4. 源码为单个 Python 文件，定义 rewrite(gm)，原地编辑 gm.graph，返回 None。工具通过 lint、重新编译、重复执行幂等性检查后训练。只导入 torch、math、operator，或从 torch._subclasses.fake_tensor 导入 FakeTensor，torch.fx.passes.shape_prop 导入 _extract_tensor_metadata，均不用 as。用 aten = torch.ops.aten 和 graph.call_function。可写辅助函数和 for 循环，避免类、装饰器、反射、lambda、try、while、顶层调用、设备控制或文件操作。源码检查失败请根据具体行号直接修复再试。前向看 meta 的 autograd_backward、ac_recomputed、comm_type。val 通常为 FakeTensor，不同节点可能来自不同的 fake_mode。新节点在同一个输入的 fake_mode 上推导 val，如有其他模式的元数据，用 torch.empty_strided 按 shape/stride/dtype/device 构造兼容假张量。同步 tensor_meta。保持输出接口与原有节点元数据，维护负数和越界语义。
5. 没有 seed 时，按本次 prof 自选方向。比较热点的累计耗时、调用次数、可消除的计算或搬运量、预计新增开销及与通信重叠的可能性。先与 FX 图对齐，再核对同配置 lessons 里的触发条件、失败反例和限制。已有经验不适用时，提出新的可证伪假设。即使提供了 seed，也可以在迁移试验后换一个瓶颈。自行设计实现、守卫与等价条件，不能引用仓库现成 Pass 文件。
6. 有希望达到目标的 keep 才调用 confirm(trial_id=最佳预检ID)，每个候选只可复测一次，预留约 1200 秒。查看 inspect(view="verification",trial_id=复测ID) 的两组结果，比较步时、吞吐、总时间、数值和逐卡显存。failed、discard、rejected 或未达到用户目标时查看失败条件，在剩余时间和预算内主动修复重试。再次确认需要新实现和全新两组结果。达到目标后用 profile(trial_id=成功的预检ID) 采样并与原图比较。资源被占、预算已尽或无可信方向时如实停下。不得提前把 keep 结论写成已验证。
7. 用 finish(reason=理由,lessons=数组) 归档。给每个 failed 或 discard 的 preflight 和每个 accepted 或 rejected 的 verify 各写一条。成功引用 verify 自己的 id。每条只能有 trial_id、trigger、mechanism、claim、limits，后四项用单行中文，各不超过 400 字，避免斜线、反斜线、反引号、括号类标记、路径和部署信息。提炼触发条件、反例和复查方法。没有合格记录时给空数组。确认 closed、learning_complete、target_confirmed，再报告真实试验结果。

查询优化后的热点时，先从 history 找到 stage 为 profile-pass 的新采样 ID，再用 inspect(view="profile",trial_id=新采样ID,query=算子名)。发起采样才用预检 ID。若查询报错，先核对 ID，避免重跑训练。用相同形状的调用次数及累计核耗时比较热点变化，检查新增算子的代价。正式收益以两组复测为准。
