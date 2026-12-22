# 设计并验证一个新 Pass

先从 `context.json` 的 `graph.edges` 和 `graph.samples` 判断热点对应的局部结构。它们是第 0 卡原图的有限样本。检查上游 HyperParallel 编译器、分片和通信调度源码，以及 `graph_rsi/backends/npu/worker.py` 注入位置。记录成立条件、可能的反例和预期收益来源。视图节点减少并不保证设备执行时间下降。

1. 按 `graph_rsi/legacy/generated_passes/inverse_transpose.py` 的模式新增独立模块。在 `legacy/generated_passes/__init__.py` 静态导入并加入 `REGISTRY`，使用全新的唯一名称。模块顶层保持无 PyTorch 依赖。不要从日志或提案动态导入代码。
2. 声明 `OP` 为精确的 FX 重载名，`HOTSPOTS` 为小写且去下划线的采样算子名集合。`count(gm)` 只读扫描安全位置。`apply(gm, span, note)` 重新检查每个位置，最多改 `span` 处，每次调用一次 `note(node, other, **info)`，返回实际命中数。元信息保持可 JSON 序列化，避免保存张量或训练内容。`ProfilePass` 统一执行合法性检查和重编译。
3. 验证别名、原地写入、通信顺序、参数分片、重算和前反向阶段。无法确认形状、步长、设备、数据类型、共享关系或数值等价时跳过。已注册的模块会在本机进程中运行，审阅源代码后才执行。
4. 参照 `tests/test_generated_passes.py`，为新算法补真实 FX 正例、未命中反例、边界条件和不同输入下的输出与完整梯度测试。运行 `python -m unittest discover -s tests -v`，检查相关测试没有被跳过。转置示例还可用 `python -m graph_rsi cpu --example inverse_transpose --repeat 20 --out runs/cpu-transpose`。
5. 代码变化后在新目录重建基线。用 `agent-init --experience 旧目录 --out 新目录 --max-rounds 剩余轮数` 保留同模式文字经验。旧配置不会自动继承。按原 `context.json` 的 `limits` 重传显存双上限、最低降幅和时间预算，不得放宽。保留原有外部 `--prof`、离线 `--scenario` 或真机 `--repo`。用新上下文重新制定提案，核查各卡命中、精度、显存和复测。

普通模拟只有固定的图机会。`agent-init --scenario transpose` 使用真实 CPU 联合图验证转置改写，设备计时仍为合成。新算法需自建对应的 FX 测试图或在已授权的真实训练图上取得证据。
