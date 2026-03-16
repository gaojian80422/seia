# Step 34: 自演化验证 + Hebbian 学习根因诊断

## 实验 1：自演化管线验证

### 配置
- Phase 1: ShiftSequence(width=32) × 1000 步，obs=[current|next]=64 维
- Phase 2: Rule110(width=32) × 1000 步
- Seed: width=8, 单层 linear+tanh

### 结果

| Phase | 初始 err | 最终 err | Cells | Frozen | EXPAND | FREEZE | RECYCLE |
|-------|---------|---------|-------|--------|--------|--------|---------|
| ShiftSequence | 2.0643 | 2.0898 | 1 | 1 | 0 | 1 | 0 |
| Rule110 | 0.7992 | 1.0235 | 2 | 2 | 4 | 1 | 3 |

成功标准：S2(冻结) S3(EXPAND) S5(无崩溃) 通过，S1(误差下降) S4(Phase2误差下降) 失败。

### 自演化机制验证结论
- EXPAND ✅：Phase 2 触发 4 次
- FREEZE ✅：Phase 1 step=118, Phase 2 step=1127
- RECYCLE ✅：Phase 2 淘汰 3 个 Cell
- **学习效果 ❌**：误差几乎不降

## 实验 2：Hebbian 学习根因诊断

### 问题
单 Cell width=32 对同一固定信号重复 200 步，误差从 3.29 只降到 2.33，无法收敛到零。

### 诊断方法
逐一隔离变量：激活函数、学习率、推理步数、推理步长。

### 结果

| 变量 | 配置 | final_err | 结论 |
|------|------|-----------|------|
| **activation=none** | 无激活 | **0.0000** | **完美收敛** |
| activation=tanh | tanh 激活 | 1.3928 | 卡在饱和区 |
| tanh + [0,1]信号 | 信号在 tanh 可表达范围 | 0.0073 | 接近完美 |
| lr=0.001/0.01/0.1 | 不同学习率 | 全 1.3928 | 不是问题 |
| steps=5/20/50 | 不同推理步数 | 全 1.3928 | 不是问题 |
| alpha=0.01/0.1/0.5 | 不同推理步长 | 全 1.3928 | 不是问题 |

### 根因确认

**tanh 饱和是唯一根因**。Hebbian 学习本身有效（activation=none 时完美收敛）。tanh 输出范围 [-1,1]，无法表达超出此范围的值，误差永远无法归零。

### 影响范围
- SEED_GENOME 默认 activation="tanh"
- 所有数据源（randn、one-hot、Rule110 的 0/1 值）都受影响
- MNIST 之所以能到 84%，是因为像素已归一化到 [0,1]，恰好在 tanh 可表达范围内

### 待决策
1. 数据归一化策略：确保所有数据落在激活函数可表达范围内
2. 激活函数选择：none/relu/gelu 等无上界限制的替代
3. 让激活函数可演化（已在 Genome 变异中支持）
4. 是否需要在 spec 层面修改 SEED_GENOME 的默认激活
