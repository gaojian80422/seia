# Step 31: 分层 PC + 双模式推理 + 自适应 EXPAND

## 实现摘要

解决三个待解决问题（#21、#22、#23），完成 v2 核心 PC 架构的分层重构。

### 变更清单

| 文件 | 行数 | 变更 |
|------|------|------|
| src/pc_layer.py | ~60 | 新增：PCLayer 类 |
| src/genome.py | ~30 | 修改：build_generative_model → list[PCLayer] |
| src/config.py | ~10 | 修改：3 个新字段 |
| src/cell.py | ~150 | 重写：W→pc_layers |
| src/link.py | ~15 | 修改：新增 learn() |
| src/system.py | ~170 | 重写：双模式+Link+EXPAND |
| tests/* | ~300 | 11 新测试 + 适配 |

### 问题解决情况

| 问题 | 方案 | 验证 |
|------|------|------|
| #21 全局 autograd 学习 | PCLayer.learn() 纯 Hebbian ΔW=lr·ε·μᵀ | test_learn_no_autograd 通过 |
| #22 Link 未集成 | System.step() Phase 2C exchange + Phase 3 learn | test_link_exchange_in_step 通过 |
| #23 EXPAND 硬编码 | Z·σ 自适应 warmup | test_expand_after_warmup 通过 |

## 关键设计决策

1. **PCLayer 索引约定**: pc_layers[0] = 最高层（Cell.mu），pc_layers[-1] = 最底层（Cell.epsilon），与 spec 编号相反
2. **推理循环末尾刷新 ε**: infer() 循环后额外调用 compute_all_epsilons()，确保 epsilon 反映最新 mu
3. **mu 更新 detach()**: update_all_mus 中每次更新后 detach，防止计算图泄露
4. **移除冗余 self.links**: System 只保留 self.link_endpoints（含两端 Cell 引用），不再维护独立 links 列表

## MNIST 实验结果

**训练** (5 epoch × 1000 step)：
- Epoch 0: 36.3%, Epoch 1: 51.4%, Epoch 2: 53.1%, Epoch 3: 59.4%, Epoch 4: 61.1%
- Cell 数始终为 1（EXPAND warmup_min=30，5000 步内未触发）

**测试**: 60.5%（目标 ≥80%，未达标但有显著提升）

**对比 Step 30（重构前）**：
| 指标 | Step 30 (旧 W) | Step 31 (PCLayer) | 变化 |
|------|----------------|-------------------|------|
| 训练最高 | 65.8% | 61.1% | -4.7% |
| 测试 | 45.0% | 60.5% | **+15.5%** |
| 训练-测试 gap | 20.8% | 0.6% | **大幅缩小** |

**关键发现**：
1. **泛化能力大幅提升**：训练-测试 gap 从 20.8% 缩小到 0.6%，说明 PCLayer Hebbian 学习的正则化效果远好于全局 autograd
2. **训练曲线略低**：训练准确率从 65.8% 降到 61.1%，这是预期的 — Hebbian 学习比 autograd 更保守，但泛化更好
3. **容量仍是瓶颈**：单 Cell width=32 限制了表达能力，需要增大 width 或启用 EXPAND 生长

## 测试统计
- 新增：11 (PCLayer) + 5 (Cell 多层) + 2 (Link learn) + 6 (System 双模式/EXPAND) = 24
- 适配：原 71 → 70（合并部分重复测试）
- 总计：94 测试通过
