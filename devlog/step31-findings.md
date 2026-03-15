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

## 测试统计
- 新增：11 (PCLayer) + 5 (Cell 多层) + 2 (Link learn) + 6 (System 双模式/EXPAND) = 24
- 适配：原 71 → 70（合并部分重复测试）
- 总计：94 测试通过
