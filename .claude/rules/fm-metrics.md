# FM（功勋值）度量规则

## 核心公式（详见 spec §9.1）
FM_i = ΔPredictionAccuracy_i / E_i（焦耳）

## 能量代理（Phase 1）
E_i ≈ w_c × (param_count × activation_count) + w_b × data_transferred + w_l × depth

- Phase 1 单节点无 Tile，带宽和延迟项为零
- FM 退化为：ΔAccuracy / (params × activations)

## 贡献回溯分配（详见 spec §9.4）
- 衰减系数 γ 沿连接链回溯：母体得 γ × 子代贡献，祖母得 γ² × ...
- 初始 γ = 0.3，γ 本身可训练
- 注意：此 γ 是贡献衰减系数，非能量权重

## FM 用途速查
| 用途 | 条件 |
|------|------|
| 分裂资格 | FM 余额 > C_spawn |
| 冬眠/剪枝 | FM 持续为负 |
| 挑战触发 | 冻结节点预测误差持续偏高 |
| 专利估值 | 该算子在全集群带来的 FM 提升总量 |

## 关键约束
- FM 不完备：仲裁/路由等间接贡献节点获得间接 FM 信用
- 原创性追踪：贡献的新算子占比，防止纯寄生策略
