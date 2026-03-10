# 方法论与哲学洞见

> 精炼汇总。每条洞见的完整内容（实验证据、提炼、指导意义、追加修正）见 `methodology/` 对应文件。

---

## 洞见索引

1. **最小化原则**：简单优先，复杂涌现。参数越少收敛越快，通用性本身是最大优势。
   → principles §1 — 强化验证 | 状态：多次验证 | [`01-minimality.md`](methodology/01-minimality.md)

2. **约束即驱动力**：物理限制推动结构涌现。PI 压缩效率由数据信息结构决定，非线性 ≠ 高信息密度。WTA 专化可消解 PI 瓶颈。
   → principles §8 — 强化验证 | 状态：多次验证+预判修正 | [`02-constraint-as-driver.md`](methodology/02-constraint-as-driver.md)

3. **信息流方向决定一切**：预测误差是"惊奇信号"，方向决定信息共享语义。三重角色（学习/生长/路由）全部验证。
   → principles §2 深化 | 状态：多次验证 | [`03-information-flow.md`](methodology/03-information-flow.md)

4. **理论上限意识**：先算天花板，再判实验。数据信息熵而非维度数才是压缩效率的真正天花板。
   → principles 附录 A | 状态：多次验证 | [`04-theoretical-ceiling.md`](methodology/04-theoretical-ceiling.md)

5. **渐变优于突变**：漂移是更好的适应触发。有效漂移需规则改变 + 数据处于敏感区域。
   → principles §3+§7 — 强化验证 | 状态：多次验证+边界条件修正 | [`05-drift-over-mutation.md`](methodology/05-drift-over-mutation.md)

6. **知识继承 >> 从零开始**：克隆+变异（μ=0.1）在五个独立场景跨四域均有效。适应速度与漂移幅度成反比。
   → principles §1 持续演化律 | 状态：多次验证 | [`06-knowledge-inheritance.md`](methodology/06-knowledge-inheritance.md)

7. **参数不是通用常数**：阈值必须随任务校准。MSE 量级由数据值域和预测难度共同决定，信号幅度不平衡需权重校准。
   → 经验规则 | 状态：多次验证 | [`07-threshold-calibration.md`](methodology/07-threshold-calibration.md)

8. **在线学习的固有特性**：波动不是 bug。FM 行为强烈依赖数据特性，混沌数据需补充性指标。
   → principles §4 FM 不完备性 | 状态：多次验证 | [`08-online-learning-fluctuation.md`](methodology/08-online-learning-fluctuation.md)

9. **任务由数据流定义，不由架构定义**：核心模块连续十八次零功能损失验证（含分形重设计）。新机制作为独立模块通过组合接入。
   → principles §2 — 完整验证 | 状态：稳定模式 | [`09-task-defined-by-data.md`](methodology/09-task-defined-by-data.md)

10. **环境的时间特性决定数据管理策略**：趋稳态数据需主动环境刷新，训练早期/后期可能需不同 reset 策略。
    → principles §6 数据与能力同步 | 状态：多次验证 | [`10-environment-time.md`](methodology/10-environment-time.md)

11. **可学习参数是自我修正的安全网**：不确定的新组件用可学习系数连接，多层安全网（初始化→观察→FM→rollback）。梯度隔离下退化为固定超参。
    → principles §1 | 状态：多次验证+边界条件 | [`11-learnable-safety-net.md`](methodology/11-learnable-safety-net.md)

12. **触发条件必须匹配数据动力学**：平台检测隐含"模型会触顶"假设，数据简单时假设不成立。
    → principles 附录 A | 状态：初步 | [`12-trigger-match-dynamics.md`](methodology/12-trigger-match-dynamics.md)

13. **安全扩展-观察-修剪**：结构探索的闭环模式。过度生成→观察实际贡献→修剪低活跃，类似突触修剪。
    → principles §3 活跃度淘汰 | 状态：初步 | [`13-expand-observe-prune.md`](methodology/13-expand-observe-prune.md)

14. **表示空间是训练路径的函数**：PI 编码方向由训练路径决定，跨源余弦相似度无意义。算子库核心价值是"时间胶囊"。
    → principles §5 | 状态：多次验证 | [`14-representation-path-dependent.md`](methodology/14-representation-path-dependent.md)

15. **训练/推理分布对齐**：掩码配置决定学习目标。训练输入不应包含目标答案，否则系统必走捷径。
    → principles §2 深化 | 状态：初步 | [`15-training-inference-mask.md`](methodology/15-training-inference-mask.md)

16. **在线序列学习的遗忘/学习平衡**：block_size ≈ 类数量，配合低 lr。统计模式与确定性规则数据有根本区别。
    → principles §1 持续演化律 | 状态：初步 | [`16-forgetting-learning-balance.md`](methodology/16-forgetting-learning-balance.md)

17. **结构加深的价值取决于信息瓶颈位置**：宽度不足加宽，深度不足加深，不能错位。有损压缩冻结后下游无法恢复丢失信息。
    → principles §8 | 状态：初步 | [`17-depth-vs-bottleneck.md`](methodology/17-depth-vs-bottleneck.md)

18. **跨节点比较必须在数据空间进行**：感知误差同视野可比（77.6%），跨视野失效。对称配置简单平均最优，非对称待验证。
    → principles §8 | 状态：多次验证+边界条件+修正 | [`18-comparison-in-data-space.md`](methodology/18-comparison-in-data-space.md)

19. **Lateral 通信有效性取决于空间相关性**：时空连续数据有效，独立 patch 静态分类无效。增益 ∝ 边界缺失严重度 × 修正边际价值。
    → spec §5.2.1 | 状态：多次验证 | [`19-lateral-spatial-correlation.md`](methodology/19-lateral-spatial-correlation.md)

20. **局部学习 = 梯度图不跨节点连通**：每节点独立 backward，跨节点只允许 detach 值传递。梯度边界 = 硬件物理边界。
    → principles §2 + spec §2.1 | 状态：初步 | [`20-local-learning-gradient-isolation.md`](methodology/20-local-learning-gradient-isolation.md)

21. **WTA 生长的信息多样性前提**：生长取决于 PI 方差的相对波动率而非绝对值。同质数据零分裂是正确行为。
    → principles §1 | 状态：多次验证+修正 | [`21-wta-info-diversity.md`](methodology/21-wta-info-diversity.md)

22. **机制可组合性 = 无害旁路**：梯度隔离确保不同机制互不干扰。先预装，后由数据选择激活。
    → principles §1 | 状态：多次验证 | [`22-composable-harmless-bypass.md`](methodology/22-composable-harmless-bypass.md)

23. **WTA 专化转移瓶颈位置**：集体智慧消解 PI 瓶颈，增加 PI 宽度边际收益趋零。对称配置简单平均已最优。
    → principles §1 | 状态：多次验证 | [`23-wta-bottleneck-shift.md`](methodology/23-wta-bottleneck-shift.md)

24. **对称配置下加权聚合必然退化或等效**：信息源质量近似时，任何置信度加权都引入噪声。归一化不能拯救不相关的度量。
    → principles §1 | 状态：初步 | [`24-symmetric-aggregation.md`](methodology/24-symmetric-aggregation.md)

25. **Patch 信息量是分类准确率的真正瓶颈**：降低 PI 压缩率不等于提升准确率。当 Patch 太小（7×7 vs 14×14），判别信息不足使瓶颈从 PI 转移到输入端。网格粒度必须匹配数据空间相关距离。
    → spec §14.6 | 状态：初步 | [`25-patch-information-bottleneck.md`](methodology/25-patch-information-bottleneck.md)

26. **分形自相似性是架构简化的核心杠杆**：系统在多尺度重复同一模式时，代码应在一处实现并复用。自治优于委托（Cell 管理自己的生命周期），统一优于区分（Link 不区分横向/纵向）。14→6 文件，源码 -78%，参数 -60%，MNIST 82.9%（+0.7%）零精度损失。
    → principles §1+§8 | 状态：多次验证 | [`26-fractal-self-similarity.md`](methodology/26-fractal-self-similarity.md)

---

## 关联文档

- **跨洞见逻辑链**（16 条）：[`methodology/chains.md`](methodology/chains.md)
- **核心假设验证进度**：[`methodology/hypotheses.md`](methodology/hypotheses.md)

---

*最后更新: Step 21 分形架构端到端验证完成 (2026-03-10)*
*下次触发: 下一个 Step 完成后，或发现与上述洞见矛盾的新证据时*
