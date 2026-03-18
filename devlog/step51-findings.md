# Step 51: 粒子 vs MLP — Fashion-MNIST 3000 epochs

## 核心发现

**粒子方案在 Fashion-MNIST 上再次超越 4x 参数量的 MLP。**

| 模型 | 参数量 | 准确率 | 时间 |
|------|--------|--------|------|
| learnable-spatial | 3,266 | **84.9%** | 163min |
| mlp-matched | 3,210 | 79.2% | 28min |
| mlp-reference | 13,002 | 84.1% | 28min |

## 与 MNIST 对比

| 数据集 | 粒子 | MLP-ref | 差值 | 粒子 vs MLP-matched |
|--------|------|---------|------|-------------------|
| MNIST | 94.7% | 94.5% | +0.2% | +10.3% |
| Fashion-MNIST | 84.9% | 84.1% | **+0.8%** | +5.7% |

Fashion-MNIST 更难，但粒子超越 MLP-ref 的幅度反而更大（+0.8% vs +0.2%）。

## 收敛行为
- 粒子在 epoch ~1500 追平 MLP-reference，3000 epoch 超越
- MLP-matched 在 epoch ~100 收敛（79.2%），之后几乎不动
- MLP-reference 在 epoch ~50 就达到 ~85%，之后缓慢下降到 84.1%（轻微过拟合）
- 粒子 3000 epoch 时仍有微升趋势

## 意义
- 粒子的参数效率优势不局限于 MNIST，在更复杂的图像分类上同样成立
- 空间局部性假设对衣物图像依然有效（衣物纹理仍有空间结构）
- 收敛慢的代价一致存在

## 实验配置
N=32, d=21, r_p=0.15, r_c=0.3, 3000 epochs, seed=42, lr=0.001
