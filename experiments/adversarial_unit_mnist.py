"""
对抗预测编码最小单元 - MNIST 验证实验

最小单元结构:
  输入 x ∈ ℝ^d
  ├→ h⁺ = W⁺·x + b⁺  (正向层, 梯度下降 min L)
  ├→ h⁻ = W⁻·x + b⁻  (负向层, 梯度上升 max L, 谱归一化)
  ├→ z = σ([h⁺; h⁻])  (拼接后 GELU 激活)
  └→ output = W_proj·z (线性投影, 梯度下降 min L)

验证策略:
  1) 单层验证: 一个对抗单元直接做分类, 证明对抗机制本身有效
  2) 堆叠验证: 多层堆叠, 每层有局部分类头提供训练信号
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.nn.utils import spectral_norm
import time


class AdversarialUnit(nn.Module):
    """对抗预测编码最小单元"""

    def __init__(self, d_in: int, k: int):
        super().__init__()
        self.k = k
        self.W_pos = nn.Linear(d_in, k)
        self.W_neg = spectral_norm(nn.Linear(d_in, k))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_pos = self.W_pos(x)
        h_neg = self.W_neg(x)
        z = self.act(torch.cat([h_pos, h_neg], dim=-1))
        return z  # ∈ ℝ^2k


def adversarial_local_step(
    unit: AdversarialUnit,
    proj: nn.Linear,
    x: torch.Tensor,
    target: torch.Tensor,
    lr_pos: float,
    lr_neg: float,
) -> float:
    """
    单个对抗单元的完整局部训练步:
    - W⁺ + W_proj: 梯度下降 (min L)
    - W⁻: 梯度上升 (max L)
    """
    z = unit(x)
    output = proj(z)
    loss = F.mse_loss(output, target)

    # 手动清零并计算梯度
    for p in list(unit.parameters()) + list(proj.parameters()):
        if p.grad is not None:
            p.grad = None
    loss.backward()

    with torch.no_grad():
        # W⁺: 梯度下降
        for p in unit.W_pos.parameters():
            if p.grad is not None:
                p.data -= lr_pos * p.grad

        # W⁻: 梯度上升 — 对抗!
        for name, p in unit.W_neg.named_parameters():
            if p.grad is not None:
                p.data += lr_neg * p.grad

        # W_proj: 梯度下降
        for p in proj.parameters():
            if p.grad is not None:
                p.data -= lr_pos * p.grad

    return loss.item()


# ============================================================
# 实验 1: 单层对抗单元 vs 单层普通网络 (对照组)
# ============================================================

def run_single_layer_experiment(device, train_loader, test_loader):
    print("\n" + "=" * 60)
    print("实验 1: 单层对抗单元 vs 普通单层 (对照组)")
    print("=" * 60)

    k = 128
    d_in, d_out = 784, 10
    lr_pos = 3e-3
    lr_neg = lr_pos * 0.3
    n_epochs = 15

    # --- 对抗单元 ---
    unit = AdversarialUnit(d_in, k).to(device)
    proj = nn.Linear(2 * k, d_out).to(device)

    # --- 普通对照: 相同参数量的单层网络 (无对抗, 全部 min L) ---
    unit_ctrl = AdversarialUnit(d_in, k).to(device)
    proj_ctrl = nn.Linear(2 * k, d_out).to(device)

    param_adv = sum(p.numel() for p in list(unit.parameters()) + list(proj.parameters()))
    print(f"参数量: {param_adv:,} (对抗 & 对照相同)")
    print(f"学习率: 正向={lr_pos}, 负向={lr_neg}")
    print()

    for epoch in range(n_epochs):
        t0 = time.time()
        loss_adv_sum = loss_ctrl_sum = 0
        n = 0

        for images, labels in train_loader:
            x = images.view(images.size(0), -1).to(device)
            target = F.one_hot(labels, 10).float().to(device)

            # 对抗训练
            loss_adv_sum += adversarial_local_step(
                unit, proj, x, target, lr_pos, lr_neg
            )
            # 对照: 全部梯度下降 (lr_neg 改为负号 → 也是下降)
            loss_ctrl_sum += adversarial_local_step(
                unit_ctrl, proj_ctrl, x, target, lr_pos, -lr_pos
            )
            n += 1

        # 评估
        acc_adv = evaluate_unit(unit, proj, test_loader, device)
        acc_ctrl = evaluate_unit(unit_ctrl, proj_ctrl, test_loader, device)
        elapsed = time.time() - t0
        print(f"Epoch {epoch+1:2d}/{n_epochs} | "
              f"对抗: loss={loss_adv_sum/n:.4f} acc={acc_adv:.2%} | "
              f"对照: loss={loss_ctrl_sum/n:.4f} acc={acc_ctrl:.2%} | "
              f"{elapsed:.1f}s")

    return acc_adv, acc_ctrl


def evaluate_unit(unit, proj, loader, device):
    correct = total = 0
    unit.eval()
    proj.eval()
    with torch.no_grad():
        for images, labels in loader:
            x = images.view(images.size(0), -1).to(device)
            z = unit(x)
            pred = proj(z).argmax(dim=1)
            correct += (pred == labels.to(device)).sum().item()
            total += labels.size(0)
    unit.train()
    proj.train()
    return correct / total


# ============================================================
# 实验 2: 三层堆叠, 每层有局部分类头
# ============================================================

def run_stacked_experiment(device, train_loader, test_loader):
    print("\n" + "=" * 60)
    print("实验 2: 三层堆叠对抗单元 (每层局部训练)")
    print("=" * 60)

    ks = [128, 64, 32]
    d_ins = [784, 256, 128]  # 2*k_prev
    d_out = 10
    lr_pos = 3e-3
    lr_neg = lr_pos * 0.3
    n_epochs = 15

    units = []
    projs = []
    for i, (d_in, k) in enumerate(zip(d_ins, ks)):
        units.append(AdversarialUnit(d_in, k).to(device))
        projs.append(nn.Linear(2 * k, d_out).to(device))

    total_params = sum(
        sum(p.numel() for p in list(u.parameters()) + list(pr.parameters()))
        for u, pr in zip(units, projs)
    )
    print(f"结构: {' → '.join(f'{d}→k={k}→{2*k}' for d, k in zip(d_ins, ks))}")
    print(f"总参数量: {total_params:,}")
    print()

    for epoch in range(n_epochs):
        t0 = time.time()
        losses = [0.0] * len(units)
        n = 0

        for images, labels in train_loader:
            x = images.view(images.size(0), -1).to(device)
            target = F.one_hot(labels, 10).float().to(device)

            h = x
            for i, (unit, proj) in enumerate(zip(units, projs)):
                h_detached = h.detach()
                losses[i] += adversarial_local_step(
                    unit, proj, h_detached, target, lr_pos, lr_neg
                )
                with torch.no_grad():
                    h = unit(h_detached)
            n += 1

        # 逐层评估
        accs = []
        for depth in range(len(units)):
            acc = evaluate_stacked(units[:depth+1], projs[depth], test_loader, device)
            accs.append(acc)
        elapsed = time.time() - t0

        loss_str = " | ".join(f"L{i}={l/n:.4f}" for i, l in enumerate(losses))
        acc_str = " | ".join(f"层{i}={a:.2%}" for i, a in enumerate(accs))
        print(f"Epoch {epoch+1:2d}/{n_epochs} | {loss_str} | {acc_str} | {elapsed:.1f}s")

    return accs


def evaluate_stacked(units, final_proj, loader, device):
    correct = total = 0
    for u in units:
        u.eval()
    final_proj.eval()
    with torch.no_grad():
        for images, labels in loader:
            h = images.view(images.size(0), -1).to(device)
            for u in units:
                h = u(h)
            pred = final_proj(h).argmax(dim=1)
            correct += (pred == labels.to(device)).sum().item()
            total += labels.size(0)
    for u in units:
        u.train()
    final_proj.train()
    return correct / total


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_set = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_set = datasets.MNIST('./data', train=False, transform=transform)
    train_loader = DataLoader(train_set, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)

    # 实验 1: 单层对抗 vs 对照
    acc_adv, acc_ctrl = run_single_layer_experiment(device, train_loader, test_loader)

    # 实验 2: 三层堆叠
    stacked_accs = run_stacked_experiment(device, train_loader, test_loader)

    # 汇总
    print("\n" + "=" * 60)
    print("汇总")
    print("=" * 60)
    print(f"单层对抗单元:   {acc_adv:.2%}")
    print(f"单层对照(无对抗): {acc_ctrl:.2%}")
    delta = acc_adv - acc_ctrl
    print(f"对抗效果差异:   {delta:+.2%} ({'对抗更好' if delta > 0 else '对照更好' if delta < 0 else '持平'})")
    print()
    for i, a in enumerate(stacked_accs):
        print(f"堆叠层{i} 准确率: {a:.2%}")
    print("=" * 60)

    if acc_adv > 0.90:
        print("✓ 验证通过: 对抗单元在 MNIST 上 >90%")
    elif acc_adv > 0.70:
        print("△ 部分验证: 机制有效, 需调优")
    else:
        print("✗ 需进一步调查")


if __name__ == '__main__':
    main()
