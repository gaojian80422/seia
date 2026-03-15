"""
对抗预测编码最小单元 - MNIST / Fashion-MNIST 验证实验

最小单元结构:
  输入 x ∈ ℝ^d
  ├→ h⁺ = W⁺·x + b⁺  (正向层, 梯度下降 min L)
  ├→ h⁻ = W⁻·x + b⁻  (负向层, 梯度上升 max L, 谱归一化)
  ├→ z = σ([h⁺; h⁻])  (拼接后 GELU 激活)
  └→ output = W_proj·z (线性投影, 梯度下降 min L)

用法:
  训练 MNIST:         python adversarial_unit_mnist.py --mode train --checkpoint checkpoints/exp1
  训练 Fashion-MNIST: python adversarial_unit_mnist.py --mode train --dataset fashion-mnist --target-acc 0.85 --checkpoint checkpoints/fashion_exp1
  鲁棒性测试:         python adversarial_unit_mnist.py --mode robustness --checkpoint checkpoints/exp1 --noise gaussian
  对抗攻击:           python adversarial_unit_mnist.py --mode robustness --checkpoint checkpoints/exp1 --noise adversarial
"""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.nn.utils import spectral_norm
import torchattacks


# ============================================================
# 数据集配置
# ============================================================

DATASET_CONFIG = {
    'mnist': {
        'class': datasets.MNIST,
        'name': 'MNIST',
        'default_target_acc': 0.93,
        'normalize': (0.1307, 0.3081),
    },
    'fashion-mnist': {
        'class': datasets.FashionMNIST,
        'name': 'Fashion-MNIST',
        'default_target_acc': 0.85,
        'normalize': (0.2860, 0.3530),
    },
}


def get_data_loaders(dataset_key, batch_size_train=256, batch_size_test=1000):
    """根据数据集名称返回 train/test DataLoader"""
    cfg = DATASET_CONFIG[dataset_key]
    mean, std = cfg['normalize']
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,))
    ])
    train_set = cfg['class']('./data', train=True, download=True, transform=transform)
    test_set = cfg['class']('./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size_train, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size_test)
    return train_loader, test_loader


def get_test_loader(dataset_key, batch_size=1000):
    """根据数据集名称返回 test DataLoader"""
    cfg = DATASET_CONFIG[dataset_key]
    mean, std = cfg['normalize']
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,))
    ])
    test_set = cfg['class']('./data', train=False, download=True, transform=transform)
    return DataLoader(test_set, batch_size=batch_size)


# ============================================================
# 模型定义
# ============================================================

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

    for p in list(unit.parameters()) + list(proj.parameters()):
        if p.grad is not None:
            p.grad = None
    loss.backward()

    with torch.no_grad():
        for p in unit.W_pos.parameters():
            if p.grad is not None:
                p.data -= lr_pos * p.grad

        for name, p in unit.W_neg.named_parameters():
            if p.grad is not None:
                p.data += lr_neg * p.grad

        for p in proj.parameters():
            if p.grad is not None:
                p.data -= lr_pos * p.grad

    return loss.item()


def evaluate_unit(unit, proj, loader, device):
    """评估模型在给定数据加载器上的准确率"""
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


def evaluate_unit_noisy(unit, proj, loader, device, sigma):
    """在加了高斯噪声的测试集上评估准确率"""
    correct = total = 0
    unit.eval()
    proj.eval()
    with torch.no_grad():
        for images, labels in loader:
            x = images.view(images.size(0), -1).to(device)
            if sigma > 0:
                noise = torch.randn_like(x) * sigma
                x = x + noise
            z = unit(x)
            pred = proj(z).argmax(dim=1)
            correct += (pred == labels.to(device)).sum().item()
            total += labels.size(0)
    unit.train()
    proj.train()
    return correct / total


def evaluate_unit_occluded(unit, proj, loader, device, occlusion_ratio):
    """在随机遮挡测试集上评估准确率。遮挡区域置零。"""
    correct = total = 0
    unit.eval()
    proj.eval()
    with torch.no_grad():
        for images, labels in loader:
            x = images.view(images.size(0), -1).to(device)
            if occlusion_ratio > 0:
                # 每张图独立随机选择遮挡像素
                mask = torch.rand_like(x) < occlusion_ratio
                x = x.masked_fill(mask, 0.0)
            z = unit(x)
            pred = proj(z).argmax(dim=1)
            correct += (pred == labels.to(device)).sum().item()
            total += labels.size(0)
    unit.train()
    proj.train()
    return correct / total


class WrappedClassifier(nn.Module):
    """将 unit + proj 包装为标准分类器，供 torchattacks 使用。
    输入: [B, 1, 28, 28] 图片, 输出: [B, 10] logits"""

    def __init__(self, unit, proj):
        super().__init__()
        self.unit = unit
        self.proj = proj

    def forward(self, x):
        flat = x.view(x.size(0), -1)
        z = self.unit(flat)
        return self.proj(z)


def evaluate_under_attack(model, attack, loader, device):
    """在对抗攻击下评估准确率"""
    correct = total = 0
    model.eval()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        adv_images = attack(images, labels)
        pred = model(adv_images).argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return correct / total


def run_adversarial_robustness(unit, proj, unit_ctrl, proj_ctrl,
                               test_loader, device, ckpt_dir, meta):
    """FGSM + PGD 对抗攻击鲁棒性测试"""
    print("\n" + "=" * 60)
    print("鲁棒性测试: 对抗攻击 FGSM & PGD (对抗 vs 对照)")
    print("=" * 60)
    adv_ep = meta.get('adv_epoch', meta.get('epoch', '?'))
    ctrl_ep = meta.get('ctrl_epoch', meta.get('epoch', '?'))
    print(f"对抗 epoch: {adv_ep}, 对照 epoch: {ctrl_ep}")

    model_adv = WrappedClassifier(unit, proj).to(device)
    model_ctrl = WrappedClassifier(unit_ctrl, proj_ctrl).to(device)

    epsilons = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

    # --- FGSM ---
    print(f"\n{'ε':>6s} | {'FGSM 对抗':>10s} | {'FGSM 对照':>10s} | {'差异':>8s}")
    print("-" * 48)
    fgsm_results = {'epsilon': epsilons, 'acc_adv': [], 'acc_ctrl': []}

    for eps in epsilons:
        if eps == 0:
            acc_a = evaluate_unit(unit, proj, test_loader, device)
            acc_c = evaluate_unit(unit_ctrl, proj_ctrl, test_loader, device)
        else:
            atk_a = torchattacks.FGSM(model_adv, eps=eps)
            atk_c = torchattacks.FGSM(model_ctrl, eps=eps)
            acc_a = evaluate_under_attack(model_adv, atk_a, test_loader, device)
            acc_c = evaluate_under_attack(model_ctrl, atk_c, test_loader, device)
        fgsm_results['acc_adv'].append(acc_a)
        fgsm_results['acc_ctrl'].append(acc_c)
        delta = acc_a - acc_c
        print(f"{eps:6.2f} | {acc_a:10.2%} | {acc_c:10.2%} | {delta:+7.2%}")

    # --- PGD ---
    print(f"\n{'ε':>6s} | {'PGD 对抗':>10s} | {'PGD 对照':>10s} | {'差异':>8s}")
    print("-" * 48)
    pgd_results = {'epsilon': epsilons, 'acc_adv': [], 'acc_ctrl': []}

    for eps in epsilons:
        if eps == 0:
            acc_a = evaluate_unit(unit, proj, test_loader, device)
            acc_c = evaluate_unit(unit_ctrl, proj_ctrl, test_loader, device)
        else:
            atk_a = torchattacks.PGD(model_adv, eps=eps, alpha=eps/4, steps=10)
            atk_c = torchattacks.PGD(model_ctrl, eps=eps, alpha=eps/4, steps=10)
            acc_a = evaluate_under_attack(model_adv, atk_a, test_loader, device)
            acc_c = evaluate_under_attack(model_ctrl, atk_c, test_loader, device)
        pgd_results['acc_adv'].append(acc_a)
        pgd_results['acc_ctrl'].append(acc_c)
        delta = acc_a - acc_c
        print(f"{eps:6.2f} | {acc_a:10.2%} | {acc_c:10.2%} | {delta:+7.2%}")

    # 保存数据
    output_dir = os.path.join(ckpt_dir, 'robustness')
    os.makedirs(output_dir, exist_ok=True)

    all_results = {'fgsm': fgsm_results, 'pgd': pgd_results}
    data_path = os.path.join(output_dir, 'adversarial_attack_results.json')
    with open(data_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[原始数据已保存] {data_path}")

    csv_path = os.path.join(output_dir, 'adversarial_attack_results.csv')
    with open(csv_path, 'w') as f:
        f.write("epsilon,fgsm_adv,fgsm_ctrl,fgsm_delta,pgd_adv,pgd_ctrl,pgd_delta\n")
        for i, eps in enumerate(epsilons):
            fa, fc = fgsm_results['acc_adv'][i], fgsm_results['acc_ctrl'][i]
            pa, pc = pgd_results['acc_adv'][i], pgd_results['acc_ctrl'][i]
            f.write(f"{eps:.2f},{fa:.6f},{fc:.6f},{fa-fc:.6f},"
                    f"{pa:.6f},{pc:.6f},{pa-pc:.6f}\n")
    print(f"[CSV 已保存] {csv_path}")

    # 绘图
    plot_path = os.path.join(output_dir, 'adversarial_attack_comparison.png')
    plot_adversarial_curve(epsilons, fgsm_results, pgd_results, plot_path, meta)
    print(f"[对比曲线已保存] {plot_path}")

    # 汇总
    print("\n" + "=" * 60)
    print("对抗攻击鲁棒性汇总")
    print("=" * 60)
    for name, res in [('FGSM', fgsm_results), ('PGD', pgd_results)]:
        avg_a = sum(res['acc_adv']) / len(epsilons)
        avg_c = sum(res['acc_ctrl']) / len(epsilons)
        print(f"\n{name} 平均准确率:")
        print(f"  对抗: {avg_a:.2%}")
        print(f"  对照: {avg_c:.2%}")
        print(f"  差异: {avg_a - avg_c:+.2%}")
        # ε=0.3 衰减
        d_a = res['acc_adv'][0] - res['acc_adv'][-1]
        d_c = res['acc_ctrl'][0] - res['acc_ctrl'][-1]
        print(f"  ε=0.3 衰减: 对抗 -{d_a:.2%}, 对照 -{d_c:.2%}")


def plot_adversarial_curve(epsilons, fgsm_results, pgd_results, save_path, meta):
    """绘制 FGSM + PGD 对抗攻击对比曲线 (2 子图)"""
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    adv_ep = meta.get('adv_epoch', meta.get('epoch', '?'))
    ctrl_ep = meta.get('ctrl_epoch', meta.get('epoch', '?'))

    for ax, name, res in [(ax1, 'FGSM', fgsm_results), (ax2, 'PGD-10', pgd_results)]:
        ax.plot(epsilons, [a * 100 for a in res['acc_adv']], 'o-', color='#e74c3c',
                linewidth=2, markersize=6, label='Adversarial Unit')
        ax.plot(epsilons, [a * 100 for a in res['acc_ctrl']], 's--', color='#3498db',
                linewidth=2, markersize=6, label='Control (no adversary)')
        ax.fill_between(epsilons,
                        [a * 100 for a in res['acc_adv']],
                        [a * 100 for a in res['acc_ctrl']],
                        alpha=0.15, color='#2ecc71')
        ax.set_xlabel('Attack ε', fontsize=13)
        ax.set_ylabel('Test Accuracy (%)', fontsize=13)
        ax.set_title(f'{name} Attack (Adv ep{adv_ep} vs Ctrl ep{ctrl_ep})',
                     fontsize=13, fontweight='bold')
        ax.legend(fontsize=11, loc='lower left')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.01, 0.31)
        ax.set_ylim(0, 100)

        for i, eps in enumerate(epsilons):
            ax.annotate(f'{res["acc_adv"][i]*100:.1f}%',
                       (eps, res['acc_adv'][i]*100), textcoords="offset points",
                       xytext=(0, 10), ha='center', fontsize=8, color='#e74c3c')
            ax.annotate(f'{res["acc_ctrl"][i]*100:.1f}%',
                       (eps, res['acc_ctrl'][i]*100), textcoords="offset points",
                       xytext=(0, -15), ha='center', fontsize=8, color='#3498db')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ============================================================
# 检查点 保存/加载
# ============================================================

def save_single_model(path, unit, proj, epoch, acc):
    """保存单个模型的检查点"""
    torch.save({
        'unit': unit.state_dict(),
        'proj': proj.state_dict(),
        'epoch': epoch,
        'acc': acc,
    }, path)


def save_checkpoint(ckpt_dir, unit, proj, unit_ctrl, proj_ctrl, meta):
    """保存对抗模型和对照模型的检查点"""
    os.makedirs(ckpt_dir, exist_ok=True)
    save_single_model(
        os.path.join(ckpt_dir, 'adv_model.pt'), unit, proj,
        meta.get('adv_epoch', 0), meta.get('final_acc_adv', 0))
    save_single_model(
        os.path.join(ckpt_dir, 'ctrl_model.pt'), unit_ctrl, proj_ctrl,
        meta.get('ctrl_epoch', 0), meta.get('final_acc_ctrl', 0))
    with open(os.path.join(ckpt_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"  [检查点已保存] {ckpt_dir}")
    print(f"    对抗: epoch {meta.get('adv_epoch')}, acc {meta.get('final_acc_adv', 0):.2%}")
    print(f"    对照: epoch {meta.get('ctrl_epoch')}, acc {meta.get('final_acc_ctrl', 0):.2%}")


def load_checkpoint(ckpt_dir, device, k=128, d_in=784, d_out=10):
    """从检查点加载对抗模型和对照模型"""
    meta_path = os.path.join(ckpt_dir, 'meta.json')
    with open(meta_path) as f:
        meta = json.load(f)

    k = meta.get('k', k)
    d_in = meta.get('d_in', d_in)
    d_out = meta.get('d_out', d_out)

    # 对抗模型
    unit = AdversarialUnit(d_in, k).to(device)
    proj = nn.Linear(2 * k, d_out).to(device)
    adv_ckpt = torch.load(os.path.join(ckpt_dir, 'adv_model.pt'), map_location=device, weights_only=True)
    unit.load_state_dict(adv_ckpt['unit'])
    proj.load_state_dict(adv_ckpt['proj'])

    # 对照模型
    unit_ctrl = AdversarialUnit(d_in, k).to(device)
    proj_ctrl = nn.Linear(2 * k, d_out).to(device)
    ctrl_ckpt = torch.load(os.path.join(ckpt_dir, 'ctrl_model.pt'), map_location=device, weights_only=True)
    unit_ctrl.load_state_dict(ctrl_ckpt['unit'])
    proj_ctrl.load_state_dict(ctrl_ckpt['proj'])

    adv_ep = meta.get('adv_epoch', meta.get('epoch', '?'))
    ctrl_ep = meta.get('ctrl_epoch', meta.get('epoch', '?'))
    print(f"[检查点已加载] {ckpt_dir} (对抗 epoch {adv_ep}, 对照 epoch {ctrl_ep})")
    return unit, proj, unit_ctrl, proj_ctrl, meta


# ============================================================
# 训练模式
# ============================================================

def run_train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset_key = args.dataset
    dataset_name = DATASET_CONFIG[dataset_key]['name']
    print(f"设备: {device}, 数据集: {dataset_name}")

    train_loader, test_loader = get_data_loaders(dataset_key)

    k = 128
    d_in, d_out = 784, 10
    lr_pos = 3e-3
    lr_neg = lr_pos * 1.0
    n_epochs = args.epochs
    target_acc = args.target_acc

    print("\n" + "=" * 60)
    print(f"训练: 单层对抗单元 vs 普通单层 (对照组)")
    print(f"停止条件: 各自达到 {target_acc:.0%} 即停, 最多 {n_epochs} epochs")
    print("=" * 60)

    # --- 对抗单元 ---
    unit = AdversarialUnit(d_in, k).to(device)
    proj = nn.Linear(2 * k, d_out).to(device)

    # --- 普通对照: 相同参数量, 全部 min L ---
    unit_ctrl = AdversarialUnit(d_in, k).to(device)
    proj_ctrl = nn.Linear(2 * k, d_out).to(device)

    param_count = sum(p.numel() for p in list(unit.parameters()) + list(proj.parameters()))
    print(f"参数量: {param_count:,} (对抗 & 对照相同)")
    print(f"学习率: 正向={lr_pos}, 负向={lr_neg}")

    meta = {
        'dataset': dataset_key,
        'k': k, 'd_in': d_in, 'd_out': d_out,
        'lr_pos': lr_pos, 'lr_neg': lr_neg,
        'param_count': param_count, 'batch_size': 256,
        'target_acc': target_acc,
    }

    # 训练历史
    history = {'epoch': [], 'loss_adv': [], 'loss_ctrl': [],
               'acc_adv': [], 'acc_ctrl': []}

    adv_done = False
    ctrl_done = False
    adv_epoch = ctrl_epoch = 0
    acc_adv = acc_ctrl = 0.0

    for epoch in range(n_epochs):
        if adv_done and ctrl_done:
            break

        t0 = time.time()
        loss_adv_sum = loss_ctrl_sum = 0
        n = 0

        for images, labels in train_loader:
            x = images.view(images.size(0), -1).to(device)
            target = F.one_hot(labels, 10).float().to(device)

            if not adv_done:
                loss_adv_sum += adversarial_local_step(
                    unit, proj, x, target, lr_pos, lr_neg
                )
            if not ctrl_done:
                loss_ctrl_sum += adversarial_local_step(
                    unit_ctrl, proj_ctrl, x, target, lr_pos, -lr_pos
                )
            n += 1

        # 评估未停止的模型
        if not adv_done:
            acc_adv = evaluate_unit(unit, proj, test_loader, device)
        if not ctrl_done:
            acc_ctrl = evaluate_unit(unit_ctrl, proj_ctrl, test_loader, device)
        elapsed = time.time() - t0

        history['epoch'].append(epoch + 1)
        history['loss_adv'].append(loss_adv_sum / n if not adv_done else None)
        history['loss_ctrl'].append(loss_ctrl_sum / n if not ctrl_done else None)
        history['acc_adv'].append(acc_adv)
        history['acc_ctrl'].append(acc_ctrl)

        adv_status = f"loss={loss_adv_sum/n:.4f} acc={acc_adv:.2%}" if not adv_done else f"[已停] acc={acc_adv:.2%}"
        ctrl_status = f"loss={loss_ctrl_sum/n:.4f} acc={acc_ctrl:.2%}" if not ctrl_done else f"[已停] acc={acc_ctrl:.2%}"
        print(f"Epoch {epoch+1:3d} | 对抗: {adv_status} | 对照: {ctrl_status} | {elapsed:.1f}s")

        # 检查是否达标
        if not adv_done and acc_adv >= target_acc:
            adv_epoch = epoch + 1
            adv_done = True
            print(f"  >>> 对抗单元达到 {acc_adv:.2%} >= {target_acc:.0%}, 在 epoch {adv_epoch} 停止训练")

        if not ctrl_done and acc_ctrl >= target_acc:
            ctrl_epoch = epoch + 1
            ctrl_done = True
            print(f"  >>> 对照模型达到 {acc_ctrl:.2%} >= {target_acc:.0%}, 在 epoch {ctrl_epoch} 停止训练")

    # 处理未达标的情况
    if not adv_done:
        adv_epoch = n_epochs
        print(f"  !!! 对抗单元 {n_epochs} epochs 内未达到 {target_acc:.0%}, 最终 {acc_adv:.2%}")
    if not ctrl_done:
        ctrl_epoch = n_epochs
        print(f"  !!! 对照模型 {n_epochs} epochs 内未达到 {target_acc:.0%}, 最终 {acc_ctrl:.2%}")

    # 保存检查点
    meta['final_acc_adv'] = acc_adv
    meta['final_acc_ctrl'] = acc_ctrl
    meta['adv_epoch'] = adv_epoch
    meta['ctrl_epoch'] = ctrl_epoch
    save_checkpoint(args.checkpoint, unit, proj, unit_ctrl, proj_ctrl, meta)

    # 保存训练历史
    history_path = os.path.join(args.checkpoint, 'train_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"[训练历史已保存] {history_path}")

    # 汇总
    print("\n" + "=" * 60)
    print("训练完成汇总")
    print("=" * 60)
    print(f"对抗单元:    {acc_adv:.2%} (epoch {adv_epoch})")
    print(f"对照(无对抗): {acc_ctrl:.2%} (epoch {ctrl_epoch})")
    print(f"epoch 差异: 对照比对抗{'少' if ctrl_epoch < adv_epoch else '多'} {abs(adv_epoch - ctrl_epoch)} epochs")


# ============================================================
# 鲁棒性测试模式
# ============================================================

def run_robustness(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    # 加载检查点
    unit, proj, unit_ctrl, proj_ctrl, meta = load_checkpoint(args.checkpoint, device)

    dataset_key = meta.get('dataset', args.dataset)
    dataset_name = DATASET_CONFIG[dataset_key]['name']
    print(f"数据集: {dataset_name}")
    test_loader = get_test_loader(dataset_key)

    noise_types = ['gaussian', 'occlusion', 'adversarial'] if args.noise == 'all' else [args.noise]

    dispatch = {
        'gaussian': run_gaussian_robustness,
        'occlusion': run_occlusion_robustness,
        'adversarial': run_adversarial_robustness,
    }
    for noise in noise_types:
        dispatch[noise](unit, proj, unit_ctrl, proj_ctrl,
                        test_loader, device, args.checkpoint, meta)


def run_gaussian_robustness(unit, proj, unit_ctrl, proj_ctrl,
                            test_loader, device, ckpt_dir, meta):
    """高斯噪声鲁棒性对比测试"""
    print("\n" + "=" * 60)
    print("鲁棒性测试: 高斯噪声 (对抗 vs 对照)")
    print("=" * 60)
    adv_ep = meta.get('adv_epoch', meta.get('epoch', '?'))
    ctrl_ep = meta.get('ctrl_epoch', meta.get('epoch', '?'))
    print(f"对抗 epoch: {adv_ep}, 对照 epoch: {ctrl_ep}")
    print(f"训练准确率: 对抗={meta.get('final_acc_adv', 'N/A')}, "
          f"对照={meta.get('final_acc_ctrl', 'N/A')}")

    sigmas = [round(i * 0.1, 1) for i in range(21)]  # 0.0, 0.1, ..., 2.0
    results = {'sigma': sigmas, 'acc_adv': [], 'acc_ctrl': []}

    print(f"\n{'σ':>6s} | {'对抗准确率':>10s} | {'对照准确率':>10s} | {'差异':>8s}")
    print("-" * 45)

    for sigma in sigmas:
        acc_adv = evaluate_unit_noisy(unit, proj, test_loader, device, sigma)
        acc_ctrl = evaluate_unit_noisy(unit_ctrl, proj_ctrl, test_loader, device, sigma)
        results['acc_adv'].append(acc_adv)
        results['acc_ctrl'].append(acc_ctrl)
        delta = acc_adv - acc_ctrl
        print(f"{sigma:6.1f} | {acc_adv:10.2%} | {acc_ctrl:10.2%} | {delta:+7.2%}")

    # 保存原始数据
    output_dir = os.path.join(ckpt_dir, 'robustness')
    os.makedirs(output_dir, exist_ok=True)

    data_path = os.path.join(output_dir, 'gaussian_noise_results.json')
    with open(data_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[原始数据已保存] {data_path}")

    # 保存 CSV
    csv_path = os.path.join(output_dir, 'gaussian_noise_results.csv')
    with open(csv_path, 'w') as f:
        f.write("sigma,acc_adv,acc_ctrl,delta\n")
        for s, a, c in zip(sigmas, results['acc_adv'], results['acc_ctrl']):
            f.write(f"{s:.1f},{a:.6f},{c:.6f},{a-c:.6f}\n")
    print(f"[CSV 已保存] {csv_path}")

    # 绘制对比曲线
    plot_path = os.path.join(output_dir, 'gaussian_noise_comparison.png')
    plot_robustness_curve(sigmas, results['acc_adv'], results['acc_ctrl'], plot_path, meta)
    print(f"[对比曲线已保存] {plot_path}")

    # 汇总
    print("\n" + "=" * 60)
    print("鲁棒性汇总")
    print("=" * 60)
    # 计算 AUC (面积越大越鲁棒)
    auc_adv = sum(results['acc_adv']) / len(sigmas)
    auc_ctrl = sum(results['acc_ctrl']) / len(sigmas)
    print(f"平均准确率 (所有噪声级别):")
    print(f"  对抗: {auc_adv:.2%}")
    print(f"  对照: {auc_ctrl:.2%}")
    print(f"  差异: {auc_adv - auc_ctrl:+.2%}")

    # σ=0.3 时的衰减
    idx_03 = sigmas.index(0.3)
    decay_adv = results['acc_adv'][0] - results['acc_adv'][idx_03]
    decay_ctrl = results['acc_ctrl'][0] - results['acc_ctrl'][idx_03]
    print(f"\nσ=0.3 时精度衰减:")
    print(f"  对抗: -{decay_adv:.2%}")
    print(f"  对照: -{decay_ctrl:.2%}")
    print(f"  对抗衰减{'更少' if decay_adv < decay_ctrl else '更多'}"
          f" ({abs(decay_adv - decay_ctrl):.2%})")


def run_occlusion_robustness(unit, proj, unit_ctrl, proj_ctrl,
                             test_loader, device, ckpt_dir, meta):
    """随机遮挡鲁棒性对比测试"""
    print("\n" + "=" * 60)
    print("鲁棒性测试: 随机遮挡 (对抗 vs 对照)")
    print("=" * 60)
    adv_ep = meta.get('adv_epoch', meta.get('epoch', '?'))
    ctrl_ep = meta.get('ctrl_epoch', meta.get('epoch', '?'))
    print(f"对抗 epoch: {adv_ep}, 对照 epoch: {ctrl_ep}")
    print(f"训练准确率: 对抗={meta.get('final_acc_adv', 'N/A')}, "
          f"对照={meta.get('final_acc_ctrl', 'N/A')}")

    ratios = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    results = {'occlusion_ratio': ratios, 'acc_adv': [], 'acc_ctrl': []}

    print(f"\n{'遮挡%':>6s} | {'对抗准确率':>10s} | {'对照准确率':>10s} | {'差异':>8s}")
    print("-" * 48)

    for ratio in ratios:
        acc_adv = evaluate_unit_occluded(unit, proj, test_loader, device, ratio)
        acc_ctrl = evaluate_unit_occluded(unit_ctrl, proj_ctrl, test_loader, device, ratio)
        results['acc_adv'].append(acc_adv)
        results['acc_ctrl'].append(acc_ctrl)
        delta = acc_adv - acc_ctrl
        print(f"{ratio*100:5.0f}% | {acc_adv:10.2%} | {acc_ctrl:10.2%} | {delta:+7.2%}")

    # 保存原始数据
    output_dir = os.path.join(ckpt_dir, 'robustness')
    os.makedirs(output_dir, exist_ok=True)

    data_path = os.path.join(output_dir, 'occlusion_results.json')
    with open(data_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[原始数据已保存] {data_path}")

    csv_path = os.path.join(output_dir, 'occlusion_results.csv')
    with open(csv_path, 'w') as f:
        f.write("occlusion_ratio,acc_adv,acc_ctrl,delta\n")
        for r, a, c in zip(ratios, results['acc_adv'], results['acc_ctrl']):
            f.write(f"{r:.1f},{a:.6f},{c:.6f},{a-c:.6f}\n")
    print(f"[CSV 已保存] {csv_path}")

    # 绘制对比曲线
    plot_path = os.path.join(output_dir, 'occlusion_comparison.png')
    plot_occlusion_curve(ratios, results['acc_adv'], results['acc_ctrl'], plot_path, meta)
    print(f"[对比曲线已保存] {plot_path}")

    # 汇总
    print("\n" + "=" * 60)
    print("遮挡鲁棒性汇总")
    print("=" * 60)
    auc_adv = sum(results['acc_adv']) / len(ratios)
    auc_ctrl = sum(results['acc_ctrl']) / len(ratios)
    print(f"平均准确率 (所有遮挡级别):")
    print(f"  对抗: {auc_adv:.2%}")
    print(f"  对照: {auc_ctrl:.2%}")
    print(f"  差异: {auc_adv - auc_ctrl:+.2%}")

    # 30% 遮挡时的衰减
    idx_30 = ratios.index(0.3)
    decay_adv = results['acc_adv'][0] - results['acc_adv'][idx_30]
    decay_ctrl = results['acc_ctrl'][0] - results['acc_ctrl'][idx_30]
    print(f"\n30% 遮挡时精度衰减:")
    print(f"  对抗: -{decay_adv:.2%}")
    print(f"  对照: -{decay_ctrl:.2%}")
    print(f"  对抗衰减{'更少' if decay_adv < decay_ctrl else '更多'}"
          f" ({abs(decay_adv - decay_ctrl):.2%})")

    # 60% / 90% 遮挡时的衰减
    for pct in [0.6, 0.9]:
        idx = ratios.index(pct)
        d_adv = results['acc_adv'][0] - results['acc_adv'][idx]
        d_ctrl = results['acc_ctrl'][0] - results['acc_ctrl'][idx]
        print(f"\n{pct*100:.0f}% 遮挡时精度衰减:")
        print(f"  对抗: -{d_adv:.2%}")
        print(f"  对照: -{d_ctrl:.2%}")
        print(f"  对抗衰减{'更少' if d_adv < d_ctrl else '更多'}"
              f" ({abs(d_adv - d_ctrl):.2%})")


def plot_occlusion_curve(ratios, acc_adv, acc_ctrl, save_path, meta):
    """绘制遮挡鲁棒性对比曲线"""
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    pct = [r * 100 for r in ratios]
    ax.plot(pct, [a * 100 for a in acc_adv], 'o-', color='#e74c3c',
            linewidth=2, markersize=6, label='Adversarial Unit')
    ax.plot(pct, [a * 100 for a in acc_ctrl], 's--', color='#3498db',
            linewidth=2, markersize=6, label='Control (no adversary)')

    ax.fill_between(pct,
                    [a * 100 for a in acc_adv],
                    [a * 100 for a in acc_ctrl],
                    alpha=0.15, color='#2ecc71')

    ax.set_xlabel('Occlusion Ratio (%)', fontsize=13)
    ax.set_ylabel('Test Accuracy (%)', fontsize=13)
    adv_ep = meta.get('adv_epoch', meta.get('epoch', '?'))
    ctrl_ep = meta.get('ctrl_epoch', meta.get('epoch', '?'))
    ax.set_title(f'Random Occlusion Robustness (Adv ep{adv_ep} vs Ctrl ep{ctrl_ep})',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=12, loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-1, 102)
    ax.set_ylim(0, 100)

    for i, r in enumerate(ratios):
        ax.annotate(f'{acc_adv[i]*100:.1f}%',
                   (r*100, acc_adv[i]*100), textcoords="offset points",
                   xytext=(0, 10), ha='center', fontsize=9, color='#e74c3c')
        ax.annotate(f'{acc_ctrl[i]*100:.1f}%',
                   (r*100, acc_ctrl[i]*100), textcoords="offset points",
                   xytext=(0, -15), ha='center', fontsize=9, color='#3498db')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_robustness_curve(sigmas, acc_adv, acc_ctrl, save_path, meta):
    """绘制鲁棒性对比曲线"""
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    ax.plot(sigmas, [a * 100 for a in acc_adv], 'o-', color='#e74c3c',
            linewidth=2, markersize=6, label='Adversarial Unit')
    ax.plot(sigmas, [a * 100 for a in acc_ctrl], 's--', color='#3498db',
            linewidth=2, markersize=6, label='Control (no adversary)')

    # 差异区域填充
    ax.fill_between(sigmas,
                    [a * 100 for a in acc_adv],
                    [a * 100 for a in acc_ctrl],
                    alpha=0.15, color='#2ecc71')

    ax.set_xlabel('Gaussian Noise σ', fontsize=13)
    ax.set_ylabel('Test Accuracy (%)', fontsize=13)
    adv_ep = meta.get('adv_epoch', meta.get('epoch', '?'))
    ctrl_ep = meta.get('ctrl_epoch', meta.get('epoch', '?'))
    ax.set_title(f'Gaussian Noise Robustness (Adv ep{adv_ep} vs Ctrl ep{ctrl_ep})',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=12, loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 2.02)
    ax.set_ylim(0, 100)

    # 标注关键数值
    for i, s in enumerate(sigmas):
        if s in [0.0, 0.3, 0.5, 1.0, 1.5, 2.0]:
            ax.annotate(f'{acc_adv[i]*100:.1f}%',
                       (s, acc_adv[i]*100), textcoords="offset points",
                       xytext=(0, 10), ha='center', fontsize=8, color='#e74c3c')
            ax.annotate(f'{acc_ctrl[i]*100:.1f}%',
                       (s, acc_ctrl[i]*100), textcoords="offset points",
                       xytext=(0, -15), ha='center', fontsize=8, color='#3498db')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='对抗预测编码最小单元 - MNIST / Fashion-MNIST 实验')
    parser.add_argument('--mode', choices=['train', 'robustness'],
                        required=True, help='运行模式: train=训练, robustness=鲁棒性测试')
    parser.add_argument('--dataset', type=str, default='mnist',
                        choices=['mnist', 'fashion-mnist'],
                        help='数据集: mnist / fashion-mnist (默认 mnist, 鲁棒性测试时优先从检查点读取)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='检查点目录 (训练时写入, 测试时读取)')
    parser.add_argument('--epochs', type=int, default=500,
                        help='最大训练轮数 (默认 500)')
    parser.add_argument('--target-acc', type=float, default=None, dest='target_acc',
                        help='目标准确率, 达到即停 (默认 MNIST=0.93, Fashion-MNIST=0.85)')
    parser.add_argument('--noise', type=str, default='gaussian',
                        choices=['gaussian', 'occlusion', 'adversarial', 'all'],
                        help='鲁棒性测试类型: gaussian/occlusion/adversarial/all')
    args = parser.parse_args()

    if args.target_acc is None:
        args.target_acc = DATASET_CONFIG[args.dataset]['default_target_acc']

    if args.mode == 'train':
        run_train(args)
    elif args.mode == 'robustness':
        if not os.path.exists(args.checkpoint):
            print(f"错误: 检查点目录不存在: {args.checkpoint}")
            return
        run_robustness(args)


if __name__ == '__main__':
    main()
