"""
对抗单元 vs 对照 vs Transformer vs 双路对抗Transformer — MNIST 鲁棒性对比实验

四个模型, 参数量相近 (~203-209K), 均在 93% 准确率停训:
  1. Adversarial Unit (双路径: W⁺ min L + W⁻ max L) — 从 exp2 检查点加载
  2. Control (双路径: 全部 min L)                    — 从 exp2 检查点加载
  3. Small Transformer (单路径: 标准反向传播)          — 从检查点加载
  4. Dual Adversarial Transformer (双路径: T⁺ min L + T⁻ max L) — 新训练

用法 (--dataset 可选 mnist / fashion, 默认 mnist):
  训练单路 Transformer:     python adversarial_vs_transformer_mnist.py --mode train --dataset fashion --checkpoint checkpoints/transformer_exp
  训练双路对抗 Transformer:  python adversarial_vs_transformer_mnist.py --mode train-dual --dataset fashion --checkpoint checkpoints/dual_tf_exp
  鲁棒性对比:               python adversarial_vs_transformer_mnist.py --mode compare --dataset fashion --adv-checkpoint checkpoints/exp2 --tf-checkpoint checkpoints/transformer_exp --dual-tf-checkpoint checkpoints/dual_tf_exp
"""

import argparse
import json
import math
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
# 模型定义: AdversarialUnit (复用)
# ============================================================

class AdversarialUnit(nn.Module):
    def __init__(self, d_in: int, k: int):
        super().__init__()
        self.k = k
        self.W_pos = nn.Linear(d_in, k)
        self.W_neg = spectral_norm(nn.Linear(d_in, k))
        self.act = nn.GELU()

    def forward(self, x):
        h_pos = self.W_pos(x)
        h_neg = self.W_neg(x)
        return self.act(torch.cat([h_pos, h_neg], dim=-1))


# ============================================================
# 模型定义: Small Transformer
# ============================================================

class PatchEmbedding(nn.Module):
    """将 28x28 图片切为 patch 并投影到 d_model 维"""

    def __init__(self, patch_size=7, d_model=80):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches = (28 // patch_size) ** 2  # 4x4=16
        self.proj = nn.Linear(patch_size * patch_size, d_model)

    def forward(self, x):
        # x: [B, 1, 28, 28]
        B = x.size(0)
        p = self.patch_size
        # 切为 patches: [B, n_patches, patch_size^2]
        x = x.unfold(2, p, p).unfold(3, p, p)  # [B,1,4,4,7,7]
        x = x.contiguous().view(B, self.n_patches, p * p)
        return self.proj(x)  # [B, n_patches, d_model]


class SmallTransformer(nn.Module):
    """
    小型 Transformer 分类器, 参数量可通过 d_model/n_layers/dim_ff 调节.
    结构: PatchEmbed + CLS token + PosEmbed + TransformerEncoder + ClassHead
    """

    def __init__(self, d_model=80, nhead=4, dim_ff=256, n_layers=3,
                 patch_size=7, n_classes=10):
        super().__init__()
        self.patch_embed = PatchEmbedding(patch_size, d_model)
        n_patches = self.patch_embed.n_patches

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            batch_first=True, activation='gelu', dropout=0.0
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, return_embedding=False):
        # x: [B, 1, 28, 28]
        B = x.size(0)
        patches = self.patch_embed(x)  # [B, 16, d_model]
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, patches], dim=1)  # [B, 17, d_model]
        tokens = tokens + self.pos_embed
        encoded = self.encoder(tokens)
        embedding = encoded[:, 0]  # CLS token
        if return_embedding:
            return embedding
        return self.head(embedding)


# ============================================================
# 模型定义: Dual Adversarial Transformer
# ============================================================

class DualAdvTransformer(nn.Module):
    """
    双路径对抗 Transformer: T⁺(min loss) + T⁻(max loss, spectral norm)
    结构镜像 AdversarialUnit 思想: 两路 CLS 拼接 → GELU → 分类头
    每路参数约为单路 Transformer 的一半, 总量不变
    """

    def __init__(self, d_model=56, nhead=4, dim_ff=180, n_layers=3,
                 patch_size=7, n_classes=10):
        super().__init__()
        self.d_model = d_model
        # T⁺ 路径: 正常梯度下降
        self.t_pos = SmallTransformer(d_model, nhead, dim_ff, n_layers,
                                      patch_size, n_classes=n_classes)
        # 移除 t_pos 的 head (将用共享 head)
        self.t_pos.head = nn.Identity()
        # T⁻ 路径: 梯度上升 + spectral norm
        self.t_neg = SmallTransformer(d_model, nhead, dim_ff, n_layers,
                                      patch_size, n_classes=n_classes)
        self.t_neg.head = nn.Identity()
        self._apply_spectral_norm(self.t_neg)

        self.act = nn.GELU()
        self.head = nn.Linear(2 * d_model, n_classes)

    @staticmethod
    def _apply_spectral_norm(module):
        """对 FFN 和 patch_embed 的 Linear 层施加 spectral normalization
        跳过 self_attn 内部的 out_proj, 避免与 MultiheadAttention 冲突"""
        for name, child in module.named_modules():
            if isinstance(child, nn.Linear) and 'self_attn' not in name:
                spectral_norm(child)

    def forward(self, x):
        h_pos = self.t_pos(x, return_embedding=True)  # [B, d_model]
        h_neg = self.t_neg(x, return_embedding=True)  # [B, d_model]
        return self.head(self.act(torch.cat([h_pos, h_neg], dim=-1)))


# ============================================================
# 包装器 (统一接口)
# ============================================================

class WrappedAdvUnit(nn.Module):
    """将 AdversarialUnit + proj 包装为: [B,1,28,28] → [B,10]"""

    def __init__(self, unit, proj):
        super().__init__()
        self.unit = unit
        self.proj = proj

    def forward(self, x):
        flat = x.view(x.size(0), -1)
        return self.proj(self.unit(flat))


# ============================================================
# 工具函数
# ============================================================

def count_params(model):
    return sum(p.numel() for p in model.parameters())


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            pred = model(images).argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    model.train()
    return correct / total


def evaluate_noisy(model, loader, device, sigma):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if sigma > 0:
                images = images + torch.randn_like(images) * sigma
            pred = model(images).argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    model.train()
    return correct / total


def evaluate_occluded(model, loader, device, ratio):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if ratio > 0:
                mask = torch.rand_like(images) < ratio
                images = images.masked_fill(mask, 0.0)
            pred = model(images).argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    model.train()
    return correct / total


def evaluate_under_attack(model, attack, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        adv_images = attack(images, labels)
        pred = model(adv_images).argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return correct / total


DATASET_CONFIG = {
    'mnist': {
        'cls': datasets.MNIST,
        'mean': (0.1307,),
        'std': (0.3081,),
    },
    'fashion': {
        'cls': datasets.FashionMNIST,
        'mean': (0.2860,),
        'std': (0.3530,),
    },
}


def get_data(dataset_name='mnist', batch_train=256, batch_test=1000):
    cfg = DATASET_CONFIG[dataset_name]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cfg['mean'], cfg['std'])
    ])
    train_set = cfg['cls']('./data', train=True, download=True, transform=transform)
    test_set = cfg['cls']('./data', train=False, transform=transform)
    return (DataLoader(train_set, batch_size=batch_train, shuffle=True),
            DataLoader(test_set, batch_size=batch_test))


# ============================================================
# 训练 Transformer
# ============================================================

def run_train_transformer(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}  数据集: {args.dataset}")

    train_loader, test_loader = get_data(args.dataset)

    model = SmallTransformer(
        d_model=args.d_model, nhead=args.nhead,
        dim_ff=args.dim_ff, n_layers=args.n_layers
    ).to(device)

    n_params = count_params(model)
    print(f"\nSmall Transformer 参数量: {n_params:,}")
    print(f"结构: d_model={args.d_model}, nhead={args.nhead}, "
          f"dim_ff={args.dim_ff}, n_layers={args.n_layers}")
    print(f"目标: 达到 {args.target_acc:.0%} 即停, 最多 {args.epochs} epochs\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        loss_sum = 0
        n = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            n += 1
        scheduler.step()

        acc = evaluate(model, test_loader, device)
        elapsed = time.time() - t0
        print(f"Epoch {epoch+1:3d} | loss={loss_sum/n:.4f} acc={acc:.2%} | {elapsed:.1f}s")

        if acc >= args.target_acc:
            print(f"  >>> 达到 {acc:.2%} >= {args.target_acc:.0%}, 停止训练")
            best_acc = acc
            break
        best_acc = max(best_acc, acc)

    # 保存
    os.makedirs(args.checkpoint, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.checkpoint, 'transformer.pt'))
    meta = {
        'n_params': n_params, 'd_model': args.d_model, 'nhead': args.nhead,
        'dim_ff': args.dim_ff, 'n_layers': args.n_layers,
        'epoch': epoch + 1, 'acc': best_acc,
    }
    with open(os.path.join(args.checkpoint, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"\n[已保存] {args.checkpoint}, epoch {epoch+1}, acc {best_acc:.2%}")


# ============================================================
# 训练双路对抗 Transformer
# ============================================================

def run_train_dual_transformer(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}  数据集: {args.dataset}")

    train_loader, test_loader = get_data(args.dataset)

    model = DualAdvTransformer(
        d_model=args.dual_d_model, nhead=args.dual_nhead,
        dim_ff=args.dual_dim_ff, n_layers=args.dual_n_layers
    ).to(device)

    n_params = count_params(model)
    print(f"\nDual Adversarial Transformer 参数量: {n_params:,}")
    print(f"结构: d_model={args.dual_d_model}, nhead={args.dual_nhead}, "
          f"dim_ff={args.dual_dim_ff}, n_layers={args.dual_n_layers}")
    print(f"  T⁺ (min loss): {count_params(model.t_pos):,} params")
    print(f"  T⁻ (max loss + SN): {count_params(model.t_neg):,} params")
    print(f"  Head: {count_params(model.head):,} params")
    print(f"目标: 达到 {args.target_acc:.0%} 即停, 最多 {args.epochs} epochs\n")

    # 两组优化器: T⁺+head 做梯度下降, T⁻ 做梯度上升
    params_pos = list(model.t_pos.parameters()) + list(model.head.parameters())
    params_neg = list(model.t_neg.parameters())
    optimizer_pos = torch.optim.Adam(params_pos, lr=1e-3)
    optimizer_neg = torch.optim.Adam(params_neg, lr=1e-3)
    scheduler_pos = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_pos, T_max=args.epochs)
    scheduler_neg = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_neg, T_max=args.epochs)

    best_acc = 0
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        loss_sum = 0
        n = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            optimizer_pos.zero_grad()
            optimizer_neg.zero_grad()
            loss.backward()

            # T⁻: 反转梯度 → 梯度上升 (maximize loss)
            for p in model.t_neg.parameters():
                if p.grad is not None:
                    p.grad.neg_()

            optimizer_pos.step()
            optimizer_neg.step()

            loss_sum += loss.item()
            n += 1

        scheduler_pos.step()
        scheduler_neg.step()

        acc = evaluate(model, test_loader, device)
        elapsed = time.time() - t0
        print(f"Epoch {epoch+1:3d} | loss={loss_sum/n:.4f} acc={acc:.2%} | {elapsed:.1f}s")

        if acc >= args.target_acc:
            print(f"  >>> 达到 {acc:.2%} >= {args.target_acc:.0%}, 停止训练")
            best_acc = acc
            break
        best_acc = max(best_acc, acc)

    # 保存
    os.makedirs(args.checkpoint, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.checkpoint, 'dual_transformer.pt'))
    meta = {
        'n_params': n_params, 'd_model': args.dual_d_model,
        'nhead': args.dual_nhead, 'dim_ff': args.dual_dim_ff,
        'n_layers': args.dual_n_layers,
        'epoch': epoch + 1, 'acc': best_acc,
    }
    with open(os.path.join(args.checkpoint, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"\n[已保存] {args.checkpoint}, epoch {epoch+1}, acc {best_acc:.2%}")


# ============================================================
# 加载所有模型
# ============================================================

def load_all_models(adv_ckpt_dir, tf_ckpt_dir, device, dual_tf_ckpt_dir=None):
    """加载模型, 返回 dict {name: wrapped_model}. 各检查点可选."""
    models = {}
    ep_info = {}

    # --- Adversarial + Control ---
    if adv_ckpt_dir and os.path.exists(adv_ckpt_dir):
        adv_meta_path = os.path.join(adv_ckpt_dir, 'meta.json')
        with open(adv_meta_path) as f:
            adv_meta = json.load(f)
        k = adv_meta['k']
        d_in, d_out = adv_meta['d_in'], adv_meta['d_out']

        for label, filename in [('Adversarial', 'adv_model.pt'), ('Control', 'ctrl_model.pt')]:
            unit = AdversarialUnit(d_in, k).to(device)
            proj = nn.Linear(2 * k, d_out).to(device)
            ckpt = torch.load(os.path.join(adv_ckpt_dir, filename),
                              map_location=device, weights_only=True)
            unit.load_state_dict(ckpt['unit'])
            proj.load_state_dict(ckpt['proj'])
            models[label] = WrappedAdvUnit(unit, proj).to(device)
        ep_info['Adversarial'] = f"ep{adv_meta.get('adv_epoch', '?')}"
        ep_info['Control'] = f"ep{adv_meta.get('ctrl_epoch', '?')}"

    # --- Transformer ---
    if tf_ckpt_dir and os.path.exists(tf_ckpt_dir):
        tf_meta_path = os.path.join(tf_ckpt_dir, 'meta.json')
        with open(tf_meta_path) as f:
            tf_meta = json.load(f)
        tf_model = SmallTransformer(
            d_model=tf_meta['d_model'], nhead=tf_meta['nhead'],
            dim_ff=tf_meta['dim_ff'], n_layers=tf_meta['n_layers']
        ).to(device)
        tf_model.load_state_dict(
            torch.load(os.path.join(tf_ckpt_dir, 'transformer.pt'),
                       map_location=device, weights_only=True))
        models['Transformer'] = tf_model
        ep_info['Transformer'] = f"ep{tf_meta['epoch']}"

    # --- Dual Adversarial Transformer ---
    if dual_tf_ckpt_dir and os.path.exists(dual_tf_ckpt_dir):
        dtf_meta_path = os.path.join(dual_tf_ckpt_dir, 'meta.json')
        with open(dtf_meta_path) as f:
            dual_tf_meta = json.load(f)
        dtf_model = DualAdvTransformer(
            d_model=dual_tf_meta['d_model'], nhead=dual_tf_meta['nhead'],
            dim_ff=dual_tf_meta['dim_ff'], n_layers=dual_tf_meta['n_layers']
        ).to(device)
        dtf_model.load_state_dict(
            torch.load(os.path.join(dual_tf_ckpt_dir, 'dual_transformer.pt'),
                       map_location=device, weights_only=True))
        models['AdvTransformer'] = dtf_model
        ep_info['AdvTransformer'] = f"ep{dual_tf_meta['epoch']}"

    # 打印参数量
    print("模型加载完成:")
    for name, m in models.items():
        print(f"  {name:15s}: {count_params(m):,} params, {ep_info[name]}")

    return models


# ============================================================
# 鲁棒性对比
# ============================================================

COLORS = {
    'Adversarial': '#e74c3c',
    'Control': '#3498db',
    'Transformer': '#2ecc71',
    'AdvTransformer': '#9b59b6',
}
MARKERS = {'Adversarial': 'o', 'Control': 's', 'Transformer': '^', 'AdvTransformer': 'D'}
STYLES = {'Adversarial': '-', 'Control': '--', 'Transformer': '-.', 'AdvTransformer': ':'}
ANNOT_OFFSETS = {'Adversarial': 12, 'Control': -14, 'Transformer': -28, 'AdvTransformer': 24}


def run_compare(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}  数据集: {args.dataset}")

    models = load_all_models(
        args.adv_checkpoint, args.tf_checkpoint, device,
        getattr(args, 'dual_tf_checkpoint', None))
    _, test_loader = get_data(args.dataset)

    output_dir = os.path.join(args.tf_checkpoint, 'comparison')
    os.makedirs(output_dir, exist_ok=True)

    names = list(models.keys())

    # 1. 高斯噪声
    print("\n" + "=" * 60)
    print("1. 高斯噪声鲁棒性 (σ = 0.0 ~ 2.0)")
    print("=" * 60)
    sigmas = [round(i * 0.1, 1) for i in range(21)]
    gauss_results = {n: [] for n in names}

    for sigma in sigmas:
        row = []
        for name in names:
            acc = evaluate_noisy(models[name], test_loader, device, sigma)
            gauss_results[name].append(acc)
            row.append(f"{acc:.2%}")
        print(f"σ={sigma:4.1f} | " + " | ".join(
            f"{n[:5]}={r}" for n, r in zip(names, row)))

    save_csv(output_dir, 'gaussian_noise.csv', 'sigma', sigmas, names, gauss_results)
    plot_comparison(sigmas, gauss_results, names,
                    'Gaussian Noise σ', 'Gaussian Noise Robustness',
                    os.path.join(output_dir, 'gaussian_noise.png'),
                    xlim=(-0.02, 2.02),
                    key_xs=[0.0, 0.5, 1.0, 1.5, 2.0])

    # 2. 随机遮挡
    print("\n" + "=" * 60)
    print("2. 随机遮挡鲁棒性 (0% ~ 100%)")
    print("=" * 60)
    ratios = [round(i * 0.1, 1) for i in range(11)]
    occ_results = {n: [] for n in names}

    for ratio in ratios:
        row = []
        for name in names:
            acc = evaluate_occluded(models[name], test_loader, device, ratio)
            occ_results[name].append(acc)
            row.append(f"{acc:.2%}")
        print(f"遮挡={ratio*100:4.0f}% | " + " | ".join(
            f"{n[:5]}={r}" for n, r in zip(names, row)))

    save_csv(output_dir, 'occlusion.csv', 'occlusion_ratio', ratios, names, occ_results)
    plot_comparison([r*100 for r in ratios], occ_results, names,
                    'Occlusion Ratio (%)', 'Random Occlusion Robustness',
                    os.path.join(output_dir, 'occlusion.png'),
                    xlim=(-1, 102))

    # 3. FGSM
    print("\n" + "=" * 60)
    print("3. FGSM 对抗攻击 (ε = 0.0 ~ 0.3)")
    print("=" * 60)
    epsilons = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    fgsm_results = {n: [] for n in names}

    for eps in epsilons:
        row = []
        for name in names:
            if eps == 0:
                acc = evaluate(models[name], test_loader, device)
            else:
                atk = torchattacks.FGSM(models[name], eps=eps)
                acc = evaluate_under_attack(models[name], atk, test_loader, device)
            fgsm_results[name].append(acc)
            row.append(f"{acc:.2%}")
        print(f"ε={eps:.2f} | " + " | ".join(
            f"{n[:5]}={r}" for n, r in zip(names, row)))

    save_csv(output_dir, 'fgsm.csv', 'epsilon', epsilons, names, fgsm_results)

    # 4. PGD
    print("\n" + "=" * 60)
    print("4. PGD-10 对抗攻击 (ε = 0.0 ~ 0.3)")
    print("=" * 60)
    pgd_results = {n: [] for n in names}

    for eps in epsilons:
        row = []
        for name in names:
            if eps == 0:
                acc = evaluate(models[name], test_loader, device)
            else:
                atk = torchattacks.PGD(models[name], eps=eps, alpha=eps/4, steps=10)
                acc = evaluate_under_attack(models[name], atk, test_loader, device)
            pgd_results[name].append(acc)
            row.append(f"{acc:.2%}")
        print(f"ε={eps:.2f} | " + " | ".join(
            f"{n[:5]}={r}" for n, r in zip(names, row)))

    save_csv(output_dir, 'pgd.csv', 'epsilon', epsilons, names, pgd_results)

    # FGSM + PGD 合并绘图
    plot_attack_comparison(epsilons, fgsm_results, pgd_results, names,
                           os.path.join(output_dir, 'adversarial_attack.png'))

    # 汇总
    print("\n" + "=" * 60)
    print("鲁棒性汇总 (平均准确率)")
    print("=" * 60)
    for test_name, xs, res in [
        ('高斯噪声', sigmas, gauss_results),
        ('随机遮挡', ratios, occ_results),
        ('FGSM', epsilons, fgsm_results),
        ('PGD-10', epsilons, pgd_results),
    ]:
        print(f"\n{test_name}:")
        for name in names:
            avg = sum(res[name]) / len(res[name])
            decay = res[name][0] - res[name][-1]
            print(f"  {name:15s}: 平均 {avg:.2%}, 最大衰减 {decay:+.2%}")

    print(f"\n[所有结果已保存] {output_dir}")


# ============================================================
# 保存与绘图
# ============================================================

def save_csv(output_dir, filename, x_label, xs, names, results):
    path = os.path.join(output_dir, filename)
    with open(path, 'w') as f:
        header = f"{x_label}," + ",".join(names) + "\n"
        f.write(header)
        for i, x in enumerate(xs):
            vals = ",".join(f"{results[n][i]:.6f}" for n in names)
            f.write(f"{x},{vals}\n")
    print(f"[CSV] {path}")


def plot_comparison(xs, results, names, xlabel, title, save_path,
                    xlim=None, key_xs=None):
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, ax = plt.subplots(figsize=(10, 6))

    for name in names:
        ys = [a * 100 for a in results[name]]
        ax.plot(xs, ys, f'{MARKERS[name]}{STYLES[name]}',
                color=COLORS[name], linewidth=2, markersize=5, label=name)

    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel('Test Accuracy (%)', fontsize=13)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)
    if xlim:
        ax.set_xlim(xlim)

    if key_xs:
        for name in names:
            for x in key_xs:
                idx = min(range(len(xs)), key=lambda i: abs(xs[i] - x))
                val = results[name][idx] * 100
                offset_y = ANNOT_OFFSETS.get(name, 0)
                ax.annotate(f'{val:.1f}%', (xs[idx], val),
                           textcoords="offset points", xytext=(0, offset_y),
                           ha='center', fontsize=7, color=COLORS[name])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[图] {save_path}")


def plot_attack_comparison(epsilons, fgsm_results, pgd_results, names, save_path):
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    for ax, title, results in [(ax1, 'FGSM', fgsm_results), (ax2, 'PGD-10', pgd_results)]:
        for name in names:
            ys = [a * 100 for a in results[name]]
            ax.plot(epsilons, ys, f'{MARKERS[name]}{STYLES[name]}',
                    color=COLORS[name], linewidth=2, markersize=6, label=name)

            for i, eps in enumerate(epsilons):
                offset_y = 10 if name == 'Adversarial' else (-15 if name == 'Control' else -30)
                ax.annotate(f'{ys[i]:.1f}%', (eps, ys[i]),
                           textcoords="offset points", xytext=(0, offset_y),
                           ha='center', fontsize=7, color=COLORS[name])

        ax.set_xlabel('Attack ε', fontsize=13)
        ax.set_ylabel('Test Accuracy (%)', fontsize=13)
        ax.set_title(f'{title} Attack', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.01, 0.31)
        ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[图] {save_path}")


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='对抗单元 vs Transformer 鲁棒性对比')
    parser.add_argument('--mode', choices=['train', 'train-dual', 'compare'], required=True)
    parser.add_argument('--dataset', choices=['mnist', 'fashion'], default='mnist',
                        help='数据集: mnist 或 fashion (FashionMNIST)')
    # 训练参数 (单路 Transformer)
    parser.add_argument('--checkpoint', type=str, default='experiments/checkpoints/transformer_exp')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--target-acc', type=float, default=0.93, dest='target_acc')
    parser.add_argument('--d-model', type=int, default=80, dest='d_model')
    parser.add_argument('--nhead', type=int, default=4)
    parser.add_argument('--dim-ff', type=int, default=256, dest='dim_ff')
    parser.add_argument('--n-layers', type=int, default=3, dest='n_layers')
    # 训练参数 (双路对抗 Transformer) — 每路约为单路一半
    parser.add_argument('--dual-d-model', type=int, default=56, dest='dual_d_model')
    parser.add_argument('--dual-nhead', type=int, default=4, dest='dual_nhead')
    parser.add_argument('--dual-dim-ff', type=int, default=180, dest='dual_dim_ff')
    parser.add_argument('--dual-n-layers', type=int, default=3, dest='dual_n_layers')
    # 对比参数
    parser.add_argument('--adv-checkpoint', type=str, default=None,
                        dest='adv_checkpoint')
    parser.add_argument('--tf-checkpoint', type=str, default='experiments/checkpoints/transformer_exp',
                        dest='tf_checkpoint')
    parser.add_argument('--dual-tf-checkpoint', type=str,
                        default='experiments/checkpoints/dual_tf_exp',
                        dest='dual_tf_checkpoint')
    args = parser.parse_args()

    if args.mode == 'train':
        run_train_transformer(args)
    elif args.mode == 'train-dual':
        run_train_dual_transformer(args)
    elif args.mode == 'compare':
        run_compare(args)


if __name__ == '__main__':
    main()
