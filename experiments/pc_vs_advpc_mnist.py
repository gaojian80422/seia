"""
纯预测编码 vs 双路对抗预测编码 — MNIST 鲁棒性对比实验

两个模型, 参数量相同 (~203,530), 完全不使用 BP (loss.backward()):
  1. PCNet（单路预测编码）: W1: 784→256 (ReLU), W2: 256→10
  2. AdvPCNet（双路对抗预测编码）:
     W1+: 784→128 (ReLU, 梯度下降 min error)
     W1-: 784→128 (ReLU, spectral norm, 梯度上升 max error)
     concat → 256 → W2: 256→10 (梯度下降 min error)

训练算法: 预测编码 (Predictive Coding), 纯局部 Hebbian 式权重更新, 无 backward()

用法:
  训练:       python pc_vs_advpc_mnist.py --mode train
  鲁棒性测试: python pc_vs_advpc_mnist.py --mode robustness --checkpoint checkpoints/pc_exp
  全部:       python pc_vs_advpc_mnist.py --mode all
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
# 预测编码核心: 推理 + 局部权重更新（完全无 BP）
# ============================================================

def _apply_act(pre_act, act_fn):
    """激活函数：relu 或 tanh"""
    if act_fn == 'relu':
        return F.relu(pre_act)
    else:
        return torch.tanh(pre_act)


def _act_deriv(pre_act, act_fn):
    """激活函数导数：relu' 或 tanh'"""
    if act_fn == 'relu':
        return (pre_act > 0).float()
    else:
        t = torch.tanh(pre_act)
        return 1 - t * t


def pc_infer(W1, W2, x, target, n_iters=20, alpha=0.1, act_fn='tanh'):
    """
    预测编码推理: 固定 μ_0=x, μ_2=target, 迭代更新 μ_1
    返回 (mu1, e1, e2, pre_act1) 用于后续权重更新

    act_fn='tanh': tanh 输出 ∈ [-1,1]，天然有界，无需 mu1_clamp。
      tanh'(z) = 1-tanh²(z)，大 |z| 时趋 0 → 自然梯度阻尼。

    详见 spec §3 预测编码原理
    """
    # 前向初始化 μ_1
    pre_act1 = x @ W1.t()  # [B, hidden]
    mu1 = _apply_act(pre_act1, act_fn)

    for _ in range(n_iters):
        # 预测误差
        pre_act1 = x @ W1.t()
        pred1 = _apply_act(pre_act1, act_fn)
        e1 = mu1 - pred1          # [B, hidden]
        e2 = target - mu1 @ W2.t()  # [B, output]

        # μ_1 梯度: ∂E/∂μ_1 = e1 - W2^T · e2
        grad_mu1 = e1 - e2 @ W2  # [B, hidden]
        mu1 = mu1 - alpha * grad_mu1

    # 最终误差（用更新后的 mu1 计算）
    pre_act1 = x @ W1.t()
    pred1 = _apply_act(pre_act1, act_fn)
    e1 = mu1 - pred1
    e2 = target - mu1 @ W2.t()

    return mu1, e1, e2, pre_act1


def pc_weight_update(W1, W2, x, mu1, e1, e2, pre_act1, lr, descent=True,
                     act_fn='tanh'):
    """
    纯局部权重更新（无 backward()）
    ∂E/∂W1 = -(e1 ⊙ act'(W1·x))^T · x / B
    ∂E/∂W2 = -(e2)^T · μ_1 / B
    descent=True: W += lr·dW (梯度下降)
    descent=False: W -= lr·dW (梯度上升)
    """
    B = x.size(0)
    act_d = _act_deriv(pre_act1, act_fn)  # [B, hidden]

    # dW1 = (e1 ⊙ act')^T · x / B  (∂E/∂W1 = -dW1)
    dW1 = (e1 * act_d).t() @ x / B  # [hidden, input]

    # dW2 = e2^T · μ_1 / B  (∂E/∂W2 = -dW2)
    dW2 = e2.t() @ mu1 / B  # [output, hidden]

    if descent:
        W1.data += lr * dW1
        W2.data += lr * dW2
    else:
        W1.data -= lr * dW1
        W2.data -= lr * dW2


# ============================================================
# 模型定义: PCNet（单路预测编码）
# ============================================================

class PCNet(nn.Module):
    """
    单路预测编码网络: W1: 784→256 (tanh), W2: 256→10
    参数量: 784*256 + 256 + 256*10 + 10 = 203,530
    """

    def __init__(self, d_in=784, d_hidden=256, d_out=10):
        super().__init__()
        self.W1 = nn.Linear(d_in, d_hidden)
        self.W2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        """推理时直接前向传播（无迭代）"""
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = torch.tanh(self.W1(x))
        return self.W2(h)

    def pc_train_step(self, x, labels, pc_iters=20, pc_alpha=0.1, lr=0.001):
        """
        单步 PC 训练（完全无 backward()）
        返回 loss 值（用于日志）
        """
        if x.dim() > 2:
            x = x.view(x.size(0), -1)

        target = F.one_hot(labels, 10).float()

        mu1, e1, e2, pre_act1 = pc_infer(
            self.W1.weight, self.W2.weight, x, target,
            n_iters=pc_iters, alpha=pc_alpha, act_fn='tanh'
        )

        # 局部权重更新
        pc_weight_update(
            self.W1.weight, self.W2.weight,
            x, mu1, e1, e2, pre_act1, lr, descent=True, act_fn='tanh'
        )

        # bias 更新
        act_d = _act_deriv(pre_act1, 'tanh')
        self.W1.bias.data += lr * (e1 * act_d).mean(0)
        self.W2.bias.data += lr * e2.mean(0)

        # 返回总预测误差作为 loss
        loss = 0.5 * (e1.pow(2).sum() + e2.pow(2).sum()) / x.size(0)
        return loss.item()


# ============================================================
# 模型定义: AdvPCNet（双路对抗预测编码）
# ============================================================

class AdvPCNet(nn.Module):
    """
    双路对抗预测编码网络:
      W1+: 784→128 (tanh, 梯度下降 min error)
      W1-: 784→128 (tanh, spectral norm, 梯度上升 max error)
      concat → 256 → W2: 256→10 (梯度下降 min error)
    参数量: 784*128*2 + 128*2 + 256*10 + 10 = 203,530

    tanh 的关键作用：输出 ∈ [-1,1] 天然有界，tanh'→0 阻尼大梯度，
    使对抗路径的梯度上升不会引发正反馈爆炸。
    """

    def __init__(self, d_in=784, d_half=128, d_out=10):
        super().__init__()
        self.d_half = d_half
        self.W1_pos = nn.Linear(d_in, d_half)
        self.W1_neg = nn.Linear(d_in, d_half)
        # spectral norm 约束 W1_neg
        spectral_norm(self.W1_neg)
        self.W2 = nn.Linear(d_half * 2, d_out)

    def forward(self, x):
        """推理时直接前向传播（无迭代）"""
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h_pos = torch.tanh(self.W1_pos(x))
        h_neg = torch.tanh(self.W1_neg(x))
        h = torch.cat([h_pos, h_neg], dim=-1)
        return self.W2(h)

    def pc_train_step(self, x, labels, pc_iters=20, pc_alpha=0.1, lr=0.001,
                      adv_lr_scale=0.1, adv_grad_clip=1.0):
        """
        双路 PC 训练（完全无 backward()）

        对标 BP 对抗训练的 PC 实现：
        - PC 推理：两路合作 minimize E（tanh 天然有界，无需 mu1_clamp）
        - W1_pos：标准 PC 梯度下降（descent on e1_pos）
        - W1_neg：反转 PC 收敛后的 e1_neg 方向（ascent on converged PC energy）
          收敛后的 e1_neg 已融合自下而上的局部结构 + 自上而下的任务信号，
          反转它 = 任务相关的结构化对抗（对标 BP 中的梯度反转）
        - W2：标准 PC 梯度下降（descent on e2）

        稳定性由 tanh + spectral_norm 双重保证：
        tanh ∈ [-1,1] 且 tanh'→0 阻尼大梯度 → e1_neg 有界且自然衰减
        """
        if x.dim() > 2:
            x = x.view(x.size(0), -1)

        target = F.one_hot(labels, 10).float()
        B = x.size(0)
        d_half = self.d_half

        # 获取权重（W1_neg.weight 触发 spectral norm hook 返回归一化权重）
        W1_pos_w = self.W1_pos.weight  # [128, 784]
        W1_neg_w = self.W1_neg.weight  # [128, 784] (已归一化)
        W2_w = self.W2.weight          # [10, 256]

        # 拼接为虚拟 W1: [256, 784]，PC 推理中两路合作
        W1_full = torch.cat([W1_pos_w, W1_neg_w], dim=0)

        # PC 推理（两路合作 minimize E, tanh 天然有界）
        mu1, e1, e2, pre_act1 = pc_infer(
            W1_full, W2_w, x, target,
            n_iters=pc_iters, alpha=pc_alpha, act_fn='tanh'
        )

        # 分割回两路
        e1_pos = e1[:, :d_half]
        e1_neg = e1[:, d_half:]
        pre_act1_pos = pre_act1[:, :d_half]
        pre_act1_neg = pre_act1[:, d_half:]

        act_d_pos = _act_deriv(pre_act1_pos, 'tanh')
        act_d_neg = _act_deriv(pre_act1_neg, 'tanh')

        # --- W1+ 标准 PC 梯度下降（descent on E → W += lr·dW）---
        dW1_pos = (e1_pos * act_d_pos).t() @ x / B
        self.W1_pos.weight.data += lr * dW1_pos
        self.W1_pos.bias.data += lr * (e1_pos * act_d_pos).mean(0)

        # --- W1- 反转 PC 梯度（ascent on E → W -= adv_lr·dW）---
        # dW1_neg 来自收敛后的 e1_neg（含局部结构+任务信号），反转即结构化对抗
        # tanh' 天然阻尼：|W1_neg·x| 大时 tanh'→0 → dW1_neg 自动衰减
        dW1_neg = (e1_neg * act_d_neg).t() @ x / B
        db1_neg = (e1_neg * act_d_neg).mean(0)

        # 裁剪对抗梯度范数（额外安全保证）
        adv_norm = dW1_neg.norm()
        if adv_norm > adv_grad_clip:
            clip_scale = adv_grad_clip / adv_norm
            dW1_neg = dW1_neg * clip_scale
            db1_neg = db1_neg * clip_scale

        adv_lr = lr * adv_lr_scale
        # 梯度上升: W -= adv_lr·dW（反向更新，对标 BP 梯度反转）
        if hasattr(self.W1_neg, 'weight_orig'):
            self.W1_neg.weight_orig.data -= adv_lr * dW1_neg
        else:
            self.W1_neg.weight.data -= adv_lr * dW1_neg
        self.W1_neg.bias.data -= adv_lr * db1_neg

        # W2 梯度下降（∂E/∂W = -dW，下降 → W += lr·dW）
        dW2 = e2.t() @ mu1 / B
        self.W2.weight.data += lr * dW2
        self.W2.bias.data += lr * e2.mean(0)

        loss = 0.5 * (e1.pow(2).sum() + e2.pow(2).sum()) / B
        return loss.item()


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


def get_data(batch_train=256, batch_test=1000):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_set = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_set = datasets.MNIST('./data', train=False, transform=transform)
    return (DataLoader(train_set, batch_size=batch_train, shuffle=True),
            DataLoader(test_set, batch_size=batch_test))


# ============================================================
# 训练
# ============================================================

def run_train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    print(f"PC 参数: iters={args.pc_iters}, alpha={args.pc_alpha}, lr={args.lr}")
    print(f"对抗参数: adv_lr_scale={args.adv_lr_scale}, adv_grad_clip={args.adv_grad_clip}")

    train_loader, test_loader = get_data()

    # 创建两个模型
    pc_model = PCNet().to(device)
    advpc_model = AdvPCNet().to(device)

    print(f"\nPCNet 参数量:    {count_params(pc_model):,}")
    print(f"AdvPCNet 参数量: {count_params(advpc_model):,}")
    print(f"目标: 达到 {args.target_acc:.0%} 即停, 最多 {args.epochs} epochs\n")

    os.makedirs(args.checkpoint, exist_ok=True)

    # 分别训练两个模型
    for model_name, model in [('PCNet', pc_model), ('AdvPCNet', advpc_model)]:
        print(f"\n{'='*60}")
        print(f"训练 {model_name}")
        print(f"{'='*60}")

        best_acc = 0.0
        train_log = []

        for epoch in range(args.epochs):
            t0 = time.time()
            model.train()
            loss_sum = 0.0
            n_batches = 0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                kwargs = dict(
                    pc_iters=args.pc_iters,
                    pc_alpha=args.pc_alpha,
                    lr=args.lr
                )
                if model_name == 'AdvPCNet':
                    kwargs['adv_lr_scale'] = args.adv_lr_scale
                    kwargs['adv_grad_clip'] = args.adv_grad_clip
                loss = model.pc_train_step(images, labels, **kwargs)
                loss_sum += loss
                n_batches += 1

            acc = evaluate(model, test_loader, device)
            elapsed = time.time() - t0
            avg_loss = loss_sum / n_batches

            train_log.append({
                'epoch': epoch + 1, 'loss': avg_loss, 'acc': acc
            })
            print(f"Epoch {epoch+1:3d} | loss={avg_loss:.4f} acc={acc:.2%} | {elapsed:.1f}s")

            if acc > best_acc:
                best_acc = acc
                # 保存最佳检查点
                torch.save(model.state_dict(),
                           os.path.join(args.checkpoint, f'{model_name.lower()}_best.pt'))

            if acc >= args.target_acc:
                print(f"  >>> 达到 {acc:.2%} >= {args.target_acc:.0%}, 停止训练")
                break

        # 保存最终检查点和日志
        torch.save(model.state_dict(),
                   os.path.join(args.checkpoint, f'{model_name.lower()}_final.pt'))

        with open(os.path.join(args.checkpoint, f'{model_name.lower()}_log.json'), 'w') as f:
            json.dump(train_log, f, indent=2)

        print(f"[{model_name}] 最佳精度: {best_acc:.2%}, epoch {epoch+1}")

    # 保存 meta
    meta = {
        'pc_params': count_params(pc_model),
        'advpc_params': count_params(advpc_model),
        'pc_iters': args.pc_iters,
        'pc_alpha': args.pc_alpha,
        'lr': args.lr,
        'target_acc': args.target_acc,
    }
    with open(os.path.join(args.checkpoint, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n[已保存] {args.checkpoint}")

    # 绘制训练曲线
    plot_training_curves(args.checkpoint)


def plot_training_curves(ckpt_dir):
    """绘制两个模型的训练曲线"""
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = {'PCNet': '#3498db', 'AdvPCNet': '#e74c3c'}

    for name in ['PCNet', 'AdvPCNet']:
        log_path = os.path.join(ckpt_dir, f'{name.lower()}_log.json')
        if not os.path.exists(log_path):
            continue
        with open(log_path) as f:
            log = json.load(f)

        epochs = [e['epoch'] for e in log]
        losses = [e['loss'] for e in log]
        accs = [e['acc'] * 100 for e in log]

        ax1.plot(epochs, losses, color=colors[name], linewidth=1.5, label=name)
        ax2.plot(epochs, accs, color=colors[name], linewidth=1.5, label=name)

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('PC Loss')
    ax1.set_title('Training Loss', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Test Accuracy (%)')
    ax2.set_title('Test Accuracy', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(ckpt_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[图] {save_path}")


# ============================================================
# 鲁棒性测试
# ============================================================

COLORS = {'PCNet': '#3498db', 'AdvPCNet': '#e74c3c'}
MARKERS = {'PCNet': 'o', 'AdvPCNet': 's'}
STYLES = {'PCNet': '-', 'AdvPCNet': '--'}
ANNOT_OFFSETS = {'PCNet': 12, 'AdvPCNet': -14}


def run_robustness(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    _, test_loader = get_data()

    # 加载模型
    models = {}
    for name, cls in [('PCNet', PCNet), ('AdvPCNet', AdvPCNet)]:
        model = cls().to(device)
        ckpt_path = os.path.join(args.checkpoint, f'{name.lower()}_best.pt')
        if not os.path.exists(ckpt_path):
            ckpt_path = os.path.join(args.checkpoint, f'{name.lower()}_final.pt')
        if not os.path.exists(ckpt_path):
            print(f"[跳过] {name}: 未找到检查点 {ckpt_path}")
            continue
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()
        models[name] = model
        acc = evaluate(model, test_loader, device)
        print(f"  {name}: {count_params(model):,} params, 基准精度 {acc:.2%}")

    if len(models) < 2:
        print("[错误] 需要至少两个模型检查点")
        return

    names = list(models.keys())
    output_dir = os.path.join(args.checkpoint, 'robustness')
    os.makedirs(output_dir, exist_ok=True)

    # 确定要运行的测试
    noise_tests = args.noise if args.noise != 'all' else ['gaussian', 'occlusion', 'adversarial']
    if isinstance(noise_tests, str):
        noise_tests = [noise_tests]

    all_results = {}

    # 1. 高斯噪声
    if 'gaussian' in noise_tests:
        print(f"\n{'='*60}")
        print("1. 高斯噪声鲁棒性 (σ = 0.0 ~ 2.0)")
        print(f"{'='*60}")
        sigmas = [round(i * 0.1, 1) for i in range(21)]
        gauss_results = {n: [] for n in names}

        for sigma in sigmas:
            row = []
            for name in names:
                acc = evaluate_noisy(models[name], test_loader, device, sigma)
                gauss_results[name].append(acc)
                row.append(f"{acc:.2%}")
            print(f"σ={sigma:4.1f} | " + " | ".join(
                f"{n}={r}" for n, r in zip(names, row)))

        save_csv(output_dir, 'gaussian_noise.csv', 'sigma', sigmas, names, gauss_results)
        plot_comparison(sigmas, gauss_results, names,
                        'Gaussian Noise σ', 'Gaussian Noise Robustness (PC vs AdvPC)',
                        os.path.join(output_dir, 'gaussian_noise.png'),
                        xlim=(-0.02, 2.02),
                        key_xs=[0.0, 0.5, 1.0, 1.5, 2.0])
        all_results['gaussian'] = (sigmas, gauss_results)

    # 2. 随机遮挡
    if 'occlusion' in noise_tests:
        print(f"\n{'='*60}")
        print("2. 随机遮挡鲁棒性 (0% ~ 100%)")
        print(f"{'='*60}")
        ratios = [round(i * 0.1, 1) for i in range(11)]
        occ_results = {n: [] for n in names}

        for ratio in ratios:
            row = []
            for name in names:
                acc = evaluate_occluded(models[name], test_loader, device, ratio)
                occ_results[name].append(acc)
                row.append(f"{acc:.2%}")
            print(f"遮挡={ratio*100:4.0f}% | " + " | ".join(
                f"{n}={r}" for n, r in zip(names, row)))

        save_csv(output_dir, 'occlusion.csv', 'occlusion_ratio', ratios, names, occ_results)
        plot_comparison([r * 100 for r in ratios], occ_results, names,
                        'Occlusion Ratio (%)', 'Random Occlusion Robustness (PC vs AdvPC)',
                        os.path.join(output_dir, 'occlusion.png'),
                        xlim=(-1, 102))
        all_results['occlusion'] = (ratios, occ_results)

    # 3. FGSM + PGD
    if 'adversarial' in noise_tests:
        epsilons = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

        # FGSM
        print(f"\n{'='*60}")
        print("3. FGSM 对抗攻击 (ε = 0.0 ~ 0.3)")
        print(f"{'='*60}")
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
                f"{n}={r}" for n, r in zip(names, row)))

        save_csv(output_dir, 'fgsm.csv', 'epsilon', epsilons, names, fgsm_results)

        # PGD-10
        print(f"\n{'='*60}")
        print("4. PGD-10 对抗攻击 (ε = 0.0 ~ 0.3)")
        print(f"{'='*60}")
        pgd_results = {n: [] for n in names}

        for eps in epsilons:
            row = []
            for name in names:
                if eps == 0:
                    acc = evaluate(models[name], test_loader, device)
                else:
                    atk = torchattacks.PGD(models[name], eps=eps, alpha=eps / 4, steps=10)
                    acc = evaluate_under_attack(models[name], atk, test_loader, device)
                pgd_results[name].append(acc)
                row.append(f"{acc:.2%}")
            print(f"ε={eps:.2f} | " + " | ".join(
                f"{n}={r}" for n, r in zip(names, row)))

        save_csv(output_dir, 'pgd.csv', 'epsilon', epsilons, names, pgd_results)

        # FGSM + PGD 合并绘图
        plot_attack_comparison(epsilons, fgsm_results, pgd_results, names,
                               os.path.join(output_dir, 'adversarial_attack.png'))
        all_results['fgsm'] = (epsilons, fgsm_results)
        all_results['pgd'] = (epsilons, pgd_results)

    # 汇总
    print(f"\n{'='*60}")
    print("鲁棒性汇总 (平均准确率)")
    print(f"{'='*60}")
    test_labels = {
        'gaussian': '高斯噪声', 'occlusion': '随机遮挡',
        'fgsm': 'FGSM', 'pgd': 'PGD-10'
    }
    for key, (xs, res) in all_results.items():
        print(f"\n{test_labels[key]}:")
        for name in names:
            avg = sum(res[name]) / len(res[name])
            decay = res[name][0] - res[name][-1]
            print(f"  {name:10s}: 平均 {avg:.2%}, 最大衰减 {decay:+.2%}")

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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, title, results in [(ax1, 'FGSM', fgsm_results), (ax2, 'PGD-10', pgd_results)]:
        for name in names:
            ys = [a * 100 for a in results[name]]
            ax.plot(epsilons, ys, f'{MARKERS[name]}{STYLES[name]}',
                    color=COLORS[name], linewidth=2, markersize=6, label=name)

            for i, eps in enumerate(epsilons):
                offset_y = ANNOT_OFFSETS.get(name, 0)
                ax.annotate(f'{ys[i]:.1f}%', (eps, ys[i]),
                           textcoords="offset points", xytext=(0, offset_y),
                           ha='center', fontsize=7, color=COLORS[name])

        ax.set_xlabel('Attack ε', fontsize=13)
        ax.set_ylabel('Test Accuracy (%)', fontsize=13)
        ax.set_title(f'{title} Attack (PC vs AdvPC)', fontsize=13, fontweight='bold')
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
    parser = argparse.ArgumentParser(
        description='纯预测编码 vs 双路对抗预测编码 MNIST 实验（完全无 BP）')
    parser.add_argument('--mode', choices=['train', 'robustness', 'all'],
                        required=True, help='train: 训练, robustness: 鲁棒性测试, all: 全部')
    parser.add_argument('--checkpoint', type=str,
                        default='experiments/checkpoints/pc_exp',
                        help='检查点目录')
    parser.add_argument('--target-acc', type=float, default=0.93, dest='target_acc',
                        help='目标精度 (默认 0.93)')
    parser.add_argument('--epochs', type=int, default=500, help='最大 epoch')
    parser.add_argument('--noise', type=str, default='all',
                        choices=['gaussian', 'occlusion', 'adversarial', 'all'],
                        help='鲁棒性测试类型')
    # PC 参数
    parser.add_argument('--pc-iters', type=int, default=20, dest='pc_iters',
                        help='PC 推理迭代次数 (默认 20)')
    parser.add_argument('--pc-alpha', type=float, default=0.1, dest='pc_alpha',
                        help='PC 推理学习率 (默认 0.1)')
    parser.add_argument('--lr', type=float, default=0.001, help='权重更新学习率 (默认 0.001)')
    # 对抗路径参数
    parser.add_argument('--adv-lr-scale', type=float, default=0.1, dest='adv_lr_scale',
                        help='对抗路径学习率缩放 (默认 0.1)')
    parser.add_argument('--adv-grad-clip', type=float, default=1.0, dest='adv_grad_clip',
                        help='对抗路径梯度范数裁剪 (默认 1.0)')

    args = parser.parse_args()

    if args.mode == 'train':
        run_train(args)
    elif args.mode == 'robustness':
        run_robustness(args)
    elif args.mode == 'all':
        run_train(args)
        run_robustness(args)


if __name__ == '__main__':
    main()
