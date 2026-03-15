"""
对抗 Cell vs 标准 Cell — MNIST 对比实验。

对比方案：
  - 标准 Cell：unit_type="standard"，encoder = Linear+Tanh
  - 对抗 Cell：unit_type="adversarial"，encoder = AdversarialEncoder

训练方式：
  输入 784 维展平图像 → Cell.encode(x) → PI 编码 → projection head → 10 类输出
  损失 MSE(output, one_hot_label)
  标准 Cell：全部梯度下降
  对抗 Cell：pos+projection 梯度下降，neg 梯度上升
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import SEIAConfig
from src.cell import Cell
from src.adversarial_encoder import AdversarialEncoder


def make_cell_and_proj(unit_type: str, pi_width: int, device: torch.device):
    """创建 Cell + projection head。"""
    config = SEIAConfig(
        input_width=784,
        pi_width=pi_width,
        lr=3e-3,
        unit_type=unit_type,
        lr_neg_ratio=1,
    )
    cell = Cell(config)
    # 将 encoder/decoder 移到 device
    cell.encoder = cell.encoder.to(device)
    cell.decoder = cell.decoder.to(device)

    proj = nn.Linear(pi_width, 10).to(device)

    # 重建 optimizer（参数已在 device 上）
    if unit_type == "adversarial":
        pos_params = cell.encoder.pos_parameters() + list(cell.decoder.parameters()) + list(proj.parameters())
        neg_params = cell.encoder.neg_parameters()
        pos_opt = torch.optim.Adam(pos_params, lr=config.lr)
        neg_opt = torch.optim.Adam(neg_params, lr=config.lr * config.lr_neg_ratio)
    else:
        pos_params = list(cell.encoder.parameters()) + list(cell.decoder.parameters()) + list(proj.parameters())
        pos_opt = torch.optim.Adam(pos_params, lr=config.lr)
        neg_opt = None

    return cell, proj, pos_opt, neg_opt


def train_step(cell, proj, pos_opt, neg_opt, x, target):
    """一步训练。"""
    z = cell.encoder(x)
    output = proj(z)
    loss = F.mse_loss(output, target)

    pos_opt.zero_grad()
    if neg_opt is not None:
        neg_opt.zero_grad()

    loss.backward()

    # 对抗模式：neg 梯度取反
    if neg_opt is not None:
        for p in cell.encoder.neg_parameters():
            if p.grad is not None:
                p.grad.neg_()
        neg_opt.step()

    pos_opt.step()
    return loss.item()


def evaluate(cell, proj, loader, device):
    """评估准确率。"""
    cell.encoder.eval()
    proj.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            x = images.view(images.size(0), -1).to(device)
            z = cell.encoder(x)
            pred = proj(z).argmax(dim=1)
            correct += (pred == labels.to(device)).sum().item()
            total += labels.size(0)
    cell.encoder.train()
    proj.train()
    return correct / total


def run_experiment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_set = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST("./data", train=False, transform=transform)
    train_loader = DataLoader(train_set, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)

    pi_width = 256
    n_epochs = 100000

    # 创建标准 Cell 和对抗 Cell
    std_cell, std_proj, std_opt, _ = make_cell_and_proj("standard", pi_width, device)
    adv_cell, adv_proj, adv_pos_opt, adv_neg_opt = make_cell_and_proj("adversarial", pi_width, device)

    std_params = sum(p.numel() for p in list(std_cell.encoder.parameters()) + list(std_proj.parameters()))
    adv_params = sum(p.numel() for p in list(adv_cell.encoder.parameters()) + list(adv_proj.parameters()))
    print(f"标准 Cell 参数量: {std_params:,}")
    print(f"对抗 Cell 参数量: {adv_params:,}")
    print(f"PI 宽度: {pi_width}, Epochs: {n_epochs}")
    print()

    print(f"{'Epoch':>5} | {'标准 loss':>10} {'标准 acc':>9} | {'对抗 loss':>10} {'对抗 acc':>9} | {'时间':>5}")
    print("-" * 70)

    for epoch in range(n_epochs):
        t0 = time.time()
        std_loss_sum = adv_loss_sum = 0.0
        n = 0

        for images, labels in train_loader:
            x = images.view(images.size(0), -1).to(device)
            target = F.one_hot(labels, 10).float().to(device)

            std_loss_sum += train_step(std_cell, std_proj, std_opt, None, x, target)
            adv_loss_sum += train_step(adv_cell, adv_proj, adv_pos_opt, adv_neg_opt, x, target)
            n += 1

        std_acc = evaluate(std_cell, std_proj, test_loader, device)
        adv_acc = evaluate(adv_cell, adv_proj, test_loader, device)
        elapsed = time.time() - t0

        print(
            f"{epoch+1:5d} | "
            f"{std_loss_sum/n:10.4f} {std_acc:9.2%} | "
            f"{adv_loss_sum/n:10.4f} {adv_acc:9.2%} | "
            f"{elapsed:5.1f}s"
        )

    # 汇总
    std_final = evaluate(std_cell, std_proj, test_loader, device)
    adv_final = evaluate(adv_cell, adv_proj, test_loader, device)
    delta = adv_final - std_final

    print()
    print("=" * 60)
    print("汇总")
    print("=" * 60)
    print(f"标准 Cell 最终准确率: {std_final:.2%}")
    print(f"对抗 Cell 最终准确率: {adv_final:.2%}")
    print(f"差异: {delta:+.2%} ({'对抗更好' if delta > 0 else '标准更好' if delta < 0 else '持平'})")
    print("=" * 60)


if __name__ == "__main__":
    run_experiment()
