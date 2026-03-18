"""Step 55 预实验：GloVe 300D 特征结构分析。

分析词向量 300 个维度之间的相关性结构，决定 anchor 空间维度。

输出：
- devlog/log/step55-glove-preanalysis.log
- devlog/log/step55-glove-eigenvalues.png
- devlog/log/step55-glove-pca-2d.png
"""
import os
import sys
import logging
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(__file__))
from utils_glove import load_glove, build_word_classification_dataset

# --- 日志 ---
os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step55-glove-preanalysis.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


def log_print(msg: str) -> None:
    log.info(msg)
    for h in log.handlers:
        h.flush()


# --- 种子词 ---
SEED_WORDS = {
    'animal': ['dog', 'cat', 'lion', 'tiger', 'bear', 'horse', 'bird', 'fish',
               'wolf', 'deer', 'elephant', 'monkey'],
    'color': ['red', 'blue', 'green', 'yellow', 'white', 'black', 'purple',
              'orange', 'pink', 'brown', 'gray', 'golden'],
    'profession': ['teacher', 'doctor', 'engineer', 'lawyer', 'nurse', 'scientist',
                   'artist', 'writer', 'chef', 'pilot', 'farmer', 'musician'],
    'food': ['bread', 'rice', 'meat', 'cheese', 'soup', 'cake', 'pasta',
             'salad', 'butter', 'cream', 'sauce', 'pie'],
    'sport': ['football', 'basketball', 'tennis', 'baseball', 'soccer', 'hockey',
              'golf', 'boxing', 'swimming', 'volleyball', 'rugby', 'cricket'],
    'country': ['china', 'france', 'japan', 'germany', 'india', 'brazil',
                'russia', 'canada', 'australia', 'mexico', 'italy', 'spain'],
}


def main():
    log_print("=" * 60)
    log_print("Step 55 预实验：GloVe 300D 特征结构分析")
    log_print("=" * 60)

    # 1. 加载 GloVe
    log_print("\n--- 加载 GloVe ---")
    word2vec, vocab = load_glove(max_vocab=50000)
    log_print(f"筛选后词表: {len(vocab)} 词")

    # 2. 构建词分类数据集
    log_print("\n--- 构建词分类数据集 ---")
    train_x, train_y, test_x, test_y, class_names = build_word_classification_dataset(
        word2vec, vocab, SEED_WORDS,
        top_k=30, ambiguity_threshold=0.1, max_per_class=150
    )
    log_print(f"训练集: {train_x.shape}, 测试集: {test_x.shape}")
    log_print(f"类别: {class_names}")
    for i, name in enumerate(class_names):
        n_train = (train_y == i).sum().item()
        n_test = (test_y == i).sum().item()
        log_print(f"  {name}: train={n_train}, test={n_test}")

    # 3. 特征相关性分析
    log_print("\n--- 300 维特征相关性分析 ---")
    all_x = torch.cat([train_x, test_x], dim=0).numpy()
    corr_matrix = np.corrcoef(all_x.T)  # (300, 300)
    log_print(f"相关矩阵: {corr_matrix.shape}")

    # 特征值分解
    eigenvalues = np.linalg.eigvalsh(corr_matrix)
    eigenvalues = np.sort(eigenvalues)[::-1]
    cumulative_var = np.cumsum(eigenvalues) / np.sum(eigenvalues)

    log_print(f"\n累积解释方差比:")
    for d in [2, 4, 8, 16, 32, 64, 128]:
        if d <= len(cumulative_var):
            log_print(f"  前 {d:3d} 维: {cumulative_var[d-1]:.4f}")

    # 4. 特征值谱图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(range(1, min(51, len(eigenvalues)+1)), eigenvalues[:50], 'b.-')
    axes[0].set_xlabel('Component')
    axes[0].set_ylabel('Eigenvalue')
    axes[0].set_title('GloVe 300D Eigenvalue Spectrum (top 50)')
    axes[0].axvline(x=16, color='r', linestyle='--', label='d=16')
    axes[0].axvline(x=32, color='orange', linestyle='--', label='d=32')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(1, min(101, len(cumulative_var)+1)), cumulative_var[:100], 'g.-')
    axes[1].set_xlabel('Components')
    axes[1].set_ylabel('Cumulative Variance Ratio')
    axes[1].set_title('Cumulative Variance Explained')
    axes[1].axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='50%')
    axes[1].axhline(y=0.8, color='orange', linestyle='--', alpha=0.5, label='80%')
    axes[1].axvline(x=16, color='r', linestyle='--', alpha=0.5, label='d=16')
    axes[1].axvline(x=32, color='orange', linestyle='--', alpha=0.5, label='d=32')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('devlog/log/step55-glove-eigenvalues.png', dpi=150)
    log_print(f"\n特征值谱 → devlog/log/step55-glove-eigenvalues.png")

    # 5. 词的 PCA 2D 可视化
    log_print("\n--- 词嵌入 PCA 2D 投影 ---")
    pca = PCA(n_components=2)
    all_2d = pca.fit_transform(all_x)
    all_y_np = torch.cat([train_y, test_y], dim=0).numpy()

    plt.figure(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    for i, name in enumerate(class_names):
        mask = all_y_np == i
        plt.scatter(all_2d[mask, 0], all_2d[mask, 1], c=[colors[i]],
                    label=f"{name} ({mask.sum()})", alpha=0.6, s=20)
    plt.legend()
    plt.title(f'Word Embeddings PCA 2D (var explained: {pca.explained_variance_ratio_.sum():.3f})')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('devlog/log/step55-glove-pca-2d.png', dpi=150)
    log_print(f"PCA 2D → devlog/log/step55-glove-pca-2d.png")

    # 6. MDS anchor 空间分析（特征维度嵌入）
    log_print("\n--- MDS anchor 空间分析 (300 特征 → 16D) ---")
    dist_matrix = 1 - np.abs(corr_matrix)
    np.fill_diagonal(dist_matrix, 0)

    # 用 torch 版 MDS（复用 compute_mds_anchors 的逻辑）
    D_sq = torch.tensor(dist_matrix ** 2, dtype=torch.float32)
    d = 300
    H = torch.eye(d) - torch.ones(d, d) / d
    B = -0.5 * H @ D_sq @ H
    eigenvalues_mds, eigenvectors_mds = torch.linalg.eigh(B)
    idx = torch.argsort(eigenvalues_mds, descending=True)[:16]
    top_vals = eigenvalues_mds[idx].clamp(min=0)
    top_vecs = eigenvectors_mds[:, idx]
    anchors_16d = top_vecs * torch.sqrt(top_vals).unsqueeze(0)

    # MDS 特征值谱
    all_mds_eigs = eigenvalues_mds.sort(descending=True).values
    positive_eigs = all_mds_eigs[all_mds_eigs > 0]
    cum_mds = torch.cumsum(positive_eigs, 0) / positive_eigs.sum()

    log_print(f"MDS 正特征值数: {len(positive_eigs)} / 300")
    log_print(f"MDS 累积方差:")
    for d_check in [2, 4, 8, 16, 32]:
        if d_check <= len(cum_mds):
            log_print(f"  前 {d_check:3d} 维: {cum_mds[d_check-1]:.4f}")

    # 归一化到 [0,1]
    a_min = anchors_16d.min(0).values
    a_max = anchors_16d.max(0).values
    anchors_norm = (anchors_16d - a_min) / (a_max - a_min + 1e-8)
    log_print(f"\nAnchor 16D 形状: {anchors_norm.shape}")
    log_print(f"  各维度标准差: {anchors_norm.std(0).numpy()[:8]}...")

    # 7. 决策
    log_print("\n" + "=" * 60)
    log_print("决策:")
    corr_var_16 = cumulative_var[15] if len(cumulative_var) > 15 else 0
    mds_var_16 = cum_mds[15].item() if len(cum_mds) > 15 else 0

    log_print(f"  相关矩阵特征值 16D 累积方差: {corr_var_16:.4f}")
    log_print(f"  MDS 距离矩阵 16D 累积方差: {mds_var_16:.4f}")

    if mds_var_16 >= 0.5:
        log_print(f"  → d_space=16 可行（MDS 方差 {mds_var_16:.3f} >= 0.5）")
    else:
        log_print(f"  → d_space=16 可能不足（MDS 方差 {mds_var_16:.3f} < 0.5）")
        for d_check in [32, 64]:
            if d_check <= len(cum_mds):
                log_print(f"     d_space={d_check}: MDS 方差 = {cum_mds[d_check-1]:.4f}")
    log_print("=" * 60)


if __name__ == '__main__':
    main()
