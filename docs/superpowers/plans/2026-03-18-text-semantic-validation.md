# 粒子基座文本语义域验证 实现计划

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 验证粒子基座在文本语义数据域（词→句子→序列）上的表现，系统对比三种 anchor 策略。

**Architecture:** 基于 Step 54 版本的 ParticleClassifier，新建实验脚本处理 GloVe 词向量和 AG News 数据。阶段 A/B 复用现有模型，阶段 C 新增 SequenceParticleClassifier（拆分 encode + readout）。

**Tech Stack:** Python 3.10, PyTorch 2.7.1, GloVe 6B 300D, HuggingFace datasets, scikit-learn (MDS/KNN), matplotlib

**Spec:** `docs/superpowers/specs/2026-03-18-text-semantic-validation-design.md`

---

## Chunk 1: 数据准备与预实验

### Task 1: 下载 GloVe 词向量并编写加载工具

**Files:**
- Create: `experiments/utils_glove.py`

- [ ] **Step 1: 下载 GloVe 6B**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && mkdir -p data/glove && cd data/glove && wget -q https://nlp.stanford.edu/data/glove.6B.zip && unzip -o glove.6B.zip glove.6B.300d.txt && rm glove.6B.zip'
```

预期：`data/glove/glove.6B.300d.txt` 约 1GB

- [ ] **Step 2: 编写 GloVe 加载函数**

创建 `experiments/utils_glove.py`：

```python
"""GloVe 词向量加载与处理工具"""
import torch
import numpy as np
from pathlib import Path
from typing import Optional


GLOVE_PATH = Path(__file__).parent.parent / "data" / "glove" / "glove.6B.300d.txt"


def load_glove(path: Optional[Path] = None, max_vocab: int = 50000) -> tuple[dict[str, np.ndarray], list[str]]:
    """加载 GloVe 词向量，返回 (word->vector 字典, 按频率排序的词列表)。

    GloVe 6B 文件中词的顺序即为频率顺序（高频在前）。

    Args:
        path: GloVe 文件路径，默认 data/glove/glove.6B.300d.txt
        max_vocab: 最大词汇量（频率排名前 N）

    Returns:
        word2vec: {word: np.ndarray(300,)} 字典
        vocab: 按频率排序的词列表
    """
    path = path or GLOVE_PATH
    word2vec = {}
    vocab = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= max_vocab:
                break
            parts = line.rstrip().split(' ')
            word = parts[0]
            # 筛选：纯小写英文单词（排除数字、标点、专有名词）
            if not word.isalpha() or not word.islower():
                continue
            vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            if len(vec) != 300:
                continue
            word2vec[word] = vec
            vocab.append(word)
    return word2vec, vocab


def build_word_classification_dataset(
    word2vec: dict[str, np.ndarray],
    vocab: list[str],
    seed_words: dict[str, list[str]],
    top_k: int = 30,
    ambiguity_threshold: float = 0.1,
    max_per_class: int = 150,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """从 GloVe 构建词分类数据集。

    流程：种子词 → 余弦相似度扩展 → 去歧义 → 划分。
    参考 spec 阶段 A 数据构建流程。

    Args:
        word2vec: GloVe word->vector 字典
        vocab: 词表（按频率排序）
        seed_words: {类别名: [种子词列表]}
        top_k: 每个种子词扩展的近邻数
        ambiguity_threshold: 去歧义阈值（与多类别种子词相似度差 < 此值则排除）
        max_per_class: 每类最大词数

    Returns:
        train_x, train_y, test_x, test_y, class_names
    """
    # 构建词向量矩阵用于批量余弦相似度计算
    all_words = list(word2vec.keys())
    all_vecs = np.stack([word2vec[w] for w in all_words])
    # L2 归一化
    norms = np.linalg.norm(all_vecs, axis=1, keepdims=True)
    all_vecs_normed = all_vecs / (norms + 1e-8)

    class_names = list(seed_words.keys())

    # 计算每个类别的种子词平均向量
    class_centroids = {}
    for cls, seeds in seed_words.items():
        vecs = [word2vec[w] for w in seeds if w in word2vec]
        if not vecs:
            raise ValueError(f"类别 '{cls}' 没有有效的种子词")
        centroid = np.mean(vecs, axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        class_centroids[cls] = centroid

    # 对每个种子词扩展 top-K 近邻
    candidates = {cls: set(seeds) for cls, seeds in seed_words.items()}
    for cls, seeds in seed_words.items():
        for seed in seeds:
            if seed not in word2vec:
                continue
            seed_vec = word2vec[seed] / (np.linalg.norm(word2vec[seed]) + 1e-8)
            sims = all_vecs_normed @ seed_vec
            top_indices = np.argsort(sims)[-top_k:][::-1]
            for idx in top_indices:
                candidates[cls].add(all_words[idx])

    # 去歧义：排除与多个类别相似度差值太小的词
    all_seed_words = set()
    for seeds in seed_words.values():
        all_seed_words.update(seeds)

    clean_data = {cls: [] for cls in class_names}
    for cls in class_names:
        for word in candidates[cls]:
            if word not in word2vec:
                continue
            word_vec = word2vec[word] / (np.linalg.norm(word2vec[word]) + 1e-8)
            # 计算与所有类别质心的相似度
            sims_to_classes = {c: float(word_vec @ class_centroids[c]) for c in class_names}
            sorted_sims = sorted(sims_to_classes.values(), reverse=True)
            # 如果与最近类和次近类的差值太小，歧义词
            if len(sorted_sims) > 1 and (sorted_sims[0] - sorted_sims[1]) < ambiguity_threshold:
                # 但种子词保留
                if word in all_seed_words:
                    clean_data[cls].append(word)
                continue
            # 确认此词最近的类别确实是当前类
            best_cls = max(sims_to_classes, key=sims_to_classes.get)
            if best_cls == cls:
                clean_data[cls].append(word)

    # 截断到 max_per_class
    for cls in class_names:
        clean_data[cls] = list(dict.fromkeys(clean_data[cls]))[:max_per_class]

    # 组装数据集
    all_x, all_y = [], []
    for cls_idx, cls in enumerate(class_names):
        for word in clean_data[cls]:
            all_x.append(word2vec[word])
            all_y.append(cls_idx)

    all_x = torch.tensor(np.stack(all_x), dtype=torch.float32)
    all_y = torch.tensor(all_y, dtype=torch.long)

    # 80/20 划分（分层）
    n = len(all_x)
    indices = torch.randperm(n)
    split = int(0.8 * n)
    train_idx, test_idx = indices[:split], indices[split:]

    return all_x[train_idx], all_y[train_idx], all_x[test_idx], all_y[test_idx], class_names
```

- [ ] **Step 3: 验证 GloVe 加载正常**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -c "
from experiments.utils_glove import load_glove
w2v, vocab = load_glove(max_vocab=50000)
print(f\"词表大小: {len(vocab)}\")
print(f\"前10词: {vocab[:10]}\")
print(f\"向量维度: {w2v[vocab[0]].shape}\")
"'
```

预期：词表约 30K-40K（过滤后），向量维度 (300,)

- [ ] **Step 4: Commit**

```bash
git add experiments/utils_glove.py data/glove/.gitkeep
git commit -m "feat: GloVe 加载与词分类数据集构建工具"
```

注意：glove.6B.300d.txt 太大不入库，只 commit 代码和 .gitkeep。确保 .gitignore 排除 data/glove/*.txt。

---

### Task 2: 预实验 — GloVe 特征相关性分析

**Files:**
- Create: `experiments/run_glove_preanalysis.py`

- [ ] **Step 1: 编写预分析脚本**

创建 `experiments/run_glove_preanalysis.py`：

```python
"""预实验：分析 GloVe 300D 特征结构，决定 anchor 空间维度。

输出：
- devlog/log/step55-glove-preanalysis.log
- devlog/log/step55-glove-eigenvalues.png
- devlog/log/step55-glove-mds-2d.png
"""
import os
import sys
import logging
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import MDS

sys.path.insert(0, os.path.dirname(__file__))
from utils_glove import load_glove, build_word_classification_dataset, GLOVE_PATH

# --- 日志设置 ---
os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step55-glove-preanalysis.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler()])

def log_print(msg: str) -> None:
    logging.info(msg)


# --- 种子词定义 ---
SEED_WORDS = {
    'animal': ['dog', 'cat', 'lion', 'tiger', 'bear', 'horse', 'bird', 'fish', 'wolf', 'deer', 'elephant', 'monkey'],
    'color': ['red', 'blue', 'green', 'yellow', 'white', 'black', 'purple', 'orange', 'pink', 'brown', 'gray', 'golden'],
    'profession': ['teacher', 'doctor', 'engineer', 'lawyer', 'nurse', 'scientist', 'artist', 'writer', 'chef', 'pilot', 'farmer', 'musician'],
    'food': ['bread', 'rice', 'meat', 'cheese', 'soup', 'cake', 'pasta', 'salad', 'butter', 'cream', 'sauce', 'pie'],
    'sport': ['football', 'basketball', 'tennis', 'baseball', 'soccer', 'hockey', 'golf', 'boxing', 'swimming', 'volleyball', 'rugby', 'cricket'],
    'country': ['china', 'france', 'japan', 'germany', 'india', 'brazil', 'russia', 'canada', 'australia', 'mexico', 'italy', 'spain'],
}


def main():
    log_print("=" * 60)
    log_print("Step 55 预实验：GloVe 300D 特征结构分析")
    log_print("=" * 60)

    # 1. 加载 GloVe
    log_print("\n--- 加载 GloVe ---")
    word2vec, vocab = load_glove(max_vocab=50000)
    log_print(f"过滤后词表大小: {len(vocab)}")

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
    log_print("\n--- 特征相关性分析 ---")
    all_x = torch.cat([train_x, test_x], dim=0).numpy()
    corr_matrix = np.corrcoef(all_x.T)  # (300, 300)
    log_print(f"相关矩阵形状: {corr_matrix.shape}")

    # 特征值分解
    eigenvalues = np.linalg.eigvalsh(corr_matrix)
    eigenvalues = np.sort(eigenvalues)[::-1]  # 降序
    cumulative_var = np.cumsum(eigenvalues) / np.sum(eigenvalues)

    log_print(f"\n累积解释方差比:")
    for d in [2, 4, 8, 16, 32, 64]:
        if d <= len(cumulative_var):
            log_print(f"  前 {d:3d} 维: {cumulative_var[d-1]:.3f}")

    # 4. 绘制特征值谱
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(range(1, min(51, len(eigenvalues)+1)), eigenvalues[:50], 'b.-')
    axes[0].set_xlabel('Component')
    axes[0].set_ylabel('Eigenvalue')
    axes[0].set_title('GloVe 300D Eigenvalue Spectrum (top 50)')
    axes[0].axvline(x=16, color='r', linestyle='--', label='d=16')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(1, min(65, len(cumulative_var)+1)), cumulative_var[:64], 'g.-')
    axes[1].set_xlabel('Components')
    axes[1].set_ylabel('Cumulative Variance Ratio')
    axes[1].set_title('Cumulative Variance Explained')
    axes[1].axhline(y=0.5, color='r', linestyle='--', label='50%')
    axes[1].axvline(x=16, color='orange', linestyle='--', label='d=16')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('devlog/log/step55-glove-eigenvalues.png', dpi=150)
    log_print(f"\n特征值谱已保存: devlog/log/step55-glove-eigenvalues.png")

    # 5. MDS 2D 可视化（词的分布）
    log_print("\n--- MDS 2D 词嵌入可视化 ---")
    # 用 PCA 做快速 2D 投影（MDS 对 ~800 样本也 OK）
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    all_2d = pca.fit_transform(all_x)
    all_y_np = torch.cat([train_y, test_y], dim=0).numpy()

    plt.figure(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    for i, name in enumerate(class_names):
        mask = all_y_np == i
        plt.scatter(all_2d[mask, 0], all_2d[mask, 1], c=[colors[i]], label=name, alpha=0.6, s=20)
    plt.legend()
    plt.title('Word Embeddings PCA 2D Projection')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('devlog/log/step55-glove-mds-2d.png', dpi=150)
    log_print(f"2D 投影已保存: devlog/log/step55-glove-mds-2d.png")

    # 6. MDS anchor 空间分析（特征维度的嵌入，而非样本的嵌入）
    log_print("\n--- MDS anchor 空间分析（300 特征维度→16D）---")
    # 相关距离矩阵
    dist_matrix = 1 - np.abs(corr_matrix)
    np.fill_diagonal(dist_matrix, 0)

    # MDS 嵌入
    mds = MDS(n_components=16, dissimilarity='precomputed', random_state=42, n_init=4, max_iter=300)
    anchors_16d = mds.fit_transform(dist_matrix)
    log_print(f"MDS stress: {mds.stress_:.4f}")
    log_print(f"Anchor 形状: {anchors_16d.shape}")

    # 归一化到 [0,1]
    anchors_16d = (anchors_16d - anchors_16d.min(0)) / (anchors_16d.max(0) - anchors_16d.min(0) + 1e-8)

    log_print(f"\nAnchor 统计:")
    log_print(f"  均值: {anchors_16d.mean(0)[:4]}...")
    log_print(f"  标准差: {anchors_16d.std(0)[:4]}...")

    # 7. 决策输出
    log_print("\n" + "=" * 60)
    log_print("决策建议:")
    var_16 = cumulative_var[15] if len(cumulative_var) > 15 else 0
    if var_16 >= 0.5:
        log_print(f"  16D 累积方差 = {var_16:.3f} >= 0.5 → anchor d_space=16 可行")
    else:
        var_32 = cumulative_var[31] if len(cumulative_var) > 31 else 0
        log_print(f"  16D 累积方差 = {var_16:.3f} < 0.5 → 考虑 d_space=32 (累积方差={var_32:.3f})")
    log_print("=" * 60)


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: 运行预分析**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python experiments/run_glove_preanalysis.py'
```

预期：输出特征值累积方差、MDS stress，以及维度建议。

- [ ] **Step 3: 根据结果决定 d_space**

检查输出：
- 如果 16D 累积方差 >= 50%，继续用 d_space=16
- 如果 < 50%，调整为 32D 或更高
- 记录决策到 devlog

- [ ] **Step 4: Commit**

```bash
git add experiments/run_glove_preanalysis.py devlog/log/step55-*
git commit -m "experiment: Step 55 GloVe 预分析 — 特征结构与 anchor 维度决策"
```

---

### Task 3: 安装 AG News 依赖并编写数据加载工具

**Files:**
- Modify: `experiments/utils_glove.py`（追加 AG News 相关函数）

- [ ] **Step 1: 安装 HuggingFace datasets**

```bash
bash -c 'source /root/gaojian/seia_env/enable && pip install datasets'
```

- [ ] **Step 2: 在 utils_glove.py 追加 AG News 加载函数**

在 `experiments/utils_glove.py` 末尾追加：

```python
def load_agnews_glove(
    word2vec: dict[str, np.ndarray],
    n_samples: int = 5000,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """加载 AG News 并用 GloVe 均值池化表示。

    Args:
        word2vec: GloVe word->vector 字典
        n_samples: 总样本数（均匀采样各类别）
        seed: 随机种子

    Returns:
        train_x (N_train, 300), train_y, test_x, test_y, class_names
    """
    from datasets import load_dataset

    ds = load_dataset("ag_news", split="train")
    class_names = ["World", "Sports", "Business", "Sci/Tech"]

    rng = np.random.RandomState(seed)
    per_class = n_samples // len(class_names)

    all_x, all_y = [], []
    for cls_idx in range(len(class_names)):
        # 筛选此类别的样本
        cls_indices = [i for i, label in enumerate(ds["label"]) if label == cls_idx]
        selected = rng.choice(cls_indices, size=min(per_class, len(cls_indices)), replace=False)

        for idx in selected:
            text = ds[int(idx)]["text"].lower()
            words = text.split()
            # 均值池化：取所有在 GloVe 中的词向量的平均
            vecs = [word2vec[w] for w in words if w in word2vec]
            if len(vecs) < 3:  # 太少的词跳过
                continue
            mean_vec = np.mean(vecs, axis=0)
            all_x.append(mean_vec)
            all_y.append(cls_idx)

    all_x = torch.tensor(np.stack(all_x), dtype=torch.float32)
    all_y = torch.tensor(all_y, dtype=torch.long)

    # 80/20 划分
    n = len(all_x)
    indices = rng.permutation(n)
    split = int(0.8 * n)
    train_idx = torch.tensor(indices[:split])
    test_idx = torch.tensor(indices[split:])

    return all_x[train_idx], all_y[train_idx], all_x[test_idx], all_y[test_idx], class_names


def load_agnews_sequences(
    word2vec: dict[str, np.ndarray],
    n_samples: int = 5000,
    max_len: int = 50,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """加载 AG News 词序列版本（阶段 C 用）。

    Args:
        word2vec: GloVe word->vector 字典
        n_samples: 总样本数
        max_len: 序列最大长度（截断/填充）
        seed: 随机种子

    Returns:
        train_x (N_train, max_len, 300), train_y, test_x, test_y, class_names
    """
    from datasets import load_dataset

    ds = load_dataset("ag_news", split="train")
    class_names = ["World", "Sports", "Business", "Sci/Tech"]

    rng = np.random.RandomState(seed)
    per_class = n_samples // len(class_names)
    d_embed = 300

    all_x, all_y = [], []
    for cls_idx in range(len(class_names)):
        cls_indices = [i for i, label in enumerate(ds["label"]) if label == cls_idx]
        selected = rng.choice(cls_indices, size=min(per_class, len(cls_indices)), replace=False)

        for idx in selected:
            text = ds[int(idx)]["text"].lower()
            words = text.split()
            # 构建词向量序列
            vecs = []
            for w in words:
                if w in word2vec:
                    vecs.append(word2vec[w])
                if len(vecs) >= max_len:
                    break
            if len(vecs) < 3:
                continue
            # 填充到 max_len
            while len(vecs) < max_len:
                vecs.append(np.zeros(d_embed, dtype=np.float32))
            seq = np.stack(vecs)  # (max_len, 300)
            all_x.append(seq)
            all_y.append(cls_idx)

    all_x = torch.tensor(np.stack(all_x), dtype=torch.float32)
    all_y = torch.tensor(all_y, dtype=torch.long)

    n = len(all_x)
    indices = rng.permutation(n)
    split = int(0.8 * n)
    train_idx = torch.tensor(indices[:split])
    test_idx = torch.tensor(indices[split:])

    return all_x[train_idx], all_y[train_idx], all_x[test_idx], all_y[test_idx], class_names
```

- [ ] **Step 3: 验证 AG News 加载**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -c "
from experiments.utils_glove import load_glove, load_agnews_glove, load_agnews_sequences
w2v, vocab = load_glove(max_vocab=50000)
# 均值池化版
tx, ty, vx, vy, cn = load_agnews_glove(w2v, n_samples=100)
print(f'AG News 均值池化: train={tx.shape}, test={vx.shape}, classes={cn}')
# 序列版
tx2, ty2, vx2, vy2, cn2 = load_agnews_sequences(w2v, n_samples=100, max_len=50)
print(f'AG News 序列: train={tx2.shape}, test={vx2.shape}')
"'
```

预期：均值池化版 shape=(N, 300)，序列版 shape=(N, 50, 300)

- [ ] **Step 4: Commit**

```bash
git add experiments/utils_glove.py
git commit -m "feat: AG News 数据加载工具（均值池化 + 词序列）"
```

---

## Chunk 2: 阶段 A — 词级别分类实验

### Task 4: 编写阶段 A 实验脚本

**Files:**
- Create: `experiments/run_text_semantic_a.py`
- Reference: `experiments/run_mds_dim_sweep.py`（复用 ParticleClassifier、compute_mds_anchors、train_and_eval）

- [ ] **Step 1: 编写阶段 A 实验脚本**

创建 `experiments/run_text_semantic_a.py`。从 `run_mds_dim_sweep.py` 复制 ParticleClassifier（131-212行）、compute_mds_anchors（46-75行）、make_grid_anchors、find_mlp_hidden、BaselineMLP（215-227行）、train_and_eval（232-297行），然后编写主实验逻辑：

```python
"""Step 55A: 词级别分类 — 粒子 vs MLP × 3 anchor 策略

验证粒子基座在 GloVe 300D 词分类任务上的表现。
6 类语义词分类（动物/颜色/职业/食物/运动/国家），三种 anchor 策略对比。

输出：
- devlog/log/step55a-word-classification.log
- devlog/log/step55a-word-classification.json
- devlog/log/step55a-word-curves.png
"""
import os
import sys
import json
import time
import logging
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, os.path.dirname(__file__))
from utils_glove import load_glove, build_word_classification_dataset

# --- 设备 ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 日志 ---
os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step55a-word-classification.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler()])

def log_print(msg: str) -> None:
    logging.info(msg)

# === 从 run_mds_dim_sweep.py 复制以下类和函数 ===
# compute_mds_anchors, make_grid_anchors, ParticleClassifier, BaselineMLP, train_and_eval
# （此处省略，实际文件中完整复制）

# === 种子词 ===
SEED_WORDS = {
    'animal': ['dog', 'cat', 'lion', 'tiger', 'bear', 'horse', 'bird', 'fish', 'wolf', 'deer', 'elephant', 'monkey'],
    'color': ['red', 'blue', 'green', 'yellow', 'white', 'black', 'purple', 'orange', 'pink', 'brown', 'gray', 'golden'],
    'profession': ['teacher', 'doctor', 'engineer', 'lawyer', 'nurse', 'scientist', 'artist', 'writer', 'chef', 'pilot', 'farmer', 'musician'],
    'food': ['bread', 'rice', 'meat', 'cheese', 'soup', 'cake', 'pasta', 'salad', 'butter', 'cream', 'sauce', 'pie'],
    'sport': ['football', 'basketball', 'tennis', 'baseball', 'soccer', 'hockey', 'golf', 'boxing', 'swimming', 'volleyball', 'rugby', 'cricket'],
    'country': ['china', 'france', 'japan', 'germany', 'india', 'brazil', 'russia', 'canada', 'australia', 'mexico', 'italy', 'spain'],
}

# === 1层 MLP 基线（按 spec 要求） ===
class BaselineMLP1Layer(nn.Module):
    """1 层 MLP 基线，用于公平参数匹配。"""
    def __init__(self, d_in: int, hidden_size: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def find_mlp_hidden_1layer(d_in: int, n_classes: int, target_params: int) -> int:
    """计算 1 层 MLP 匹配目标参数量的隐藏维度。
    参数量 = d_in*h + h + h*C + C = h*(d_in+1+C) + C
    """
    C = n_classes
    h = max(1, (target_params - C) // (d_in + 1 + C))
    return h


def run_word_classification():
    log_print("=" * 60)
    log_print("Step 55A: 词级别分类 — 粒子 vs MLP × 3 anchor 策略")
    log_print("=" * 60)

    # 1. 加载数据
    log_print("\n--- 加载 GloVe ---")
    word2vec, vocab = load_glove(max_vocab=50000)
    log_print(f"词表: {len(vocab)} 词")

    log_print("\n--- 构建词分类数据集 ---")
    train_x, train_y, test_x, test_y, class_names = build_word_classification_dataset(
        word2vec, vocab, SEED_WORDS
    )
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)

    d_in = train_x.shape[1]  # 300
    n_classes = len(class_names)  # 6
    log_print(f"数据: train={train_x.shape}, test={test_x.shape}, classes={n_classes}")

    # 2. KNN 基线（数据可分性检查）
    log_print("\n--- KNN 基线 ---")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(train_x.cpu().numpy(), train_y.cpu().numpy())
    knn_acc = knn.score(test_x.cpu().numpy(), test_y.cpu().numpy())
    log_print(f"KNN(k=5) 精度: {knn_acc:.4f}")

    # 3. 实验配置
    # d_space 将由预实验决定，此处默认 16
    D_SPACE = 16  # TODO: 根据 Task 2 预实验结果调整
    N_PARTICLES = 32
    D_HIDDEN = 16
    N_EPOCHS = 10000
    BATCH_SIZE = 256
    LR = 0.001

    results = {}

    # 4. 粒子-grid
    log_print("\n--- 粒子-grid ---")
    grid_anchors = make_grid_anchors(d_in, D_SPACE)
    model_grid = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, n_particles=N_PARTICLES,
        d_hidden=D_HIDDEN, radius=0.3, perception_radius=0.15,
        d_space=D_SPACE, seed=42, custom_anchors=grid_anchors, learnable_anchors=False
    ).to(DEVICE)
    results['particle-grid'] = train_and_eval(
        model_grid, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="particle-grid"
    )

    # 5. 粒子-MDS
    log_print("\n--- 粒子-MDS ---")
    mds_anchors = compute_mds_anchors(train_x, d_space=D_SPACE)
    model_mds = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, n_particles=N_PARTICLES,
        d_hidden=D_HIDDEN, radius=0.3, perception_radius=0.15,
        d_space=D_SPACE, seed=42, custom_anchors=mds_anchors, learnable_anchors=False
    ).to(DEVICE)
    results['particle-mds'] = train_and_eval(
        model_mds, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="particle-mds"
    )

    # 6. 粒子-learnable
    log_print("\n--- 粒子-learnable ---")
    model_learn = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, n_particles=N_PARTICLES,
        d_hidden=D_HIDDEN, radius=0.3, perception_radius=0.15,
        d_space=D_SPACE, seed=42, custom_anchors=mds_anchors, learnable_anchors=True
    ).to(DEVICE)
    results['particle-learnable'] = train_and_eval(
        model_learn, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="particle-learn"
    )

    # 7. MLP-fixed（匹配 grid/MDS 参数量）
    log_print("\n--- MLP（匹配 fixed anchor 参数量）---")
    target_fixed = results['particle-grid']['n_params']
    h_fixed = find_mlp_hidden_1layer(d_in, n_classes, target_fixed)
    model_mlp_fixed = BaselineMLP1Layer(d_in, h_fixed, n_classes).to(DEVICE)
    results['mlp-fixed'] = train_and_eval(
        model_mlp_fixed, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp-fixed"
    )

    # 8. MLP-learnable（匹配 learnable anchor 参数量）
    log_print("\n--- MLP（匹配 learnable anchor 参数量）---")
    target_learn = results['particle-learnable']['n_params']
    h_learn = find_mlp_hidden_1layer(d_in, n_classes, target_learn)
    model_mlp_learn = BaselineMLP1Layer(d_in, h_learn, n_classes).to(DEVICE)
    results['mlp-learnable'] = train_and_eval(
        model_mlp_learn, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp-learn"
    )

    # 9. 汇总
    log_print("\n" + "=" * 60)
    log_print("汇总结果:")
    log_print(f"{'模型':<25} {'参数量':>8} {'最终精度':>10} {'最佳精度':>10} {'时间(s)':>10}")
    log_print("-" * 65)
    log_print(f"{'KNN(k=5)':<25} {'—':>8} {knn_acc:>10.4f} {'—':>10} {'—':>10}")
    for name, r in results.items():
        log_print(f"{name:<25} {r['n_params']:>8} {r['final_acc']:>10.4f} {r['best_acc']:>10.4f} {r['time_sec']:>10.1f}")

    # 10. 保存 JSON
    save_data = {
        'knn_acc': knn_acc,
        'config': {
            'd_space': D_SPACE, 'n_particles': N_PARTICLES,
            'd_hidden': D_HIDDEN, 'n_epochs': N_EPOCHS,
        },
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'acc_history'}
                    for k, v in results.items()},
        'acc_history': {k: v.get('acc_history', []) for k, v in results.items()},
    }
    with open('devlog/log/step55a-word-classification.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nJSON 已保存: devlog/log/step55a-word-classification.json")

    # 11. 绘制学习曲线
    plt.figure(figsize=(12, 6))
    for name, r in results.items():
        if 'acc_history' in r and r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            plt.plot(epochs, accs, label=f"{name} ({r['n_params']}p)")
    plt.axhline(y=knn_acc, color='gray', linestyle=':', label=f'KNN={knn_acc:.3f}')
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Step 55A: Word Classification — Particle vs MLP × Anchor Strategies')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('devlog/log/step55a-word-curves.png', dpi=150)
    log_print(f"曲线已保存: devlog/log/step55a-word-curves.png")


def main():
    run_word_classification()


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: 运行阶段 A 实验**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python experiments/run_text_semantic_a.py'
```

预期：5 个模型各 10K epochs，GPU 上总计约 30-60 分钟。

- [ ] **Step 3: 分析结果，记录发现**

检查输出：
- 粒子各策略 vs MLP 的精度差距是否 < 5%
- grid vs MDS vs learnable 的排序是否符合预期
- KNN 基线作为数据可分性参考
- 写入 `devlog/step55-findings.md`

- [ ] **Step 4: 行为分析（如果精度达标）**

在实验脚本末尾追加感知权重分析：
- 提取粒子-MDS 模型的感知权重矩阵 (N_particles × d_in)
- 计算与特征语义相似度矩阵的 Spearman 相关
- 可视化粒子功能专化（哪些粒子聚焦哪些特征维度）

- [ ] **Step 5: Commit**

```bash
git add experiments/run_text_semantic_a.py devlog/log/step55a-* devlog/step55-findings.md
git commit -m "experiment: Step 55A 词级别分类 — 粒子 vs MLP × 3 anchor 策略"
```

---

## Chunk 3: 阶段 B — 句子级别分类实验

### Task 5: 编写阶段 B 实验脚本

**Files:**
- Create: `experiments/run_text_semantic_b.py`
- Reference: `experiments/run_text_semantic_a.py`（复用模型和训练框架）

- [ ] **Step 1: 编写阶段 B 实验脚本**

创建 `experiments/run_text_semantic_b.py`，结构与阶段 A 基本一致，关键区别：

```python
"""Step 55B: 句子级别分类 — AG News 均值池化 GloVe

输出：
- devlog/log/step55b-sentence-classification.log
- devlog/log/step55b-sentence-classification.json
- devlog/log/step55b-sentence-curves.png
"""
# ... 同 A 的导入和模型定义 ...

from utils_glove import load_glove, load_agnews_glove

def run_sentence_classification():
    log_print("=" * 60)
    log_print("Step 55B: 句子级别分类 — AG News GloVe 均值池化")
    log_print("=" * 60)

    # 1. 加载数据
    word2vec, vocab = load_glove(max_vocab=50000)
    train_x, train_y, test_x, test_y, class_names = load_agnews_glove(word2vec, n_samples=5000)
    # ... to(DEVICE) ...

    d_in = 300
    n_classes = 4  # AG News 4 类

    # 2. 表示质量预检 — KNN
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(train_x.cpu().numpy(), train_y.cpu().numpy())
    knn_acc = knn.score(test_x.cpu().numpy(), test_y.cpu().numpy())
    log_print(f"KNN(k=5) 精度: {knn_acc:.4f}")

    if knn_acc < 0.65:
        log_print("警告：KNN 精度 < 65%，表示可分性差。考虑 TF-IDF 加权。")
        # 如果太差，可以在此处切换到 TF-IDF 加权池化

    # 3-8. 同阶段 A 的三种 anchor + 两种 MLP 对比
    # D_SPACE 沿用预实验决定的值
    # N_EPOCHS = 10000（如果 KNN 很高可以减少）

    # 9. 与阶段 A 结果对比
    # 加载 step55a JSON 做跨阶段对比

    # 10. 保存
```

完整实现与 Task 4 结构一致，区别：
- 数据：`load_agnews_glove()` 替代 `build_word_classification_dataset()`
- n_classes=4（AG News）
- 新增 KNN 预检和可分性警告
- 新增跨阶段对比

- [ ] **Step 2: 运行阶段 B 实验**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python experiments/run_text_semantic_b.py'
```

- [ ] **Step 3: 分析结果，更新 findings**

- 对比阶段 A 和 B 的 anchor 策略排序是否一致
- 评估均值池化表示是否削弱了粒子优势
- 更新 `devlog/step55-findings.md`

- [ ] **Step 4: Commit**

```bash
git add experiments/run_text_semantic_b.py devlog/log/step55b-* devlog/step55-findings.md
git commit -m "experiment: Step 55B 句子级别分类 — AG News 均值池化 GloVe"
```

---

## Chunk 4: 阶段 C — 词序列聚合实验

### Task 6: 实现 SequenceParticleClassifier

**Files:**
- Create: `experiments/run_text_semantic_c.py`

- [ ] **Step 1: 编写阶段 C 实验脚本（含 SequenceParticleClassifier）**

创建 `experiments/run_text_semantic_c.py`，关键新增部分：

```python
"""Step 55C: 词序列聚合 — AG News 词向量序列 + 粒子编码器

输出：
- devlog/log/step55c-sequence-classification.log
- devlog/log/step55c-sequence-classification.json
- devlog/log/step55c-sequence-curves.png
"""
# ... 导入和基础定义同 A/B ...

from utils_glove import load_glove, load_agnews_sequences

# === 从 ParticleClassifier 拆分 encoder ===
class ParticleEncoder(nn.Module):
    """粒子编码器（无 readout），输出 d_hidden 维表示。

    从 ParticleClassifier 提取，保留 positions + anchors + perception + mp_layers。
    输出经过粒子维度均值池化后的 (B, d_hidden) 向量。
    """
    def __init__(self, d_in, n_particles=32, d_hidden=16, radius=0.3,
                 perception_radius=0.15, d_space=2, seed=42,
                 custom_anchors=None, learnable_anchors=False):
        super().__init__()
        # ... 与 ParticleClassifier.__init__ 相同，但去掉 readout ...
        # positions, input_anchors, particle_embed, dim_proj, mp_layers

    def forward(self, x):
        # ... 与 ParticleClassifier.forward 相同的感知+消息传递 ...
        # 最后对粒子维度做均值池化
        # h shape: (B, N, d_hidden) → mean → (B, d_hidden)
        return h.mean(dim=1)


class SequenceParticleClassifier(nn.Module):
    """序列粒子分类器：逐词编码 → 序列池化 → readout。"""

    def __init__(self, d_in, n_classes, n_particles=32, d_hidden=16,
                 radius=0.3, perception_radius=0.15, d_space=2, seed=42,
                 custom_anchors=None, learnable_anchors=False):
        super().__init__()
        self.encoder = ParticleEncoder(
            d_in, n_particles, d_hidden, radius, perception_radius,
            d_space, seed, custom_anchors, learnable_anchors
        )
        self.readout = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, n_classes),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_seq: (B, L, d_in) 词向量序列
        Returns:
            logits: (B, n_classes)
        """
        B, L, D = x_seq.shape
        x_flat = x_seq.reshape(B * L, D)      # (B*L, d_in)
        h = self.encoder(x_flat)                # (B*L, d_hidden)
        h = h.reshape(B, L, -1)                 # (B, L, d_hidden)
        # 忽略零填充的位置
        mask = (x_seq.abs().sum(dim=-1) > 0).float()  # (B, L)
        mask_sum = mask.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1)
        h = (h * mask.unsqueeze(-1)).sum(dim=1) / mask_sum  # (B, d_hidden)
        return self.readout(h)


class SequenceBaselineMLP(nn.Module):
    """序列 MLP 基线：逐词变换 → 池化 → 分类。"""

    def __init__(self, d_in, hidden_size, n_classes):
        super().__init__()
        self.word_proj = nn.Sequential(
            nn.Linear(d_in, hidden_size),
            nn.ReLU(),
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, L, D = x_seq.shape
        x_flat = x_seq.reshape(B * L, D)
        h = self.word_proj(x_flat)
        h = h.reshape(B, L, -1)
        mask = (x_seq.abs().sum(dim=-1) > 0).float()
        mask_sum = mask.sum(dim=1, keepdim=True).clamp(min=1)
        h = (h * mask.unsqueeze(-1)).sum(dim=1) / mask_sum
        return self.readout(h)


def train_and_eval_seq(model, train_x, train_y, test_x, test_y,
                       n_epochs=10000, batch_size=64, lr=0.001, log_prefix=""):
    """序列数据的训练循环。

    与标准 train_and_eval 的区别：
    - 输入 shape (B, L, D) 而非 (B, D)
    - batch_size 更小（每个样本计算量 ×L）
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    n_params = sum(p.numel() for p in model.parameters())

    best_acc = 0
    acc_history = []
    t0 = time.time()

    for epoch in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(len(train_x), device=train_x.device)
        total_loss = 0
        for i in range(0, len(train_x), batch_size):
            idx = perm[i:i+batch_size]
            logits = model(train_x[idx])
            loss = criterion(logits, train_y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % 100 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                # 分批评估避免 OOM
                preds = []
                for i in range(0, len(test_x), batch_size):
                    preds.append(model(test_x[i:i+batch_size]).argmax(1))
                preds = torch.cat(preds)
                acc = (preds == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch, acc))
            if epoch % 1000 == 0:
                log_print(f"  [{log_prefix}] ep={epoch}, loss={total_loss:.4f}, acc={acc:.4f}, best={best_acc:.4f}")

    elapsed = time.time() - t0
    final_acc = acc_history[-1][1] if acc_history else 0
    return {
        'final_acc': final_acc, 'best_acc': best_acc,
        'n_params': n_params, 'time_sec': elapsed,
        'acc_history': acc_history,
    }


def run_sequence_classification():
    log_print("=" * 60)
    log_print("Step 55C: 词序列聚合 — AG News 词向量序列")
    log_print("=" * 60)

    # 1. 加载数据
    word2vec, vocab = load_glove(max_vocab=50000)
    train_x, train_y, test_x, test_y, class_names = load_agnews_sequences(
        word2vec, n_samples=5000, max_len=50
    )
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)

    d_in = 300
    n_classes = 4
    D_SPACE = 16  # 沿用预实验值
    N_EPOCHS = 2000  # 减少 epochs（每步计算量 ×50）
    BATCH_SIZE = 64  # 更小 batch（内存）

    results = {}

    # 2-6. 同阶段 A/B 的三种 anchor + MLP 对比
    # 使用 SequenceParticleClassifier 和 SequenceBaselineMLP
    # MDS anchors 基于阶段 A/B 的训练数据计算（300D 特征相关性不变）

    # 7. 与阶段 B 对比
    # 加载 step55b JSON，对比 C vs B

    # 8. 保存
```

- [ ] **Step 2: 运行阶段 C 实验**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python experiments/run_text_semantic_c.py'
```

预期：计算量约为 B 的 50 倍，2K epochs 约 1-3 小时。如超时，减少样本或 epochs。

- [ ] **Step 3: 分析 C vs B 结果**

关键判断：
- C 精度 > B？→ 粒子从词级别信息提取了更好的表示
- C 精度 ≈ B？→ 粒子编码等价于简单均值池化
- C 精度 < B？→ 序列处理引入了噪声

更新 `devlog/step55-findings.md`

- [ ] **Step 4: Commit**

```bash
git add experiments/run_text_semantic_c.py devlog/log/step55c-* devlog/step55-findings.md
git commit -m "experiment: Step 55C 词序列聚合 — AG News 序列粒子编码"
```

---

## Chunk 5: 汇总与收尾

### Task 7: 三阶段汇总分析

**Files:**
- Update: `devlog/step55-findings.md`
- Update: `PROGRESS.md`
- Update: `devlog/methodology.md`（如有新方法论洞见）

- [ ] **Step 1: 编写汇总分析**

在 `devlog/step55-findings.md` 中编写三阶段对比总结：
- A/B/C 各阶段的 grid vs MDS vs learnable 排序
- 粒子 vs MLP 在文本语义域的总体结论
- 语义空间局部性假设是否成立
- 与图像/表格数据的对比

- [ ] **Step 2: 更新 PROGRESS.md**

在粒子方案验证表格追加一行：
```
| **55** | **文本语义验证 A/B/C** | [一行结论] |
```

更新待办列表中的验证状态。

- [ ] **Step 3: 更新 methodology.md**

如果产生了新的方法论洞见（如"语义空间局部性的条件"），追加编号条目。

- [ ] **Step 4: Commit 并 push**

```bash
git add devlog/step55-findings.md PROGRESS.md devlog/methodology.md
git commit -m "experiment: Step 55 文本语义域验证汇总 — [一行结论]"
git push
```
