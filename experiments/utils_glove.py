"""GloVe 词向量加载与文本数据集构建工具。

支持：
- GloVe 6B 300D 词向量加载与筛选
- 词级别分类数据集构建（种子词扩展 + 去歧义）
- AG News 句子级别数据集（均值池化）
- AG News 词序列数据集（变长序列）
"""
import torch
import numpy as np
from pathlib import Path
from typing import Optional


GLOVE_PATH = Path(__file__).parent.parent / "data" / "glove" / "glove.6B.300d.txt"


def load_glove(path: Optional[Path] = None, max_vocab: int = 50000) -> tuple[dict[str, np.ndarray], list[str]]:
    """加载 GloVe 词向量。

    GloVe 6B 文件中词顺序即频率顺序（高频在前）。
    筛选：仅保留纯小写英文单词。

    Args:
        path: GloVe 文件路径
        max_vocab: 读取的最大行数（频率前 N）

    Returns:
        word2vec: {word: np.ndarray(300,)}
        vocab: 按频率排序的筛选后词列表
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
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """从 GloVe 构建词分类数据集。

    流程：种子词 → 余弦相似度 top-K 扩展 → 去歧义 → 80/20 划分。

    Args:
        word2vec: GloVe word->vector
        vocab: 筛选后词表
        seed_words: {类别名: [种子词]}
        top_k: 每个种子词扩展的近邻数
        ambiguity_threshold: 与最近两个类别质心相似度差 < 此值则排除
        max_per_class: 每类最大词数
        seed: 随机种子

    Returns:
        train_x, train_y, test_x, test_y, class_names
    """
    # 构建词向量矩阵
    all_words = list(word2vec.keys())
    all_vecs = np.stack([word2vec[w] for w in all_words])
    norms = np.linalg.norm(all_vecs, axis=1, keepdims=True)
    all_vecs_normed = all_vecs / (norms + 1e-8)

    class_names = list(seed_words.keys())

    # 类别质心（L2 归一化）
    class_centroids = {}
    for cls, seeds in seed_words.items():
        vecs = [word2vec[w] for w in seeds if w in word2vec]
        if not vecs:
            raise ValueError(f"类别 '{cls}' 没有有效种子词")
        centroid = np.mean(vecs, axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        class_centroids[cls] = centroid

    # 扩展：每个种子词取 top-K 近邻
    candidates = {cls: set(seeds) for cls, seeds in seed_words.items()}
    for cls, seeds in seed_words.items():
        for s in seeds:
            if s not in word2vec:
                continue
            s_vec = word2vec[s] / (np.linalg.norm(word2vec[s]) + 1e-8)
            sims = all_vecs_normed @ s_vec
            top_indices = np.argsort(sims)[-top_k:][::-1]
            for idx in top_indices:
                candidates[cls].add(all_words[idx])

    # 去歧义
    all_seed_set = set()
    for seeds in seed_words.values():
        all_seed_set.update(seeds)

    clean_data = {cls: [] for cls in class_names}
    for cls in class_names:
        for word in candidates[cls]:
            if word not in word2vec:
                continue
            w_vec = word2vec[word] / (np.linalg.norm(word2vec[word]) + 1e-8)
            sims_to_classes = {c: float(w_vec @ class_centroids[c]) for c in class_names}
            sorted_sims = sorted(sims_to_classes.values(), reverse=True)
            # 歧义检测
            if len(sorted_sims) > 1 and (sorted_sims[0] - sorted_sims[1]) < ambiguity_threshold:
                if word in all_seed_set:
                    clean_data[cls].append(word)
                continue
            best_cls = max(sims_to_classes, key=sims_to_classes.get)
            if best_cls == cls:
                clean_data[cls].append(word)

    # 去重并截断
    for cls in class_names:
        clean_data[cls] = list(dict.fromkeys(clean_data[cls]))[:max_per_class]

    # 组装
    all_x, all_y = [], []
    for cls_idx, cls in enumerate(class_names):
        for word in clean_data[cls]:
            all_x.append(word2vec[word])
            all_y.append(cls_idx)

    all_x = torch.tensor(np.stack(all_x), dtype=torch.float32)
    all_y = torch.tensor(all_y, dtype=torch.long)

    # 80/20 分层划分
    rng = np.random.RandomState(seed)
    n = len(all_x)
    indices = rng.permutation(n)
    split = int(0.8 * n)
    train_idx = torch.tensor(indices[:split])
    test_idx = torch.tensor(indices[split:])

    return all_x[train_idx], all_y[train_idx], all_x[test_idx], all_y[test_idx], class_names


def load_agnews_glove(
    word2vec: dict[str, np.ndarray],
    n_samples: int = 5000,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """加载 AG News，用 GloVe 均值池化表示。

    Args:
        word2vec: GloVe word->vector
        n_samples: 总样本数（均匀采样各类别）
        seed: 随机种子

    Returns:
        train_x (N, 300), train_y, test_x, test_y, class_names
    """
    from datasets import load_dataset

    ds = load_dataset("ag_news", split="train")
    class_names = ["World", "Sports", "Business", "Sci/Tech"]

    rng = np.random.RandomState(seed)
    per_class = n_samples // len(class_names)

    all_x, all_y = [], []
    for cls_idx in range(len(class_names)):
        cls_indices = [i for i, label in enumerate(ds["label"]) if label == cls_idx]
        selected = rng.choice(cls_indices, size=min(per_class, len(cls_indices)), replace=False)

        for idx in selected:
            text = ds[int(idx)]["text"].lower()
            words = text.split()
            vecs = [word2vec[w] for w in words if w in word2vec]
            if len(vecs) < 3:
                continue
            mean_vec = np.mean(vecs, axis=0)
            all_x.append(mean_vec)
            all_y.append(cls_idx)

    all_x = torch.tensor(np.stack(all_x), dtype=torch.float32)
    all_y = torch.tensor(all_y, dtype=torch.long)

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
        word2vec: GloVe word->vector
        n_samples: 总样本数
        max_len: 序列最大长度
        seed: 随机种子

    Returns:
        train_x (N, max_len, 300), train_y, test_x, test_y, class_names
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
            vecs = []
            for w in words:
                if w in word2vec:
                    vecs.append(word2vec[w])
                if len(vecs) >= max_len:
                    break
            if len(vecs) < 3:
                continue
            while len(vecs) < max_len:
                vecs.append(np.zeros(d_embed, dtype=np.float32))
            all_x.append(np.stack(vecs))
            all_y.append(cls_idx)

    all_x = torch.tensor(np.stack(all_x), dtype=torch.float32)
    all_y = torch.tensor(all_y, dtype=torch.long)

    n = len(all_x)
    indices = rng.permutation(n)
    split = int(0.8 * n)
    train_idx = torch.tensor(indices[:split])
    test_idx = torch.tensor(indices[split:])

    return all_x[train_idx], all_y[train_idx], all_x[test_idx], all_y[test_idx], class_names
