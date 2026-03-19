# 粒子基座时序数据域验证 实现计划

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 验证粒子基座在时序数据（ECG 波形 + MFCC 特征）上的表现，测试 1D 时间局部性和 2D 时频局部性假设。

**Architecture:** 基于 Step 55 的实验框架（ParticleClassifier + 1 层 MLP 基线 + train_and_eval），新增 d_space=1 支持。两个独立实验脚本分别处理 ECG5000 和 Spoken Digits MFCC。

**Tech Stack:** Python 3.10, PyTorch 2.7.1, torchaudio（MFCC 提取）, scikit-learn（KNN）, matplotlib

**Spec:** `docs/superpowers/specs/2026-03-19-timeseries-validation-design.md`

---

## Chunk 1: 数据准备 + 阶段 A

### Task 1: 下载 ECG5000 数据

**Files:**
- Create: `data/ecg5000/` 目录

- [ ] **Step 1: 下载 ECG5000**

```bash
bash -c 'mkdir -p /root/gaojian/working/seia/data/ecg5000 && cd /root/gaojian/working/seia/data/ecg5000 && wget -q "https://timeseriesclassification.com/aeon-toolkit/ECG5000.zip" && unzip -o ECG5000.zip && ls'
```

预期：包含 ECG5000_TRAIN.tsv 和 ECG5000_TEST.tsv（或 .arff 格式）。

- [ ] **Step 2: 验证数据格式**

```bash
bash -c 'source /root/gaojian/seia_env/enable && python -c "
import numpy as np
# UCR 格式：第一列是标签，其余是时间序列
train = np.loadtxt(\"data/ecg5000/ECG5000_TRAIN.tsv\")
test = np.loadtxt(\"data/ecg5000/ECG5000_TEST.tsv\")
print(f\"Train: {train.shape}, Test: {test.shape}\")
print(f\"标签: {np.unique(train[:,0])}\")
print(f\"值域: [{train[:,1:].min():.3f}, {train[:,1:].max():.3f}]\")
"'
```

预期：Train (500, 141), Test (4500, 141)，第一列标签 1-5。

---

### Task 2: 编写阶段 A 实验脚本

**Files:**
- Create: `experiments/run_timeseries_a.py`
- Reference: `experiments/run_text_semantic_a.py`（复用模型框架）

- [ ] **Step 1: 编写完整实验脚本**

创建 `experiments/run_timeseries_a.py`，从 `run_text_semantic_a.py` 复制 ParticleClassifier、train_and_eval、BaselineMLP1Layer 等，修改数据加载和实验配置：

```python
"""Step 56A: ECG5000 原始波形分类 — 粒子 1D-line vs grid vs MLP

140 时间步心电图，5 类。测试粒子能否利用 1D 时间局部性。

输出：
- devlog/log/step56a-ecg-classification.log
- devlog/log/step56a-ecg-classification.json
- devlog/log/step56a-ecg-curves.png
"""
# 导入和设备/日志设置同 run_text_semantic_a.py...
# ParticleClassifier, BaselineMLP1Layer, train_and_eval 完整复制...

# === make_grid_anchors 增加 d_space=1 ===
def make_grid_anchors(d_in: int, d_space: int = 2) -> torch.Tensor:
    if d_space == 1:
        return torch.linspace(0, 1, d_in).unsqueeze(1)  # (d_in, 1)
    elif d_space == 2:
        n_side = int(math.ceil(math.sqrt(d_in)))
        gy, gx = torch.meshgrid(
            torch.linspace(0, 1, n_side),
            torch.linspace(0, 1, n_side), indexing='ij')
        return torch.stack([gx.flatten(), gy.flatten()], dim=1)[:d_in]
    else:
        rng = torch.Generator().manual_seed(12345)
        return torch.rand(d_in, d_space, generator=rng)

# === 数据加载 ===
def load_ecg5000():
    """ECG5000: 500 train + 4500 test, 140 时间步, 5 类。"""
    train = np.loadtxt('data/ecg5000/ECG5000_TRAIN.tsv')
    test = np.loadtxt('data/ecg5000/ECG5000_TEST.tsv')

    train_y = torch.tensor(train[:, 0].astype(int) - 1, dtype=torch.long)  # 1-5 → 0-4
    test_y = torch.tensor(test[:, 0].astype(int) - 1, dtype=torch.long)
    train_x = torch.tensor(train[:, 1:], dtype=torch.float32)
    test_x = torch.tensor(test[:, 1:], dtype=torch.float32)

    # z-score 标准化
    mean = train_x.mean(0)
    std = train_x.std(0).clamp(min=1e-8)
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std

    return train_x, train_y, test_x, test_y

def main():
    # 1. 加载数据
    train_x, train_y, test_x, test_y = load_ecg5000()
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)
    d_in, n_classes = 140, 5

    # 2. KNN 基线
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(train_x.cpu().numpy(), train_y.cpu().numpy())
    knn_acc = knn.score(test_x.cpu().numpy(), test_y.cpu().numpy())

    # 3. 配置
    N_PARTICLES, D_HIDDEN = 32, 16
    N_EPOCHS, LR, BATCH_SIZE, SEED = 10000, 0.001, 256, 42
    results = {}

    # 4. 粒子 1D-line (d_space=1)
    anchors_1d = make_grid_anchors(d_in, d_space=1)
    torch.manual_seed(SEED)
    model = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, n_particles=N_PARTICLES,
        d_hidden=D_HIDDEN, radius=0.3, perception_radius=0.15,
        d_space=1, seed=SEED, custom_anchors=anchors_1d
    ).to(DEVICE)
    results['particle-1d-line'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="1d-line")

    # 5. 粒子 grid (d_space=2)
    anchors_2d = make_grid_anchors(d_in, d_space=2)
    torch.manual_seed(SEED)
    model = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, n_particles=N_PARTICLES,
        d_hidden=D_HIDDEN, radius=0.3, perception_radius=0.15,
        d_space=2, seed=SEED, custom_anchors=anchors_2d
    ).to(DEVICE)
    results['particle-grid'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="grid")

    # 6. MLP 基线
    target_params = results['particle-1d-line']['n_params']
    h = find_mlp_hidden_1layer(d_in, n_classes, target_params)
    torch.manual_seed(SEED)
    model = BaselineMLP1Layer(d_in, h, n_classes).to(DEVICE)
    results['mlp'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp")

    # 7. 过拟合检查
    # 在训练集上评估最终模型精度，与测试精度对比

    # 8. 粒子位置可视化（1D-line 模型）
    # 绘制 32 个粒子在 [0,1] 上的分布 vs ECG 波形模板

    # 9. 汇总 + JSON + 曲线图（同 Step 55 模式）
```

- [ ] **Step 2: 运行阶段 A**

```bash
bash -c 'source /root/gaojian/seia_env/enable && python experiments/run_timeseries_a.py'
```

预期：3 个模型 × 10K epochs，GPU 上约 30 分钟。

- [ ] **Step 3: 分析结果**

检查：
- 1D-line vs grid vs MLP 精度对比
- 1D-line 是否优于 grid（验证时间局部性假设）
- 过拟合 gap（训练集仅 500）
- 粒子位置分布

- [ ] **Step 4: Commit**

```bash
git add experiments/run_timeseries_a.py devlog/log/step56a-*
git commit -m "experiment: Step 56A ECG5000 波形分类 — 粒子 1D 时间局部性"
```

---

## Chunk 2: 阶段 B + 汇总

### Task 3: 下载 FSDD 并编写阶段 B 实验脚本

**Files:**
- Create: `experiments/run_timeseries_b.py`

- [ ] **Step 1: 下载 FSDD + 安装 torchaudio（如需）**

```bash
bash -c 'source /root/gaojian/seia_env/enable && mkdir -p /root/gaojian/working/seia/data/fsdd && cd /root/gaojian/working/seia/data/fsdd && git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset.git . 2>/dev/null || echo "已存在" && ls recordings/ | head -5'
```

验证 torchaudio 可用：
```bash
bash -c 'source /root/gaojian/seia_env/enable && python -c "import torchaudio; print(torchaudio.__version__)"'
```

- [ ] **Step 2: 编写阶段 B 实验脚本**

创建 `experiments/run_timeseries_b.py`：

```python
"""Step 56B: Spoken Digits MFCC 分类 — 粒子 2D-grid(时频) vs random vs MLP

13 MFCC × 20 帧 = 260D，10 类数字。测试粒子 2D 时频局部性。

输出：
- devlog/log/step56b-mfcc-classification.log
- devlog/log/step56b-mfcc-classification.json
- devlog/log/step56b-mfcc-curves.png
"""
# 模型框架同 run_timeseries_a.py...

def load_fsdd_mfcc(data_dir='data/fsdd/recordings', n_mfcc=13, max_frames=20):
    """加载 FSDD 并提取 MFCC 特征。

    返回展平的 (n_mfcc × max_frames) 向量。
    """
    import torchaudio
    import glob

    mfcc_transform = torchaudio.transforms.MFCC(
        sample_rate=8000, n_mfcc=n_mfcc,
        melkwargs={'n_fft': 512, 'hop_length': 160}
    )

    all_x, all_y = [], []
    for wav_path in sorted(glob.glob(f'{data_dir}/*.wav')):
        # 文件名格式: {digit}_{speaker}_{index}.wav
        filename = os.path.basename(wav_path)
        digit = int(filename.split('_')[0])

        waveform, sr = torchaudio.load(wav_path)
        if sr != 8000:
            waveform = torchaudio.functional.resample(waveform, sr, 8000)

        mfcc = mfcc_transform(waveform)  # (1, n_mfcc, n_frames)
        mfcc = mfcc.squeeze(0)  # (n_mfcc, n_frames)

        # 截断/填充到 max_frames
        n_frames = mfcc.shape[1]
        if n_frames >= max_frames:
            mfcc = mfcc[:, :max_frames]
        else:
            pad = torch.zeros(n_mfcc, max_frames - n_frames)
            mfcc = torch.cat([mfcc, pad], dim=1)

        # 展平: (n_mfcc, max_frames) → (n_mfcc * max_frames,)
        # 按"帧优先"展平，使相邻帧的同一 MFCC 系数在向量中也相邻
        flat = mfcc.T.reshape(-1)  # (max_frames, n_mfcc) → (max_frames * n_mfcc,)
        all_x.append(flat)
        all_y.append(digit)

    all_x = torch.stack(all_x)
    all_y = torch.tensor(all_y, dtype=torch.long)

    # z-score 标准化
    mean = all_x.mean(0)
    std = all_x.std(0).clamp(min=1e-8)
    all_x = (all_x - mean) / std

    # 80/20 划分
    n = len(all_x)
    rng = np.random.RandomState(42)
    indices = rng.permutation(n)
    split = int(0.8 * n)
    train_idx = torch.tensor(indices[:split])
    test_idx = torch.tensor(indices[split:])

    return all_x[train_idx], all_y[train_idx], all_x[test_idx], all_y[test_idx]


def make_2d_grid_anchors_time_freq(n_frames: int, n_mfcc: int) -> torch.Tensor:
    """20×13 的 2D 网格：时间轴 × 频率轴。

    展平顺序与数据一致（帧优先）。
    """
    gy, gx = torch.meshgrid(
        torch.linspace(0, 1, n_frames),   # 时间轴
        torch.linspace(0, 1, n_mfcc),     # 频率轴
        indexing='ij')
    # 展平顺序: (n_frames, n_mfcc) → (n_frames * n_mfcc,)
    return torch.stack([gy.flatten(), gx.flatten()], dim=1)


def main():
    # 1. 加载数据
    train_x, train_y, test_x, test_y = load_fsdd_mfcc()
    d_in = train_x.shape[1]  # 260
    n_classes = 10

    # 2. KNN 基线
    # 3. 粒子 2D-grid (时频网格)
    anchors_tf = make_2d_grid_anchors_time_freq(20, 13)
    # ... ParticleClassifier(d_space=2, custom_anchors=anchors_tf) ...

    # 4. 粒子 random-grid
    rng = torch.Generator().manual_seed(12345)
    anchors_rand = torch.rand(d_in, 2, generator=rng)
    # ... ParticleClassifier(d_space=2, custom_anchors=anchors_rand) ...

    # 5. MLP 基线
    # 6. 汇总 + JSON + 曲线图
```

- [ ] **Step 3: 运行阶段 B**

```bash
bash -c 'source /root/gaojian/seia_env/enable && python experiments/run_timeseries_b.py'
```

- [ ] **Step 4: 分析结果**

关键判断：
- 2D-grid(时频) vs random-grid 的差距是否 > 2%
- 粒子 vs MLP 差距是否 < 5%

- [ ] **Step 5: Commit**

```bash
git add experiments/run_timeseries_b.py devlog/log/step56b-*
git commit -m "experiment: Step 56B Spoken Digits MFCC — 粒子 2D 时频局部性"
```

---

### Task 4: 汇总分析

**Files:**
- Create: `devlog/step56-findings.md`
- Modify: `PROGRESS.md`
- Modify: `devlog/methodology.md`

- [ ] **Step 1: 编写 findings**

在 `devlog/step56-findings.md` 中汇总 A/B 结果：
- 1D 时间局部性假设是否成立
- 2D 时频局部性假设是否成立
- 与图像/表格/文本域的对比

- [ ] **Step 2: 更新 PROGRESS.md**

追加一行：
```
| **56** | **时序数据验证 A/B** | [一行结论] |
```

- [ ] **Step 3: 更新 methodology.md**

如有新洞见（如"1D 时间局部性的有效性条件"），追加编号条目。

- [ ] **Step 4: Commit 并 push**

```bash
git add devlog/step56-findings.md PROGRESS.md devlog/methodology.md
git commit -m "experiment: Step 56 时序数据域验证汇总"
git push
```
