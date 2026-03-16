"""基因组、层基因、生成模型构建与变异 — spec §3"""
from __future__ import annotations
import copy
import random
from dataclasses import dataclass, field
from typing import Optional

import torch.nn as nn

from src.config import PARAM_CONSTRAINTS, clamp_param
from src.operators import OPERATOR_REGISTRY
# 确保 linear 算子已注册
import src.operators.linear  # noqa: F401


@dataclass
class LayerGene:
    """单层生成模型基因 — spec §3.1"""
    operator: str
    out_features: int
    activation: str = "tanh"
    in_features: Optional[int] = None
    params: dict = field(default_factory=dict)
    adversarial: bool = False           # 对抗双路径修饰符
    adv_lr_scale: float = 0.1           # W⁻ 学习率缩放


@dataclass
class DevelopmentalGene:
    """可演化的发育规则 — spec §3.6"""
    # 生长规则
    expand_threshold: float = 0.5
    expand_direction: str = "width"
    expand_aggression: float = 0.3
    expand_gain_estimate: float = 1.0
    struct_mutation_rate: float = 0.1
    # 冻结规则
    freeze_patience: int = 50
    freeze_error_ratio: float = 0.1
    freeze_fm_min: float = 0.01          # 冻结所需最低 FM，低于则触发分化压力
    wake_ratio: float = 1.3               # 唤醒阈值：ε < baseline × wake_ratio 时唤醒
    # 回收规则
    recycle_fm_threshold: float = 0.0
    recycle_buffer_steps: int = 30
    # 稳态可塑性（慢时间尺度，避免 gain 在短期内剧变）
    homeo_tau: float = 500.0
    homeo_target: float = 0.3
    # 侧向抑制
    lateral_inhibition_strength: float = 0.5
    # 复杂度惩罚
    complexity_alpha: float = 0.01


@dataclass
class Genome:
    """完整基因组 — spec §3.1"""
    layers: list[LayerGene]
    width: int = 32
    pi_bandwidth: int = 8
    lr: float = 1e-3
    inference_steps: int = 5
    inference_alpha: float = 0.1
    mutation_rate: float = 0.1
    # 发育基因：编码所有可演化的生长/冻结/回收规则 — spec §3.6
    developmental: DevelopmentalGene = field(default_factory=DevelopmentalGene)


# 种子基因组 — spec §3.5
SEED_GENOME = Genome(
    layers=[LayerGene("linear", out_features=32, activation="none")],
    width=32,
    pi_bandwidth=8,
    developmental=DevelopmentalGene(),
)


def build_generative_model(genome: Genome, obs_dim: int,
                           device: 'torch.device | None' = None) -> list:
    """基因组 → PCLayer 列表（确定性映射）— spec §3.3"""
    import copy
    from src.pc_layer import PCLayer
    from src.adversarial import AdversarialWrapper
    # 维度推断 — spec §3.2（操作副本，不修改传入 genome）
    genes = [copy.copy(g) for g in genome.layers]
    genes[-1].out_features = obs_dim
    genes[0].in_features = genome.width
    for i in range(1, len(genes)):
        genes[i].in_features = genes[i - 1].out_features
    # 构建 PCLayer 列表
    activation_map = {
        "tanh": nn.Tanh, "relu": nn.ReLU, "gelu": nn.GELU,
    }
    # 可演化激活函数候选 — spec §3.4
    AVAILABLE_ACTIVATIONS = list(activation_map.keys()) + ["none"]
    pc_layers = []
    for gene in genes:
        entry = OPERATOR_REGISTRY[gene.operator]
        if gene.adversarial:
            half = gene.out_features // 2
            other = gene.out_features - half
            pos = entry.build(in_features=gene.in_features,
                              out_features=half, **gene.params)
            neg = entry.build(in_features=gene.in_features,
                              out_features=other, **gene.params)
            W = AdversarialWrapper(pos, neg, adv_lr_scale=gene.adv_lr_scale)
        else:
            W = entry.build(
                in_features=gene.in_features,
                out_features=gene.out_features,
                **gene.params,
            )
        activation_fn = None
        if gene.activation != "none" and gene.activation in activation_map:
            activation_fn = activation_map[gene.activation]()
        pc_layers.append(PCLayer(
            W=W,
            activation_fn=activation_fn,
            in_features=gene.in_features,
            out_features=gene.out_features,
            operator_name=gene.operator,
            device=device,
        ))
    return pc_layers


def mutate_numeric(parent: Genome) -> Genome:
    """数值变异（每次分裂必发生）— spec §3.4"""
    child = copy.deepcopy(parent)
    mr = parent.mutation_rate
    child.lr = clamp_param("lr", parent.lr * (1 + random.gauss(0, mr)))
    child.inference_alpha = clamp_param(
        "inference_alpha",
        parent.inference_alpha * (1 + random.gauss(0, mr)),
    )
    child.pi_bandwidth = int(clamp_param(
        "pi_bandwidth",
        parent.pi_bandwidth + random.randint(-2, 2),
    ))
    # pi_bandwidth 不能超过 width（公开接口 ≤ 内部状态维度）
    child.pi_bandwidth = min(child.pi_bandwidth, child.width)
    child.inference_steps = int(clamp_param(
        "inference_steps",
        parent.inference_steps + random.randint(-1, 1),
    ))
    child.mutation_rate = clamp_param(
        "mutation_rate",
        parent.mutation_rate * (1 + random.gauss(0, 0.1)),
    )
    # 对抗参数变异
    for layer in child.layers:
        if layer.adversarial:
            layer.adv_lr_scale = clamp_param(
                "adv_lr_scale",
                layer.adv_lr_scale * (1 + random.gauss(0, mr)),
            )
    # DevelopmentalGene 数值字段变异 — spec §3.6
    dg = child.developmental
    pdg = parent.developmental
    dg.expand_threshold = clamp_param(
        "expand_threshold",
        pdg.expand_threshold * (1 + random.gauss(0, mr)),
    )
    dg.expand_aggression = clamp_param(
        "expand_aggression",
        pdg.expand_aggression * (1 + random.gauss(0, mr)),
    )
    dg.expand_gain_estimate = clamp_param(
        "expand_gain_estimate",
        pdg.expand_gain_estimate * (1 + random.gauss(0, mr)),
    )
    dg.struct_mutation_rate = clamp_param(
        "struct_mutation_rate",
        pdg.struct_mutation_rate * (1 + random.gauss(0, mr)),
    )
    dg.freeze_patience = int(clamp_param(
        "freeze_patience",
        pdg.freeze_patience + random.randint(-5, 5),
    ))
    dg.freeze_error_ratio = clamp_param(
        "freeze_error_ratio",
        pdg.freeze_error_ratio * (1 + random.gauss(0, mr)),
    )
    dg.wake_ratio = clamp_param(
        "wake_ratio",
        pdg.wake_ratio * (1 + random.gauss(0, mr)),
    )
    dg.recycle_fm_threshold = clamp_param(
        "recycle_fm_threshold",
        pdg.recycle_fm_threshold + random.gauss(0, mr * 0.1),
    )
    dg.recycle_buffer_steps = int(clamp_param(
        "recycle_buffer_steps",
        pdg.recycle_buffer_steps + random.randint(-3, 3),
    ))
    dg.homeo_tau = clamp_param(
        "homeo_tau",
        pdg.homeo_tau * (1 + random.gauss(0, mr)),
    )
    dg.homeo_target = clamp_param(
        "homeo_target",
        pdg.homeo_target * (1 + random.gauss(0, mr)),
    )
    dg.lateral_inhibition_strength = clamp_param(
        "lateral_inhibition_strength",
        pdg.lateral_inhibition_strength * (1 + random.gauss(0, mr)),
    )
    dg.complexity_alpha = clamp_param(
        "complexity_alpha",
        pdg.complexity_alpha * (1 + random.gauss(0, mr)),
    )
    return child


def mutate_structure(parent: Genome, force: bool = False,
                     available_operators: list[str] | None = None) -> Genome:
    """结构变异 — spec §3.4"""
    child = copy.deepcopy(parent)
    if not force and random.random() > parent.developmental.struct_mutation_rate:
        return child
    if available_operators is None:
        available_operators = list(OPERATOR_REGISTRY.keys())
    action = random.choice(["replace", "add", "remove", "toggle_adversarial",
                             "change_activation"])
    if action == "replace" and available_operators:
        idx = random.randrange(len(child.layers))
        new_op = random.choice(available_operators)
        child.layers[idx] = LayerGene(
            operator=new_op,
            out_features=child.layers[idx].out_features,
            activation=child.layers[idx].activation,
        )
    elif action == "add":
        # 插入恒等映射层
        idx = random.randrange(len(child.layers) + 1)
        ref_dim = child.layers[min(idx, len(child.layers) - 1)].out_features
        child.layers.insert(idx, LayerGene(
            operator="linear", out_features=ref_dim, activation="none",
        ))
    elif action == "remove" and len(child.layers) > 1:
        idx = random.randrange(len(child.layers))
        child.layers.pop(idx)
    elif action == "toggle_adversarial":
        idx = random.randrange(len(child.layers))
        child.layers[idx].adversarial = not child.layers[idx].adversarial
        if child.layers[idx].adversarial:
            # False → True: 初始化 adv_lr_scale 带变异噪声
            child.layers[idx].adv_lr_scale = clamp_param(
                "adv_lr_scale",
                0.1 * (1 + random.gauss(0, 0.1)),
            )
    elif action == "change_activation":
        available = ["tanh", "relu", "gelu", "none"]
        idx = random.randrange(len(child.layers))
        # 排除当前值，确保发生变化
        others = [a for a in available if a != child.layers[idx].activation]
        child.layers[idx].activation = random.choice(others)
    return child
