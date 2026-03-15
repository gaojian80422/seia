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
class Genome:
    """完整基因组 — spec §3.1"""
    layers: list[LayerGene]
    width: int = 32
    pi_bandwidth: int = 8
    lr: float = 1e-3
    inference_steps: int = 5
    inference_alpha: float = 0.1
    plateau_patience: int = 50
    freeze_ratio: float = 0.3
    mutation_rate: float = 0.1
    structure_mutation_prob: float = 0.1


# 种子基因组 — spec §3.5
SEED_GENOME = Genome(
    layers=[LayerGene("linear", out_features=32, activation="tanh")],
    width=32,
    pi_bandwidth=8,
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
    child.inference_steps = int(clamp_param(
        "inference_steps",
        parent.inference_steps + random.randint(-1, 1),
    ))
    child.plateau_patience = int(clamp_param(
        "plateau_patience",
        parent.plateau_patience + random.randint(-5, 5),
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
    return child


def mutate_structure(parent: Genome, force: bool = False,
                     available_operators: list[str] | None = None) -> Genome:
    """结构变异 — spec §3.4"""
    child = copy.deepcopy(parent)
    if not force and random.random() > parent.structure_mutation_prob:
        return child
    if available_operators is None:
        available_operators = list(OPERATOR_REGISTRY.keys())
    action = random.choice(["replace", "add", "remove", "toggle_adversarial"])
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
    return child
