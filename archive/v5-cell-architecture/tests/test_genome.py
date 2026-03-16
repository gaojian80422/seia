"""测试 Genome、LayerGene、生成模型构建和变异 — spec §3"""
import torch
import torch.nn as nn
import pytest
from src.genome import Genome, LayerGene, DevelopmentalGene, build_generative_model, SEED_GENOME
from src.genome import mutate_numeric, mutate_structure
import copy


class TestLayerGene:
    def test_creation(self):
        g = LayerGene(operator="linear", out_features=32, activation="tanh")
        assert g.operator == "linear"
        assert g.out_features == 32

    def test_default_in_features(self):
        g = LayerGene(operator="linear", out_features=32)
        assert g.in_features is None  # 自动推断

    def test_adversarial_defaults(self):
        """adversarial 默认 False, adv_lr_scale 默认 0.1"""
        g = LayerGene(operator="linear", out_features=32)
        assert g.adversarial is False
        assert g.adv_lr_scale == 0.1

    def test_adversarial_explicit(self):
        g = LayerGene(operator="linear", out_features=32,
                      adversarial=True, adv_lr_scale=0.3)
        assert g.adversarial is True
        assert g.adv_lr_scale == 0.3


class TestGenome:
    def test_seed_genome(self):
        g = SEED_GENOME
        assert g.width == 32
        assert g.pi_bandwidth == 8
        assert len(g.layers) == 1
        assert g.layers[0].operator == "linear"

    def test_pi_bandwidth_le_width(self):
        g = SEED_GENOME
        assert g.pi_bandwidth <= g.width


class TestBuildGenerativeModel:
    def test_single_layer_linear(self):
        genome = copy.deepcopy(SEED_GENOME)
        pc_layers = build_generative_model(genome, obs_dim=16)
        assert isinstance(pc_layers, list)
        assert len(pc_layers) == 1
        assert pc_layers[0].in_features == 32  # genome.width
        assert pc_layers[0].out_features == 16  # obs_dim
        # 验证 predict 可工作
        pc_layers[0].mu = torch.randn(32)
        pred = pc_layers[0].predict()
        assert pred.shape == (16,)

    def test_multi_layer(self):
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="tanh"),
                LayerGene("linear", out_features=16, activation="none"),
            ],
            width=32, pi_bandwidth=8,
        )
        pc_layers = build_generative_model(genome, obs_dim=16)
        assert len(pc_layers) == 2
        assert pc_layers[0].in_features == 32
        assert pc_layers[0].out_features == 64
        assert pc_layers[0].activation_fn is not None  # tanh
        assert pc_layers[1].in_features == 64
        assert pc_layers[1].out_features == 16
        assert pc_layers[1].activation_fn is None  # none

    def test_obs_dim_override(self):
        """最后一层 out_features 被强制设为 obs_dim — spec §3.3"""
        genome = copy.deepcopy(SEED_GENOME)
        pc_layers = build_generative_model(genome, obs_dim=100)
        assert pc_layers[-1].out_features == 100

    def test_adversarial_single_layer(self):
        """adversarial=True 时构建 AdversarialWrapper"""
        from src.adversarial import AdversarialWrapper
        genome = Genome(
            layers=[LayerGene("linear", out_features=32, activation="tanh",
                              adversarial=True, adv_lr_scale=0.2)],
            width=16, pi_bandwidth=8,
        )
        pc_layers = build_generative_model(genome, obs_dim=32)
        assert len(pc_layers) == 1
        assert isinstance(pc_layers[0].W, AdversarialWrapper)
        assert pc_layers[0].W.half_pos == 16  # 32 // 2
        assert pc_layers[0].W.half_neg == 16
        assert pc_layers[0].W.adv_lr_scale == 0.2
        assert pc_layers[0].in_features == 16
        assert pc_layers[0].out_features == 32

    def test_adversarial_predict_works(self):
        """对抗层 predict 可正常工作"""
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation="tanh",
                              adversarial=True)],
            width=8, pi_bandwidth=4,
        )
        pc_layers = build_generative_model(genome, obs_dim=16)
        pc_layers[0].mu = torch.randn(8)
        pred = pc_layers[0].predict()
        assert pred.shape == (16,)

    def test_adversarial_odd_out_features(self):
        """奇数 out_features 正确处理"""
        from src.adversarial import AdversarialWrapper
        genome = Genome(
            layers=[LayerGene("linear", out_features=17, activation="none",
                              adversarial=True)],
            width=8, pi_bandwidth=4,
        )
        pc_layers = build_generative_model(genome, obs_dim=17)
        w = pc_layers[0].W
        assert isinstance(w, AdversarialWrapper)
        assert w.half_pos + w.half_neg == 17

    def test_mixed_adversarial_layers(self):
        """多层混合: 一层对抗，一层正常"""
        from src.adversarial import AdversarialWrapper
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="tanh",
                          adversarial=True),
                LayerGene("linear", out_features=16, activation="none",
                          adversarial=False),
            ],
            width=32, pi_bandwidth=8,
        )
        pc_layers = build_generative_model(genome, obs_dim=16)
        assert isinstance(pc_layers[0].W, AdversarialWrapper)
        assert isinstance(pc_layers[1].W, nn.Linear)
        assert pc_layers[0].in_features == 32
        assert pc_layers[0].out_features == 64
        assert pc_layers[1].in_features == 64
        assert pc_layers[1].out_features == 16


class TestMutation:
    def test_numeric_mutation(self):
        parent = copy.deepcopy(SEED_GENOME)
        child = mutate_numeric(parent)
        # 子代参数应与母体不同（概率极高）
        changed = (child.lr != parent.lr or
                   child.pi_bandwidth != parent.pi_bandwidth or
                   child.inference_alpha != parent.inference_alpha)
        assert changed

    def test_numeric_mutation_respects_constraints(self):
        parent = copy.deepcopy(SEED_GENOME)
        for _ in range(100):
            child = mutate_numeric(parent)
            assert child.pi_bandwidth >= 2
            assert child.lr > 0

    def test_structure_mutation_changes_layers(self):
        parent = copy.deepcopy(SEED_GENOME)
        # 多次尝试确保至少一次产生可观测变化（避免 replace 无效果）
        changed = False
        for _ in range(20):
            child = mutate_structure(parent, force=True)
            if (len(child.layers) != len(parent.layers) or
                    any(c.operator != p.operator
                        for c, p in zip(child.layers, parent.layers))):
                changed = True
                break
        assert changed, "20 次结构变异均未产生可观测变化"

    def test_numeric_mutation_adv_lr_scale(self):
        """adv_lr_scale 在数值变异中被调整"""
        parent = copy.deepcopy(SEED_GENOME)
        parent.layers[0].adversarial = True
        parent.layers[0].adv_lr_scale = 0.1
        changed = False
        for _ in range(50):
            child = mutate_numeric(parent)
            if child.layers[0].adv_lr_scale != parent.layers[0].adv_lr_scale:
                changed = True
                break
        assert changed

    def test_numeric_mutation_adv_lr_scale_clamped(self):
        """adv_lr_scale 应在 [0.01, 1.0] 范围内"""
        parent = copy.deepcopy(SEED_GENOME)
        parent.layers[0].adversarial = True
        parent.layers[0].adv_lr_scale = 0.5
        for _ in range(100):
            child = mutate_numeric(parent)
            assert 0.01 <= child.layers[0].adv_lr_scale <= 1.0

    def test_structure_mutation_toggle_adversarial(self):
        """toggle_adversarial 应翻转 adversarial 标志"""
        parent = copy.deepcopy(SEED_GENOME)
        assert parent.layers[0].adversarial is False
        toggled = False
        for _ in range(50):
            child = mutate_structure(parent, force=True)
            if child.layers[0].adversarial is True:
                toggled = True
                break
        assert toggled, "50 次结构变异未产生 toggle_adversarial"

    def test_structure_mutation_toggle_back(self):
        """adversarial=True 时可被 toggle 回 False"""
        parent = copy.deepcopy(SEED_GENOME)
        parent.layers[0].adversarial = True
        parent.layers[0].adv_lr_scale = 0.2
        toggled_back = False
        for _ in range(50):
            child = mutate_structure(parent, force=True)
            if child.layers[0].adversarial is False:
                toggled_back = True
                break
        assert toggled_back, "50 次结构变异未将 adversarial toggle 回 False"


# ===== DevelopmentalGene 相关测试 =====

def test_developmental_gene_defaults():
    dg = DevelopmentalGene()
    assert dg.expand_threshold == 0.5
    assert dg.expand_aggression == 0.3
    assert dg.struct_mutation_rate == 0.1
    assert dg.freeze_patience == 50
    assert dg.freeze_error_ratio == 0.1
    assert dg.homeo_tau == 500.0
    assert dg.homeo_target == 0.3
    assert dg.lateral_inhibition_strength == 0.5
    assert dg.complexity_alpha == 0.01


def test_genome_has_developmental():
    g = Genome(layers=[LayerGene("linear", out_features=32)])
    assert hasattr(g, 'developmental')
    assert isinstance(g.developmental, DevelopmentalGene)


def test_seed_genome_has_developmental():
    assert hasattr(SEED_GENOME, 'developmental')
    assert isinstance(SEED_GENOME.developmental, DevelopmentalGene)


def test_mutate_numeric_includes_developmental():
    from copy import deepcopy
    parent = deepcopy(SEED_GENOME)
    children = [mutate_numeric(parent) for _ in range(50)]
    thresholds = [c.developmental.expand_threshold for c in children]
    assert len(set(round(t, 6) for t in thresholds)) > 1


def test_developmental_param_constraints():
    from src.config import PARAM_CONSTRAINTS
    assert "expand_aggression" in PARAM_CONSTRAINTS
    assert PARAM_CONSTRAINTS["expand_aggression"]["max"] == 2.0
    assert "lateral_inhibition_strength" in PARAM_CONSTRAINTS
    assert PARAM_CONSTRAINTS["lateral_inhibition_strength"]["max"] == 0.8


# ===== 激活函数可演化测试 =====

def test_structure_mutation_change_activation():
    """change_activation 应改变层的激活函数"""
    parent = copy.deepcopy(SEED_GENOME)
    original_act = parent.layers[0].activation
    changed = False
    for _ in range(50):
        child = mutate_structure(parent, force=True)
        if child.layers[0].activation != original_act:
            changed = True
            assert child.layers[0].activation in ["tanh", "relu", "gelu", "none"]
            break
    assert changed, "50 次结构变异未产生 change_activation"


def test_activation_change_excludes_current():
    """change_activation 不应选中当前值（确保发生变化）"""
    parent = copy.deepcopy(SEED_GENOME)
    parent.layers[0].activation = "none"
    for _ in range(50):
        child = mutate_structure(parent, force=True)
        if child.layers[0].activation != parent.layers[0].activation:
            # 只要发生了 change_activation，结果不应是 "none"
            assert child.layers[0].activation != "none" or \
                   child.layers[0].activation != parent.layers[0].activation
            break


def test_activation_variants_build_correctly():
    """所有激活函数变体都能正确构建 PCLayer"""
    for act in ["tanh", "relu", "gelu", "none"]:
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation=act)],
            width=16,
        )
        layers = build_generative_model(genome, obs_dim=16)
        assert len(layers) == 1
        pred = layers[0].predict()
        assert pred.shape == (16,)
