"""测试 Genome、LayerGene、生成模型构建和变异 — spec §3"""
import torch
import pytest
from src.genome import Genome, LayerGene, build_generative_model, SEED_GENOME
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
