"""SEIA v2 — 标准预测编码 + 混合进化架构"""
from src.cell import Cell, CellState
from src.genome import Genome, LayerGene, SEED_GENOME
from src.genome import build_generative_model, mutate_numeric, mutate_structure
from src.config import SystemConfig, PARAM_CONSTRAINTS, clamp_param
from src.receptor import Receptor, ObservationFrame
from src.link import Link, LinkGenome
from src.evaluation import compute_fm, compute_energy
from src.system import System
from src.library import OperatorLibrary
from src.meta import MetaLearner, MetaSignals
from src.pc_layer import PCLayer

# 确保算子注册
import src.operators.linear  # noqa: F401
import src.operators.conv  # noqa: F401

__all__ = [
    "Cell", "CellState",
    "Genome", "LayerGene", "SEED_GENOME",
    "build_generative_model", "mutate_numeric", "mutate_structure",
    "SystemConfig", "PARAM_CONSTRAINTS", "clamp_param",
    "Receptor", "ObservationFrame",
    "Link", "LinkGenome",
    "compute_fm", "compute_energy",
    "System",
    "OperatorLibrary",
    "MetaLearner", "MetaSignals",
    "PCLayer",
]
