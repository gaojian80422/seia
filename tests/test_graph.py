"""动态图结构测试"""
import torch
import pytest


def test_graph_creation():
    """创建固定图：N 个节点，k 近邻连接"""
    from src.graph import Graph

    g = Graph(n_nodes=10, d_state=8, d_pos=3, k_neighbors=4, seed=42)

    assert g.h.shape == (10, 8)
    assert g.pos.shape == (10, 3)
    assert g.edge_index.shape[0] == 2
    assert g.edge_index.shape[1] == 10 * 4


def test_graph_knn_recompute():
    """位置变化后重新计算 k 近邻"""
    from src.graph import Graph

    g = Graph(n_nodes=10, d_state=8, d_pos=3, k_neighbors=4, seed=42)
    old_edges = g.edge_index.clone()

    g.pos[0] = g.pos[0] + 100.0
    g.recompute_edges()

    assert not torch.equal(old_edges, g.edge_index)


def test_graph_add_node():
    """动态添加节点"""
    from src.graph import Graph

    g = Graph(n_nodes=10, d_state=8, d_pos=3, k_neighbors=4, seed=42)
    g.add_node()

    assert g.h.shape == (11, 8)
    assert g.pos.shape == (11, 3)


def test_graph_remove_node():
    """动态移除节点"""
    from src.graph import Graph

    g = Graph(n_nodes=10, d_state=8, d_pos=3, k_neighbors=4, seed=42)
    g.remove_node(idx=5)

    assert g.h.shape == (9, 8)
    assert g.pos.shape == (9, 3)
