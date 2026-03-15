"""Tissue 单元测试：分形空间组合。"""
import pytest
import torch

from src.config import SEIAConfig
from src.cell import Cell, CellState
from src.tissue import Tissue


@pytest.fixture
def config():
    return SEIAConfig(pi_width=4, input_width=8, lr=1e-2)


@pytest.fixture
def tissue(config):
    return Tissue(config, rows=3, cols=3, patch_h=2, patch_w=4)


class TestTissueCreation:
    def test_empty_initially(self, tissue):
        assert tissue.node_count == 0
        assert len(tissue.positions) == 0

    def test_dimensions(self, tissue):
        assert tissue.rows == 3
        assert tissue.cols == 3
        assert tissue.patch_h == 2
        assert tissue.patch_w == 4


class TestAddCell:
    def test_add_single_cell(self, tissue):
        cell = tissue.add_cell(0, 0)
        assert tissue.node_count == 1
        assert (0, 0) in tissue.cells
        assert cell.config.input_width == 2 * 4  # patch_h * patch_w

    def test_add_multiple_cells(self, tissue):
        tissue.add_cell(0, 0)
        tissue.add_cell(1, 1)
        assert tissue.node_count == 2

    def test_reject_duplicate_position(self, tissue):
        tissue.add_cell(0, 0)
        with pytest.raises(AssertionError):
            tissue.add_cell(0, 0)

    def test_reject_out_of_bounds(self, tissue):
        with pytest.raises(AssertionError):
            tissue.add_cell(5, 0)

    def test_add_from_parent(self, tissue):
        parent = tissue.add_cell(0, 0)
        child = tissue.add_cell_from_parent(0, 1, parent)
        assert tissue.node_count == 2
        assert child.param_count == parent.param_count


class TestConnect:
    def test_connect_two_cells(self, tissue):
        tissue.add_cell(0, 0)
        tissue.add_cell(0, 1)
        link = tissue.connect((0, 0), (0, 1))
        assert link is not None

    def test_connect_idempotent(self, tissue):
        tissue.add_cell(0, 0)
        tissue.add_cell(0, 1)
        link1 = tissue.connect((0, 0), (0, 1))
        link2 = tissue.connect((0, 1), (0, 0))
        assert link1 is link2

    def test_get_link(self, tissue):
        tissue.add_cell(0, 0)
        tissue.add_cell(0, 1)
        link = tissue.connect((0, 0), (0, 1))
        assert tissue.get_link((0, 0), (0, 1)) is link
        assert tissue.get_link((0, 1), (0, 0)) is link

    def test_get_link_nonexistent(self, tissue):
        tissue.add_cell(0, 0)
        tissue.add_cell(0, 1)
        assert tissue.get_link((0, 0), (0, 1)) is None


class TestNeighbors:
    def test_no_neighbors(self, tissue):
        tissue.add_cell(1, 1)
        assert tissue.get_neighbors(1, 1) == []

    def test_neighbors_exist(self, tissue):
        tissue.add_cell(1, 1)
        tissue.add_cell(0, 1)
        tissue.add_cell(1, 2)
        neighbors = tissue.get_neighbors(1, 1)
        assert (0, 1) in neighbors
        assert (1, 2) in neighbors

    def test_empty_neighbors(self, tissue):
        tissue.add_cell(0, 0)
        empty = tissue.get_empty_neighbors(0, 0)
        assert (0, 1) in empty
        assert (1, 0) in empty
        assert len(empty) == 2  # 角落，2 个方向在范围内

    def test_empty_neighbors_excludes_occupied(self, tissue):
        tissue.add_cell(0, 0)
        tissue.add_cell(0, 1)
        empty = tissue.get_empty_neighbors(0, 0)
        assert (0, 1) not in empty


class TestRoute:
    def test_route_single_cell(self, tissue):
        tissue.add_cell(0, 0)
        frame = torch.randn(8)
        idx, pred = tissue.route(frame, perception_width=4)
        assert idx == 0

    def test_route_selects_best(self, config):
        tissue = Tissue(config, rows=1, cols=2, patch_h=2, patch_w=4)
        cell0 = tissue.add_cell(0, 0)
        cell1 = tissue.add_cell(0, 1)

        target = torch.randn(8)

        # 训练 cell1 来预测 target
        for _ in range(200):
            pred = cell1.predict(target)
            err = cell1.compute_error(pred, target)
            cell1.learn(err)

        idx, _ = tissue.route(target, perception_width=4)
        assert idx == 1  # cell1 应该表现更好

    def test_route_empty_tissue(self, tissue):
        frame = torch.randn(8)
        idx, pred = tissue.route(frame, perception_width=4)
        assert idx == -1
        assert pred is None

    def test_route_semantic_prediction(self, tissue):
        tissue.add_cell(0, 0)
        frame = torch.randn(8)
        idx, semantic = tissue.route(frame, perception_width=4)
        assert semantic is not None
        assert semantic.shape == (4,)  # input_width - perception_width

    def test_route_no_semantic_if_exact(self, tissue):
        tissue.add_cell(0, 0)
        frame = torch.randn(8)
        idx, semantic = tissue.route(frame, perception_width=8)
        assert semantic is None


class TestNodeCount:
    def test_count_includes_children(self, tissue):
        cell = tissue.add_cell(0, 0)
        assert tissue.node_count == 1
        cell.spawn_child()
        assert tissue.node_count == 2

    def test_positions_sorted(self, tissue):
        tissue.add_cell(1, 1)
        tissue.add_cell(0, 0)
        assert tissue.positions == [(0, 0), (1, 1)]
