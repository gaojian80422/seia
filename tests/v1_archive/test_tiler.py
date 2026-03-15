"""
AutoTiler 单元测试。

验证 tile 切分、零填充、full/grow 模式、生长触发。
"""
import torch
import pytest

from src.tiler import AutoTiler


class TestAutoTilerBasic:
    """基础切分逻辑。"""

    def test_exact_division(self):
        """输入长度被 node_width 整除时无填充。"""
        tiler = AutoTiler(input_dim=784, node_width=196)
        assert tiler.max_tiles == 4
        assert tiler.active_tiles == 4

        data = torch.randn(784)
        tiles = tiler.extract(data)
        assert len(tiles) == 4
        for t in tiles:
            assert t.shape == (196,)

    def test_exact_values(self):
        """切出的 tile 内容与原始数据一致。"""
        tiler = AutoTiler(input_dim=8, node_width=4)
        data = torch.arange(8, dtype=torch.float32)
        tiles = tiler.extract(data)
        assert len(tiles) == 2
        assert torch.equal(tiles[0], torch.tensor([0., 1., 2., 3.]))
        assert torch.equal(tiles[1], torch.tensor([4., 5., 6., 7.]))

    def test_padding_last_tile(self):
        """输入不整除时，最后一个 tile 零填充。"""
        tiler = AutoTiler(input_dim=10, node_width=4)
        assert tiler.max_tiles == 3
        data = torch.arange(10, dtype=torch.float32)
        tiles = tiler.extract(data)
        assert len(tiles) == 3
        assert torch.equal(tiles[2], torch.tensor([8., 9., 0., 0.]))

    def test_single_tile(self):
        """输入小于等于 node_width 时只有一个 tile。"""
        tiler = AutoTiler(input_dim=100, node_width=196)
        assert tiler.max_tiles == 1
        data = torch.randn(100)
        tiles = tiler.extract(data)
        assert len(tiles) == 1
        assert tiles[0].shape == (196,)
        assert torch.allclose(tiles[0][:100], data)
        assert (tiles[0][100:] == 0).all()

    def test_cifar10_layout(self):
        """CIFAR-10 3072 / 196 = 16 tiles（最后一个 tile 部分填充）。"""
        tiler = AutoTiler(input_dim=3072, node_width=196)
        assert tiler.max_tiles == 16
        data = torch.randn(3072)
        tiles = tiler.extract(data)
        assert len(tiles) == 16
        for t in tiles:
            assert t.shape == (196,)

    def test_no_overlap(self):
        """Tile 之间不重叠。"""
        tiler = AutoTiler(input_dim=12, node_width=4)
        data = torch.arange(12, dtype=torch.float32)
        tiles = tiler.extract(data)
        assert torch.equal(tiles[0], data[0:4])
        assert torch.equal(tiles[1], data[4:8])
        assert torch.equal(tiles[2], data[8:12])

    def test_clone_independence(self):
        """提取的 tile 与原数据独立（修改 tile 不影响原数据）。"""
        tiler = AutoTiler(input_dim=8, node_width=4)
        data = torch.randn(8)
        original = data.clone()
        tiles = tiler.extract(data)
        tiles[0][0] = 999.0
        assert torch.equal(data, original)


class TestAutoTilerFullMode:
    """Full 模式。"""

    def test_full_mode_all_active(self):
        tiler = AutoTiler(input_dim=784, node_width=196, mode="full")
        assert tiler.active_tiles == tiler.max_tiles == 4

    def test_record_error_noop_in_full(self):
        """Full 模式下 record_error 总返回 False。"""
        tiler = AutoTiler(input_dim=784, node_width=196, mode="full")
        for _ in range(1000):
            assert tiler.record_error(0.5) is False
        assert tiler.active_tiles == 4

    def test_fully_covered(self):
        tiler = AutoTiler(input_dim=784, node_width=196, mode="full")
        assert tiler.fully_covered is True

    def test_coverage_ratio_full(self):
        tiler = AutoTiler(input_dim=784, node_width=196, mode="full")
        assert tiler.coverage_ratio == 1.0


class TestAutoTilerGrowMode:
    """Grow 模式。"""

    def test_initial_one_tile(self):
        tiler = AutoTiler(input_dim=784, node_width=196, mode="grow")
        assert tiler.active_tiles == 1

    def test_extract_only_active(self):
        """只返回已激活 tile 的数据。"""
        tiler = AutoTiler(input_dim=784, node_width=196, mode="grow")
        data = torch.randn(784)
        tiles = tiler.extract(data)
        assert len(tiles) == 1
        assert tiles[0].shape == (196,)

    def test_grow_on_plateau(self):
        """误差平台期触发新 tile 激活。"""
        tiler = AutoTiler(
            input_dim=784, node_width=196, mode="grow",
            grow_patience=20, grow_threshold=0.01,
        )
        assert tiler.active_tiles == 1
        for i in range(20):
            result = tiler.record_error(0.5, step=i)
        assert result is True
        assert tiler.active_tiles == 2

    def test_no_grow_if_error_decreasing(self):
        """误差持续下降时不触发生长。"""
        tiler = AutoTiler(
            input_dim=784, node_width=196, mode="grow",
            grow_patience=20, grow_threshold=0.01,
        )
        for i in range(100):
            tiler.record_error(1.0 - i * 0.005, step=i)
        assert tiler.active_tiles == 1

    def test_grow_stops_at_max(self):
        """达到 max_tiles 后不再生长。"""
        tiler = AutoTiler(
            input_dim=8, node_width=4, mode="grow",
            grow_patience=5, grow_threshold=0.01,
        )
        assert tiler.max_tiles == 2
        for i in range(100):
            tiler.record_error(0.5, step=i)
        assert tiler.active_tiles == 2
        assert tiler.fully_covered is True

    def test_growth_events_recorded(self):
        """生长事件被记录。"""
        tiler = AutoTiler(
            input_dim=12, node_width=4, mode="grow",
            grow_patience=10, grow_threshold=0.01,
        )
        for i in range(50):
            tiler.record_error(0.5, step=i)
        assert len(tiler._growth_events) > 0
        evt = tiler._growth_events[0]
        assert "step" in evt
        assert "new_active" in evt
        assert evt["new_active"] == 2

    def test_coverage_ratio_grow(self):
        tiler = AutoTiler(input_dim=784, node_width=196, mode="grow")
        assert tiler.coverage_ratio == pytest.approx(196 / 784)

    def test_coverage_grows_with_tiles(self):
        tiler = AutoTiler(
            input_dim=784, node_width=196, mode="grow",
            grow_patience=10, grow_threshold=0.01,
        )
        initial_coverage = tiler.coverage_ratio
        for i in range(10):
            tiler.record_error(0.5, step=i)
        assert tiler.coverage_ratio > initial_coverage


class TestAutoTilerEdgeCases:
    """边界情况。"""

    def test_input_dim_equals_node_width(self):
        tiler = AutoTiler(input_dim=196, node_width=196)
        assert tiler.max_tiles == 1
        data = torch.randn(196)
        tiles = tiler.extract(data)
        assert len(tiles) == 1

    def test_node_width_one(self):
        tiler = AutoTiler(input_dim=5, node_width=1)
        assert tiler.max_tiles == 5
        data = torch.arange(5, dtype=torch.float32)
        tiles = tiler.extract(data)
        assert len(tiles) == 5
        for i, t in enumerate(tiles):
            assert t.item() == float(i)

    def test_invalid_mode(self):
        with pytest.raises(AssertionError):
            AutoTiler(input_dim=100, node_width=10, mode="invalid")

    def test_invalid_input_dim(self):
        with pytest.raises(AssertionError):
            AutoTiler(input_dim=0, node_width=10)

    def test_invalid_node_width(self):
        with pytest.raises(AssertionError):
            AutoTiler(input_dim=100, node_width=0)

    def test_gpu_device_propagation(self):
        """若输入在 GPU 上，输出 tile 也应在 GPU 上（含零填充）。"""
        if not torch.cuda.is_available():
            pytest.skip("CUDA 不可用")
        tiler = AutoTiler(input_dim=10, node_width=4)
        data = torch.randn(10, device="cuda")
        tiles = tiler.extract(data)
        for t in tiles:
            assert t.device.type == "cuda"
