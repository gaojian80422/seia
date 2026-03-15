"""Library 单元测试：集体记忆。"""
import pytest
import torch

from src.config import SEIAConfig
from src.cell import Cell
from src.library import Library, OperatorStatus


@pytest.fixture
def config():
    return SEIAConfig(pi_width=4, input_width=8, lr=1e-2)


@pytest.fixture
def library():
    return Library()


@pytest.fixture
def frozen_cell(config):
    cell = Cell(config)
    pi = cell.encode(torch.randn(8))
    cell.freeze(pi.detach())
    return cell


class TestLibraryCreation:
    def test_empty_initially(self, library):
        assert len(library) == 0
        assert library.active_count == 0


class TestRegister:
    def test_register_returns_id(self, library, frozen_cell):
        op_id = library.register(
            frozen_cell,
            identity_code=frozen_cell.identity_code,
        )
        assert op_id.startswith("op_")
        assert len(library) == 1

    def test_register_multiple(self, library, config):
        for _ in range(3):
            cell = Cell(config)
            pi = cell.encode(torch.randn(8))
            cell.freeze(pi.detach())
            library.register(cell, identity_code=cell.identity_code)
        assert len(library) == 3
        assert library.active_count == 3

    def test_register_preserves_weights(self, library, config):
        cell = Cell(config)
        x = torch.randn(8)
        pred_before = cell.predict(x)
        pi = cell.encode(x)
        cell.freeze(pi.detach())
        op_id = library.register(cell, identity_code=cell.identity_code)

        entry = library.get_entry(op_id)
        assert entry is not None


class TestRetrieve:
    def test_retrieve_by_similarity(self, library, config):
        codes = [torch.randn(4) for _ in range(3)]
        for code in codes:
            cell = Cell(config)
            cell.freeze(code)
            library.register(cell, identity_code=code)

        # 查询与第一个码最近
        results = library.retrieve(codes[0], top_k=1)
        assert len(results) == 1
        assert results[0][1] > 0.9

    def test_retrieve_top_k(self, library, config):
        for _ in range(5):
            cell = Cell(config)
            code = torch.randn(4)
            cell.freeze(code)
            library.register(cell, identity_code=code)

        results = library.retrieve(torch.randn(4), top_k=3)
        assert len(results) == 3

    def test_retrieve_threshold(self, library, config):
        code = torch.randn(4)
        cell = Cell(config)
        cell.freeze(code)
        library.register(cell, identity_code=code)

        results = library.retrieve(-code, top_k=1, threshold=0.5)
        assert len(results) == 0

    def test_retrieve_empty_library(self, library):
        results = library.retrieve(torch.randn(4))
        assert results == []

    def test_retrieve_zero_query(self, library, config):
        cell = Cell(config)
        cell.freeze(torch.randn(4))
        library.register(cell, identity_code=torch.randn(4))
        results = library.retrieve(torch.zeros(4))
        assert results == []

    def test_superseded_excluded_by_default(self, library, config):
        cell = Cell(config)
        code = torch.randn(4)
        cell.freeze(code)
        op_id = library.register(cell, identity_code=code)
        library.mark_superseded(op_id)

        results = library.retrieve(code, top_k=1)
        assert len(results) == 0

    def test_superseded_included_with_flag(self, library, config):
        cell = Cell(config)
        code = torch.randn(4)
        cell.freeze(code)
        op_id = library.register(cell, identity_code=code)
        library.mark_superseded(op_id)

        results = library.retrieve(code, top_k=1, include_superseded=True)
        assert len(results) == 1


class TestInstantiate:
    def test_instantiate_returns_active_cell(self, library, config):
        cell = Cell(config)
        x = torch.randn(8)
        cell.predict(x)
        pi = cell.encode(x)
        cell.freeze(pi.detach())
        op_id = library.register(cell, identity_code=cell.identity_code)

        restored = library.instantiate(op_id, config)
        assert restored is not None
        assert restored.state.name == "ACTIVE"
        for p in restored._all_params():
            assert p.requires_grad

    def test_instantiate_preserves_predictions(self, library, config):
        cell = Cell(config)
        x = torch.randn(8)
        pred_orig = cell.predict(x).detach()
        pi = cell.encode(x)
        cell.freeze(pi.detach())
        op_id = library.register(cell, identity_code=cell.identity_code)

        restored = library.instantiate(op_id, config)
        pred_restored = restored.predict(x)
        torch.testing.assert_close(pred_orig, pred_restored, atol=1e-5, rtol=1e-5)

    def test_instantiate_nonexistent_id(self, library, config):
        result = library.instantiate("nonexistent", config)
        assert result is None


class TestMarkSuperseded:
    def test_mark_superseded(self, library, frozen_cell):
        op_id = library.register(
            frozen_cell, identity_code=frozen_cell.identity_code
        )
        assert library.mark_superseded(op_id)
        entry = library.get_entry(op_id)
        assert entry.status == OperatorStatus.SUPERSEDED
        assert library.active_count == 0

    def test_mark_nonexistent(self, library):
        assert not library.mark_superseded("nonexistent")


class TestGetAllEntries:
    def test_get_all(self, library, config):
        for _ in range(3):
            cell = Cell(config)
            cell.freeze(torch.randn(4))
            library.register(cell, identity_code=torch.randn(4))
        entries = library.get_all_entries()
        assert len(entries) == 3
