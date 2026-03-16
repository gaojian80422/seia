"""测试算子库 — spec §11"""
import pytest
import copy
from src.library import OperatorLibrary
from src.genome import SEED_GENOME


class TestOperatorLibrary:
    def test_archive_and_retrieve(self):
        lib = OperatorLibrary(max_size=100)
        genome = copy.deepcopy(SEED_GENOME)
        lib.archive(genome, weights=None, fm_score=0.5)
        assert lib.size == 1

    def test_max_size_eviction(self):
        lib = OperatorLibrary(max_size=3)
        for i in range(5):
            genome = copy.deepcopy(SEED_GENOME)
            genome.lr = 0.001 * (i + 1)
            lib.archive(genome, weights=None, fm_score=float(i))
        assert lib.size <= 3

    def test_retrieve_best(self):
        lib = OperatorLibrary(max_size=10)
        for i in range(5):
            genome = copy.deepcopy(SEED_GENOME)
            genome.lr = 0.001 * (i + 1)
            lib.archive(genome, weights=None, fm_score=float(i))
        best = lib.retrieve_best()
        assert best is not None
