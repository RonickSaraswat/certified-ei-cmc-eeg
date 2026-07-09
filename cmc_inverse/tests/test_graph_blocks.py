"""Tests for cmc_inverse/inverse/graph_blocks.py and ssm_blocks.py."""

from __future__ import annotations

import pytest
import torch

from cmc_inverse.inverse.graph_blocks import (
    GatedGraphBlock,
    RelationalGraphBlock,
    make_graph_block,
)
from cmc_inverse.inverse.ssm_blocks import DiagonalSSMBlock

B, R, D, T = 2, 6, 16, 10


def _random_sc(R: int = R) -> torch.Tensor:
    sc = torch.rand(R, R)
    sc = (sc + sc.T) / 2.0
    sc.fill_diagonal_(0.0)
    sc[sc < 0.4] = 0.0  # sparsify
    return sc


class TestRelationalGraphBlock:
    def test_shape_preserved(self) -> None:
        block = RelationalGraphBlock(node_dim=D, n_layers=2)
        h = torch.randn(B, R, D)
        sc = _random_sc()
        out = block(h, sc)
        assert out.shape == h.shape

    def test_gradients_flow(self) -> None:
        block = RelationalGraphBlock(node_dim=D, n_layers=1)
        h = torch.randn(B, R, D, requires_grad=True)
        sc = _random_sc()
        out = block(h, sc)
        out.sum().backward()
        assert h.grad is not None
        assert torch.isfinite(h.grad).all()


class TestGatedGraphBlock:
    def test_shape_preserved(self) -> None:
        block = GatedGraphBlock(node_dim=D, n_layers=2)
        h = torch.randn(B, R, D)
        sc = _random_sc()
        dist = torch.rand(R, R) * 50.0
        out = block(h, sc, dist)
        assert out.shape == h.shape

    def test_default_distance_zero(self) -> None:
        # No distance argument should still work.
        block = GatedGraphBlock(node_dim=D, n_layers=1)
        h = torch.randn(B, R, D)
        sc = _random_sc()
        out = block(h, sc)
        assert out.shape == (B, R, D)

    def test_oversmoothing_bounded(self) -> None:
        """Distinct inputs must remain distinguishable after stacked layers.

        Stacked unconditional message passing washes out region-specific
        signal (oversmoothing). With diverse random inputs, the gated block
        should keep the pairwise variance well above zero.
        """
        torch.manual_seed(0)
        block = GatedGraphBlock(node_dim=D, n_layers=3)
        # Diverse inputs across regions
        h = torch.randn(B, R, D)
        sc = torch.ones(R, R)
        sc.fill_diagonal_(0.0)
        out = block(h, sc)
        # Variance across regions must remain above a non-trivial floor.
        var_per_dim = out.var(dim=1)  # [B, D]
        assert var_per_dim.mean().item() > 1e-3

    def test_gradients_flow(self) -> None:
        block = GatedGraphBlock(node_dim=D, n_layers=2)
        h = torch.randn(B, R, D, requires_grad=True)
        sc = _random_sc()
        out = block(h, sc)
        out.sum().backward()
        assert h.grad is not None
        assert torch.isfinite(h.grad).all()


class TestMakeGraphBlock:
    def test_relational(self) -> None:
        block = make_graph_block("relational", node_dim=D)
        assert isinstance(block, RelationalGraphBlock)

    def test_gated(self) -> None:
        block = make_graph_block("gated", node_dim=D)
        assert isinstance(block, GatedGraphBlock)

    def test_unknown(self) -> None:
        with pytest.raises(ValueError):
            make_graph_block("transformer", node_dim=D)


class TestDiagonalSSM:
    def test_shape_preserved(self) -> None:
        ssm = DiagonalSSMBlock(d_model=D)
        x = torch.randn(B, T, R, D)
        y = ssm(x)
        assert y.shape == x.shape

    def test_gradients_flow(self) -> None:
        ssm = DiagonalSSMBlock(d_model=D)
        x = torch.randn(B, T, R, D, requires_grad=True)
        y = ssm(x)
        y.sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_stable_recurrence(self) -> None:
        """Output must remain finite over a moderately long sequence."""
        ssm = DiagonalSSMBlock(d_model=D)
        x = torch.randn(1, 200, 4, D)
        with torch.no_grad():
            y = ssm(x)
        assert torch.isfinite(y).all()

    def test_input_dim_validation(self) -> None:
        ssm = DiagonalSSMBlock(d_model=D)
        with pytest.raises(ValueError):
            ssm(torch.randn(B, T, R, D + 1))
        with pytest.raises(ValueError):
            ssm(torch.randn(B, T, R))  # 3D not 4D
