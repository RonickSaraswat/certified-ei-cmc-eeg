"""Tests for cmc_inverse/wholebrain/connectome.py."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cmc_inverse.wholebrain.connectome import (
    ConnectomeConfig,
    ConnectomeOperator,
    normalise_sc,
    polysynaptic_mask,
)


class TestNormaliseSC:
    def test_row_sums_to_one(self) -> None:
        sc = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 1.0], [0.5, 0.5, 0.0]])
        out = normalise_sc(sc)
        row_sums = out.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones(3), atol=1e-6)
        assert (out.diagonal() == 0).all()


class TestPolysynapticMask:
    def test_one_hop_equals_adjacency(self) -> None:
        sc = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float64)
        mask = polysynaptic_mask(sc, k_hops=1)
        adj_no_diag = (sc > 0).astype(np.float64)
        np.fill_diagonal(adj_no_diag, 0.0)
        np.testing.assert_array_equal(mask, adj_no_diag)

    def test_two_hops_includes_indirect(self) -> None:
        # Path graph 0-1-2: at k=2, node 0 reaches node 2 via node 1.
        sc = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float64)
        mask = polysynaptic_mask(sc, k_hops=2)
        assert mask[0, 2] == 1.0
        assert mask[2, 0] == 1.0
        # Diagonal still zero
        assert mask[0, 0] == 0.0

    def test_invalid_k_hops(self) -> None:
        with pytest.raises(ValueError):
            polysynaptic_mask(np.eye(3), k_hops=0)


class TestConnectomeOperator:
    def _example_sc(self) -> torch.Tensor:
        sc = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.5],
                [1.0, 0.0, 0.5, 0.0],
                [0.0, 0.5, 0.0, 1.0],
                [0.5, 0.0, 1.0, 0.0],
            ]
        )
        return sc

    def test_hard_sc_mask_returns_sc(self) -> None:
        sc = self._example_sc()
        op = ConnectomeOperator(n_regions=4, config=ConnectomeConfig(mode="hard_sc_mask"))
        with torch.no_grad():
            out = op(sc)
        # Diagonal should be zeroed; off-diagonals match sc.
        expected = sc.clone()
        expected.fill_diagonal_(0.0)
        assert torch.allclose(out, expected)

    def test_soft_sc_prior_within_support(self) -> None:
        sc = self._example_sc()
        op = ConnectomeOperator(n_regions=4, config=ConnectomeConfig(mode="soft_sc_prior"))
        with torch.no_grad():
            out = op(sc)
        # Output non-zero only where SC is non-zero
        support = sc > 0
        assert (out[~support] == 0).all()
        # Output non-negative
        assert (out >= 0).all()

    def test_polysynaptic_adds_two_hop_edges(self) -> None:
        # Construct a chain: 0-1-2-3 with no direct 0-2 or 1-3 edges.
        sc = torch.zeros(4, 4)
        sc[0, 1] = sc[1, 0] = 1.0
        sc[1, 2] = sc[2, 1] = 1.0
        sc[2, 3] = sc[3, 2] = 1.0

        op = ConnectomeOperator(
            n_regions=4,
            config=ConnectomeConfig(
                mode="direct_plus_polysynaptic", alpha=1.0, beta=0.5, polysynaptic_hops=2
            ),
        )
        with torch.no_grad():
            out = op(sc)
        # 0-2 has no direct edge but is reachable in 2 hops; 0.5 * mask should appear.
        assert out[0, 2] > 0
        assert out[1, 3] > 0

    def test_polysynaptic_recomputed_for_each_anatomy(self) -> None:
        sc_chain = torch.zeros(4, 4)
        sc_chain[0, 1] = sc_chain[1, 0] = 1.0
        sc_chain[1, 2] = sc_chain[2, 1] = 1.0

        sc_disconnected = torch.zeros(4, 4)
        sc_disconnected[0, 1] = sc_disconnected[1, 0] = 1.0
        sc_disconnected[2, 3] = sc_disconnected[3, 2] = 1.0

        op = ConnectomeOperator(
            n_regions=4,
            config=ConnectomeConfig(
                mode="direct_plus_polysynaptic", alpha=1.0, beta=0.5, polysynaptic_hops=2
            ),
        )
        with torch.no_grad():
            out_chain = op(sc_chain)
            out_disconnected = op(sc_disconnected)

        assert out_chain[0, 2] > 0.0
        assert out_disconnected[0, 2] == pytest.approx(0.0, abs=1e-7)

    def test_unknown_mode_raises(self) -> None:
        sc = self._example_sc()
        op = ConnectomeOperator(n_regions=4, config=ConnectomeConfig(mode="hard_sc_mask"))
        op.config.mode = "garbage"  # type: ignore[assignment]
        with pytest.raises(ValueError):
            op(sc)

    def test_sc_shape_validation(self) -> None:
        op = ConnectomeOperator(n_regions=4)
        with pytest.raises(ValueError):
            op(torch.zeros(3, 3))

    def test_sparsity_penalty_finite(self) -> None:
        op = ConnectomeOperator(n_regions=4)
        loss = op.sparsity_penalty()
        assert torch.isfinite(loss)
