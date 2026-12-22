"""Tests for the low-rank-plus-diagonal covariance estimator.

Everything in this module is a factored shortcut around linear algebra that has an exact dense
form, so every shortcut is checked against the dense answer on problems small enough to
compute it. That is the only way to be confident: a Woodbury solve or a randomized SVD that is
subtly wrong still returns plausible numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from progenitor_cov.covariance import (
	LowRankCovariance,
	fit_low_rank,
	pool_covariances,
	randomized_svd,
	shrink_toward,
)


@pytest.fixture
def low_rank_cells():
	"""Cells drawn from a known rank-3 process, so the truth is recoverable exactly."""
	rng = np.random.default_rng(0)
	n_genes, rank, n_cells = 40, 3, 600
	loadings = rng.standard_normal((n_genes, rank))
	scores = rng.standard_normal((n_cells, rank))
	noise = 0.3 * rng.standard_normal((n_cells, n_genes))
	return scores @ loadings.T + noise + 5.0


class TestRandomizedSVD:
	def test_matches_dense_singular_values(self):
		rng = np.random.default_rng(1)
		matrix = rng.standard_normal((80, 30))
		got, _ = randomized_svd(matrix, rank=5, seed=0)
		expected = np.linalg.svd(matrix, compute_uv=False)[:5]
		np.testing.assert_allclose(got, expected, rtol=1e-6)

	def test_right_vectors_are_orthonormal(self):
		rng = np.random.default_rng(2)
		_, right = randomized_svd(rng.standard_normal((60, 25)), rank=6, seed=0)
		np.testing.assert_allclose(right @ right.T, np.eye(6), atol=1e-8)

	def test_reconstructs_an_exactly_low_rank_matrix(self):
		rng = np.random.default_rng(3)
		a, b = rng.standard_normal((50, 4)), rng.standard_normal((4, 20))
		matrix = a @ b
		singular, right = randomized_svd(matrix, rank=4, seed=0)
		projected = matrix @ right.T @ right
		np.testing.assert_allclose(projected, matrix, atol=1e-8)
		assert singular.min() > 1e-8

	def test_rank_beyond_dimensions_raises(self):
		with pytest.raises(ValueError):
			randomized_svd(np.zeros((5, 4)), rank=10)


class TestFitLowRank:
	def test_diagonal_is_reproduced_exactly(self, low_rank_cells):
		"""Load-bearing for the CIPHER ablation: variances must be right by construction."""
		for rank in (0, 1, 5, 20):
			cov = fit_low_rank(low_rank_cells, rank=rank)
			np.testing.assert_allclose(
				cov.variances(), low_rank_cells.var(axis=0, ddof=1), rtol=1e-8
			)

	def test_full_rank_recovers_the_empirical_covariance(self, low_rank_cells):
		n_cells, n_genes = low_rank_cells.shape
		cov = fit_low_rank(low_rank_cells, rank=min(n_cells - 1, n_genes))
		np.testing.assert_allclose(cov.to_dense(), np.cov(low_rank_cells, rowvar=False), atol=1e-6)

	def test_mean_is_the_sample_mean(self, low_rank_cells):
		cov = fit_low_rank(low_rank_cells, rank=3)
		np.testing.assert_allclose(cov.mean, low_rank_cells.mean(axis=0))

	def test_rank_three_captures_a_rank_three_process(self, low_rank_cells):
		"""Error should drop sharply up to the true rank and flatten after it."""
		empirical = np.cov(low_rank_cells, rowvar=False)
		errors = [
			np.linalg.norm(fit_low_rank(low_rank_cells, rank=r).to_dense() - empirical)
			for r in (1, 2, 3, 4, 5)
		]
		assert errors[2] < 0.25 * errors[0]
		assert errors[4] > 0.5 * errors[2], "error should flatten past the true rank"

	def test_is_positive_definite(self, low_rank_cells):
		cov = fit_low_rank(low_rank_cells, rank=5)
		assert np.linalg.eigvalsh(cov.to_dense()).min() > 0

	def test_rank_exceeding_the_data_raises(self):
		rng = np.random.default_rng(4)
		with pytest.raises(ValueError, match="exceeds the rank of the data"):
			fit_low_rank(rng.standard_normal((10, 50)), rank=20)

	def test_single_cell_raises(self):
		with pytest.raises(ValueError, match="at least 2 cells"):
			fit_low_rank(np.zeros((1, 5)), rank=0)

	def test_constant_gene_does_not_break_positivity(self):
		"""A gene with zero variance must not produce a singular diagonal."""
		rng = np.random.default_rng(5)
		cells = rng.standard_normal((50, 8))
		cells[:, 3] = 2.0
		cov = fit_low_rank(cells, rank=2)
		assert np.all(cov.diagonal > 0)


class TestMatvec:
	def test_matches_dense_product(self, low_rank_cells):
		cov = fit_low_rank(low_rank_cells, rank=6)
		rng = np.random.default_rng(6)
		u = rng.standard_normal(cov.n_genes)
		np.testing.assert_allclose(cov.matvec(u), cov.to_dense() @ u, rtol=1e-8)

	def test_handles_a_batch_of_vectors(self, low_rank_cells):
		cov = fit_low_rank(low_rank_cells, rank=4)
		rng = np.random.default_rng(7)
		u = rng.standard_normal((cov.n_genes, 5))
		np.testing.assert_allclose(cov.matvec(u), cov.to_dense() @ u, rtol=1e-8)

	def test_wrong_length_raises(self, low_rank_cells):
		cov = fit_low_rank(low_rank_cells, rank=2)
		with pytest.raises(ValueError):
			cov.matvec(np.zeros(3))


class TestLogLikelihood:
	def test_matches_dense_multivariate_normal(self, low_rank_cells):
		cov = fit_low_rank(low_rank_cells, rank=5)
		rng = np.random.default_rng(8)
		held_out = low_rank_cells[:20] + 0.1 * rng.standard_normal((20, cov.n_genes))

		dense = cov.to_dense()
		sign, logdet = np.linalg.slogdet(dense)
		assert sign > 0
		centered = held_out - cov.mean
		quad = np.einsum("ng,gh,nh->n", centered, np.linalg.inv(dense), centered)
		expected = np.mean(-0.5 * (quad + logdet + cov.n_genes * np.log(2.0 * np.pi)))
		assert cov.log_likelihood(held_out) == pytest.approx(expected, rel=1e-6)

	def test_prefers_the_generating_rank_on_held_out_cells(self, low_rank_cells):
		"""The point of using held-out likelihood: it must turn over, not rise forever."""
		train, test = low_rank_cells[:400], low_rank_cells[400:]
		scores = {r: fit_low_rank(train, rank=r).log_likelihood(test) for r in (1, 3, 25)}
		assert scores[3] > scores[1]
		assert scores[3] > scores[25], "over-fitting a high rank should hurt held-out cells"


class TestTruncate:
	def test_equals_the_exact_rank_r_truncation(self, low_rank_cells):
		"""Truncation must equal the exact eigenvalue truncation, up to the diagonal fix-up."""
		empirical = np.cov(low_rank_cells, rowvar=False)
		eigenvalues, eigenvectors = np.linalg.eigh(empirical)
		order = np.argsort(eigenvalues)[::-1]
		full = fit_low_rank(low_rank_cells, rank=12)

		for rank in (1, 3, 6):
			top = order[:rank]
			exact = (eigenvectors[:, top] * eigenvalues[top]) @ eigenvectors[:, top].T
			exact[np.diag_indices_from(exact)] = np.diag(empirical)
			np.testing.assert_allclose(full.truncate(rank).to_dense(), exact, atol=5e-3)

	def test_equals_refitting_on_a_well_separated_spectrum(self):
		"""Exact when components are identifiable.

		On a degenerate spectrum two randomized SVDs legitimately disagree, because
		near-equal singular values leave their eigenvectors undetermined -- a property of the
		problem, not of the implementation. With well-separated components the subspaces are
		pinned down and truncation reproduces refitting to numerical precision.
		"""
		rng = np.random.default_rng(21)
		n_genes, n_cells = 30, 500
		basis = np.linalg.qr(rng.standard_normal((n_genes, n_genes)))[0]
		scales = np.array([40.0, 16.0, 6.0, 2.2, 0.8] + [0.05] * (n_genes - 5))
		cells = rng.standard_normal((n_cells, n_genes)) * scales @ basis.T

		full = fit_low_rank(cells, rank=5)
		for rank in (0, 1, 2, 3):
			np.testing.assert_allclose(
				full.truncate(rank).to_dense(),
				fit_low_rank(cells, rank=rank).to_dense(),
				atol=1e-6,
			)

	def test_preserves_variances(self, low_rank_cells):
		full = fit_low_rank(low_rank_cells, rank=12)
		np.testing.assert_allclose(full.truncate(4).variances(), full.variances(), rtol=1e-8)

	def test_out_of_range_raises(self, low_rank_cells):
		full = fit_low_rank(low_rank_cells, rank=5)
		with pytest.raises(ValueError):
			full.truncate(6)


class TestDiagonalAblation:
	def test_keeps_variances_and_removes_correlations(self, low_rank_cells):
		cov = fit_low_rank(low_rank_cells, rank=5)
		ablated = cov.with_diagonal_only()
		np.testing.assert_allclose(ablated.variances(), cov.variances(), rtol=1e-10)
		dense = ablated.to_dense()
		np.testing.assert_allclose(dense, np.diag(np.diag(dense)), atol=1e-12)

	def test_rank_becomes_zero(self, low_rank_cells):
		assert fit_low_rank(low_rank_cells, rank=5).with_diagonal_only().rank == 0


class TestShrinkage:
	def test_endpoints_recover_the_inputs(self, low_rank_cells):
		rng = np.random.default_rng(9)
		child = fit_low_rank(low_rank_cells, rank=3, context="child")
		parent = fit_low_rank(
			low_rank_cells + rng.standard_normal(low_rank_cells.shape), rank=3, context="parent"
		)
		np.testing.assert_allclose(
			shrink_toward(child, parent, 1.0).to_dense(), child.to_dense(), atol=1e-10
		)
		np.testing.assert_allclose(
			shrink_toward(child, parent, 0.0).to_dense(), parent.to_dense(), atol=1e-10
		)

	def test_is_the_convex_combination(self, low_rank_cells):
		rng = np.random.default_rng(10)
		child = fit_low_rank(low_rank_cells, rank=3)
		parent = fit_low_rank(low_rank_cells + rng.standard_normal(low_rank_cells.shape), rank=3)
		blended = shrink_toward(child, parent, 0.3)
		expected = 0.3 * child.to_dense() + 0.7 * parent.to_dense()
		np.testing.assert_allclose(blended.to_dense(), expected, atol=1e-10)

	def test_stays_positive_definite(self, low_rank_cells):
		rng = np.random.default_rng(11)
		child = fit_low_rank(low_rank_cells, rank=3)
		parent = fit_low_rank(low_rank_cells + rng.standard_normal(low_rank_cells.shape), rank=3)
		assert np.linalg.eigvalsh(shrink_toward(child, parent, 0.5).to_dense()).min() > 0

	def test_rank_adds(self, low_rank_cells):
		child = fit_low_rank(low_rank_cells, rank=3)
		parent = fit_low_rank(low_rank_cells, rank=4)
		assert shrink_toward(child, parent, 0.5).rank == 7

	def test_weight_outside_unit_interval_raises(self, low_rank_cells):
		cov = fit_low_rank(low_rank_cells, rank=2)
		with pytest.raises(ValueError):
			shrink_toward(cov, cov, 1.5)

	def test_gene_axis_mismatch_raises(self, low_rank_cells):
		rng = np.random.default_rng(12)
		a = fit_low_rank(low_rank_cells, rank=2)
		b = fit_low_rank(rng.standard_normal((50, 7)), rank=2)
		with pytest.raises(ValueError, match="gene axis mismatch"):
			shrink_toward(a, b, 0.5)


class TestConstruction:
	def test_rejects_a_non_positive_diagonal(self):
		with pytest.raises(ValueError, match="strictly positive"):
			LowRankCovariance(np.zeros((4, 2)), np.zeros(4), np.zeros(4), n_cells=10)

	def test_rejects_shape_mismatch(self):
		with pytest.raises(ValueError, match="shape mismatch"):
			LowRankCovariance(np.zeros((4, 2)), np.ones(3), np.zeros(4), n_cells=10)


class TestPooling:
	def test_matches_the_weighted_average(self, low_rank_cells):
		rng = np.random.default_rng(30)
		a = fit_low_rank(low_rank_cells, rank=3)
		b = fit_low_rank(low_rank_cells + rng.standard_normal(low_rank_cells.shape), rank=3)
		got = pool_covariances([a, b], [1.0, 3.0]).to_dense()
		np.testing.assert_allclose(got, 0.25 * a.to_dense() + 0.75 * b.to_dense(), atol=1e-10)

	def test_uniform_weights_by_default(self, low_rank_cells):
		rng = np.random.default_rng(31)
		a = fit_low_rank(low_rank_cells, rank=2)
		b = fit_low_rank(low_rank_cells + rng.standard_normal(low_rank_cells.shape), rank=2)
		np.testing.assert_allclose(
			pool_covariances([a, b]).to_dense(), 0.5 * (a.to_dense() + b.to_dense()), atol=1e-10
		)

	def test_single_estimate_is_the_identity(self, low_rank_cells):
		a = fit_low_rank(low_rank_cells, rank=3)
		np.testing.assert_allclose(pool_covariances([a]).to_dense(), a.to_dense(), atol=1e-10)

	def test_weights_are_normalized(self, low_rank_cells):
		a = fit_low_rank(low_rank_cells, rank=2)
		np.testing.assert_allclose(
			pool_covariances([a, a], [7.0, 7.0]).to_dense(), a.to_dense(), atol=1e-10
		)

	def test_stays_positive_definite(self, low_rank_cells):
		rng = np.random.default_rng(32)
		parts = [
			fit_low_rank(low_rank_cells + s * rng.standard_normal(low_rank_cells.shape), rank=3)
			for s in (0.0, 1.0, 2.0)
		]
		assert np.linalg.eigvalsh(pool_covariances(parts).to_dense()).min() > 0

	def test_empty_raises(self):
		with pytest.raises(ValueError, match="at least one"):
			pool_covariances([])

	def test_mismatched_weight_count_raises(self, low_rank_cells):
		a = fit_low_rank(low_rank_cells, rank=2)
		with pytest.raises(ValueError, match="weights for"):
			pool_covariances([a, a], [1.0])

	def test_negative_weight_raises(self, low_rank_cells):
		a = fit_low_rank(low_rank_cells, rank=2)
		with pytest.raises(ValueError, match="non-negative"):
			pool_covariances([a, a], [1.0, -1.0])

	def test_zero_weights_raise(self, low_rank_cells):
		a = fit_low_rank(low_rank_cells, rank=2)
		with pytest.raises(ValueError, match="positive value"):
			pool_covariances([a, a], [0.0, 0.0])

	def test_gene_axis_mismatch_raises(self, low_rank_cells):
		rng = np.random.default_rng(33)
		a = fit_low_rank(low_rank_cells, rank=2)
		b = fit_low_rank(rng.standard_normal((60, 9)), rank=2)
		with pytest.raises(ValueError, match="share a gene axis"):
			pool_covariances([a, b])
