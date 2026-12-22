"""Pin the hand-rolled metrics against scikit-learn and scipy.

The package implements average precision and Spearman in NumPy to avoid runtime dependencies.
That is only defensible if the implementations are verified against the reference libraries,
including the tie-heavy inputs the baselines actually produce -- a metric that quietly
mishandles ties would flatter every model equally and never look wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from progenitor_cov.evaluate.metrics import (
	average_precision,
	average_precision_rows,
	de_count_spearman,
	rankdata,
	spearman,
	spearman_rows,
	summarize,
)

sklearn = pytest.importorskip("sklearn.metrics", reason="reference implementation")
scipy_stats = pytest.importorskip("scipy.stats", reason="reference implementation")


def _random_case(rng, n=200, tie_blocks=0):
	y = rng.random(n) < 0.15
	score = rng.random(n)
	if tie_blocks:
		# Force heavy ties, as a thresholded or constant baseline prediction would.
		score = np.round(score * tie_blocks) / tie_blocks
	if not y.any():
		y[0] = True
	return y, score


class TestAveragePrecision:
	@pytest.mark.parametrize("seed", range(10))
	def test_matches_sklearn_continuous(self, seed):
		rng = np.random.default_rng(seed)
		y, score = _random_case(rng)
		assert average_precision(y, score) == pytest.approx(
			sklearn.average_precision_score(y, score)
		)

	@pytest.mark.parametrize("tie_blocks", [2, 3, 5, 10])
	def test_matches_sklearn_with_heavy_ties(self, tie_blocks):
		rng = np.random.default_rng(tie_blocks)
		y, score = _random_case(rng, tie_blocks=tie_blocks)
		assert average_precision(y, score) == pytest.approx(
			sklearn.average_precision_score(y, score)
		)

	def test_all_scores_identical(self):
		"""The degenerate case a constant baseline produces: AP must equal the base rate."""
		y = np.array([True, False, False, True, False, False, False, False])
		score = np.ones(8)
		assert average_precision(y, score) == pytest.approx(y.mean())
		assert average_precision(y, score) == pytest.approx(
			sklearn.average_precision_score(y, score)
		)

	def test_perfect_ranking_is_one(self):
		y = np.array([True, True, False, False])
		assert average_precision(y, np.array([1.0, 0.9, 0.2, 0.1])) == pytest.approx(1.0)

	def test_worst_ranking(self):
		y = np.array([True, True, False, False])
		got = average_precision(y, np.array([0.1, 0.2, 0.9, 1.0]))
		assert got == pytest.approx(sklearn.average_precision_score(y, [0.1, 0.2, 0.9, 1.0]))
		assert got < 0.6

	def test_no_positives_is_nan_not_zero(self):
		"""A row with nothing to find is undefined; scoring it 0 would punish the model."""
		assert np.isnan(average_precision(np.zeros(5, dtype=bool), np.random.random(5)))

	def test_rows_wrapper(self):
		rng = np.random.default_rng(0)
		y = rng.random((6, 50)) < 0.2
		score = rng.random((6, 50))
		got = average_precision_rows(y, score)
		for i in range(6):
			assert got[i] == pytest.approx(sklearn.average_precision_score(y[i], score[i]))


class TestRankdata:
	@pytest.mark.parametrize("seed", range(5))
	def test_matches_scipy(self, seed):
		rng = np.random.default_rng(seed)
		values = rng.integers(0, 6, size=100).astype(float)  # guaranteed ties
		np.testing.assert_allclose(rankdata(values), scipy_stats.rankdata(values))

	def test_all_tied_gives_midpoint(self):
		np.testing.assert_allclose(rankdata(np.ones(4)), [2.5, 2.5, 2.5, 2.5])

	def test_strictly_increasing(self):
		np.testing.assert_allclose(rankdata(np.array([1.0, 2.0, 3.0])), [1.0, 2.0, 3.0])


class TestSpearman:
	@pytest.mark.parametrize("seed", range(10))
	def test_matches_scipy(self, seed):
		rng = np.random.default_rng(seed)
		x, y = rng.random(80), rng.random(80)
		assert spearman(x, y) == pytest.approx(scipy_stats.spearmanr(x, y).statistic)

	def test_matches_scipy_with_ties(self):
		rng = np.random.default_rng(7)
		x = rng.integers(0, 4, size=120).astype(float)
		y = rng.integers(0, 5, size=120).astype(float)
		assert spearman(x, y) == pytest.approx(scipy_stats.spearmanr(x, y).statistic)

	def test_monotone_transform_is_invariant(self):
		rng = np.random.default_rng(1)
		x = rng.random(50)
		y = rng.random(50)
		assert spearman(x, y) == pytest.approx(spearman(np.exp(x), y))

	def test_constant_input_is_nan(self):
		"""Not 0.0: a constant prediction expresses no ordering, so correlation is undefined."""
		assert np.isnan(spearman(np.ones(10), np.arange(10.0)))

	def test_mask_restricts_to_selected_genes(self):
		x = np.array([[1.0, 2.0, 3.0, 4.0]])
		y = np.array([[1.0, 2.0, 40.0, 30.0]])
		mask = np.array([[True, True, False, False]])
		assert spearman_rows(x, y, mask=mask)[0] == pytest.approx(1.0)
		assert spearman_rows(x, y)[0] < 1.0

	def test_mask_with_too_few_genes_is_nan(self):
		x = np.array([[1.0, 2.0, 3.0]])
		mask = np.array([[True, False, False]])
		assert np.isnan(spearman_rows(x, x.copy(), mask=mask)[0])


class TestDECountSpearman:
	"""``DESpearmanSignificant``: rank perturbations by how many genes they move."""

	def test_perfect_count_ordering(self):
		truth = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]], dtype=bool)
		pred = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=bool)
		assert de_count_spearman(truth, pred) == pytest.approx(1.0)

	def test_ignores_which_genes_are_hit(self):
		"""Only counts matter: a prediction can be wrong about every gene and still score 1."""
		truth = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=bool)
		pred = np.array([[0, 0, 1, 1], [0, 0, 0, 1]], dtype=bool)
		assert de_count_spearman(truth, pred) == pytest.approx(1.0)

	def test_constant_prediction_is_nan(self):
		truth = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=bool)
		pred = np.ones((3, 3), dtype=bool)
		assert np.isnan(de_count_spearman(truth, pred))

	def test_matches_scipy_on_counts(self):
		rng = np.random.default_rng(11)
		truth = rng.random((40, 60)) < 0.2
		pred = rng.random((40, 60)) < 0.25
		expected = scipy_stats.spearmanr(truth.sum(1), pred.sum(1)).statistic
		assert de_count_spearman(truth, pred) == pytest.approx(expected)

	def test_anticorrelated_counts(self):
		truth = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0]], dtype=bool)
		pred = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=bool)
		assert de_count_spearman(truth, pred) == pytest.approx(-1.0)


class TestSummarize:
	def test_ignores_undefined_rows_and_counts_them(self):
		got = summarize(np.array([1.0, np.nan, 3.0]))
		assert got["mean"] == pytest.approx(2.0)
		assert got["n"] == 2
		assert got["n_undefined"] == 1

	def test_all_undefined(self):
		got = summarize(np.array([np.nan, np.nan]))
		assert np.isnan(got["mean"])
		assert got["n"] == 0


class TestShapeGuards:
	def test_mismatched_shapes_raise(self):
		with pytest.raises(ValueError):
			average_precision_rows(np.zeros((2, 3), dtype=bool), np.zeros((2, 4)))

	def test_one_dimensional_input_raises(self):
		with pytest.raises(ValueError):
			spearman_rows(np.zeros(3), np.zeros(3))
