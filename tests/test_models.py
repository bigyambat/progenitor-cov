"""Tests for the covariance-conditioned residual model.

The substantive risk in this model is not numerical, it is leakage: the fitted weight is
estimated from residuals against a consensus, and if that consensus contains the row being
fitted the weight is biased. Most of what is pinned here is therefore the leave-one-out
bookkeeping rather than the arithmetic.
"""

from __future__ import annotations

import numpy as np
import pytest

from progenitor_cov.covariance import LowRankCovariance
from progenitor_cov.evaluate.models import (
	LinearResponseResidual,
	RidgeResidual,
	_standardize,
)


class _FakeBenchmark:
	"""Minimal stand-in exposing only what the model reads."""

	def __init__(self, contexts, perts, genes, lfc, delta_p, de):
		self.genes = list(genes)
		self.n_genes = len(genes)
		self._rows = {(c, p): i for i, (c, p) in enumerate(zip(contexts, perts, strict=True))}
		self.lfc_true = np.asarray(lfc, dtype=np.float64)
		self.delta_p = np.asarray(delta_p, dtype=np.float64)
		self._de = np.asarray(de, dtype=bool)

	def row_index(self):
		return dict(self._rows)

	def de_mask(self):
		return self._de


def _bench():
	genes = ["A", "B", "C"]
	contexts = ["c1", "c1", "c2", "c2"]
	perts = ["A", "B", "A", "B"]
	lfc = [[1.0, 0.0, -1.0], [0.0, 2.0, 1.0], [3.0, 0.0, -3.0], [0.0, 4.0, 2.0]]
	dp = [[0.1, 0.0, -0.1], [0.0, 0.2, 0.1], [0.3, 0.0, -0.3], [0.0, 0.4, 0.2]]
	de = [[1, 0, 1], [0, 1, 1], [1, 0, 0], [0, 1, 1]]
	return _FakeBenchmark(contexts, perts, genes, lfc, dp, de)


def _covs():
	rng = np.random.default_rng(0)
	out = {}
	for name in ("c1", "c2"):
		factors = rng.normal(size=(3, 2))
		out[name] = LowRankCovariance(
			factors=factors,
			diagonal=np.full(3, 0.5),
			mean=np.zeros(3),
			n_cells=100,
			context=name,
		)
	return out


class TestStandardize:
	def test_zero_mean_unit_scale(self):
		out = _standardize(np.array([[1.0, 2.0, 3.0], [10.0, -10.0, 0.0]]))
		assert np.allclose(out.mean(axis=1), 0.0, atol=1e-12)
		assert np.allclose(np.sqrt((out**2).mean(axis=1)), 1.0, atol=1e-8)

	def test_constant_row_does_not_divide_by_zero(self):
		out = _standardize(np.array([[5.0, 5.0, 5.0]]))
		assert np.all(np.isfinite(out))
		assert np.allclose(out, 0.0)


class TestChannel:
	def test_sign_is_negated_column(self):
		"""CRISPRi knockdown is u = -e_p, so the response is minus the covariance column."""
		bench, covs = _bench(), _covs()
		model = LinearResponseResidual(covs)
		raw = model._channel(bench, np.array([0]))
		cov = covs["c1"]
		expected = -(cov.factors @ cov.factors[0] + np.array([cov.diagonal[0], 0.0, 0.0]))
		assert np.allclose(raw, _standardize(expected[None, :]))

	def test_unmeasured_target_gives_zero_row(self):
		bench = _bench()
		bench._rows = {("c1", "NOT_A_GENE"): 0, ("c2", "B"): 1}
		bench.lfc_true = bench.lfc_true[:2]
		bench.delta_p = bench.delta_p[:2]
		bench._de = bench._de[:2]
		model = LinearResponseResidual(_covs())
		assert np.allclose(model._channel(bench, np.array([0]))[0], 0.0)

	def test_diagonal_only_is_a_single_spike(self):
		bench = _bench()
		model = LinearResponseResidual(_covs(), diagonal_only=True)
		row = model._channel(bench, np.array([0]))[0]
		assert np.argmin(row) == 0
		assert np.allclose(row[1], row[2])

	def test_swap_uses_the_other_context(self):
		bench, covs = _bench(), _covs()
		swapped = LinearResponseResidual(covs, swap={"c1": "c2"})._channel(bench, np.array([0]))
		native = LinearResponseResidual(covs)._channel(bench, np.array([2]))
		assert np.allclose(swapped, native)


class TestLeaveOneOut:
	def test_training_row_is_excluded_from_its_own_consensus(self):
		bench, model = _bench(), LinearResponseResidual(_covs())
		rows = np.array([0, 1, 2, 3])
		model.fit(bench, rows)
		loo = model._consensus_leave_one_out(bench, rows, "lfc")
		# Rows 0 and 2 are both perturbation "A"; each must see only the other.
		assert np.allclose(loo[0], bench.lfc_true[2])
		assert np.allclose(loo[2], bench.lfc_true[0])

	def test_loo_differs_from_plain_consensus(self):
		bench, model = _bench(), LinearResponseResidual(_covs())
		rows = np.array([0, 1, 2, 3])
		model.fit(bench, rows)
		plain = model._consensus(bench, rows, "lfc")
		loo = model._consensus_leave_one_out(bench, rows, "lfc")
		assert not np.allclose(plain, loo)

	def test_singleton_perturbation_falls_back_to_global(self):
		bench, model = _bench(), LinearResponseResidual(_covs())
		rows = np.array([0, 1])  # one row per perturbation
		model.fit(bench, rows)
		loo = model._consensus_leave_one_out(bench, rows, "lfc")
		assert np.allclose(loo[0], bench.lfc_true[rows].mean(axis=0))


class TestFitAndPredict:
	def test_prediction_reduces_to_consensus_when_weight_is_zero(self):
		bench, model = _bench(), LinearResponseResidual(_covs())
		rows = np.array([0, 1, 2, 3])
		model.fit(bench, rows)
		model.weights_ = {"lfc": 0.0, "dp": 0.0, "de": 0.0}
		pred = model.predict(bench, rows)
		assert np.allclose(pred.lfc, model._consensus(bench, rows, "lfc"))

	def test_unseen_perturbation_counts_as_a_fallback(self):
		bench, model = _bench(), LinearResponseResidual(_covs())
		model.fit(bench, np.array([0, 2]))  # trained only on perturbation "A"
		model.predict(bench, np.array([1]))  # row 1 is perturbation "B"
		assert model.n_fallback_ == 1

	def test_weights_are_finite(self):
		bench, model = _bench(), LinearResponseResidual(_covs())
		model.fit(bench, np.array([0, 1, 2, 3]))
		assert all(np.isfinite(v) for v in model.weights_.values())

	def test_predict_before_fit_raises(self):
		bench = _bench()
		with pytest.raises(AttributeError):
			LinearResponseResidual(_covs()).predict(bench, np.array([0]))


class TestRidgeResidual:
	def test_design_matrix_shape_matches_feature_list(self):
		bench, model = _bench(), RidgeResidual(_covs())
		design = model._design(bench, np.array([0, 1]))
		assert design.shape == (2, bench.n_genes, len(RidgeResidual.FEATURES))

	def test_first_feature_is_the_scalar_models_channel(self):
		"""Ridge must be a strict generalization: feature 0 is exactly the scalar feature."""
		bench, covs = _bench(), _covs()
		rows = np.array([0, 1])
		assert np.allclose(
			RidgeResidual(covs)._design(bench, rows)[..., 0],
			LinearResponseResidual(covs)._channel(bench, rows),
		)

	def test_bias_feature_is_constant(self):
		bench = _bench()
		design = RidgeResidual(_covs())._design(bench, np.array([0, 1]))
		assert np.allclose(design[..., RidgeResidual.FEATURES.index("bias")], 1.0)

	def test_block_size_does_not_change_the_fit(self):
		"""The normal equations are accumulated over row blocks; chunking must be exact."""
		import progenitor_cov.evaluate.models as mod

		bench, rows = _bench(), np.array([0, 1, 2, 3])
		original = mod.BLOCK
		try:
			mod.BLOCK = 1
			chunked = RidgeResidual(_covs()).fit(bench, rows).coefficients_
			mod.BLOCK = 1000
			whole = RidgeResidual(_covs()).fit(bench, rows).coefficients_
		finally:
			mod.BLOCK = original
		for key in chunked:
			assert np.allclose(chunked[key], whole[key], atol=1e-8)

	def test_block_size_does_not_change_predictions(self):
		import progenitor_cov.evaluate.models as mod

		bench, rows = _bench(), np.array([0, 1, 2, 3])
		original = mod.BLOCK
		try:
			model = RidgeResidual(_covs()).fit(bench, rows)
			mod.BLOCK = 1
			a = model.predict(bench, rows).lfc
			mod.BLOCK = 1000
			b = model.predict(bench, rows).lfc
		finally:
			mod.BLOCK = original
		assert np.allclose(a, b, atol=1e-10)

	def test_zero_coefficients_reduce_to_consensus(self):
		bench, rows = _bench(), np.array([0, 1, 2, 3])
		model = RidgeResidual(_covs()).fit(bench, rows)
		model.coefficients_ = {
			k: np.zeros(len(RidgeResidual.FEATURES)) for k in model.coefficients_
		}
		assert np.allclose(model.predict(bench, rows).lfc, model._consensus(bench, rows, "lfc"))

	def test_stronger_regularization_shrinks_coefficients(self):
		bench, rows = _bench(), np.array([0, 1, 2, 3])
		weak = RidgeResidual(_covs(), alpha=1e-6).fit(bench, rows).coefficients_["lfc"]
		strong = RidgeResidual(_covs(), alpha=1e6).fit(bench, rows).coefficients_["lfc"]
		assert np.linalg.norm(strong) < np.linalg.norm(weak)

	def test_coefficients_are_finite(self):
		model = RidgeResidual(_covs()).fit(_bench(), np.array([0, 1, 2, 3]))
		assert all(np.all(np.isfinite(v)) for v in model.coefficients_.values())
