r"""Covariance-conditioned predictors, evaluated in the same harness as the baselines.

The first model here is deliberately the smallest thing that could possibly work: the
perturbation consensus plus a **single scalar** multiple of the linear-response channel,

.. math:: \hat{y}_{c,p} = \bar{y}_p + w \cdot \mathrm{std}(-\Sigma_c[:, p])

with :math:`w` fitted by least squares on the fold's training rows. One free parameter per
output. It cannot win by capacity, by architecture, or by tuning -- only if the covariance
channel carries signal that the cross-context consensus does not already contain. If this
model does not improve on :class:`~progenitor_cov.evaluate.baselines.PerturbationMean`, a
larger network conditioned on the same feature is very unlikely to be the difference, and we
would want to know that before building one.

Leave-one-out consensus during fitting
--------------------------------------
Fitting :math:`w` requires the residual ``truth - consensus`` on training rows. If the
consensus for a training row included that row, the residual would be shrunk toward zero by
construction and :math:`w` would be biased downward -- the model would be fitted against a
target it had already partly seen. Training consensus is therefore computed **leaving the row
out**, while test rows use the full training consensus. The bookkeeping is in
:func:`_consensus_leave_one_out`.
"""

from __future__ import annotations

import logging

import numpy as np

from progenitor_cov.covariance import LowRankCovariance
from progenitor_cov.data.benchmark import Benchmark
from progenitor_cov.evaluate.baselines import Prediction

logger = logging.getLogger(__name__)

__all__ = ["LinearResponseResidual", "RidgeResidual"]

BLOCK = 256


def _standardize(values: np.ndarray) -> np.ndarray:
	centered = values - values.mean(axis=1, keepdims=True)
	scale = np.sqrt((centered**2).mean(axis=1, keepdims=True))
	return centered / np.maximum(scale, 1e-8)


class LinearResponseResidual:
	"""Perturbation consensus plus a fitted scalar times the linear-response channel."""

	name = "lin_response_residual"

	def __init__(
		self,
		covariances: dict[str, LowRankCovariance],
		swap: dict[str, str] | None = None,
		diagonal_only: bool = False,
	) -> None:
		"""``swap`` maps a context to the context whose covariance should be used instead.

		That single argument is ablation A2 on the trained model: pass
		``{"rpe1": "k562", ...}`` and every feature is rebuilt from the wrong cell line while
		the fitting procedure is untouched.
		"""
		self.covariances = covariances
		self.swap = swap or {}
		self.diagonal_only = diagonal_only

	# -- feature construction -------------------------------------------------------------

	def _covariance_for(self, context: str) -> LowRankCovariance:
		return self.covariances[self.swap.get(context, context)]

	def _channel(self, bench: Benchmark, rows: np.ndarray) -> np.ndarray:
		"""Standardized ``-Sigma_c[:, p]`` per row; zero where the target gene is unmeasured."""
		gene_index = {gene: i for i, gene in enumerate(bench.genes)}
		row_meta = {row: (ctx, pert) for (ctx, pert), row in bench.row_index().items()}
		out = np.zeros((rows.size, bench.n_genes), dtype=np.float64)
		for i, row in enumerate(rows):
			context, pert = row_meta[int(row)]
			target = gene_index.get(pert)
			if target is None:
				continue
			cov = self._covariance_for(context)
			if self.diagonal_only:
				column = np.zeros(bench.n_genes)
				column[target] = cov.variances()[target]
			else:
				column = cov.factors @ cov.factors[target]
				column[target] += cov.diagonal[target]
			out[i] = -column
		return _standardize(out)

	# -- fitting --------------------------------------------------------------------------

	def fit(self, bench: Benchmark, train_rows: np.ndarray) -> LinearResponseResidual:
		train = set(train_rows.tolist())
		row_meta = {row: (ctx, pert) for (ctx, pert), row in bench.row_index().items()}

		by_pert: dict[str, list[int]] = {}
		for row in train_rows:
			_, pert = row_meta[int(row)]
			by_pert.setdefault(pert, []).append(int(row))
		self._by_pert = by_pert
		self._train = train

		de = bench.de_mask()
		self._global = {
			"de": de[train_rows].mean(axis=0),
			"lfc": bench.lfc_true[train_rows].mean(axis=0),
			"dp": bench.delta_p[train_rows].mean(axis=0),
		}

		channel = self._channel(bench, train_rows)
		weights = {}
		for key, truth in (
			("lfc", bench.lfc_true[train_rows]),
			("dp", bench.delta_p[train_rows]),
			("de", de[train_rows].astype(np.float64)),
		):
			consensus = self._consensus_leave_one_out(bench, train_rows, key)
			residual = truth - consensus
			denominator = float(np.sum(channel * channel))
			weights[key] = float(np.sum(residual * channel) / denominator) if denominator else 0.0
		self.weights_ = weights
		logger.info(
			"[model] fitted weights lfc=%+.4f dp=%+.4f de=%+.4f",
			weights["lfc"],
			weights["dp"],
			weights["de"],
		)
		return self

	def _consensus_leave_one_out(self, bench: Benchmark, rows: np.ndarray, key: str) -> np.ndarray:
		"""Consensus for training rows with each row excluded from its own average."""
		source = {
			"lfc": bench.lfc_true,
			"dp": bench.delta_p,
			"de": bench.de_mask().astype(np.float64),
		}[key]
		row_meta = {row: (ctx, pert) for (ctx, pert), row in bench.row_index().items()}
		out = np.empty((rows.size, bench.n_genes), dtype=np.float64)
		for i, row in enumerate(rows):
			_, pert = row_meta[int(row)]
			siblings = [r for r in self._by_pert.get(pert, []) if r != int(row)]
			out[i] = source[siblings].mean(axis=0) if siblings else self._global[key]
		return out

	def _consensus(self, bench: Benchmark, rows: np.ndarray, key: str) -> np.ndarray:
		source = {
			"lfc": bench.lfc_true,
			"dp": bench.delta_p,
			"de": bench.de_mask().astype(np.float64),
		}[key]
		row_meta = {row: (ctx, pert) for (ctx, pert), row in bench.row_index().items()}
		out = np.empty((rows.size, bench.n_genes), dtype=np.float64)
		self.n_fallback_ = 0
		for i, row in enumerate(rows):
			_, pert = row_meta[int(row)]
			siblings = self._by_pert.get(pert)
			if siblings:
				out[i] = source[siblings].mean(axis=0)
			else:
				self.n_fallback_ += 1
				out[i] = self._global[key]
		return out

	# -- prediction -----------------------------------------------------------------------

	def predict(self, bench: Benchmark, rows: np.ndarray) -> Prediction:
		channel = self._channel(bench, rows)
		return Prediction(
			de_score=self._consensus(bench, rows, "de") + self.weights_["de"] * channel,
			lfc=self._consensus(bench, rows, "lfc") + self.weights_["lfc"] * channel,
			delta_p=self._consensus(bench, rows, "dp") + self.weights_["dp"] * channel,
		)


class RidgeResidual(LinearResponseResidual):
	r"""Strict generalization of :class:`LinearResponseResidual` to several features.

	The scalar model fits one coefficient on the linear-response channel. This one fits a
	ridge regression on a small basis that includes that channel plus nonlinear transforms of
	it and two context descriptors the scalar model cannot express:

	====================  ===================================================================
	``channel``           standardized :math:`-\Sigma_c[:, p]` -- the scalar model's feature
	``signed_sqrt``       :math:`\mathrm{sign}(x)\sqrt{|x|}` -- compresses the target spike
	``cubed``             :math:`x^3` -- sharpens it instead
	``control_mean``      context's control expression per gene
	``log_variance``      context's per-gene variance, the diagonal of :math:`\Sigma_c`
	``channel_x_mean``    interaction: response weighted by how expressed the gene is
	``bias``              intercept
	====================  ===================================================================

	Setting every coefficient but ``channel`` and ``bias`` to zero recovers the scalar model,
	so this can only do better **in training**; whether it does better on held-out contexts is
	the question. ``control_mean`` and ``log_variance`` matter for a specific reason: they are
	the context's own first and second moments, so if added capacity helps mainly by
	exploiting *those*, the gain is context-specific in a way the shared co-expression
	structure is not -- which is exactly the 17.5% problem from the scalar model.

	The design matrix is never materialized: ``n_rows * n_genes * n_features`` is terabytes at
	benchmark scale, so :math:`X^\top X` and :math:`X^\top r` are accumulated over row blocks.
	"""

	name = "ridge_residual"
	FEATURES = (
		"channel",
		"signed_sqrt",
		"cubed",
		"control_mean",
		"log_variance",
		"channel_x_mean",
		"bias",
	)

	def __init__(self, covariances, swap=None, diagonal_only=False, alpha: float = 1.0):
		super().__init__(covariances, swap=swap, diagonal_only=diagonal_only)
		self.alpha = alpha

	def _design(self, bench: Benchmark, rows: np.ndarray) -> np.ndarray:
		"""``(len(rows), n_genes, n_features)`` for one block of rows."""
		channel = self._channel(bench, rows)
		row_meta = {row: (ctx, pert) for (ctx, pert), row in bench.row_index().items()}
		means = np.empty_like(channel)
		logvar = np.empty_like(channel)
		for i, row in enumerate(rows):
			context, _ = row_meta[int(row)]
			cov = self._covariance_for(context)
			means[i] = cov.mean
			logvar[i] = np.log(np.maximum(cov.variances(), 1e-8))
		means = _standardize(means)
		logvar = _standardize(logvar)
		return np.stack(
			[
				channel,
				np.sign(channel) * np.sqrt(np.abs(channel)),
				channel**3,
				means,
				logvar,
				channel * means,
				np.ones_like(channel),
			],
			axis=-1,
		)

	def fit(self, bench: Benchmark, train_rows: np.ndarray) -> RidgeResidual:
		super().fit(bench, train_rows)  # sets consensus bookkeeping and the scalar weights
		n_feat = len(self.FEATURES)
		gram = np.zeros((n_feat, n_feat))
		rhs = {key: np.zeros(n_feat) for key in ("lfc", "dp", "de")}
		truth = {
			"lfc": bench.lfc_true,
			"dp": bench.delta_p,
			"de": bench.de_mask().astype(np.float64),
		}
		for start in range(0, train_rows.size, BLOCK):
			block = train_rows[start : start + BLOCK]
			design = self._design(bench, block).reshape(-1, n_feat)
			gram += design.T @ design
			for key, source in truth.items():
				consensus = self._consensus_leave_one_out(bench, block, key)
				rhs[key] += design.T @ (source[block] - consensus).reshape(-1)
		scale = gram.shape[0] * self.alpha * np.trace(gram) / max(n_feat, 1)
		regularized = gram + np.eye(n_feat) * (scale / gram.shape[0])
		self.coefficients_ = {k: np.linalg.solve(regularized, v) for k, v in rhs.items()}
		logger.info(
			"[ridge] channel coefficients lfc=%+.4f dp=%+.4f de=%+.4f",
			self.coefficients_["lfc"][0],
			self.coefficients_["dp"][0],
			self.coefficients_["de"][0],
		)
		return self

	def predict(self, bench: Benchmark, rows: np.ndarray) -> Prediction:
		out = {}
		for key in ("lfc", "dp", "de"):
			out[key] = self._consensus(bench, rows, key)
		for start in range(0, rows.size, BLOCK):
			block = rows[start : start + BLOCK]
			design = self._design(bench, block)
			for key in out:
				out[key][start : start + block.size] += design @ self.coefficients_[key]
		return Prediction(de_score=out["de"], lfc=out["lfc"], delta_p=out["dp"])
