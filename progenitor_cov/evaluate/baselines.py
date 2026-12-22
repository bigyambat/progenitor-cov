"""Baselines that any real model must beat, fitted strictly on a fold's training rows.

Three predictors, in increasing order of how much they know:

``GlobalMean``
	Ignores the perturbation entirely and emits the average training response. It carries no
	perturbation-specific information at all, so its AUPRC should land at the DE base rate.
	That makes it the harness's calibration check rather than a serious competitor.

``PerturbationMean``
	The real baseline, and the one this project has to beat. For a held-out context it
	predicts what the *same perturbation* did in the other cell lines. This is precisely the
	"no context-specificity" hypothesis: it is what you get by assuming a perturbation does
	the same thing everywhere. Published models beat it by surprisingly little, which is the
	gap the covariance channel is meant to close.

``ContextShift``
	``PerturbationMean`` plus the held-out context's own control-mean expression as an offset.
	Included because the control mean is exactly the context channel SOTA already uses, so it
	marks the line we need to clear to claim the *second* moment adds anything.

All three are fitted with a train/test split enforced by the caller: ``fit`` only ever sees
training rows, and for an unseen-context fold none of those rows belong to the held-out
context.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from progenitor_cov.data.benchmark import Benchmark

__all__ = ["Prediction", "GlobalMean", "PerturbationMean", "ContextShift", "BASELINES"]


@dataclass
class Prediction:
	"""What every model in this project emits for a set of rows.

	``de_score`` only needs to *rank* genes, not be calibrated -- AUPRC is rank-based.
	"""

	de_score: np.ndarray  # (n_rows, n_genes), higher = more likely differentially expressed
	lfc: np.ndarray  # (n_rows, n_genes), predicted log2 fold change
	delta_p: np.ndarray  # (n_rows, n_genes), predicted effect size


class GlobalMean:
	"""Predicts the training-set average for every row, regardless of perturbation."""

	name = "global_mean"

	def fit(self, bench: Benchmark, train_rows: np.ndarray) -> GlobalMean:
		de = bench.de_mask()[train_rows]
		self.de_ = de.mean(axis=0)
		self.lfc_ = bench.lfc_true[train_rows].mean(axis=0)
		self.dp_ = bench.delta_p[train_rows].mean(axis=0)
		return self

	def predict(self, bench: Benchmark, rows: np.ndarray) -> Prediction:
		n = rows.size
		return Prediction(
			de_score=np.tile(self.de_, (n, 1)),
			lfc=np.tile(self.lfc_, (n, 1)),
			delta_p=np.tile(self.dp_, (n, 1)),
		)


class PerturbationMean:
	"""Predicts, for perturbation ``p``, its average response across training contexts."""

	name = "pert_mean"

	def fit(self, bench: Benchmark, train_rows: np.ndarray) -> PerturbationMean:
		self.fallback_ = GlobalMean().fit(bench, train_rows)
		de = bench.de_mask()
		lfc = bench.lfc_true
		dp = bench.delta_p

		train = self._as_set(train_rows)
		by_pert: dict[str, list[int]] = {}
		for (_, pert), row in bench.row_index().items():
			if row in train:
				by_pert.setdefault(pert, []).append(row)

		self.de_: dict[str, np.ndarray] = {}
		self.lfc_: dict[str, np.ndarray] = {}
		self.dp_: dict[str, np.ndarray] = {}
		for pert, rows in by_pert.items():
			idx = np.asarray(rows)
			self.de_[pert] = de[idx].mean(axis=0)
			self.lfc_[pert] = lfc[idx].mean(axis=0)
			self.dp_[pert] = dp[idx].mean(axis=0)
		self.n_seen_ = len(self.de_)
		return self

	@staticmethod
	def _as_set(rows: np.ndarray) -> set[int]:
		return set(rows.tolist())

	def predict(self, bench: Benchmark, rows: np.ndarray) -> Prediction:
		perts = self._perts_for(bench, rows)
		self.n_fallback_ = 0
		de, lfc, dp = [], [], []
		for pert in perts:
			if pert in self.de_:
				de.append(self.de_[pert])
				lfc.append(self.lfc_[pert])
				dp.append(self.dp_[pert])
			else:
				# Unseen perturbation: nothing better than the global average is available.
				self.n_fallback_ += 1
				de.append(self.fallback_.de_)
				lfc.append(self.fallback_.lfc_)
				dp.append(self.fallback_.dp_)
		return Prediction(np.stack(de), np.stack(lfc), np.stack(dp))

	@staticmethod
	def _perts_for(bench: Benchmark, rows: np.ndarray) -> list[int]:
		row_to_pert = {row: pert for (_, pert), row in bench.row_index().items()}
		return [row_to_pert[int(r)] for r in rows]


class ContextShift(PerturbationMean):
	"""``PerturbationMean`` recentred on the held-out context's control mean.

	The shift uses only control cells from the target context -- no perturbation in that
	context is ever touched -- so it stays legal under leave-one-context-out. It encodes the
	first moment of the target context, which is the information SOTA already conditions on.
	"""

	name = "context_shift"

	def fit(self, bench: Benchmark, train_rows: np.ndarray) -> ContextShift:
		super().fit(bench, train_rows)
		train = self._as_set(train_rows)
		names = {ctx for (ctx, _), row in bench.row_index().items() if row in train}
		ids = np.array(sorted(bench.meta["context_to_id"][n] for n in names), dtype=np.int64)
		self.train_ctrl_ = bench.ctrl_means[ids].mean(axis=0)
		return self

	def predict(self, bench: Benchmark, rows: np.ndarray) -> Prediction:
		base = super().predict(bench, rows)
		to_id = bench.meta["context_to_id"]
		row_to_ctx = {row: to_id[ctx] for (ctx, _), row in bench.row_index().items()}
		shift = np.stack([bench.ctrl_means[row_to_ctx[int(r)]] - self.train_ctrl_ for r in rows])
		# A gene expressed far above its training-context level has more room to fall and less
		# to rise; shifting the LFC prediction by that offset is the crudest possible use of
		# target-context information, and deliberately so.
		return Prediction(de_score=base.de_score, lfc=base.lfc + shift, delta_p=base.delta_p)


BASELINES = {cls.name: cls for cls in (GlobalMean, PerturbationMean, ContextShift)}
