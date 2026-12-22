"""Fold-level evaluation: fit on train rows, score on test rows, report per-fold and mean.

The harness owns the train/test discipline so individual models cannot get it wrong: it hands
a model only ``fold.train`` at fit time and only ``fold.test`` at predict time, and
:class:`~progenitor_cov.data.benchmark.Fold` has already verified those sets are disjoint and
that no training row comes from the held-out context.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from progenitor_cov.data.benchmark import Benchmark, Fold
from progenitor_cov.evaluate.metrics import (
	average_precision_rows,
	de_count_spearman,
	spearman_rows,
	summarize,
)

logger = logging.getLogger(__name__)

__all__ = ["FoldResult", "evaluate_fold", "evaluate_regime"]


@dataclass
class FoldResult:
	model: str
	regime: str
	held_out: str
	n_test: int
	auprc: float
	spearman_lfc: float
	spearman_effect: float
	de_count_rho: float
	de_rate: float
	extra: dict[str, float] = field(default_factory=dict)


def evaluate_fold(
	model: object, bench: Benchmark, fold: Fold, name: str, de_threshold: float = 0.5
) -> FoldResult:
	"""Fit ``model`` on ``fold.train`` and score it on ``fold.test``."""
	model.fit(bench, fold.train)
	prediction = model.predict(bench, fold.test)

	truth_de = bench.de_mask()[fold.test]
	truth_lfc = bench.lfc_true[fold.test]
	truth_dp = bench.delta_p[fold.test]

	auprc = average_precision_rows(truth_de, prediction.de_score)
	# LFC is only meaningful where the gene actually responded; elsewhere it is noise about 0.
	lfc = spearman_rows(truth_lfc, prediction.lfc, mask=truth_de)
	effect = spearman_rows(truth_dp, prediction.delta_p)
	# DESpearmanSignificant needs a thresholded call. de_score is the fraction of training
	# rows in which the gene was DE, so 0.5 means "DE in most contexts where we saw it".
	magnitude = de_count_spearman(truth_de, prediction.de_score >= de_threshold)

	extra = {}
	fallback = getattr(model, "n_fallback_", None)
	if fallback is not None:
		extra["frac_fallback"] = float(fallback) / max(fold.test.size, 1)

	return FoldResult(
		model=name,
		regime=fold.regime,
		held_out=fold.held_out,
		n_test=int(fold.test.size),
		auprc=summarize(auprc)["mean"],
		spearman_lfc=summarize(lfc)["mean"],
		spearman_effect=summarize(effect)["mean"],
		de_count_rho=magnitude,
		de_rate=float(truth_de.mean()),
		extra=extra,
	)


def evaluate_regime(
	models: dict[str, type],
	bench: Benchmark,
	splits_root: Path,
	regime: str,
) -> list[FoldResult]:
	"""Run every model over every fold of a regime."""
	results: list[FoldResult] = []
	folds = list(bench.folds(splits_root, regime))
	for name, factory in models.items():
		for fold in folds:
			result = evaluate_fold(factory(), bench, fold, name)
			logger.info(
				"%-14s %-16s %-7s n=%4d  AUPRC %.4f  rho_lfc %+.4f  rho_eff %+.4f",
				name,
				regime,
				fold.held_out,
				result.n_test,
				result.auprc,
				result.spearman_lfc,
				result.spearman_effect,
			)
			results.append(result)
	return results


def mean_over_folds(results: list[FoldResult]) -> dict[str, dict[str, float]]:
	"""Average each model's metrics over folds, weighting every fold equally."""
	out: dict[str, dict[str, float]] = {}
	for model in dict.fromkeys(r.model for r in results):
		rows = [r for r in results if r.model == model]
		out[model] = {
			"auprc": float(np.mean([r.auprc for r in rows])),
			"spearman_lfc": float(np.mean([r.spearman_lfc for r in rows])),
			"spearman_effect": float(np.mean([r.spearman_effect for r in rows])),
			"de_count_rho": float(np.mean([r.de_count_rho for r in rows])),
			"de_rate": float(np.mean([r.de_rate for r in rows])),
			"n_test": int(sum(r.n_test for r in rows)),
		}
	return out
