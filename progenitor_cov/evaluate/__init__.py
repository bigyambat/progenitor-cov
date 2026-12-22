"""Evaluation: row-wise metrics, reference baselines, and the fold-level harness."""

from progenitor_cov.evaluate.baselines import (
	BASELINES,
	ContextShift,
	GlobalMean,
	PerturbationMean,
	Prediction,
)
from progenitor_cov.evaluate.harness import (
	FoldResult,
	evaluate_fold,
	evaluate_regime,
	mean_over_folds,
)
from progenitor_cov.evaluate.metrics import (
	average_precision,
	average_precision_rows,
	de_count_spearman,
	spearman,
	spearman_rows,
	summarize,
)

__all__ = [
	"BASELINES",
	"ContextShift",
	"GlobalMean",
	"PerturbationMean",
	"Prediction",
	"FoldResult",
	"evaluate_fold",
	"evaluate_regime",
	"mean_over_folds",
	"average_precision",
	"average_precision_rows",
	"de_count_spearman",
	"spearman",
	"spearman_rows",
	"summarize",
]
