"""Data acquisition and loading for the Replogle-Nadig benchmark."""

from progenitor_cov.data.artifacts import (
	PIE_PREPROCESSED,
	PIE_SPLITS,
	fetch_preprocessed,
	fetch_splits,
)
from progenitor_cov.data.benchmark import Benchmark, Fold, Regime

__all__ = [
	"PIE_PREPROCESSED",
	"PIE_SPLITS",
	"Benchmark",
	"Fold",
	"Regime",
	"fetch_preprocessed",
	"fetch_splits",
]
