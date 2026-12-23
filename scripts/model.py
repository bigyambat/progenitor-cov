#!/usr/bin/env python
"""Evaluate the covariance-conditioned model against the baselines, with ablations.

Usage::

	python scripts/model.py                  # baselines + model on unseen_ctx
	python scripts/model.py --ablations      # also A1 (diagonal) and A2 (swapped context)

A2 on the trained model is a one-argument change: the model is handed a different
context-to-covariance mapping and refitted. If it scores the same with the wrong cell line's
covariance, the channel is not context-specific *in the model*, whatever the parameter-free
test showed.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from progenitor_cov.covariance import fit_low_rank, load_controls
from progenitor_cov.data.benchmark import Benchmark
from progenitor_cov.data.controls import SOURCES
from progenitor_cov.evaluate import BASELINES, evaluate_fold
from progenitor_cov.evaluate.models import LinearResponseResidual

logger = logging.getLogger("model")


def _covariances(root: Path, rank: int) -> dict:
	out = {}
	for context in sorted(SOURCES):
		path = root / f"{context}.npz"
		if path.exists():
			matrix, _ = load_controls(path)
			out[context] = fit_low_rank(matrix.astype(np.float64), rank=rank, context=context)
	return out


def _rotate(contexts: list[str]) -> dict[str, str]:
	"""Map each context to a different one, deterministically. The A2 intervention."""
	ordered = sorted(contexts)
	return {c: ordered[(i + 1) % len(ordered)] for i, c in enumerate(ordered)}


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--rank", type=int, default=32)
	parser.add_argument("--regime", default="unseen_ctx")
	parser.add_argument("--data", type=Path, default=Path("data"))
	parser.add_argument("--ablations", action="store_true")
	parser.add_argument("-q", "--quiet", action="store_true")
	args = parser.parse_args()

	logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(message)s")
	bench = Benchmark(args.data / "pie_preprocessed")
	covariances = _covariances(args.data / "controls", args.rank)
	folds = list(bench.folds(args.data / "pie_splits", args.regime))

	entries: list[tuple[str, object]] = [(name, cls) for name, cls in BASELINES.items()]
	entries.append(("cov_model", lambda: LinearResponseResidual(covariances)))
	if args.ablations:
		swap = _rotate(list(covariances))
		entries.append(
			("A1_diag_only", lambda: LinearResponseResidual(covariances, diagonal_only=True))
		)
		entries.append(("A2_swapped_ctx", lambda: LinearResponseResidual(covariances, swap=swap)))
		print(f"A2 swap map: {swap}\n")

	print(f"{'model':<18}{'AUPRC':>9}{'rho_LFC':>10}{'rho_eff':>10}{'rho_nsig':>10}")
	print("-" * 57)
	for name, factory in entries:
		results = [evaluate_fold(factory(), bench, fold, name) for fold in folds]
		print(
			f"{name:<18}"
			f"{np.mean([r.auprc for r in results]):9.4f}"
			f"{np.mean([r.spearman_lfc for r in results]):10.4f}"
			f"{np.mean([r.spearman_effect for r in results]):10.4f}"
			f"{np.mean([r.de_count_rho for r in results]):10.4f}"
		)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
