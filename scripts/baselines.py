#!/usr/bin/env python
"""Run the reference baselines over every fold of a regime and print a comparison table.

Usage::

	python scripts/baselines.py                       # unseen_ctx
	python scripts/baselines.py --regime unseen_pert
	python scripts/baselines.py --regime all --json results/baselines.json

Published numbers are printed alongside, with the caveat that they come from PIE's own runs.
The splits and preprocessing are identical (same pinned artifacts), but the published figures
were not regenerated here, so treat them as targets rather than head-to-head results.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from progenitor_cov.data.artifacts import REGIMES
from progenitor_cov.data.benchmark import Benchmark
from progenitor_cov.evaluate import BASELINES, evaluate_regime
from progenitor_cov.evaluate.harness import mean_over_folds

# PIE paper, Fig. 2, unseen contexts. Sources of truth for what we must beat.
PUBLISHED = {
	"unseen_ctx": {
		"PIE, all inputs removed": {"auprc": 0.238},
		"Rhaister-O (prior best)": {
			"auprc": 0.344,
			"spearman_lfc": 0.591,
			"spearman_effect": 0.741,
		},
		"PIE (SOTA)": {"auprc": 0.424, "spearman_lfc": 0.664, "spearman_effect": 0.734},
	},
	"unseen_ctx_pert": {
		"context mean": {"auprc": 0.088},
		"PIE (SOTA)": {"auprc": 0.239},
	},
}


def _print_table(regime: str, aggregate: dict[str, dict[str, float]]) -> None:
	print(f"\n=== {regime} ===")
	print(f"{'model':<26}{'AUPRC':>9}{'rho_LFC':>10}{'rho_eff':>10}{'rho_mag':>10}{'DE rate':>10}")
	print("-" * 75)
	for name, row in aggregate.items():
		print(
			f"{name:<26}{row['auprc']:9.4f}{row['spearman_lfc']:10.4f}"
			f"{row['spearman_effect']:10.4f}{row['effect_magnitude']:10.4f}"
			f"{row['de_rate']:10.4f}"
		)
	published = PUBLISHED.get(regime)
	if published:
		print("-" * 75)
		for name, row in published.items():
			auprc = f"{row['auprc']:9.4f}"
			lfc = f"{row['spearman_lfc']:10.4f}" if "spearman_lfc" in row else f"{'-':>10}"
			eff = f"{row['spearman_effect']:10.4f}" if "spearman_effect" in row else f"{'-':>10}"
			print(f"{name + ' *':<26}{auprc}{lfc}{'-':>10}{eff}")
		print("\n* published by PIE, same splits and preprocessing, but not re-run here.")
		print(
			"  The published effect-size column is aligned with rho_mag, not rho_eff; see "
			"effect_magnitude_spearman()."
		)


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--regime", default="unseen_ctx", choices=[*REGIMES, "all"])
	parser.add_argument("--data", type=Path, default=Path("data"))
	parser.add_argument("--json", type=Path, help="also write raw per-fold results here")
	parser.add_argument("-q", "--quiet", action="store_true")
	args = parser.parse_args()

	logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(message)s")
	bench = Benchmark(args.data / "pie_preprocessed")
	regimes = list(REGIMES) if args.regime == "all" else [args.regime]

	everything = []
	for regime in regimes:
		results = evaluate_regime(BASELINES, bench, args.data / "pie_splits", regime)
		_print_table(regime, mean_over_folds(results))
		everything.extend(results)

	if args.json:
		args.json.parent.mkdir(parents=True, exist_ok=True)
		args.json.write_text(json.dumps([vars(r) for r in everything], indent=2))
		print(f"\nwrote {args.json}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
