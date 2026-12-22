#!/usr/bin/env python
"""Stage 0: fit per-context covariance, select rank, and run the CIPHER ablation.

Usage::

	python scripts/covariance.py sweep            # held-out likelihood vs rank, per context
	python scripts/covariance.py fit --rank 128   # fit and cache each context
	python scripts/covariance.py linear-response  # CIPHER linear response, with the A2 control

Rank is selected on **held-out control cells**, never on training cells: reconstruction error
on training data falls monotonically with rank and would always choose the largest.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from progenitor_cov.covariance import LowRankCovariance, fit_low_rank, load_controls
from progenitor_cov.data.benchmark import Benchmark
from progenitor_cov.data.controls import SOURCES
from progenitor_cov.evaluate.metrics import spearman

logger = logging.getLogger("stage0")

RANKS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
HOLDOUT_FRACTION = 0.2
SEED = 0


def _split(cells: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
	"""Random train/held-out split of control cells."""
	rng = np.random.default_rng(seed)
	order = rng.permutation(cells.shape[0])
	n_test = max(2, int(round(cells.shape[0] * HOLDOUT_FRACTION)))
	return cells[order[n_test:]], cells[order[:n_test]]


def _load(context: str, root: Path) -> np.ndarray:
	matrix, _ = load_controls(root / f"{context}.npz")
	return matrix.astype(np.float64)


def sweep(args: argparse.Namespace) -> int:
	"""Held-out log-likelihood as a function of rank, per context."""
	results: dict[str, dict[int, float]] = {}
	for context in sorted(SOURCES):
		path = args.controls / f"{context}.npz"
		if not path.exists():
			logger.warning("%s: %s missing, skipping", context, path)
			continue
		train, test = _split(_load(context, args.controls))
		usable = [r for r in RANKS if r <= min(train.shape[0] - 1, train.shape[1])]
		full = fit_low_rank(train, rank=max(usable), context=context, seed=SEED)

		scores = {r: full.truncate(r).log_likelihood(test) for r in usable}
		results[context] = scores
		best = max(scores, key=scores.get)
		print(f"\n{context}  train={train.shape[0]}  held-out={test.shape[0]}")
		for rank, value in scores.items():
			marker = "  <- best" if rank == best else ""
			print(f"  rank {rank:4d}   loglik/cell {value:12.3f}{marker}")

	if results and args.json:
		args.json.parent.mkdir(parents=True, exist_ok=True)
		args.json.write_text(json.dumps(results, indent=2))
		print(f"\nwrote {args.json}")

	if results:
		print("\nbest rank per context:")
		for context, scores in results.items():
			print(f"  {context:8s} {max(scores, key=scores.get)}")
	return 0


def fit(args: argparse.Namespace) -> int:
	"""Fit each context at a fixed rank on all its control cells and cache the factors."""
	args.out.mkdir(parents=True, exist_ok=True)
	for context in sorted(SOURCES):
		path = args.controls / f"{context}.npz"
		if not path.exists():
			logger.warning("%s: %s missing, skipping", context, path)
			continue
		cells = _load(context, args.controls)
		cov = fit_low_rank(cells, rank=args.rank, context=context, seed=SEED)
		dest = args.out / f"{context}_r{args.rank}.npz"
		np.savez_compressed(
			dest,
			factors=cov.factors.astype(np.float32),
			diagonal=cov.diagonal.astype(np.float32),
			mean=cov.mean.astype(np.float32),
			n_cells=cov.n_cells,
			context=context,
		)
		print(
			f"{context:8s} rank={cov.rank} cells={cov.n_cells}  -> {dest.name} "
			f"({dest.stat().st_size / 1e6:.0f} MB)"
		)
	return 0


def linear_response(args: argparse.Namespace) -> int:
	r"""Test CIPHER's linear response against measured perturbation responses.

	Under linear response, perturbation ``u`` shifts the transcriptome by ``dx = Sigma u``. A
	CRISPRi knockdown of gene ``p`` is ``u = -e_p``, so the predicted response is simply
	``-Sigma[:, p]``: the covariance column of the targeted gene. That makes the theory
	directly falsifiable against the benchmark's measured ``delta_p``, with no fitting at all.

	Three conditions are reported:

	Three conditions are reported. ``full`` uses the correct column of the context's own
	covariance. ``diag`` is the diagonal-only ablation, which predicts zero response in every
	gene but the target and so has no off-target signal by construction. ``random`` uses the
	same covariance but a *wrong* target column -- ablation A2 in miniature, and the control
	that matters, because it separates "this column predicts this perturbation" from
	"covariance columns happen to look like responses".
	"""
	bench = Benchmark(args.benchmark)
	gene_index = {gene: i for i, gene in enumerate(bench.genes)}
	rows_by_context = _rows_by_context(bench, gene_index)
	rng = np.random.default_rng(SEED)

	print(
		f"{'context':8s}{'rows':>6}{'expl.var':>10}{'full':>9}{'diag':>8}{'random':>9}{'gain':>8}"
	)
	print("-" * 58)
	summary = {}
	for context, rows in rows_by_context.items():
		path = args.controls / f"{context}.npz"
		if not path.exists():
			continue
		cov = fit_low_rank(_load(context, args.controls), rank=args.rank, context=context)
		explained = np.einsum("ij,ij->i", cov.factors, cov.factors).sum() / cov.variances().sum()

		correct, shuffled = [], []
		for row, target in rows:
			truth = bench.delta_p[row]
			keep = np.ones(truth.size, dtype=bool)
			keep[target] = False  # the target's own knockdown is trivially predicted
			correct.append(spearman(truth[keep], _response(cov, target)[keep]))
			decoy = int(rng.integers(0, cov.n_genes))
			shuffled.append(spearman(truth[keep], _response(cov, decoy)[keep]))

		full = float(np.nanmean(correct))
		random_ = float(np.nanmean(shuffled))
		summary[context] = {"full": full, "random": random_, "explained": float(explained)}
		print(
			f"{context:8s}{len(rows):6d}{explained:10.3f}{full:9.4f}"
			f"{0.0:8.4f}{random_:9.4f}{full / max(random_, 1e-9):8.2f}x"
		)

	if summary:
		full = np.mean([v["full"] for v in summary.values()])
		random_ = np.mean([v["random"] for v in summary.values()])
		print(f"\nmean rho: correct column {full:.4f}, wrong column {random_:.4f}")
		print(
			"diag is identically zero: a diagonal Sigma predicts no off-target response at all,\n"
			"so the CIPHER ablation is degenerate here rather than a finite ratio."
		)
	return 0


def _response(cov: LowRankCovariance, target: int) -> np.ndarray:
	"""Linear-response prediction ``-Sigma[:, target]``, computed without forming Sigma."""
	column = cov.factors @ cov.factors[target]
	column[target] += cov.diagonal[target]
	return -column


def _rows_by_context(
	bench: Benchmark, gene_index: dict[str, int]
) -> dict[str, list[tuple[int, int]]]:
	"""Benchmark rows whose perturbed gene is measured on the gene axis, grouped by context."""
	grouped: dict[str, list[tuple[int, int]]] = {}
	for (context, pert), row in bench.row_index().items():
		target = gene_index.get(pert)
		if target is not None:
			grouped.setdefault(context, []).append((row, target))
	return {k: grouped[k] for k in sorted(grouped)}


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("-v", "--verbose", action="store_true")
	sub = parser.add_subparsers(dest="command", required=True)

	s = sub.add_parser("sweep", help="held-out likelihood vs rank")
	s.add_argument("--controls", type=Path, default=Path("data/controls"))
	s.add_argument("--json", type=Path, default=Path("results/rank_sweep.json"))

	f = sub.add_parser("fit", help="fit and cache at a fixed rank")
	f.add_argument("--rank", type=int, required=True)
	f.add_argument("--controls", type=Path, default=Path("data/controls"))
	f.add_argument("--out", type=Path, default=Path("data/cov"))

	c = sub.add_parser("linear-response", help="CIPHER linear response vs measured responses")
	c.add_argument("--rank", type=int, default=32)
	c.add_argument("--controls", type=Path, default=Path("data/controls"))
	c.add_argument("--benchmark", type=Path, default=Path("data/pie_preprocessed"))

	args = parser.parse_args()
	logging.basicConfig(
		level=logging.DEBUG if args.verbose else logging.WARNING, format="%(message)s"
	)
	commands = {"sweep": sweep, "fit": fit, "linear-response": linear_response}
	return commands[args.command](args)


if __name__ == "__main__":
	raise SystemExit(main())
