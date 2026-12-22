#!/usr/bin/env python
"""Stage 0: fit per-context covariance, select rank, and run the CIPHER ablation.

Usage::

	python scripts/covariance.py sweep            # held-out likelihood vs rank, per context
	python scripts/covariance.py fit --rank 128   # fit and cache each context
	python scripts/covariance.py linear-response  # linear response + target-gene control
	python scripts/covariance.py a2               # ablation A2: swap Sigma between contexts
	python scripts/covariance.py a3               # ablation A3: hierarchical vs flat shrinkage

Rank is selected on **held-out control cells**, never on training cells: reconstruction error
on training data falls monotonically with rank and would always choose the largest.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from progenitor_cov.covariance import (
	LowRankCovariance,
	fit_low_rank,
	load_controls,
	pool_covariances,
	shrink_toward,
)
from progenitor_cov.data.benchmark import Benchmark
from progenitor_cov.data.controls import SOURCES
from progenitor_cov.evaluate.metrics import rankdata, spearman
from progenitor_cov.ontology import OntologyView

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


def a2(args: argparse.Namespace) -> int:
	r"""Ablation A2 -- the kill criterion. Swap :math:`\Sigma` between **contexts**.

	For every measured response in context ``c``, predict it by linear response using each
	context's covariance in turn. If :math:`\Sigma_{c'}` predicts ``c``'s responses as well as
	:math:`\Sigma_c` does, then the covariance channel carries no *context-specific*
	information and the central hypothesis of this project is dead -- whatever gain a model
	showed would be "covariance is a useful prior", not "this cell line's wiring differs".

	The comparison is **paired per row**: the same measured response is scored under every
	covariance, so each row acts as its own control and differences in how predictable a
	given perturbation is cannot bias the result. The reported interval is a bootstrap over
	rows.

	The contrast is own versus the **mean** of the other contexts, deliberately not the best
	of them. Taking a per-row maximum over several noisy alternatives is upward-biased -- it
	would read as a deficit for the own-covariance even when every context is equally good --
	and an earlier version of this script reported a spurious failure for exactly that reason.
	"""
	bench = Benchmark(args.benchmark)
	gene_index = {gene: i for i, gene in enumerate(bench.genes)}
	rows_by_context = _rows_by_context(bench, gene_index)
	contexts = [c for c in rows_by_context if (args.controls / f"{c}.npz").exists()]

	covariances = {
		c: fit_low_rank(_load(c, args.controls), rank=args.rank, context=c) for c in contexts
	}

	print(f"mean Spearman, rank {args.rank}; rows = responses measured in that context\n")
	print(f"{'response ctx':>14} |" + "".join(f"{c:>10}" for c in contexts) + f"{'own-best':>12}")
	print("-" * (16 + 10 * len(contexts) + 12))

	per_row_gap: list[np.ndarray] = []
	for response_context in contexts:
		rows = rows_by_context[response_context]
		# Rank the measured response once; it is reused against every candidate covariance.
		truth_ranks = {}
		scores: dict[str, list[float]] = {c: [] for c in contexts}
		for row, target in rows:
			truth = bench.delta_p[row]
			keep = np.ones(truth.size, dtype=bool)
			keep[target] = False
			truth_ranks[row] = rankdata(truth[keep])
			for c in contexts:
				prediction = _response(covariances[c], target)[keep]
				scores[c].append(_pearson(truth_ranks[row], rankdata(prediction)))

		means = {c: float(np.nanmean(scores[c])) for c in contexts}
		own = np.asarray(scores[response_context])
		others = np.nanmean([scores[c] for c in contexts if c != response_context], axis=0)
		gap = own - others
		per_row_gap.append(gap)

		cells = "".join(
			f"{means[c]:>10.4f}" if c != response_context else f"{means[c]:>9.4f}*"
			for c in contexts
		)
		mark = "best" if max(means, key=means.get) == response_context else "NOT best"
		print(f"{response_context:>14} |{cells}{float(np.nanmean(gap)):>+11.4f}  {mark}")

	gaps = np.concatenate(per_row_gap)
	gaps = gaps[np.isfinite(gaps)]
	rng = np.random.default_rng(SEED)
	boot = np.array(
		[rng.choice(gaps, size=gaps.size, replace=True).mean() for _ in range(args.n_bootstrap)]
	)
	low, high = np.percentile(boot, [2.5, 97.5])
	win_rate = float((gaps > 0).mean())

	print("\n* = the context's own covariance (the diagonal of the table)")
	print(f"\npaired own-vs-mean-of-others over {gaps.size} responses:")
	print(f"  mean gap    {gaps.mean():+.4f}   95% CI [{low:+.4f}, {high:+.4f}]")
	print(f"  own wins    {win_rate:.1%} of rows")
	if low > 0:
		verdict = "A2 PASSED -- own covariance predicts own responses better"
	elif high < 0:
		verdict = "A2 FAILED -- own covariance is actively worse"
	else:
		verdict = "A2 INCONCLUSIVE -- interval spans zero"
	print(f"  verdict     {verdict}")
	return 0


def a3(args: argparse.Namespace) -> int:
	r"""Stage 1 + ablation A3: does shrinking toward a *lineage* parent beat shrinking flat?

	Two shrinkage targets for each context ``c``, both built **without** ``c``:

	*hierarchical* is the mean covariance of ``c``'s ontology siblings. With four contexts in
	two lineages (hematopoietic: k562, jurkat; epithelial: rpe1, hepg2) each context has
	exactly one sibling, so this reduces to the sibling's covariance. *flat* is the mean
	covariance of all three other contexts, ignoring lineage entirely.

	A3 asks whether the ontology earns its place. If flat pooling does just as well, the
	lineage tree is decoration and should be dropped from the model rather than defended.
	"""
	bench = Benchmark(args.benchmark)
	gene_index = {gene: i for i, gene in enumerate(bench.genes)}
	rows_by_context = _rows_by_context(bench, gene_index)
	contexts = [c for c in rows_by_context if (args.controls / f"{c}.npz").exists()]
	available = OntologyView(frozenset(contexts))

	covariances = {
		c: fit_low_rank(_load(c, args.controls), rank=args.rank, context=c) for c in contexts
	}
	lambdas = np.round(np.arange(0.0, 1.0001, 0.1), 2)

	print(f"mean Spearman vs shrinkage weight lambda (rank {args.rank})")
	print("lambda = 1.0 is the context's own covariance; 0.0 is the parent alone.\n")

	summary: dict[str, dict[str, float]] = {}
	for context in contexts:
		siblings = available.pool_members(context)
		targets = {
			"hierarchical": pool_covariances([covariances[s] for s in siblings]),
			"flat": pool_covariances([covariances[c] for c in contexts if c != context]),
		}
		rows = rows_by_context[context]
		truth_ranks, keeps, targets_idx = [], [], []
		for row, target in rows:
			truth = bench.delta_p[row]
			keep = np.ones(truth.size, dtype=bool)
			keep[target] = False
			truth_ranks.append(rankdata(truth[keep]))
			keeps.append(keep)
			targets_idx.append(target)

		print(f"{context}  (siblings: {', '.join(siblings)})")
		record: dict[str, float] = {}
		for name, parent in targets.items():
			scores = []
			for weight in lambdas:
				blended = shrink_toward(covariances[context], parent, float(weight))
				values = [
					_pearson(tr, rankdata(_response(blended, t)[k]))
					for tr, k, t in zip(truth_ranks, keeps, targets_idx, strict=True)
				]
				scores.append(float(np.nanmean(values)))
			best = int(np.argmax(scores))
			record[name] = scores[best]
			record[f"{name}_lambda"] = float(lambdas[best])
			# lambda = 1.0 is the unshrunk own covariance, identical under either target.
			record["own"] = scores[-1]
			print(f"  {name:<13} " + " ".join(f"{s:.4f}" for s in scores))
			print(f"  {'':<13} best lambda {lambdas[best]:.1f} -> {scores[best]:.4f}")
		summary[context] = record
		print()

	print(
		f"{'context':10}{'own':>9}{'flat':>9}{'hier':>9}{'lam':>6}{'hier-own':>10}{'hier-flat':>11}"
	)
	print("-" * 64)
	for context in contexts:
		r = summary[context]
		print(
			f"{context:10}{r['own']:9.4f}{r['flat']:9.4f}{r['hierarchical']:9.4f}"
			f"{r['hierarchical_lambda']:6.1f}{r['hierarchical'] - r['own']:+10.4f}"
			f"{r['hierarchical'] - r['flat']:+11.4f}"
		)
	gain_own = np.mean([summary[c]["hierarchical"] - summary[c]["own"] for c in contexts])
	gain_flat = np.mean([summary[c]["hierarchical"] - summary[c]["flat"] for c in contexts])
	print(f"\nmean gain of hierarchical shrinkage over no shrinkage: {gain_own:+.4f}")
	print(f"mean gain of hierarchical over flat pooling:           {gain_flat:+.4f}")
	if abs(gain_flat) < 0.002:
		print("\nA3: lineage structure adds nothing measurable over flat pooling here.")
	return 0


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
	a = a - a.mean()
	b = b - b.mean()
	denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
	return float(np.dot(a, b) / denom) if denom else float("nan")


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

	a = sub.add_parser("a2", help="ablation A2: swap Sigma between contexts (kill criterion)")
	a.add_argument("--rank", type=int, default=32)
	a.add_argument("--n-bootstrap", type=int, default=2000)
	a.add_argument("--controls", type=Path, default=Path("data/controls"))
	a.add_argument("--benchmark", type=Path, default=Path("data/pie_preprocessed"))

	t = sub.add_parser("a3", help="ablation A3: hierarchical vs flat shrinkage")
	t.add_argument("--rank", type=int, default=32)
	t.add_argument("--controls", type=Path, default=Path("data/controls"))
	t.add_argument("--benchmark", type=Path, default=Path("data/pie_preprocessed"))

	args = parser.parse_args()
	logging.basicConfig(
		level=logging.DEBUG if args.verbose else logging.WARNING, format="%(message)s"
	)
	commands = {"sweep": sweep, "fit": fit, "linear-response": linear_response, "a2": a2, "a3": a3}
	return commands[args.command](args)


if __name__ == "__main__":
	raise SystemExit(main())
