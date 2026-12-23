#!/usr/bin/env python
"""Ablation A2 on 14 DepMap contexts — the share estimate that §5.5 measured on four.

The question is not "does the covariance channel help" but **how much of its help is
context-specific**. §5.5 answered that on Replogle at 17.5%, from 4 contexts and 6 context
pairs. Here there are 14 contexts and 91 pairs, which is the only reason this corpus is worth
using: it separates slightly *less* than Replogle (§5.7), so it cannot flatter the thesis, but
it can measure it far more precisely.

Protocol, matching §5.5 so the numbers are comparable:

* Leave-one-context-out. For a held-out line, the consensus for target *p* is the mean
  log-fold-change of *p* over the training lines.
* The covariance channel is the standardized linear response :math:`-\\Sigma_c[:, p]`.
* One scalar weight, fitted on training rows against a **leave-one-out** consensus so that a
  training row never contributes to the target it is fitted against.
* Scored by Spearman correlation between predicted and true log-fold-change across genes.
* The wrong-context comparator is the **mean** over all other contexts, never the best of
  them: the maximum of noisy estimates is upward-biased and reversed this verdict once
  already (§5.4).
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from progenitor_cov.covariance import fit_low_rank
from progenitor_cov.data.benchmark import Benchmark
from progenitor_cov.data.controls import _make_unique, normalize_cp10k_log1p
from progenitor_cov.data.depmap import CONTROL, assign_guides, real_barcodes
from progenitor_cov.evaluate.metrics import average_precision, spearman

logger = logging.getLogger("a2")

RANK = 32
MAX_CONTROL = 4000
# Genes scored per response, chosen by |true LFC|. cell-eval scores over genes significant in
# the real data; this is the same idea without DE calls available for this corpus.
TOP_GENES = 100


def control_matrix(expression: Path, assignment: dict[str, str], genes: list[str]) -> np.ndarray:
	import h5py

	with h5py.File(expression, "r") as handle:
		matrix = handle["matrix"]
		stored = [b.decode().split("-")[0] for b in matrix["barcodes"][:]]
		symbols = _make_unique(
			np.array([n.decode() for n in matrix["features/name"][:]], dtype=object)
		)
		wanted = {gene: i for i, gene in enumerate(genes)}
		column = np.array([wanted.get(s, -1) for s in symbols])
		rows = [i for i, b in enumerate(stored) if assignment.get(b) == CONTROL]
		if len(rows) > MAX_CONTROL:
			rows = list(np.random.default_rng(0).choice(rows, MAX_CONTROL, replace=False))
		pointer = matrix["indptr"][:]
		data, indices = matrix["data"], matrix["indices"]
		out = np.zeros((len(rows), len(genes)), dtype=np.float32)
		for slot, cell in enumerate(sorted(rows)):
			lo, hi = int(pointer[cell]), int(pointer[cell + 1])
			if hi <= lo:
				continue
			mapped = column[indices[lo:hi]]
			keep = mapped >= 0
			if np.any(keep):
				out[slot, mapped[keep]] = data[lo:hi][keep]
	normalize_cp10k_log1p(out)
	return out.astype(np.float64)


def standardize(values: np.ndarray) -> np.ndarray:
	centered = values - values.mean(axis=-1, keepdims=True)
	scale = np.sqrt((centered**2).mean(axis=-1, keepdims=True))
	return centered / np.maximum(scale, 1e-8)


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--root", type=Path, default=Path("data/depmap/single_cell_data"))
	parser.add_argument("--benchmark", type=Path, default=Path("data/pie_preprocessed"))
	args = parser.parse_args()
	logging.basicConfig(level=logging.INFO, format="%(message)s")

	genes = list(Benchmark(args.benchmark).genes)
	gene_index = {g: i for i, g in enumerate(genes)}
	with open("data/depmap/responses.pkl", "rb") as handle:
		responses = pickle.load(handle)
	manifest = pd.read_csv(args.root / "raw_data_file_manifest.csv").set_index("CellLine")

	covariances = {}
	for line in sorted(responses):
		row = manifest.loc[line]
		expression = args.root / str(row["GeneExpression"])
		assignment = assign_guides(args.root / str(row["CRISPR"]), real_barcodes(expression))
		covariances[line] = fit_low_rank(
			control_matrix(expression, assignment, genes), rank=RANK, context=line
		)

	lines = sorted(responses)
	truth = {
		(line, target): responses[line].lfc[i]
		for line in lines
		for i, target in enumerate(responses[line].targets)
		if target in gene_index
	}
	logger.info("[a2] %d contexts, %d measured responses", len(lines), len(truth))

	def channel(line: str, target: str, source: str) -> np.ndarray:
		cov = covariances[source]
		j = gene_index[target]
		column = cov.factors @ cov.factors[j]
		column[j] += cov.diagonal[j]
		return standardize(-column)

	# Responses indexed by target then context, so leave-one-out is exact rather than
	# positional. An earlier version dropped the last element of a list regardless of which
	# context was being held out, which silently fitted the weight against a consensus that
	# still contained the row.
	by_target: dict[str, dict[str, np.ndarray]] = {}
	for (line, target), values in truth.items():
		by_target.setdefault(target, {})[line] = values

	def score(prediction: np.ndarray, actual: np.ndarray) -> float:
		"""Spearman over the genes that actually responded, mirroring cell-eval's DESpearmanLFC.

		Scoring across all 6,642 genes is dominated by genes with no response in either
		prediction or truth, and reports ~0.16 for every model regardless of merit.
		"""
		top = np.argsort(np.abs(actual))[-TOP_GENES:]
		return spearman(prediction[top], actual[top])

	# Two metrics. On Replogle the covariance channel moved AUPRC by +0.0894 but rho LFC by
	# only +0.0072, so a correlation-only test is run at the point where the effect is
	# weakest. The ranking metric is the one that carried the result.
	def rank_score(prediction: np.ndarray, actual: np.ndarray) -> float:
		labels = np.zeros(actual.size, dtype=bool)
		labels[np.argsort(np.abs(actual))[-TOP_GENES:]] = True
		return average_precision(labels, np.abs(prediction))

	own, wrong, base = [], [], []
	own_r, wrong_r, base_r = [], [], []
	for held in lines:
		train = [c for c in lines if c != held]

		fitted = {}
		for mode in ("own", "wrong"):
			num = den = 0.0
			for c in train:
				for t, per_context in by_target.items():
					if c not in per_context:
						continue
					siblings = [v for d, v in per_context.items() if d != c and d != held]
					if not siblings:
						continue
					residual = per_context[c] - np.mean(siblings, axis=0)
					feature = (
						channel(c, t, c)
						if mode == "own"
						else np.mean([channel(c, t, o) for o in train if o != c], axis=0)
					)
					num += float(residual @ feature)
					den += float(feature @ feature)
			fitted[mode] = num / den if den else 0.0
		logger.info(
			"[a2] held out %-9s weights own=%+.4f wrong=%+.4f",
			held,
			fitted["own"],
			fitted["wrong"],
		)

		for t, per_context in by_target.items():
			if held not in per_context:
				continue
			siblings = [v for d, v in per_context.items() if d != held]
			if not siblings:
				continue
			actual = per_context[held]
			consensus = np.mean(siblings, axis=0)
			base.append(score(consensus, actual))
			own_prediction = consensus + fitted["own"] * channel(held, t, held)
			others = np.mean([channel(held, t, o) for o in train], axis=0)
			wrong_prediction = consensus + fitted["wrong"] * others
			own.append(score(own_prediction, actual))
			wrong.append(score(wrong_prediction, actual))
			base_r.append(rank_score(consensus, actual))
			own_r.append(rank_score(own_prediction, actual))
			wrong_r.append(rank_score(wrong_prediction, actual))

	def report(label, o, w, b):
		o, w, b = np.array(o), np.array(w), np.array(b)
		ok = np.isfinite(o) & np.isfinite(w) & np.isfinite(b)
		o, w, b = o[ok], w[ok], b[ok]
		d = o - w
		rng = np.random.default_rng(0)
		boot = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(10000)])
		gain = o.mean() - b.mean()
		print(f"\n== {label} ==  rows {o.size}")
		print(f"  consensus only   : {b.mean():.4f}")
		print(f"  own covariance   : {o.mean():.4f}   gain {gain:+.4f}")
		print(f"  wrong covariance : {w.mean():.4f}   gain {w.mean() - b.mean():+.4f}")
		print(
			f"  own - wrong      : {d.mean():+.4f}"
			f"   95% CI [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]"
		)
		if gain > 1e-6:
			print(f"  >>> context-specific share: {100 * d.mean() / gain:.1f}%  (Replogle 17.5%)")
		else:
			print("  >>> covariance channel adds nothing here; share undefined")

	report("Spearman LFC (top genes)", own, wrong, base)
	report("Ranking / AUPRC analogue", own_r, wrong_r, base_r)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
