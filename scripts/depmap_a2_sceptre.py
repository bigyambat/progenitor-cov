#!/usr/bin/env python
"""Ablation A2 on DepMap using the authors' SCEPTRE results — the rigorous replication.

`scripts/depmap_a2.py` ran this test on our own pseudobulk differences and returned a null
(§5.7): the covariance channel moved nothing, plausibly because the responses were crude. This
version removes that explanation by using the published statistics instead:

* ``zscore_matrix.csv`` -- SCEPTRE z-scores, genes x (cell line, target), 22,966 x 1,440.
* ``fdr_matrix.csv`` -- matching FDRs, so **real DE calls** are available rather than a
  threshold on |effect|. That matters because the Replogle gain lived in AUPRC (+0.0894), a
  DE-ranking metric, not in correlation (+0.0072).

If the channel is still inert with properly computed responses and genuine DE labels, the null
is a fact about this corpus rather than an artifact of our preprocessing.

Metrics mirror §5.5 as closely as the corpus allows: AUPRC of DE genes ranked by |prediction|,
and Spearman of the response over genes significant in the *real* data (cell-eval's
``DESpearmanLFC`` convention). The wrong-context comparator is always the **mean** of other
contexts, never the best, for the bias reason in §5.4.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from progenitor_cov.covariance import fit_low_rank
from progenitor_cov.data.benchmark import Benchmark
from progenitor_cov.data.depmap import assign_guides, control_matrix, real_barcodes
from progenitor_cov.evaluate.metrics import average_precision, spearman

logger = logging.getLogger("a2s")

RANK = 32
MIN_DE = 10
FDR = 0.05


def standardize(values: np.ndarray) -> np.ndarray:
	centered = values - values.mean()
	return centered / max(float(np.sqrt((centered**2).mean())), 1e-8)


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--root", type=Path, default=Path("data/depmap/single_cell_data"))
	parser.add_argument("--benchmark", type=Path, default=Path("data/pie_preprocessed"))
	parser.add_argument("--min-de", type=int, default=MIN_DE)
	args = parser.parse_args()
	logging.basicConfig(level=logging.INFO, format="%(message)s")

	zscore = pd.read_pickle("data/depmap/zscore.pkl")
	fdr = pd.read_pickle("data/depmap/fdr.pkl")
	available = set(zscore.index)
	genes = [g for g in Benchmark(args.benchmark).genes if g in available]
	gene_index = {g: i for i, g in enumerate(genes)}
	zscore = zscore.loc[genes]
	fdr = fdr.loc[genes]

	manifest = pd.read_csv(args.root / "raw_data_file_manifest.csv").set_index("CellLine")
	covariances = {}
	for line in sorted(set(zscore.columns.get_level_values(0))):
		if line not in manifest.index:
			continue
		expression = args.root / str(manifest.loc[line, "GeneExpression"])
		try:
			assignment = assign_guides(
				args.root / str(manifest.loc[line, "CRISPR"]), real_barcodes(expression)
			)
			cells = control_matrix(expression, assignment, genes)
		except ValueError as error:
			logger.info("[a2s] %-10s no covariance: %s", line, error)
			continue
		covariances[line] = fit_low_rank(cells, rank=RANK, context=line)

	# Usable rows: a measured response with enough real DE genes, whose target is itself on the
	# gene axis (the linear-response channel is a column of Sigma indexed by the target).
	rows: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
	z_values = zscore.to_numpy(dtype=np.float64)
	significant = (fdr.to_numpy(dtype=np.float64) < FDR) & np.isfinite(z_values)
	for column, (line, target) in enumerate(zscore.columns):
		if line not in covariances or target not in gene_index:
			continue
		mask = significant[:, column]
		if mask.sum() < args.min_de:
			continue
		values = np.nan_to_num(z_values[:, column])
		rows.setdefault(target, {})[line] = (values, mask)

	usable = [(t, c) for t, per in rows.items() for c in per]
	logger.info(
		"[a2s] %d contexts with Sigma, %d usable responses over %d targets",
		len(covariances),
		len(usable),
		len(rows),
	)

	def channel(source: str, target: str) -> np.ndarray:
		cov = covariances[source]
		j = gene_index[target]
		column = cov.factors @ cov.factors[j]
		column[j] += cov.diagonal[j]
		return standardize(-column)

	lines = sorted(covariances)
	own_ap, wrong_ap, base_ap = [], [], []
	own_rho, wrong_rho, base_rho = [], [], []
	for held in lines:
		train = [c for c in lines if c != held]
		fitted = {}
		for mode in ("own", "wrong"):
			num = den = 0.0
			for target, per_line in rows.items():
				for c in per_line:
					if c == held:
						continue
					siblings = [v for d, (v, _) in per_line.items() if d not in (c, held)]
					if not siblings:
						continue
					residual = per_line[c][0] - np.mean(siblings, axis=0)
					feature = (
						channel(c, target)
						if mode == "own"
						else np.mean([channel(o, target) for o in train if o != c], axis=0)
					)
					num += float(residual @ feature)
					den += float(feature @ feature)
			fitted[mode] = num / den if den else 0.0

		for target, per_line in rows.items():
			if held not in per_line:
				continue
			siblings = [v for d, (v, _) in per_line.items() if d != held]
			if not siblings:
				continue
			actual, mask = per_line[held]
			consensus = np.mean(siblings, axis=0)
			others = np.mean([channel(o, target) for o in train], axis=0)
			predictions = {
				"base": consensus,
				"own": consensus + fitted["own"] * channel(held, target),
				"wrong": consensus + fitted["wrong"] * others,
			}
			for key, store_ap, store_rho in (
				("base", base_ap, base_rho),
				("own", own_ap, own_rho),
				("wrong", wrong_ap, wrong_rho),
			):
				store_ap.append(average_precision(mask, np.abs(predictions[key])))
				store_rho.append(spearman(predictions[key][mask], actual[mask]))

	def report(label: str, own, wrong, base) -> None:
		own, wrong, base = np.array(own), np.array(wrong), np.array(base)
		ok = np.isfinite(own) & np.isfinite(wrong) & np.isfinite(base)
		own, wrong, base = own[ok], wrong[ok], base[ok]
		delta = own - wrong
		rng = np.random.default_rng(0)
		boot = np.array(
			[delta[rng.integers(0, delta.size, delta.size)].mean() for _ in range(10000)]
		)
		gain = own.mean() - base.mean()
		print(f"\n== {label} ==  rows {own.size}")
		print(f"  consensus only   : {base.mean():.4f}")
		print(f"  own covariance   : {own.mean():.4f}   gain {gain:+.4f}")
		print(f"  wrong covariance : {wrong.mean():.4f}   gain {wrong.mean() - base.mean():+.4f}")
		print(
			f"  own - wrong      : {delta.mean():+.4f}"
			f"   95% CI [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]"
		)
		if gain > 1e-4:
			print(
				f"  >>> context-specific share: {100 * delta.mean() / gain:.1f}%  (Replogle 17.5%)"
			)
		else:
			print("  >>> covariance channel adds nothing; share undefined")

	report("AUPRC (real DE calls)", own_ap, wrong_ap, base_ap)
	report("Spearman over significant genes", own_rho, wrong_rho, base_rho)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
