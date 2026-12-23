#!/usr/bin/env python
"""Screening test: how context-diverse is the DepMap 16-line Perturb-seq panel?

This asks one question before any modelling work is done, because it is the question that
decides whether the corpus is worth building on. Measured on control cells only:

	separation = (within-context split-half overlap) - (between-context overlap)

using mean cosine of the top-8 principal angles between rank-32 covariance factor spans.
Reference values already measured by this project:

	Replogle, 4 immortalized lines      +0.116
	GSE250378, 3 differentiation days   +0.076

A corpus only helps the context-specificity thesis if it separates *more* than +0.116. The
test needs control cells alone -- no perturbation responses, no DE calls -- so it costs
minutes rather than days, and it would have saved the entire GSE250378 excursion had it been
run first. That is the point of running it here.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from progenitor_cov.covariance import fit_low_rank
from progenitor_cov.data.benchmark import Benchmark
from progenitor_cov.data.controls import _make_unique, normalize_cp10k_log1p
from progenitor_cov.data.neuro import subspace_overlap

logger = logging.getLogger("depmap")

RANK = 32
TOP_ANGLES = 8
MIN_CELLS = 200
# Cap per context: rank-32 is well determined long before this, and the largest line has
# 66,924 control cells, which would be 1.8 GB dense on the benchmark axis.
MAX_CELLS = 5000
# Real cells show a clearly dominant guide (median 59.7% of a median 1,377 UMIs), so a
# dominance rule is the right call for this corpus.
MIN_GUIDE_UMI = 10
MIN_DOMINANCE = 0.5


def real_barcodes(path: Path) -> list[str]:
	"""Cell-called barcodes from the filtered expression matrix, suffix stripped."""
	import h5py

	with h5py.File(path, "r") as handle:
		return [b.decode().split("-")[0] for b in handle["matrix/barcodes"][:]]


def control_barcodes(path: Path, real: list[str]) -> list[str]:
	"""Barcodes among ``real`` whose dominant guide targets an olfactory receptor.

	Order matters and getting it wrong is silent. Selecting control cells from the guide file
	alone picks *empty droplets*: a rule like "exactly one guide detected at >=1 UMI" is
	satisfied by ambient debris and almost never by a real cell, which carries background
	reads from ~95 of the 200 guides. Run that way, one context yielded 66,924 "control cells"
	of which 2 survived intersection with its 40,262 called cells.

	Restricted to called cells the signal is unambiguous -- median total guide depth 1,377 with
	the top guide holding 928 of it (59.7%) -- so a dominance rule is appropriate here, unlike
	in the GSE250378 amplicon data where the top guide held 5%.

	The file is guides-by-barcodes, so it has ~200 rows and up to 1.2 million *columns*.
	Parsing that with ``pandas.read_csv`` is pathologically slow because cost scales with
	column count, so rows are streamed and only the called-cell columns are retained.
	"""
	wanted = set(real)
	with open(path) as handle:
		barcodes = handle.readline().rstrip("\n").split(",")[1:]
		columns = np.array([i for i, b in enumerate(barcodes) if b in wanted])
		if columns.size == 0:
			return []
		names, rows = [], []
		for line in handle:
			name, _, rest = line.partition(",")
			if not rest:
				continue
			values = np.fromstring(rest, sep=",")
			if values.size != len(barcodes):
				raise ValueError(f"ragged row {name!r} in {path.name}")
			names.append(name)
			rows.append(values[columns])
	counts = np.asarray(rows)
	total = counts.sum(axis=0)
	best = counts.argmax(axis=0)
	top = counts.max(axis=0)
	is_control = np.array([n.split("_")[0].startswith("OR") for n in names])
	assigned = (top >= MIN_GUIDE_UMI) & (top / np.maximum(total, 1) >= MIN_DOMINANCE)
	keep = assigned & is_control[best]
	return [barcodes[columns[i]] for i in np.flatnonzero(keep)]


def read_cells(
	path: Path, barcodes: list[str], genes: list[str], rng: np.random.Generator
) -> np.ndarray:
	"""CellRanger HDF5 is feature-major: ``indptr`` runs over barcodes, ``indices`` over genes.

	The cap on cell count is applied *after* intersecting with this file's barcodes. Capping
	first silently discards matches -- it took one context down from 195 usable cells to 162
	and another from 170 to zero, because the control barcode list is drawn from a far larger
	raw barcode universe than the filtered expression matrix.
	"""
	import h5py

	with h5py.File(path, "r") as handle:
		matrix = handle["matrix"]
		stored = [b.decode().split("-")[0] for b in matrix["barcodes"][:]]
		position = {barcode: i for i, barcode in enumerate(stored)}
		columns = [position[b] for b in barcodes if b in position]
		if not columns:
			raise ValueError(f"no control barcodes matched in {path.name}")
		if len(columns) > MAX_CELLS:
			columns = [columns[i] for i in rng.choice(len(columns), MAX_CELLS, replace=False)]

		symbols = _make_unique(
			np.array([n.decode() for n in matrix["features/name"][:]], dtype=object)
		)
		wanted = {gene: i for i, gene in enumerate(genes)}
		target = np.array([wanted.get(s, -1) for s in symbols])

		pointer = matrix["indptr"][:]
		data, indices = matrix["data"], matrix["indices"]
		out = np.zeros((len(columns), len(genes)), dtype=np.float32)
		for row, column in enumerate(sorted(columns)):
			start, end = int(pointer[column]), int(pointer[column + 1])
			if end <= start:
				continue
			mapped = target[indices[start:end]]
			keep = mapped >= 0
			if np.any(keep):
				out[row, mapped[keep]] = data[start:end][keep]
	normalize_cp10k_log1p(out)
	return out


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--root", type=Path, default=Path("data/depmap/single_cell_data"))
	parser.add_argument("--benchmark", type=Path, default=Path("data/pie_preprocessed"))
	parser.add_argument("--out", type=Path, default=Path("data/depmap/screen.npz"))
	args = parser.parse_args()
	logging.basicConfig(level=logging.INFO, format="%(message)s")

	genes = list(Benchmark(args.benchmark).genes)
	manifest = pd.read_csv(args.root / "raw_data_file_manifest.csv")
	rng = np.random.default_rng(0)

	whole, halves = {}, {}
	for _, row in manifest.iterrows():
		line = str(row["CellLine"])
		expression = args.root / str(row["GeneExpression"])
		barcodes = control_barcodes(args.root / str(row["CRISPR"]), real_barcodes(expression))
		if len(barcodes) < MIN_CELLS:
			logger.info("[depmap] %-10s only %d control cells, skipped", line, len(barcodes))
			continue
		try:
			cells = read_cells(args.root / str(row["GeneExpression"]), barcodes, genes, rng).astype(
				np.float64
			)
		except ValueError as error:
			logger.info("[depmap] %-10s %s", line, error)
			continue
		if cells.shape[0] < MIN_CELLS:
			logger.info("[depmap] %-10s only %d matched cells, skipped", line, cells.shape[0])
			continue
		whole[line] = fit_low_rank(cells, rank=RANK, context=line)
		order = rng.permutation(cells.shape[0])
		middle = cells.shape[0] // 2
		halves[line] = (
			fit_low_rank(cells[order[:middle]], rank=RANK, context=line),
			fit_low_rank(cells[order[middle:]], rank=RANK, context=line),
		)
		logger.info("[depmap] %-10s %d control cells", line, cells.shape[0])

	def overlap(a, b) -> float:
		return float(subspace_overlap(a.factors, b.factors)[:TOP_ANGLES].mean())

	lines = sorted(whole)
	floors = np.array([overlap(*halves[line]) for line in lines])
	between = np.array(
		[overlap(whole[a], whole[b]) for i, a in enumerate(lines) for b in lines[i + 1 :]]
	)
	print(f"\ncontexts: {len(lines)}  pairs: {between.size}")
	print(f"within-context split-half floor : {floors.mean():.3f}")
	print(f"between-context overlap         : {between.mean():.3f}")
	print(f">>> SEPARATION                  : {floors.mean() - between.mean():+.3f}")
	print("    Replogle 4 cell lines        : +0.116")
	print("    GSE250378 3 timepoints       : +0.076")
	np.savez(
		args.out,
		lines=np.array(lines),
		floors=floors,
		between=between,
		factors=np.stack([whole[line].factors for line in lines]),
	)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
