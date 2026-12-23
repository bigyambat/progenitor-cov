r"""DepMap Perturb-seq pilot — 16 Cas9 cancer lines, one shared 100-gene CRISPR library.

This corpus is used for **statistical power, not diversity**. The screening test in
``scripts/depmap_screen.py`` showed it separates slightly *less* than the four Replogle lines
at a matched noise floor (+0.091 vs +0.102), so it does not rescue the context-specificity
thesis. What it does provide is 14 usable contexts and therefore 91 context pairs against
Replogle's 6, which is what the A2 *share* estimate needs: that number carried the whole
argument of §5.5 and was measured on four contexts.

Guide calling here is the mirror image of GSE250378 and the contrast is the useful part.
Restricted to called cells the top guide holds a median 59.7% of a median 1,377 guide UMIs, so
a dominance rule is correct. Applied to the guide file *before* intersecting with called cells
the same rule selects ambient droplets instead -- one line yielded 66,924 "control cells" of
which 2 survived intersection with its 40,262 called cells. Cell identity comes from the
expression matrix first, always.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from progenitor_cov.data.controls import _make_unique, normalize_cp10k_log1p

logger = logging.getLogger(__name__)

__all__ = [
	"LineResponses",
	"assign_guides",
	"build_responses",
	"control_matrix",
	"real_barcodes",
]

MIN_GUIDE_UMI = 10
MIN_DOMINANCE = 0.5
MIN_CELLS_PER_TARGET = 10
BLOCK = 2000
CONTROL = "__control__"


@dataclass
class LineResponses:
	"""Pseudobulk log-fold-changes for one cell line, on the benchmark gene axis."""

	line: str
	targets: list[str]
	lfc: np.ndarray
	n_cells: np.ndarray
	control_mean: np.ndarray
	n_control: int


def real_barcodes(path: Path) -> list[str]:
	"""Cell-called barcodes from a filtered CellRanger matrix, suffix stripped."""
	import h5py

	with h5py.File(path, "r") as handle:
		return [b.decode().split("-")[0] for b in handle["matrix/barcodes"][:]]


def assign_guides(path: Path, real: list[str]) -> dict[str, str]:
	"""Map called barcode to target gene, or to ``CONTROL`` for olfactory-receptor guides.

	Streams the guide-by-barcode CSV: it has ~200 rows but up to 1.2 million columns, and
	``pandas.read_csv`` costs minutes per file because its cost scales with column count.
	"""
	wanted = set(real)
	with open(path) as handle:
		barcodes = handle.readline().rstrip("\n").split(",")[1:]
		columns = np.array([i for i, b in enumerate(barcodes) if b in wanted])
		if columns.size == 0:
			return {}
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
	keep = (top >= MIN_GUIDE_UMI) & (top / np.maximum(total, 1) >= MIN_DOMINANCE)

	gene = [n.split("_")[0] for n in names]
	out = {}
	for slot in np.flatnonzero(keep):
		target = gene[best[slot]]
		out[barcodes[columns[slot]]] = CONTROL if target.startswith("OR") else target
	return out


def build_responses(
	expression: Path, assignment: dict[str, str], genes: list[str], line: str
) -> LineResponses:
	"""Pseudobulk mean per target minus the control mean, on ``genes``.

	Cells are normalized individually and accumulated into per-target sums rather than held in
	one matrix: a line can have 40,000 assigned cells, which would be ~1 GB dense on the
	benchmark axis for no benefit, since only group means are used.
	"""
	import h5py

	targets = sorted({t for t in assignment.values() if t != CONTROL})
	slot = {t: i for i, t in enumerate(targets)}
	sums = np.zeros((len(targets), len(genes)), dtype=np.float64)
	counts = np.zeros(len(targets), dtype=np.int64)
	control_sum = np.zeros(len(genes), dtype=np.float64)
	n_control = 0

	with h5py.File(expression, "r") as handle:
		matrix = handle["matrix"]
		stored = [b.decode().split("-")[0] for b in matrix["barcodes"][:]]
		symbols = _make_unique(
			np.array([n.decode() for n in matrix["features/name"][:]], dtype=object)
		)
		wanted = {gene: i for i, gene in enumerate(genes)}
		target_column = np.array([wanted.get(s, -1) for s in symbols])

		selected = [(i, assignment[b]) for i, b in enumerate(stored) if b in assignment]
		pointer = matrix["indptr"][:]
		data, indices = matrix["data"], matrix["indices"]
		for start in range(0, len(selected), BLOCK):
			chunk = selected[start : start + BLOCK]
			block = np.zeros((len(chunk), len(genes)), dtype=np.float32)
			for row, (column, _) in enumerate(chunk):
				lo, hi = int(pointer[column]), int(pointer[column + 1])
				if hi <= lo:
					continue
				mapped = target_column[indices[lo:hi]]
				keep = mapped >= 0
				if np.any(keep):
					block[row, mapped[keep]] = data[lo:hi][keep]
			normalize_cp10k_log1p(block)
			for row, (_, label) in enumerate(chunk):
				if label == CONTROL:
					control_sum += block[row]
					n_control += 1
				else:
					sums[slot[label]] += block[row]
					counts[slot[label]] += 1

	if n_control == 0:
		raise ValueError(f"no control cells for {line}")
	control_mean = control_sum / n_control
	enough = counts >= MIN_CELLS_PER_TARGET
	lfc = np.zeros_like(sums)
	lfc[enough] = sums[enough] / counts[enough, None] - control_mean
	logger.info(
		"[depmap] %-10s %d targets with >=%d cells, %d control cells",
		line,
		int(enough.sum()),
		MIN_CELLS_PER_TARGET,
		n_control,
	)
	return LineResponses(
		line=line,
		targets=[t for t, ok in zip(targets, enough, strict=True) if ok],
		lfc=lfc[enough],
		n_cells=counts[enough],
		control_mean=control_mean,
		n_control=n_control,
	)


def control_matrix(
	expression: Path,
	assignment: dict[str, str],
	genes: list[str],
	max_cells: int = 4000,
	seed: int = 0,
) -> np.ndarray:
	"""Normalized control-cell expression on ``genes``, for covariance estimation."""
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
		if not rows:
			raise ValueError(f"no control cells in {expression.name}")
		if len(rows) > max_cells:
			rows = list(np.random.default_rng(seed).choice(rows, max_cells, replace=False))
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
