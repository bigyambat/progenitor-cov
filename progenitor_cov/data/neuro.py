r"""GSE250378 (Sun 2026) — CRISPRi across cortical neurogenesis at D0, D2 and D4.

This corpus exists in the project for one reason: the Replogle contexts are four immortalized
cell lines, and the measured context-specific share of the covariance gain there is only 17.5%
(§5.5). Differentiation states are a genuinely different kind of "context", and this is the
public dataset that provides them.

Why guide assignment needs a model
----------------------------------
The 10X files are raw droplet matrices and carry no guide features; the only guide source is a
separate amplicon (``pcr``) library, which is heavily contaminated. In real cells the top guide
holds a median 5.3% of that cell's guide counts, spread over ~26 guides, so a dominance rule
keeps 176 of 67,330 cells. Assignment therefore compares each guide against **its own**
background distribution rather than against a uniform expectation: guides differ in
amplification efficiency, so one guide's background is another guide's signal, and a single
global threshold mis-calls both ends.

:func:`call_guides` fits a two-component Gaussian mixture per guide on depth-normalized log
counts, but uses it only to characterize the **low** (background) component. Calling a cell
positive whenever the high component wins does not work here and the failure is instructive:
run that way, 67,188 of 67,330 cells came back as multiplets, because for most guides the two
components simply split the bulk background into "lower half" and "upper half" rather than
isolating a rare carrier population. Each guide is present in roughly 1/91 of cells, so the
signal component is far too small to be recovered by unconstrained EM on a heavy background.

Fitting the background from the cells themselves also fails, for a related reason: the low
component latches onto the zero spike, its :math:`\sigma` collapses, and every nonzero count
becomes a large :math:`z`. That version assigned ~39,000 cells per library against ~10,000
expected and was almost perfectly insensitive to its own thresholds (38,966 vs 38,975 across a
wide range) -- insensitivity being the symptom that the cutoff was no longer binding on
anything.

What works is to stop inferring the background and **measure it**. The amplicon library
contains ~340,000 droplets that are not cells, and those are pure ambient, so they give a
direct estimate of the contamination profile :math:`p_g` -- the share of ambient guide UMIs
belonging to each guide. A real cell with guide depth :math:`d_i` then expects
:math:`d_i p_g` counts of guide :math:`g` from contamination alone, and a genuine carrier is a
Poisson outlier against that. This handles the thing that defeated the earlier attempts:
guides differ enormously in abundance, and :math:`p_g` absorbs exactly that difference.

Assignment keeps a per-cell competition on top. A cell goes to its most significant guide only
if that guide also beats the runner-up by ``margin`` in log-probability, because ambient
contamination scales *all* guides in a droplet together -- it inflates significance without
creating a gap.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import poisson

from progenitor_cov.data.controls import _make_unique

logger = logging.getLogger(__name__)

__all__ = [
	"GuideCalls",
	"Library",
	"call_guides",
	"discover",
	"read_expression",
	"subspace_overlap",
]

MIN_TRANSCRIPTOME_UMI = 1000
EM_ITERATIONS = 200
EM_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Library:
	"""One sequencing library: a timepoint, a replicate, and its paired files."""

	day: str
	replicate: str
	transcriptome: Path
	guides: Path


@dataclass
class GuideCalls:
	"""Per-cell guide assignment for one library.

	``rows`` indexes into the transcriptome matrix, so callers never have to re-derive the
	barcode mapping between the two assays.
	"""

	rows: np.ndarray
	guide: np.ndarray
	guide_names: list[str]
	n_real_cells: int
	n_multiplet: int

	@property
	def is_control(self) -> np.ndarray:
		ntc = {i for i, g in enumerate(self.guide_names) if g.upper().startswith("NTC")}
		return np.array([g in ntc for g in self.guide], dtype=bool)


def discover(root: Path) -> list[Library]:
	"""Pair ``*_10X.h5ad`` with ``*_pcr.h5ad`` by day and replicate."""
	by_key: dict[tuple[str, str], dict[str, Path]] = {}
	for path in sorted(root.glob("*.h5ad")):
		match = re.search(r"_(D\d)_(Lib\d)_(10X|pcr)\.h5ad$", path.name)
		if match is None:
			continue
		day, replicate, kind = match.groups()
		by_key.setdefault((day, replicate), {})[kind] = path
	libraries = []
	for (day, replicate), paths in sorted(by_key.items()):
		if "10X" in paths and "pcr" in paths:
			libraries.append(Library(day, replicate, paths["10X"], paths["pcr"]))
		else:
			logger.warning("[neuro] %s %s is missing a half, skipping", day, replicate)
	return libraries


def _fit_two_component(values: np.ndarray) -> tuple[float, float]:
	"""Mean and standard deviation of the **background** component, by 1-D two-component EM."""
	finite = values[np.isfinite(values)]
	if finite.size == 0 or np.allclose(finite, finite[0]):
		return float(np.mean(finite)) if finite.size else 0.0, 1.0
	lo, hi = np.percentile(finite, [25, 99])
	if hi <= lo:
		return float(finite.mean()), float(max(finite.std(), 1e-6))
	mu = np.array([lo, hi], dtype=np.float64)
	var = np.full(2, max(float(finite.var()), 1e-6))
	weight = np.array([0.9, 0.1])
	previous = -np.inf
	for _ in range(EM_ITERATIONS):
		density = (
			weight / np.sqrt(2 * np.pi * var) * np.exp(-((values[:, None] - mu) ** 2) / (2 * var))
		)
		total = density.sum(axis=1)
		total = np.maximum(total, 1e-300)
		responsibility = density / total[:, None]
		mass = responsibility.sum(axis=0)
		if np.any(mass < 1e-8):
			break
		weight = mass / values.size
		mu = (responsibility * values[:, None]).sum(axis=0) / mass
		var = np.maximum((responsibility * (values[:, None] - mu) ** 2).sum(axis=0) / mass, 1e-6)
		log_likelihood = float(np.log(total).sum())
		if abs(log_likelihood - previous) < EM_TOLERANCE:
			break
		previous = log_likelihood
	low = int(np.argmin(mu))
	return float(mu[low]), float(np.sqrt(var[low]))


def call_guides(
	library: Library,
	min_umi: int = MIN_TRANSCRIPTOME_UMI,
	z_min: float = 3.0,
	margin: float = 2.0,
	ambient_max_umi: int = 50,
) -> GuideCalls:
	"""Assign one guide per cell, or none."""
	import h5py

	with h5py.File(library.transcriptome, "r") as handle:
		barcodes = np.array([b.decode() for b in handle["obs/barcode"][:]])
		pointer = handle["X/indptr"][:]
		totals = np.add.reduceat(handle["X/data"][:], pointer[:-1])
	totals[np.diff(pointer) == 0] = 0

	with h5py.File(library.guides, "r") as handle:
		names = [g.decode() for g in handle["var/gene_id"][:]]
		data = handle["X/data"][:]
		indices = handle["X/indices"][:]
		pointer_g = handle["X/indptr"][:]
		guide_barcodes = np.array([b.decode() for b in handle["obs/barcode"][:]])

	position = {barcode: i for i, barcode in enumerate(barcodes)}
	mapped = np.array([position.get(b, -1) for b in guide_barcodes])
	cell_umi = np.where(mapped >= 0, totals[np.clip(mapped, 0, None)], 0.0)
	real = np.where((mapped >= 0) & (cell_umi >= min_umi))[0]
	empty = np.where(cell_umi < ambient_max_umi)[0]
	if real.size == 0:
		raise ValueError(f"no real cells in {library.transcriptome.name}")

	def dense(selection: np.ndarray) -> np.ndarray:
		out = np.zeros((selection.size, len(names)), dtype=np.float64)
		for k, cell in enumerate(selection):
			start, end = pointer_g[cell], pointer_g[cell + 1]
			if end > start:
				out[k, indices[start:end]] = data[start:end]
		return out

	ambient = dense(empty).sum(axis=0)
	if ambient.sum() <= 0:
		raise ValueError(f"no ambient guide signal in {library.guides.name}")
	profile = ambient / ambient.sum()
	logger.info(
		"[neuro] %s %s: ambient profile from %d empty droplets, max share %.3f",
		library.day,
		library.replicate,
		empty.size,
		profile.max(),
	)

	counts = dense(real)
	depth = counts.sum(axis=1)
	expected = np.maximum(depth[:, None] * profile[None, :], 1e-9)
	# Upper-tail Poisson significance, as -log10 p, computed via the regularized gamma
	# function so that the whole matrix is done in one vectorized call.
	significance = -poisson.logsf(counts - 1, expected) / np.log(10.0)
	significance[counts == 0] = 0.0

	ordered = np.argsort(significance, axis=1)
	best = ordered[:, -1]
	index = np.arange(significance.shape[0])
	top = significance[index, best]
	second = significance[index, ordered[:, -2]]
	keep = (top >= z_min) & ((top - second) >= margin)
	assigned = np.where(keep)[0]
	ambiguous = int(((top >= z_min) & ~keep).sum())
	logger.info(
		"[neuro] %s %s: %d real cells, %d assigned, %d ambiguous",
		library.day,
		library.replicate,
		real.size,
		assigned.size,
		ambiguous,
	)
	return GuideCalls(
		rows=mapped[real[assigned]],
		guide=best[assigned],
		guide_names=names,
		n_real_cells=int(real.size),
		n_multiplet=ambiguous,
	)


def read_expression(library: Library, rows: np.ndarray, genes: list[str]) -> np.ndarray:
	"""Counts for ``rows`` projected onto ``genes``, subset **before** normalizing (§3.4)."""
	import h5py

	from progenitor_cov.data.controls import normalize_cp10k_log1p

	with h5py.File(library.transcriptome, "r") as handle:
		categories = [c.decode() for c in handle["var/__categories/gene_name"][:]]
		codes = handle["var/gene_name"][:]
		symbols = _make_unique(np.array([categories[c] for c in codes], dtype=object))
		wanted = {gene: i for i, gene in enumerate(genes)}
		column = np.array([wanted.get(symbol, -1) for symbol in symbols])

		pointer = handle["X/indptr"][:]
		order = np.argsort(rows)
		matrix = np.zeros((rows.size, len(genes)), dtype=np.float32)
		data_set, index_set = handle["X/data"], handle["X/indices"]
		for slot in order:
			cell = int(rows[slot])
			start, end = int(pointer[cell]), int(pointer[cell + 1])
			if end <= start:
				continue
			cols = column[index_set[start:end]]
			keep = cols >= 0
			if np.any(keep):
				matrix[slot, cols[keep]] = data_set[start:end][keep]
	normalize_cp10k_log1p(matrix)
	return matrix


def subspace_overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	"""Cosines of the principal angles between two factor subspaces, descending.

	Reported instead of a correlation between covariance entries because what the model uses
	is the *subspace* the factors span -- two estimates can disagree entrywise while spanning
	the same directions, and only the latter matters for the linear-response channel.
	"""
	qa, _ = np.linalg.qr(a)
	qb, _ = np.linalg.qr(b)
	return np.linalg.svd(qa.T @ qb, compute_uv=False)
