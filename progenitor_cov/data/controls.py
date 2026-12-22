"""Track B: extract unperturbed control cells, the input to every covariance estimate.

Why this module exists
----------------------
PIE's published artifact stores only ``ctrl_means`` — one mean vector per context. Covariance
needs the cells themselves, so this is the one part of the data pipeline we derive ourselves.

Why we download the file rather than range-reading control cells
----------------------------------------------------------------
This looked like an obvious win and is not. ``X`` is dense float32, every host serves HTTP
range requests, and controls are only a few percent of each screen — so reading just those
rows should move ~1 GB instead of ~17 GB.

The chunk layout kills it. These files are **gzip-compressed with chunks of (969, 69)**: a
chunk spans 969 cells but only 69 genes. Reading one cell across all ~8.7k genes therefore
touches ``8749 / 69 ~= 127`` chunks, each decompressing 969 cells to keep one. That is roughly
**34 MB of decompression per cell**, so a few thousand scattered controls cost more than the
entire file, whether the bytes come from disk or from the network.

So we download once and make exactly one **chunk-aligned sequential pass**, decompressing each
chunk at most once (:func:`_read_rows`). The raw screen can then be deleted; only the
extracted controls are kept.

Normalization, and why the order matters
----------------------------------------
We reproduce PIE's ``process`` stage: CP10k then natural ``log1p``
(``pie/process/normalize.py``). The order is load-bearing and is **subset first, then
normalize**: each cell's total is summed over the 6,642 benchmark genes only, not over every
gene in the source file.

This was established empirically, not assumed. Normalizing on the source file's full
8,749-gene axis and then subsetting leaves a near-constant ``-0.128`` offset in log space
against PIE's published ``ctrl_means`` (Pearson 0.99984) — the signature of a denominator that
is ~12% too large. Subsetting first reproduces ``ctrl_means`` to Pearson ``1.00000000`` with a
maximum deviation of ``5e-05``, i.e. float32 rounding. See
:func:`validate_against_ctrl_means`.

Correctness check
-----------------
:func:`validate_against_ctrl_means` compares the mean of our extracted cells with PIE's
published ``ctrl_means``. Agreement is strong evidence that cell selection, normalization and
gene mapping are all correct simultaneously; disagreement localizes the bug before any
covariance is estimated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: Target size of one decompressed read block. Blocks are rounded up to whole chunk rows.
BLOCK_TARGET_BYTES = 256 << 20

#: HDF5 chunk cache. The default 1 MB evicts chunks mid-row and forces re-decompression.
CHUNK_CACHE_BYTES = 512 << 20

#: CP10k, matching pie/process/normalize.py.
TARGET_SUM = 10_000.0


@dataclass(frozen=True)
class ControlSource:
	"""Where one context's control cells live, and how they are labelled.

	``pert_col``/``control_label`` identify control cells in ``obs``; ``gene_col`` is the
	``var`` column holding HGNC symbols, which is the axis the benchmark uses.
	"""

	context: str
	url: str
	pert_col: str = "gene"
	control_label: str = "non-targeting"
	gene_col: str = "gene_name"
	note: str = ""


SOURCES: dict[str, ControlSource] = {
	"k562": ControlSource(
		context="k562",
		url=(
			"https://zenodo.org/records/13350497/files/"
			"ReplogleWeissman2022_K562_essential.h5ad?download=1"
		),
		note="Replogle 2022 K562 essential-scale screen, day 6 (scPerturb harmonized).",
	),
	"rpe1": ControlSource(
		context="rpe1",
		url=(
			"https://zenodo.org/records/13350497/files/"
			"ReplogleWeissman2022_rpe1.h5ad?download=1"
		),
		note="Replogle 2022 RPE1 essential-scale screen, day 7 (scPerturb harmonized).",
	),
	"hepg2": ControlSource(
		context="hepg2",
		url=(
			"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/"
			"GSE264667_hepg2_raw_singlecell_01.h5ad"
		),
		note="Nadig 2025 HepG2 essential screen, day 7 (GEO GSE264667).",
	),
	"jurkat": ControlSource(
		context="jurkat",
		url=(
			"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/"
			"GSE264667_jurkat_raw_singlecell_01.h5ad"
		),
		note="Nadig 2025 Jurkat essential screen, day 7 (GEO GSE264667).",
	),
}


def open_h5ad(source: str | Path, *, block_size: int = 1 << 22) -> tuple[Any, Any]:
	"""Open a local or remote ``.h5ad``; return ``(h5py.File, closeable)``.

	A remote URL is opened through ``fsspec`` with a read-ahead block cache, so HDF5's many
	small metadata reads coalesce into few range requests.
	"""
	import h5py

	path = str(source)
	if path.startswith(("http://", "https://")):
		import fsspec

		handle = fsspec.open(path, "rb", block_size=block_size).open()
		return h5py.File(handle, "r"), handle
	# A large chunk cache matters: these datasets are chunked across the gene axis, so one
	# row block touches ~127 chunks and the default 1 MB cache evicts them mid-pass.
	return h5py.File(path, "r", rdcc_nbytes=CHUNK_CACHE_BYTES, rdcc_nslots=100_003), None


def _decode(values: Any) -> np.ndarray:
	return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in values])


def _from_codes(codes: np.ndarray, categories: np.ndarray) -> np.ndarray:
	out = np.empty(codes.shape[0], dtype=object)
	known = codes >= 0
	out[known] = categories[codes[known]]
	out[~known] = ""
	return out


def _read_categorical(group: Any) -> np.ndarray:
	"""Decode a modern AnnData categorical (a group holding ``categories`` and ``codes``)."""
	return _from_codes(group["codes"][:], _decode(group["categories"][:]))


def _read_strings(dataset: Any) -> np.ndarray:
	return _decode(dataset[:])


def _read_column(frame: Any, column: str, kind: str) -> np.ndarray:
	"""Read one column of an AnnData dataframe as strings, in either on-disk layout.

	Two layouts exist in the wild and we need both. Modern h5ad (anndata >= 0.7) stores a
	categorical as its own group with ``categories`` and ``codes``. The legacy layout --
	which the Nadig GEO screens still use -- stores bare integer codes at ``obs/<column>``
	and parks the levels in a shared sibling group, ``obs/__categories/<column>``.

	Without the legacy branch the codes decode as the strings ``"0"``, ``"1"``, ... That is
	the dangerous kind of wrong: it fails loudly on the perturbation column, where no label
	matches ``non-targeting``, but on a gene-name axis it would quietly match nothing and
	leave an all-zero matrix.
	"""
	if column not in frame:
		raise KeyError(f"{kind} has no column {column!r}; have {sorted(frame.keys())}")
	node = frame[column]

	if hasattr(node, "keys") and "categories" in node:
		return _read_categorical(node)

	legacy = frame.get("__categories")
	if legacy is not None and column in legacy:
		return _from_codes(node[:], _decode(legacy[column][:]))

	return _read_strings(node)


def _obs_column(h5: Any, column: str) -> np.ndarray:
	return _read_column(h5["obs"], column, "obs")


def _make_unique(names: np.ndarray, join: str = "-") -> np.ndarray:
	"""Disambiguate repeated gene symbols the way ``anndata.var_names_make_unique`` does.

	Gene symbols are not unique on these axes -- HepG2 carries two rows named ``HSPA14``.
	AnnData keeps the first occurrence and renames later ones ``HSPA14-1``, ``HSPA14-2``, ...,
	and PIE's benchmark axis contains those suffixed names, so we have to reproduce the
	renaming to line up with it.

	This matters more than two genes suggests. A plain ``{name: index}`` lookup silently keeps
	the *last* duplicate and never matches the suffixed name at all, so one gene gets the
	wrong column and another is dropped to zero -- with no error. It cost 0.086 of deviation
	against PIE's published means, on a pair of genes nobody would think to check.
	"""
	seen: dict[str, int] = {}
	taken = set(names.tolist())
	out = np.empty(names.shape[0], dtype=object)
	for i, name in enumerate(names):
		count = seen.get(name, 0)
		if count == 0:
			out[i] = name
		else:
			candidate = f"{name}{join}{count}"
			while candidate in taken:
				count += 1
				candidate = f"{name}{join}{count}"
			out[i] = candidate
			taken.add(candidate)
		seen[name] = count + 1
	return out


def _var_names(h5: Any, gene_col: str) -> np.ndarray:
	var = h5["var"]
	names = None
	if gene_col in var:
		names = _read_column(var, gene_col, "var")
	else:
		index_key = var.attrs.get("_index")
		if index_key is not None:
			key = index_key.decode() if isinstance(index_key, bytes) else str(index_key)
			if key in var:
				names = _read_column(var, key, "var")
	if names is None:
		raise KeyError(f"var has no {gene_col!r} column; have {sorted(var.keys())}")
	return _make_unique(names)


def _block_rows(X: Any) -> int:
	"""Rows per read block: a whole number of chunk rows, near :data:`BLOCK_TARGET_BYTES`."""
	chunk_rows = X.chunks[0] if X.chunks else 8192
	row_bytes = X.shape[1] * 4
	multiple = max(1, BLOCK_TARGET_BYTES // max(chunk_rows * row_bytes, 1))
	return int(chunk_rows * multiple)


def _read_rows(X: Any, rows: np.ndarray) -> np.ndarray:
	"""Read the given (sorted) rows via one chunk-aligned sequential pass.

	Reading rows individually would decompress each chunk once per requested row. Walking the
	dataset in order and selecting within each block decompresses every chunk at most once,
	and blocks containing no wanted row are skipped entirely.
	"""
	out = np.empty((rows.size, X.shape[1]), dtype=np.float32)
	block = _block_rows(X)
	n_rows = X.shape[0]
	cursor = 0
	n_blocks_read = 0
	for lo in range(0, n_rows, block):
		hi = min(lo + block, n_rows)
		lo_i = int(np.searchsorted(rows, lo, "left"))
		hi_i = int(np.searchsorted(rows, hi, "left"))
		if hi_i <= lo_i:
			continue
		selected = rows[lo_i:hi_i]
		data = X[lo:hi, :]
		out[cursor : cursor + selected.size] = data[selected - lo]
		cursor += selected.size
		n_blocks_read += 1
		logger.debug("[controls] block %d-%d: %d rows", lo, hi, selected.size)
	if cursor != rows.size:
		raise RuntimeError(f"read {cursor} rows, expected {rows.size}")
	logger.info(
		"[controls] read %d rows from %d blocks of %d (%.1f%% of the dataset scanned)",
		rows.size,
		n_blocks_read,
		block,
		100.0 * n_blocks_read * block / max(n_rows, 1),
	)
	return out


def normalize_cp10k_log1p(counts: np.ndarray, target_sum: float = TARGET_SUM) -> np.ndarray:
	"""CP10k + natural log1p, in place, matching ``pie/process/normalize.py``.

	Totals are summed in float64 and stored as float32, and a zero total is replaced by 1,
	exactly as scanpy's ``normalize_total`` does.
	"""
	totals = counts.sum(axis=1, dtype=np.float64).astype(np.float32)
	scale = totals / np.float32(target_sum)
	scale = scale + (scale == 0)
	counts /= scale[:, None]
	np.log1p(counts, out=counts)
	return counts


def extract_controls(
	source: ControlSource,
	genes: list[str],
	*,
	local_path: Path | None = None,
	max_cells: int | None = None,
	seed: int = 0,
) -> dict[str, Any]:
	"""Extract, normalize and reindex one context's control cells onto ``genes``.

	Returns a dict with ``matrix`` (n_cells, len(genes)) float32 of log-normalized expression,
	``present`` (bool mask over ``genes``), and provenance fields. Genes missing from the
	source file are left as zeros and reported in ``present``; callers should check it rather
	than assume full coverage.
	"""
	src = local_path if local_path is not None else source.url
	h5, handle = open_h5ad(src)
	try:
		labels = _obs_column(h5, source.pert_col)
		rows = np.flatnonzero(labels == source.control_label)
		if rows.size == 0:
			observed = sorted({str(v) for v in labels[:5000]})[:20]
			raise ValueError(
				f"{source.context}: no cells labelled {source.control_label!r} in "
				f"obs[{source.pert_col!r}]; first labels seen: {observed}"
			)
		n_total = int(labels.size)

		if max_cells is not None and rows.size > max_cells:
			rng = np.random.default_rng(seed)
			rows = np.sort(rng.choice(rows, size=max_cells, replace=False))

		var_names = _var_names(h5, source.gene_col)
		X = h5["X"]
		if X.ndim != 2:
			raise ValueError(f"{source.context}: expected a 2-D X, got shape {X.shape}")

		logger.info(
			"[controls] %s: %d control cells of %d, %d source genes",
			source.context,
			rows.size,
			n_total,
			var_names.size,
		)
		counts = _read_rows(X, rows)
	finally:
		h5.close()
		if handle is not None:
			handle.close()

	if not np.allclose(counts, np.floor(counts)):
		raise ValueError(
			f"{source.context}: X is not integral, so it is already normalized. "
			"This pipeline needs raw counts: CP10k on normalized values would be wrong."
		)

	# Subset to the benchmark axis FIRST, then normalize. Order matters -- see module docs.
	# Genes absent from the source stay zero and so contribute nothing to the per-cell total,
	# which is what reproduces PIE's ctrl_means exactly.
	source_index = {name: i for i, name in enumerate(var_names)}
	cols = np.array([source_index.get(g, -1) for g in genes], dtype=np.int64)
	present = cols >= 0
	matrix = np.zeros((counts.shape[0], len(genes)), dtype=np.float32)
	matrix[:, present] = counts[:, cols[present]]
	del counts
	normalize_cp10k_log1p(matrix)

	return {
		"matrix": matrix,
		"present": present,
		"context": source.context,
		"n_control_cells": int(rows.size),
		"n_total_cells": n_total,
		"n_source_genes": int(var_names.size),
		"rows": rows,
	}


def validate_against_ctrl_means(
	matrix: np.ndarray,
	present: np.ndarray,
	reference: np.ndarray,
) -> dict[str, float]:
	"""Compare our control-cell mean with PIE's published ``ctrl_means`` row.

	This is the Track B gate. It checks cell selection, CP10k+log1p normalization and gene
	mapping at once: all three have to be right for the means to line up.
	"""
	ours = matrix.mean(axis=0)
	ref = np.asarray(reference, dtype=np.float64)
	mask = present & np.isfinite(ref)
	if mask.sum() < 2:
		raise ValueError("fewer than two comparable genes; cannot validate")
	a, b = ours[mask].astype(np.float64), ref[mask]
	denom = max(float(np.abs(b).max()), 1e-12)
	return {
		"n_genes": int(mask.sum()),
		"pearson": float(np.corrcoef(a, b)[0, 1]),
		"max_abs_diff": float(np.abs(a - b).max()),
		"mean_abs_diff": float(np.abs(a - b).mean()),
		"relative_max_diff": float(np.abs(a - b).max() / denom),
	}


def save_controls(result: dict[str, Any], path: Path) -> Path:
	"""Persist an extraction result as a compressed ``.npz``."""
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	np.savez_compressed(
		path,
		matrix=result["matrix"],
		present=result["present"],
		context=np.array(result["context"]),
		n_control_cells=np.array(result["n_control_cells"]),
		n_total_cells=np.array(result["n_total_cells"]),
		n_source_genes=np.array(result["n_source_genes"]),
	)
	return path
