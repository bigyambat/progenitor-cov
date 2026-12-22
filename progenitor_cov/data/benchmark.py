"""Read-only access to the Replogle-Nadig benchmark: labels, gene axis and folds.

A *row* is one (context, perturbation) experimental condition. Labels are population-level
quantities derived by comparing the perturbed cells with that context's control cells, never
per-cell values.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

Regime = Literal["unseen_ctx", "unseen_pert", "unseen_ctx_pert"]

_ARRAYS = (
	"fold_changes",
	"fdr",
	"tested",
	"lfc_true",
	"delta_p",
	"ctrl_means",
	"ctx_ids",
	"pert_ids",
)


@dataclass(frozen=True)
class Fold:
	"""One leave-one-context-out fold: row indices into the label arrays.

	``held_out`` is the context absent from ``train``/``val``. In the ``unseen_ctx`` regime
	every ``test`` row belongs to it, and the model may use only its control cells.
	"""

	regime: str
	held_out: str
	train: np.ndarray
	val: np.ndarray
	test: np.ndarray

	def __repr__(self) -> str:
		return (
			f"Fold(regime={self.regime!r}, held_out={self.held_out!r}, "
			f"train={self.train.size}, val={self.val.size}, test={self.test.size})"
		)


class Benchmark:
	"""The preprocessed Replogle-Nadig dataset.

	Arrays are memory-mapped, so constructing this is cheap and only the slices actually
	touched are read from disk.
	"""

	def __init__(self, path: Path) -> None:
		self.path = Path(path)
		meta_path = self.path / "meta.json"
		if not meta_path.is_file():
			raise FileNotFoundError(
				f"{meta_path} not found. Run `progenitor_cov.data.fetch_preprocessed(root)` first."
			)
		self.meta: dict = json.loads(meta_path.read_text())
		self._cache: dict[str, np.ndarray] = {}
		self._row_index: dict[tuple[str, str], int] | None = None

	# -- vocabularies -------------------------------------------------------------------

	@property
	def genes(self) -> list[str]:
		"""The 6,642-gene measurement axis, as HGNC symbols, in column order."""
		return self.meta["genes"]

	@property
	def contexts(self) -> list[str]:
		"""Context names ordered by id: hepg2, jurkat, k562, rpe1."""
		return sorted(self.meta["context_to_id"], key=self.meta["context_to_id"].__getitem__)

	@property
	def perts(self) -> list[str]:
		"""Perturbation (target gene) names ordered by id."""
		return sorted(self.meta["pert_to_id"], key=self.meta["pert_to_id"].__getitem__)

	@property
	def n_genes(self) -> int:
		return int(self.meta["num_genes"])

	@property
	def n_rows(self) -> int:
		return int(self.meta["num_rows"])

	def gene_index(self) -> dict[str, int]:
		"""Gene symbol -> column. Used to locate a perturbation's own target gene."""
		return {gene: i for i, gene in enumerate(self.genes)}

	# -- label arrays -------------------------------------------------------------------

	def _array(self, name: str) -> np.ndarray:
		if name not in _ARRAYS:
			raise KeyError(f"unknown array {name!r}; expected one of {_ARRAYS}")
		if name not in self._cache:
			self._cache[name] = np.load(self.path / f"{name}.npy", mmap_mode="r")
		return self._cache[name]

	@property
	def lfc_true(self) -> np.ndarray:
		"""(N, G) float64 log2 fold change; NaN where the gene was not tested."""
		return self._array("lfc_true")

	@property
	def delta_p(self) -> np.ndarray:
		"""(N, G) float32 pseudobulk delta in log-normalized space."""
		return self._array("delta_p")

	@property
	def fdr(self) -> np.ndarray:
		"""(N, G) float32 BH-adjusted p-value; 1.0 where untested."""
		return self._array("fdr")

	@property
	def tested(self) -> np.ndarray:
		"""(N, G) bool: gene passed the 5-CPM-per-cell filter for this condition."""
		return self._array("tested")

	@property
	def ctrl_means(self) -> np.ndarray:
		"""(C, G) float32 control mean expression per context, log-normalized.

		This is the *entire* context representation available to PIE. ProgenitorCov adds the
		second moment, which has to come from the control cells themselves (Track B).
		"""
		return self._array("ctrl_means")

	@property
	def ctx_ids(self) -> np.ndarray:
		return self._array("ctx_ids")

	@property
	def pert_ids(self) -> np.ndarray:
		return self._array("pert_ids")

	def de_mask(self, alpha: float = 0.05) -> np.ndarray:
		"""(N, G) bool: the reference DE call, ``tested`` and ``fdr < alpha``.

		``alpha`` is 0.05 upstream; exposed only so sensitivity to it can be checked.
		"""
		return np.asarray(self.tested) & (np.asarray(self.fdr) < alpha)

	# -- rows ---------------------------------------------------------------------------

	def row_keys(self) -> list[tuple[str, str]]:
		contexts, perts = self.contexts, self.perts
		return [
			(contexts[c], perts[p])
			for c, p in zip(self.ctx_ids.tolist(), self.pert_ids.tolist(), strict=True)
		]

	def row_index(self) -> dict[tuple[str, str], int]:
		"""(context, perturbation) -> row index, cached."""
		if self._row_index is None:
			index: dict[tuple[str, str], int] = {}
			for row, key in enumerate(self.row_keys()):
				if key in index:
					raise ValueError(f"duplicate row key {key}")
				index[key] = row
			self._row_index = index
		return self._row_index

	def rows_for_context(self, context: str) -> np.ndarray:
		"""All row indices belonging to one context."""
		cid = self.meta["context_to_id"].get(context)
		if cid is None:
			raise KeyError(f"unknown context {context!r}; have {self.contexts}")
		return np.flatnonzero(np.asarray(self.ctx_ids) == cid)

	# -- folds --------------------------------------------------------------------------

	def load_fold(self, split_root: Path, regime: Regime, held_out: str) -> Fold:
		"""Resolve PIE's split JSON files into row indices for one fold."""
		base = Path(split_root) / regime / held_out
		index = self.row_index()
		resolved: dict[str, np.ndarray] = {}
		for part in ("train", "val", "test"):
			path = base / f"{part}.json"
			if not path.is_file():
				raise FileNotFoundError(
					f"{path} not found. Run `fetch_splits(root, regimes=({regime!r},))` first."
				)
			raw = json.loads(path.read_text())
			rows: list[int] = []
			missing: list[str] = []
			for key, perts in raw.items():
				_dataset, _, context = key.partition(".")
				for pert in perts:
					row = index.get((context, pert))
					if row is None:
						missing.append(f"{context}.{pert}")
					else:
						rows.append(row)
			if missing:
				raise ValueError(
					f"{path}: {len(missing)} split entries have no label row "
					f"(e.g. {', '.join(missing[:5])})"
				)
			resolved[part] = np.array(sorted(rows), dtype=np.int64)

		fold = Fold(
			regime=regime,
			held_out=held_out,
			train=resolved["train"],
			val=resolved["val"],
			test=resolved["test"],
		)
		self._check_leakage(fold)
		return fold

	def _check_leakage(self, fold: Fold) -> None:
		"""Assert the fold is what it claims: no shared rows, and no held-out context in train.

		Cheap, and it catches the single most expensive silent bug available here — a held-out
		context leaking into training would inflate every number with no visible symptom.
		"""
		for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
			shared = np.intersect1d(getattr(fold, a), getattr(fold, b))
			if shared.size:
				raise ValueError(f"fold {fold.held_out}: {a} and {b} share {shared.size} rows")
		held_rows = set(self.rows_for_context(fold.held_out).tolist())
		for part in ("train", "val"):
			overlap = held_rows & set(getattr(fold, part).tolist())
			if overlap:
				raise ValueError(
					f"fold {fold.held_out}: {len(overlap)} {part} rows belong to the "
					f"held-out context {fold.held_out!r}"
				)

	def folds(self, split_root: Path, regime: Regime = "unseen_ctx") -> Iterator[Fold]:
		for context in self.contexts:
			yield self.load_fold(split_root, regime, context)

	def __repr__(self) -> str:
		return (
			f"Benchmark(rows={self.n_rows}, genes={self.n_genes}, "
			f"contexts={self.contexts}, perts={self.meta['num_perts']})"
		)
