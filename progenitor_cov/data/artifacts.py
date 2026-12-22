"""Pinned remote artifacts for the Replogle-Nadig benchmark.

We reuse the *published* preprocessed labels and fold definitions from PIE rather than
re-deriving them. This matters for one reason: it makes our numbers directly comparable to
PIE's published results instead of approximately comparable.

Re-deriving the labels ourselves would mean reproducing, bit for bit, a pipeline of
CP10k + log1p normalization, a 5-CPM-per-cell gene filter, and a GPU-only Wilcoxon rank-sum
test (``gpudge``, which has no CPU fallback). Any drift in any of those steps silently moves
every metric. The upstream artifacts remove that entire class of error.

Both revisions below are the exact commit hashes referenced by PIE's own experiment config
(``src/pie/configs/experiment/replogle_wdataset.yaml``), vendored at ``vendor/pie``.

What the preprocessed directory contains (per ``pie.data.preprocessed``):

====================  ==============  =========================================================
file                  shape           meaning
====================  ==============  =========================================================
``fold_changes.npy``  (N, G) f32      linear fold change, 0.0 where untested
``fdr.npy``           (N, G) f32      Benjamini-Hochberg adjusted p-value, 1.0 where untested
``tested.npy``        (N, G) bool     whether the gene passed the CPM filter for that condition
``lfc_true.npy``      (N, G) f64      log2 fold change, NaN where untested
``delta_p.npy``       (N, G) f32      pseudobulk(perturbed) - control mean, log-normalized space
``ctrl_means.npy``    (C, G) f32      per-context control mean, log-normalized
``ctx_ids.npy``       (N,) i32        row -> context id
``pert_ids.npy``      (N,) i32        row -> perturbation id
====================  ==============  =========================================================

Note what is *absent*: control **cells**. The upstream artifact keeps only the control
**mean** per context — which is precisely the gap this project exists to fill. Covariance
requires the cells themselves, fetched separately in Track B.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HF_ENDPOINT = "https://huggingface.co"

#: Regimes published by PIE; we target ``unseen_ctx``, the held-out-cell-line setting.
REGIMES: tuple[str, ...] = ("unseen_ctx", "unseen_pert", "unseen_ctx_pert")

#: The four Replogle-Nadig cell lines, lower-cased as PIE labels them.
FOLDS: tuple[str, ...] = ("hepg2", "jurkat", "k562", "rpe1")

SPLIT_FILES: tuple[str, ...] = ("train.json", "val.json", "test.json")

PREPROCESSED_FILES: tuple[str, ...] = (
	"meta.json",
	"contexts.yaml",
	"ctrl_means.npy",
	"ctx_ids.npy",
	"pert_ids.npy",
	"tested.npy",
	"fold_changes.npy",
	"fdr.npy",
	"lfc_true.npy",
	"delta_p.npy",
)


@dataclass(frozen=True)
class RemoteDataset:
	"""A HuggingFace dataset repo pinned to an immutable commit."""

	repo_id: str
	revision: str
	subpath: str = ""

	def url(self, filename: str) -> str:
		prefix = f"{self.subpath}/" if self.subpath else ""
		return (
			f"{HF_ENDPOINT}/datasets/{self.repo_id}/resolve/"
			f"{self.revision}/{prefix}{filename}"
		)


#: Preprocessed Replogle-Nadig labels, gene axis and control means.
PIE_PREPROCESSED = RemoteDataset(
	repo_id="arcinstitute/PIE_replogle_nadig_essential",
	revision="d4b7b6bbe7ea4fb0ad38cbdec9c4fe7dd223437f",
	subpath="preprocessed",
)

#: Fold definitions. Reusing these is what makes our splits identical to the published ones.
PIE_SPLITS = RemoteDataset(
	repo_id="arcinstitute/PIE_splits",
	revision="396ab9563175ee887750c9eed7ccaea6f5fdbf50",
	subpath="replogle_wdataset",
)


def _download(url: str, dest: Path, *, chunk: int = 1 << 20) -> Path:
	"""Download ``url`` to ``dest`` atomically via a ``.part`` file.

	Atomic because a half-written ``.npy`` that looks complete is far worse than a missing
	one: NumPy will happily memory-map a truncated array and every downstream number is then
	quietly wrong.
	"""
	dest.parent.mkdir(parents=True, exist_ok=True)
	part = dest.with_suffix(dest.suffix + ".part")
	try:
		with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
			with part.open("wb") as handle:
				shutil.copyfileobj(response, handle, chunk)
	except urllib.error.HTTPError as err:
		part.unlink(missing_ok=True)
		raise RuntimeError(f"failed to download {url}: HTTP {err.code}") from err
	part.replace(dest)
	return dest


def _sha256(path: Path, *, chunk: int = 1 << 20) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as handle:
		while block := handle.read(chunk):
			digest.update(block)
	return digest.hexdigest()


def fetch_preprocessed(root: Path, *, verify: bool = True) -> Path:
	"""Fetch the preprocessed Replogle-Nadig directory into ``root``; return its path.

	Already-present files are skipped, so this is safe to re-run. When ``verify`` is set, every
	array is checked against the ``array_sha256`` digests recorded in ``meta.json`` upstream.
	"""
	out = Path(root) / "pie_preprocessed"
	out.mkdir(parents=True, exist_ok=True)

	for name in PREPROCESSED_FILES:
		dest = out / name
		if dest.exists():
			continue
		_download(PIE_PREPROCESSED.url(name), dest)

	if verify:
		meta = json.loads((out / "meta.json").read_text())
		expected: dict[str, str] = meta.get("array_sha256", {})
		for name, want in expected.items():
			path = out / name
			if not path.exists():
				raise FileNotFoundError(f"{path} is missing but listed in meta.json")
			got = _sha256(path)
			if got != want:
				path.unlink()
				raise ValueError(
					f"{name}: sha256 mismatch (expected {want[:12]}..., got {got[:12]}...). "
					"The corrupt file was deleted; re-run to download it again."
				)
	return out


def fetch_splits(
	root: Path,
	*,
	regimes: tuple[str, ...] = ("unseen_ctx",),
	folds: tuple[str, ...] = FOLDS,
) -> Path:
	"""Fetch PIE fold definitions into ``root``; return the split root directory."""
	out = Path(root) / "pie_splits"
	for regime in regimes:
		if regime not in REGIMES:
			raise ValueError(f"unknown regime {regime!r}; expected one of {REGIMES}")
		for fold in folds:
			if fold not in FOLDS:
				raise ValueError(f"unknown fold {fold!r}; expected one of {FOLDS}")
			for name in SPLIT_FILES:
				dest = out / regime / fold / name
				if dest.exists():
					continue
				_download(PIE_SPLITS.url(f"{regime}/{fold}/{name}"), dest)
	return out
