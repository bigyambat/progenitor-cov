r"""Low-rank-plus-diagonal gene-gene covariance, estimated per cellular context.

The object of interest is :math:`\Sigma_c`, the covariance of gene expression across
unperturbed control cells of context :math:`c`. CIPHER's linear-response argument says this
matrix governs how a perturbation propagates: :math:`\Delta X = \Sigma u`. No perturbation
prediction model conditions on it, which is the gap this project targets.

Why it cannot be estimated directly
-----------------------------------
:math:`\Sigma_c` has :math:`G(G+1)/2 \approx 22` million free parameters for :math:`G = 6642`.
The contexts carry 4,976 to 12,013 control cells. **Every context has fewer cells than genes**,
so the empirical covariance is singular in all four -- rank at most :math:`n-1`, and
catastrophically noisy well before that. Inverting it, or trusting its small eigenvalues, is
meaningless.

The factorization
-----------------
.. math:: \Sigma_c \approx W_c W_c^\top + D_c

with :math:`W_c \in \mathbb{R}^{G \times r}` and :math:`D_c` diagonal and positive. The
low-rank term carries the correlated structure -- co-regulated programs, which is the part
CIPHER shows matters -- and the diagonal absorbs per-gene residual variance.

:math:`D_c` is set so the **diagonal is reproduced exactly**:

.. math:: D_c = \mathrm{diag}(\hat\Sigma_c) - \mathrm{diag}(W_c W_c^\top)

This is deliberate, not incidental. CIPHER's headline ablation zeroes the off-diagonals *while
retaining per-gene variances* and reports an 11-fold degradation. Reproducing that experiment
requires an estimator whose variances are right by construction, so that the ablation isolates
correlation structure and nothing else. An estimator that got variances wrong would confound
the two.

Everything is kept factored. The dense matrix is 176 MB in float32 and is never needed:
:meth:`LowRankCovariance.matvec` applies :math:`\Sigma u` in :math:`O(Gr)`, and
:meth:`log_likelihood` uses the Woodbury identity to avoid forming or inverting it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
	"LowRankCovariance",
	"fit_low_rank",
	"load_controls",
	"pool_covariances",
	"randomized_svd",
	"shrink_toward",
]

#: Floor on diagonal entries. Guards the Woodbury solve against a gene with zero residual
#: variance -- for example one that is constant across a context's control cells.
MIN_VARIANCE = 1e-6


def load_controls(path: Path) -> tuple[np.ndarray, np.ndarray]:
	"""Load a cached control matrix and its gene-present mask."""
	with np.load(path, allow_pickle=True) as handle:
		return handle["matrix"], handle["present"]


def randomized_svd(
	matrix: np.ndarray,
	rank: int,
	n_oversamples: int = 10,
	n_iter: int = 7,
	seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
	"""Top-``rank`` singular values and right singular vectors of ``matrix`` (Halko et al.).

	Returns ``(s, Vt)`` with ``s`` of length ``rank`` and ``Vt`` of shape ``(rank, n_cols)``.

	A dense SVD of a 12,013 x 6,642 matrix is wasteful when only the leading few hundred
	directions are wanted. The power iterations matter here specifically: single-cell spectra
	decay slowly, so without them the trailing requested components are badly mixed. ``n_iter``
	is defaulted high for that reason, and each iteration is re-orthonormalized to stop the
	basis collapsing onto the top eigenvector in float32.
	"""
	n_rows, n_cols = matrix.shape
	size = min(rank + n_oversamples, min(n_rows, n_cols))
	if size < rank:
		raise ValueError(f"rank {rank} exceeds matrix dimensions {matrix.shape}")

	rng = np.random.default_rng(seed)
	projection = rng.standard_normal((n_cols, size)).astype(np.float64)
	basis, _ = np.linalg.qr(matrix @ projection)
	for _ in range(n_iter):
		basis, _ = np.linalg.qr(matrix.T @ basis)
		basis, _ = np.linalg.qr(matrix @ basis)

	small = basis.T @ matrix
	_, singular, right = np.linalg.svd(small, full_matrices=False)
	return singular[:rank], right[:rank]


@dataclass
class LowRankCovariance:
	r"""A factored estimate :math:`\Sigma = W W^\top + \mathrm{diag}(d)`."""

	factors: np.ndarray  # (n_genes, rank)
	diagonal: np.ndarray  # (n_genes,)
	mean: np.ndarray  # (n_genes,)
	n_cells: int
	context: str = ""

	def __post_init__(self) -> None:
		n_genes, _ = self.factors.shape
		if self.diagonal.shape != (n_genes,) or self.mean.shape != (n_genes,):
			raise ValueError(
				f"shape mismatch: factors {self.factors.shape}, "
				f"diagonal {self.diagonal.shape}, mean {self.mean.shape}"
			)
		if np.any(self.diagonal <= 0):
			raise ValueError("diagonal must be strictly positive for the Woodbury solve")

	@property
	def n_genes(self) -> int:
		return int(self.factors.shape[0])

	@property
	def rank(self) -> int:
		return int(self.factors.shape[1])

	def matvec(self, u: np.ndarray) -> np.ndarray:
		r"""Apply :math:`\Sigma u` in :math:`O(Gr)`, never forming the dense matrix.

		This is the linear-response operator: for a perturbation vector ``u``, the predicted
		transcriptome shift is ``Sigma @ u``.
		"""
		u = np.asarray(u, dtype=np.float64)
		if u.shape[0] != self.n_genes:
			raise ValueError(f"expected {self.n_genes} genes, got {u.shape[0]}")
		scaled = self.diagonal[:, None] * u if u.ndim == 2 else self.diagonal * u
		return self.factors @ (self.factors.T @ u) + scaled

	def variances(self) -> np.ndarray:
		"""Per-gene variance, i.e. the diagonal of the full estimate."""
		return np.einsum("ij,ij->i", self.factors, self.factors) + self.diagonal

	def to_dense(self) -> np.ndarray:
		"""Materialize the full matrix. 176 MB at G = 6642 -- for tests and small cases only."""
		dense = self.factors @ self.factors.T
		dense[np.diag_indices_from(dense)] += self.diagonal
		return dense

	def log_likelihood(self, cells: np.ndarray) -> float:
		r"""Mean Gaussian log-likelihood of held-out ``cells`` under this estimate.

		Uses Woodbury so nothing of size :math:`G \times G` is ever formed:

		.. math::
			\Sigma^{-1} = D^{-1} - D^{-1} W (I_r + W^\top D^{-1} W)^{-1} W^\top D^{-1}

		.. math::
			\log\det\Sigma = \log\det D + \log\det(I_r + W^\top D^{-1} W)

		This is the rank-selection criterion. Held-out likelihood is the honest way to choose
		:math:`r`: training reconstruction error falls monotonically with rank and would
		always pick the largest, whereas likelihood on unseen cells turns over once the extra
		components start fitting sampling noise.
		"""
		cells = np.asarray(cells, dtype=np.float64)
		centered = cells - self.mean
		inv_d = 1.0 / self.diagonal
		weighted = self.factors * inv_d[:, None]  # D^-1 W
		capacitance = np.eye(self.rank) + self.factors.T @ weighted
		chol = np.linalg.cholesky(capacitance)

		quad_diag = np.einsum("ng,g,ng->n", centered, inv_d, centered)
		projected = centered @ weighted  # (n, r)
		solved = np.linalg.solve(chol, projected.T)  # (r, n)
		quad = quad_diag - np.einsum("rn,rn->n", solved, solved)

		logdet = np.sum(np.log(self.diagonal)) + 2.0 * np.sum(np.log(np.diag(chol)))
		n_genes = self.n_genes
		return float(np.mean(-0.5 * (quad + logdet + n_genes * np.log(2.0 * np.pi))))

	def truncate(self, rank: int) -> LowRankCovariance:
		"""Drop to the leading ``rank`` factors, re-deriving the diagonal to preserve variances.

		Makes a rank sweep cost one SVD per context rather than one per rank: the leading
		components of a rank-R fit *are* the rank-r fit for any r <= R. The diagonal must be
		recomputed, since discarded factors return their variance to the residual.
		"""
		if not 0 <= rank <= self.rank:
			raise ValueError(f"rank must be in [0, {self.rank}], got {rank}")
		total = self.variances()
		factors = self.factors[:, :rank]
		explained = np.einsum("ij,ij->i", factors, factors)
		return LowRankCovariance(
			factors=factors,
			diagonal=np.maximum(total - explained, MIN_VARIANCE),
			mean=self.mean,
			n_cells=self.n_cells,
			context=self.context,
		)

	def with_diagonal_only(self) -> LowRankCovariance:
		r"""CIPHER's ablation: drop all off-diagonal structure, **keep per-gene variances**.

		Returns an estimate with zero rank whose diagonal equals this one's full variances. The
		point of the ablation is that it changes only the correlations -- so if prediction
		collapses, correlation structure is what carried the signal.
		"""
		return LowRankCovariance(
			factors=np.zeros((self.n_genes, 0)),
			diagonal=self.variances(),
			mean=self.mean,
			n_cells=self.n_cells,
			context=f"{self.context}:diag",
		)


def fit_low_rank(
	cells: np.ndarray,
	rank: int,
	context: str = "",
	seed: int = 0,
) -> LowRankCovariance:
	"""Estimate a rank-``rank`` plus diagonal covariance from ``cells`` of shape (n, G)."""
	cells = np.asarray(cells, dtype=np.float64)
	n_cells, n_genes = cells.shape
	if n_cells < 2:
		raise ValueError(f"need at least 2 cells, got {n_cells}")
	max_rank = min(n_cells - 1, n_genes)
	if rank > max_rank:
		raise ValueError(
			f"rank {rank} exceeds the rank of the data ({max_rank} for {n_cells} cells); "
			"the extra components would be pure noise"
		)

	mean = cells.mean(axis=0)
	centered = cells - mean
	total_variance = np.einsum("ng,ng->g", centered, centered) / (n_cells - 1)

	if rank == 0:
		factors = np.zeros((n_genes, 0))
	else:
		singular, right = randomized_svd(centered, rank, seed=seed)
		# Columns of W are the principal directions scaled by their standard deviation, so
		# that W W^T is exactly the rank-r truncation of the empirical covariance.
		scale = singular / np.sqrt(n_cells - 1)
		factors = (right * scale[:, None]).T

	explained = np.einsum("ij,ij->i", factors, factors)
	# Residual variance. The clip is defensive: the truncation is PSD so this is non-negative
	# in exact arithmetic, but randomized SVD can overshoot a gene's variance by rounding.
	diagonal = np.maximum(total_variance - explained, MIN_VARIANCE)

	logger.info(
		"[cov] %s rank=%d cells=%d genes=%d  explained=%.1f%% of total variance",
		context or "?",
		rank,
		n_cells,
		n_genes,
		100.0 * explained.sum() / max(total_variance.sum(), 1e-12),
	)
	return LowRankCovariance(factors, diagonal, mean, n_cells, context)


def pool_covariances(
	estimates: Sequence[LowRankCovariance],
	weights: Sequence[float] | None = None,
	context: str = "pooled",
) -> LowRankCovariance:
	r"""Weighted average :math:`\sum_i w_i \Sigma_i`, used to build an ontology parent node.

	Averaging the *estimates* rather than pooling the underlying cells is deliberate. Cells
	from different contexts have different mean expression, so concatenating them would fold
	those between-context mean differences into the covariance and manufacture correlation
	structure that exists in no single cell line. Averaging second moments about each
	context's own mean keeps the parent an average of *wiring*, not an artefact of mixing.

	Weights default to uniform, and are normalized to sum to one.
	"""
	if not estimates:
		raise ValueError("need at least one estimate to pool")
	n_genes = estimates[0].n_genes
	if any(e.n_genes != n_genes for e in estimates):
		raise ValueError("all estimates must share a gene axis")

	if weights is None:
		weights = [1.0] * len(estimates)
	if len(weights) != len(estimates):
		raise ValueError(f"got {len(weights)} weights for {len(estimates)} estimates")
	if any(w < 0 for w in weights):
		raise ValueError("weights must be non-negative")
	total = float(sum(weights))
	if total <= 0:
		raise ValueError("weights must sum to a positive value")
	normalized = [w / total for w in weights]

	factors = np.hstack(
		[e.factors * np.sqrt(w) for e, w in zip(estimates, normalized, strict=True)]
	)
	diagonal = sum(w * e.diagonal for e, w in zip(estimates, normalized, strict=True))
	mean = sum(w * e.mean for e, w in zip(estimates, normalized, strict=True))
	return LowRankCovariance(
		factors=factors,
		diagonal=np.maximum(diagonal, MIN_VARIANCE),
		mean=mean,
		n_cells=sum(e.n_cells for e in estimates),
		context=context,
	)


def shrink_toward(
	child: LowRankCovariance,
	parent: LowRankCovariance,
	weight: float,
) -> LowRankCovariance:
	r"""Hierarchical shrinkage :math:`\lambda \Sigma_{child} + (1-\lambda) \Sigma_{parent}`.

	``weight`` is :math:`\lambda`: 1.0 trusts the child entirely, 0.0 defers to the parent.
	The result stays factored -- a convex combination of two low-rank-plus-diagonal estimates
	is itself low-rank-plus-diagonal, with the factors concatenated and rescaled, so the rank
	is the sum of the inputs'.
	"""
	if not 0.0 <= weight <= 1.0:
		raise ValueError(f"weight must be in [0, 1], got {weight}")
	if child.n_genes != parent.n_genes:
		raise ValueError(f"gene axis mismatch: {child.n_genes} vs {parent.n_genes}")

	factors = np.hstack(
		[
			child.factors * np.sqrt(weight),
			parent.factors * np.sqrt(1.0 - weight),
		]
	)
	diagonal = weight * child.diagonal + (1.0 - weight) * parent.diagonal
	return LowRankCovariance(
		factors=factors,
		diagonal=np.maximum(diagonal, MIN_VARIANCE),
		mean=weight * child.mean + (1.0 - weight) * parent.mean,
		n_cells=child.n_cells,
		context=f"{child.context}<-{parent.context}@{weight:.2f}",
	)
