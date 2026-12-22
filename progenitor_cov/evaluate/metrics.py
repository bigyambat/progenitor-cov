"""Row-wise metrics for perturbation prediction.

Every metric here is computed **per (context, perturbation) row** and then averaged over rows.
That choice is not cosmetic. Pooling all 5,459 x 6,642 gene scores into one global ranking
would let a model win by learning which *genes* are DE often -- the marginal DE rate per gene
varies enormously -- without ever learning which *perturbation* does what. Row-wise scoring
asks the only question we care about: within this one experiment, can you rank the responding
genes above the quiet ones?

The implementations are plain NumPy so the package needs no scikit-learn or scipy at runtime.
They are pinned against those libraries in ``tests/test_metrics.py``, because a hand-rolled
average precision or a Spearman that mishandles ties is exactly the kind of error that
silently flatters a model.
"""

from __future__ import annotations

import numpy as np

__all__ = [
	"average_precision",
	"average_precision_rows",
	"effect_magnitude_spearman",
	"rankdata",
	"spearman",
	"spearman_rows",
	"summarize",
]


def rankdata(values: np.ndarray) -> np.ndarray:
	"""Ranks of ``values``, with ties assigned their average rank (``scipy.stats.rankdata``).

	Average ranks matter here because baseline predictions are full of ties -- a global-mean
	predictor emits the same vector for every row, and any thresholded score has large tied
	blocks. Assigning ordinal ranks within a tie group would invent an ordering the model
	never expressed and make the correlation look better than it is.
	"""
	values = np.asarray(values)
	order = np.argsort(values, kind="mergesort")
	ordered = values[order]
	n = values.size
	is_new = np.empty(n, dtype=bool)
	is_new[0] = True
	np.not_equal(ordered[1:], ordered[:-1], out=is_new[1:])
	dense = np.cumsum(is_new)
	bounds = np.append(np.flatnonzero(is_new), n)
	averaged = 0.5 * (bounds[dense - 1] + bounds[dense] + 1)
	ranks = np.empty(n, dtype=np.float64)
	ranks[order] = averaged
	return ranks


def average_precision(y_true: np.ndarray, score: np.ndarray) -> float:
	"""Average precision for one row, matching ``sklearn.average_precision_score``.

	Returns NaN when the row has no positives, so callers can drop it rather than score it as
	zero: a row with nothing to find is undefined, not failed.
	"""
	y_true = np.asarray(y_true).astype(bool)
	score = np.asarray(score, dtype=np.float64)
	n_pos = int(y_true.sum())
	if n_pos == 0:
		return float("nan")

	order = np.argsort(-score, kind="mergesort")
	hits = y_true[order]
	ordered = score[order]
	true_positives = np.cumsum(hits)
	seen = np.arange(1, hits.size + 1)

	# Collapse tie groups to their final index. Scores inside a tie group are indistinguishable
	# to the model, so precision/recall may only be read at the end of each group -- otherwise
	# an arbitrary sort order inside the group changes the score.
	last_of_group = np.empty(hits.size, dtype=bool)
	np.not_equal(ordered[1:], ordered[:-1], out=last_of_group[:-1])
	last_of_group[-1] = True

	tp = true_positives[last_of_group]
	precision = tp / seen[last_of_group]
	recall = tp / n_pos
	return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
	"""Spearman rank correlation for one row; NaN when either side is constant."""
	x = np.asarray(x, dtype=np.float64)
	y = np.asarray(y, dtype=np.float64)
	if x.size < 2:
		return float("nan")
	rx = rankdata(x)
	ry = rankdata(y)
	rx -= rx.mean()
	ry -= ry.mean()
	denom = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
	if denom == 0.0:
		return float("nan")
	return float(np.dot(rx, ry) / denom)


def average_precision_rows(y_true: np.ndarray, score: np.ndarray) -> np.ndarray:
	"""Average precision for each row of a ``(n_rows, n_genes)`` pair."""
	_check_shapes(y_true, score)
	return np.array([average_precision(y_true[i], score[i]) for i in range(y_true.shape[0])])


def spearman_rows(x: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
	"""Spearman for each row, optionally restricted per row by a boolean ``mask``.

	``mask`` is how "Spearman LFC over DE genes" is expressed: fold changes on non-responding
	genes are noise around zero, and including them would let a model score well by predicting
	the shape of that noise.
	"""
	_check_shapes(x, y)
	out = np.empty(x.shape[0], dtype=np.float64)
	for i in range(x.shape[0]):
		if mask is None:
			out[i] = spearman(x[i], y[i])
			continue
		keep = mask[i]
		out[i] = spearman(x[i][keep], y[i][keep]) if keep.sum() >= 2 else np.nan
	return out


def effect_magnitude_spearman(truth: np.ndarray, pred: np.ndarray) -> float:
	"""Spearman **across rows** of overall effect magnitude: can you rank perturbations by strength?

	This is a different question from the row-wise metrics above, and it is reported separately
	rather than in place of them. The reason it exists: PIE's published "Spearman effect size"
	is ~0.74 for *every* model, including the prior best -- a spread far too narrow for a
	per-row, per-gene correlation, where our baselines score ~0.22. Scoring the L2 magnitude of
	each row's effect and correlating across rows reproduces the right order of magnitude
	(~0.68 for a perturbation-mean baseline), which suggests this is the published quantity.

	That identification is **inferred from the numbers, not read off a definition**, so treat
	this metric as a best-effort reconstruction of the published column until it can be
	confirmed against ``cell-eval2``. The row-wise metrics are the ones to trust for
	model comparison within this project: they are the ones that ask whether a prediction is
	right about *which genes* respond.
	"""
	_check_shapes(truth, pred)
	return spearman(np.linalg.norm(truth, axis=1), np.linalg.norm(pred, axis=1))


def _check_shapes(a: np.ndarray, b: np.ndarray) -> None:
	if a.shape != b.shape:
		raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
	if a.ndim != 2:
		raise ValueError(f"expected 2-D (rows, genes), got {a.ndim}-D")


def summarize(values: np.ndarray) -> dict[str, float]:
	"""Mean over rows that are defined, plus how many were not.

	The count is reported rather than hidden: a metric averaged over 300 of 983 rows is a
	different claim from one averaged over all of them.
	"""
	values = np.asarray(values, dtype=np.float64)
	finite = np.isfinite(values)
	return {
		"mean": float(values[finite].mean()) if finite.any() else float("nan"),
		"std": float(values[finite].std()) if finite.any() else float("nan"),
		"n": int(finite.sum()),
		"n_undefined": int((~finite).sum()),
	}
