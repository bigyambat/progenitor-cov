"""Tests for control-cell extraction.

These cover the two defects that actually cost time during Phase 1:

1. ``_read_rows`` must return exactly the requested rows in order. The chunk-aligned
   implementation is subtle enough that an off-by-one in the ``searchsorted`` bounds would
   silently return the wrong *cells* while still producing a plausible matrix.
2. Normalization is subset-then-normalize. A test pins the per-cell denominator to the
   benchmark axis so nobody "fixes" the order back.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from progenitor_cov.data.controls import (
	_block_rows,
	_make_unique,
	_read_rows,
	normalize_cp10k_log1p,
)


@pytest.fixture
def chunked_file(tmp_path):
	"""Chunked the pathological way the real screens are: many genes per row, few per chunk."""
	rng = np.random.default_rng(0)
	data = rng.integers(0, 50, size=(500, 120)).astype(np.float32)
	path = tmp_path / "x.h5"
	with h5py.File(path, "w") as handle:
		handle.create_dataset("X", data=data, chunks=(37, 11), compression="gzip")
	return path, data


class TestReadRows:
	def test_returns_requested_rows_in_order(self, chunked_file):
		path, data = chunked_file
		rows = np.array([0, 1, 5, 36, 37, 38, 199, 400, 499], dtype=np.int64)
		with h5py.File(path, "r") as handle:
			out = _read_rows(handle["X"], rows)
		np.testing.assert_array_equal(out, data[rows])

	def test_single_row(self, chunked_file):
		path, data = chunked_file
		with h5py.File(path, "r") as handle:
			out = _read_rows(handle["X"], np.array([250], dtype=np.int64))
		np.testing.assert_array_equal(out, data[[250]])

	def test_all_rows(self, chunked_file):
		path, data = chunked_file
		rows = np.arange(data.shape[0], dtype=np.int64)
		with h5py.File(path, "r") as handle:
			out = _read_rows(handle["X"], rows)
		np.testing.assert_array_equal(out, data)

	def test_matches_naive_fancy_indexing(self, chunked_file):
		"""Cross-check against the slow path we replaced, on a scattered selection."""
		path, data = chunked_file
		rng = np.random.default_rng(1)
		rows = np.sort(rng.choice(data.shape[0], size=60, replace=False)).astype(np.int64)
		with h5py.File(path, "r") as handle:
			fast = _read_rows(handle["X"], rows)
			naive = np.stack([handle["X"][int(i), :] for i in rows])
		np.testing.assert_array_equal(fast, naive)

	def test_block_rows_is_a_chunk_multiple(self, chunked_file):
		path, _ = chunked_file
		with h5py.File(path, "r") as handle:
			block = _block_rows(handle["X"])
		assert block % 37 == 0
		assert block >= 37


class TestMakeUnique:
	"""Must match ``anndata.var_names_make_unique``, which PIE's gene axis was built with."""

	def test_no_duplicates_is_a_no_op(self):
		names = np.array(["A", "B", "C"], dtype=object)
		np.testing.assert_array_equal(_make_unique(names), names)

	def test_first_occurrence_keeps_the_bare_name(self):
		out = _make_unique(np.array(["HSPA14", "X", "HSPA14"], dtype=object))
		np.testing.assert_array_equal(out, ["HSPA14", "X", "HSPA14-1"])

	def test_counts_up_for_further_duplicates(self):
		out = _make_unique(np.array(["A", "A", "A", "A"], dtype=object))
		np.testing.assert_array_equal(out, ["A", "A-1", "A-2", "A-3"])

	def test_skips_names_already_present(self):
		"""If ``A-1`` already exists, the renamed ``A`` must not collide with it."""
		out = _make_unique(np.array(["A", "A-1", "A"], dtype=object))
		assert len(set(out.tolist())) == 3
		np.testing.assert_array_equal(out, ["A", "A-1", "A-2"])

	def test_output_is_always_unique(self):
		rng = np.random.default_rng(3)
		names = np.array(rng.choice(["A", "B", "A-1", "C"], size=40), dtype=object)
		out = _make_unique(names)
		assert len(set(out.tolist())) == len(out)

	def test_order_is_preserved(self):
		names = np.array(["B", "A", "B"], dtype=object)
		out = _make_unique(names)
		assert out[0] == "B" and out[1] == "A"


class TestNormalize:
	def test_cp10k_then_log1p(self):
		counts = np.array([[1.0, 1.0, 2.0], [0.0, 0.0, 10.0]], dtype=np.float32)
		out = normalize_cp10k_log1p(counts.copy())
		expected = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 10_000.0)
		np.testing.assert_allclose(out, expected, rtol=1e-6)

	def test_in_place(self):
		counts = np.array([[1.0, 3.0]], dtype=np.float32)
		out = normalize_cp10k_log1p(counts)
		assert out is counts, (
			"expected in-place normalization; the caller relies on it to save memory"
		)

	def test_empty_cell_does_not_divide_by_zero(self):
		counts = np.zeros((2, 4), dtype=np.float32)
		out = normalize_cp10k_log1p(counts)
		assert np.all(np.isfinite(out))
		assert np.all(out == 0.0)

	def test_denominator_is_the_subset_not_the_source(self):
		"""Pins the ordering finding: totals are summed over the benchmark axis only.

		A cell with counts [10, 90] on the source axis, subset to just the first gene, must
		normalize against a denominator of 10 (-> log1p(10000)), not 100 (-> log1p(1000)).
		Getting this backwards is what produced the -0.128 offset against PIE's ctrl_means.
		"""
		source = np.array([[10.0, 90.0]], dtype=np.float32)
		subset_first = normalize_cp10k_log1p(source[:, [0]].copy())
		normalize_first = normalize_cp10k_log1p(source.copy())[:, [0]]
		np.testing.assert_allclose(subset_first, np.log1p(10_000.0), rtol=1e-6)
		assert not np.allclose(subset_first, normalize_first)
