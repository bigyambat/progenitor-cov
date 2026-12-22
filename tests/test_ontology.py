"""Tests for the cell-ontology tree and shrinkage weights.

The tree is small enough to eyeball, so these tests target the invariants that the model code
will silently depend on: every context reaches the root, the shrinkage weight is a well-behaved
fraction, and `OntologyView` really does hide a held-out context's lineage (the leave-one-
context-out protocol is worthless if a sibling leaks the answer).
"""

from __future__ import annotations

import pytest

from progenitor_cov.ontology import (
	CONTEXTS,
	ROOT,
	OntologyView,
	children_of,
	parent_of,
	path_to_root,
	primary_contexts,
	shrinkage_weight,
	siblings_of,
)


class TestTree:
	def test_every_context_reaches_the_root(self):
		for name in CONTEXTS:
			path = path_to_root(name)
			assert path[0] == name
			assert path[-1] == ROOT

	def test_no_cycles(self):
		for name in CONTEXTS:
			path = path_to_root(name)
			assert len(path) == len(set(path)), f"{name} has a cycle: {path}"

	def test_root_has_no_parent(self):
		assert parent_of(ROOT) is None

	def test_parent_child_consistency(self):
		for name in CONTEXTS:
			for child in children_of(name):
				assert parent_of(child) == name

	def test_unknown_context_raises(self):
		with pytest.raises(KeyError):
			parent_of("not_a_cell_line")

	def test_primary_contexts_are_the_four_benchmark_lines(self):
		assert set(primary_contexts()) == {"k562", "rpe1", "hepg2", "jurkat"}

	def test_benchmark_lines_span_more_than_one_lineage(self):
		"""If all four sat in one lineage, pooling could never be tested."""
		lineages = {path_to_root(c)[-2] for c in primary_contexts()}
		assert len(lineages) > 1, f"all benchmark lines share lineage {lineages}"

	def test_siblings_exclude_self(self):
		for name in CONTEXTS:
			assert name not in siblings_of(name)


class TestShrinkageWeight:
	def test_bounded_between_zero_and_one(self):
		for n_cells in (0, 1, 10, 1_000, 100_000, 10_000_000):
			w = shrinkage_weight(n_cells, n_genes=6642)
			assert 0.0 <= w <= 1.0

	def test_zero_cells_defers_entirely_to_the_parent(self):
		assert shrinkage_weight(0, n_genes=6642) == 0.0

	def test_monotone_in_sample_size(self):
		weights = [shrinkage_weight(n, n_genes=6642) for n in (10, 100, 1_000, 10_000, 100_000)]
		assert weights == sorted(weights)

	def test_approaches_one_with_abundant_cells(self):
		assert shrinkage_weight(10_000_000, n_genes=6642) > 0.99

	def test_more_genes_means_more_shrinkage(self):
		"""Same cells, higher dimension -> noisier covariance -> lean harder on the parent."""
		assert shrinkage_weight(5_000, n_genes=20_000) < shrinkage_weight(5_000, n_genes=2_000)


def _loco_view(held_out: str) -> OntologyView:
	"""The view a leave-one-context-out fold sees: every primary context except the held-out one."""
	return OntologyView(frozenset(c for c in primary_contexts() if c != held_out))


class TestOntologyView:
	def test_rejects_unknown_contexts(self):
		with pytest.raises(KeyError):
			OntologyView(frozenset({"not_a_cell_line"}))

	def test_held_out_context_never_pools_itself(self):
		"""The core LOCO guarantee: rpe1's shrinkage target cannot contain rpe1."""
		for held_out in primary_contexts():
			view = _loco_view(held_out)
			assert held_out not in view.pool_members(held_out)

	def test_pool_is_drawn_only_from_available_contexts(self):
		for held_out in primary_contexts():
			view = _loco_view(held_out)
			assert set(view.pool_members(held_out)) <= view.available

	def test_prefers_siblings_over_the_whole_tree(self):
		"""rpe1 and hepg2 are both epithelial, so rpe1 should pool to hepg2 alone."""
		view = _loco_view("rpe1")
		assert view.pool_members("rpe1") == ["hepg2"]
		assert not view.is_lineage_isolated("rpe1")

	def test_pool_is_never_empty(self):
		"""A fold with no shrinkage target would make the hierarchical term undefined."""
		for held_out in primary_contexts():
			assert _loco_view(held_out).pool_members(held_out)

	def test_isolated_lineage_falls_back_to_every_available_context(self):
		"""With both epithelial lines gone, rpe1 has no sibling and must pool across lineages."""
		view = OntologyView(frozenset({"k562", "jurkat"}))
		assert view.is_lineage_isolated("rpe1")
		assert view.pool_members("rpe1") == ["jurkat", "k562"]

	def test_full_view_pools_hematopoietic_siblings(self):
		view = OntologyView(frozenset(primary_contexts()))
		assert view.pool_members("k562") == ["jurkat"]
		assert view.pool_members("jurkat") == ["k562"]
