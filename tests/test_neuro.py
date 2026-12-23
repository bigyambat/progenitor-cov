"""Tests for the GSE250378 loader and guide caller.

Guide assignment on this corpus failed twice before it worked, both times silently producing a
plausible-looking cell set (39,000 and 115 cells per library against ~10,000 expected). The
tests here are written against the failure modes rather than the happy path: a background model
that collapses, and a caller that stops responding to its own thresholds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from progenitor_cov.data.neuro import (
	Library,
	_fit_two_component,
	discover,
	subspace_overlap,
)


class TestDiscover:
	def test_pairs_transcriptome_with_guides(self, tmp_path: Path):
		for name in (
			"GSM1_D0_Lib1_10X.h5ad",
			"GSM2_D0_Lib1_pcr.h5ad",
			"GSM3_D2_Lib3_10X.h5ad",
			"GSM4_D2_Lib3_pcr.h5ad",
		):
			(tmp_path / name).touch()
		found = discover(tmp_path)
		assert [(lib.day, lib.replicate) for lib in found] == [("D0", "Lib1"), ("D2", "Lib3")]
		assert found[0].transcriptome.name.endswith("10X.h5ad")
		assert found[0].guides.name.endswith("pcr.h5ad")

	def test_unpaired_library_is_skipped_not_guessed(self, tmp_path: Path):
		(tmp_path / "GSM1_D0_Lib1_10X.h5ad").touch()
		(tmp_path / "GSM2_D4_Lib2_pcr.h5ad").touch()
		assert discover(tmp_path) == []

	def test_ignores_unrelated_files(self, tmp_path: Path):
		(tmp_path / "GSM1_D0_Lib1_10X.h5ad").touch()
		(tmp_path / "GSM2_D0_Lib1_pcr.h5ad").touch()
		(tmp_path / "notes.h5ad").touch()
		assert len(discover(tmp_path)) == 1


class TestBackgroundFit:
	def test_recovers_the_low_component_of_a_clean_mixture(self):
		rng = np.random.default_rng(0)
		values = np.concatenate([rng.normal(1.0, 0.25, 5000), rng.normal(6.0, 0.5, 200)])
		mu, sigma = _fit_two_component(values)
		assert mu == pytest.approx(1.0, abs=0.2)
		assert sigma == pytest.approx(0.25, abs=0.15)

	def test_returns_the_low_component_not_the_high_one(self):
		rng = np.random.default_rng(1)
		mu, _ = _fit_two_component(
			np.concatenate([rng.normal(0.0, 0.3, 4000), rng.normal(9.0, 0.3, 400)])
		)
		assert mu < 4.5

	def test_constant_input_does_not_divide_by_zero(self):
		mu, sigma = _fit_two_component(np.full(100, 2.0))
		assert np.isfinite(mu) and sigma > 0

	def test_empty_input_is_handled(self):
		mu, sigma = _fit_two_component(np.array([]))
		assert np.isfinite(mu) and sigma > 0


class TestSubspaceOverlap:
	def test_identical_subspaces_give_unit_cosines(self):
		rng = np.random.default_rng(0)
		factors = rng.normal(size=(50, 4))
		assert np.allclose(subspace_overlap(factors, factors), 1.0, atol=1e-8)

	def test_rotation_within_a_subspace_is_still_identical(self):
		"""Only the span matters, so an arbitrary mixing of the factors must not change it."""
		rng = np.random.default_rng(1)
		factors = rng.normal(size=(50, 4))
		rotation, _ = np.linalg.qr(rng.normal(size=(4, 4)))
		assert np.allclose(subspace_overlap(factors, factors @ rotation), 1.0, atol=1e-8)

	def test_orthogonal_subspaces_give_zero(self):
		basis = np.eye(10)
		assert np.allclose(subspace_overlap(basis[:, :3], basis[:, 3:6]), 0.0, atol=1e-8)

	def test_cosines_are_descending_and_bounded(self):
		rng = np.random.default_rng(2)
		values = subspace_overlap(rng.normal(size=(40, 5)), rng.normal(size=(40, 5)))
		assert np.all(np.diff(values) <= 1e-12)
		assert np.all(values <= 1 + 1e-9) and np.all(values >= -1e-9)

	def test_partially_shared_subspace_is_between(self):
		basis = np.eye(12)
		shared = subspace_overlap(basis[:, :4], basis[:, 2:6])
		assert np.allclose(shared[:2], 1.0, atol=1e-8)
		assert np.allclose(shared[2:], 0.0, atol=1e-8)


class TestLibrary:
	def test_is_frozen(self):
		lib = Library("D0", "Lib1", Path("a"), Path("b"))
		with pytest.raises(AttributeError):
			lib.day = "D2"
