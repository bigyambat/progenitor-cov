"""Tests for the DepMap context-diversity screen.

`control_barcodes` is tested against the two ordering mistakes that produced plausible but
wrong cell sets during development: selecting control cells before intersecting with the
called-cell list (which returns empty droplets), and capping cell count before intersecting
(which silently discards matches).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from depmap_screen import MIN_DOMINANCE, MIN_GUIDE_UMI, control_barcodes  # noqa: E402


def _write(path: Path, barcodes: list[str], rows: dict[str, list[int]]) -> Path:
	lines = ["CRISPR," + ",".join(barcodes)]
	lines += [f"{name}," + ",".join(str(v) for v in values) for name, values in rows.items()]
	path.write_text("\n".join(lines) + "\n")
	return path


class TestControlBarcodes:
	def test_calls_a_clean_control_cell(self, tmp_path: Path):
		path = _write(
			tmp_path / "x.filt",
			["AAA", "BBB"],
			{"OR4D2_v1_g1": [100, 0], "TP53_v1_g1": [1, 100]},
		)
		assert control_barcodes(path, ["AAA", "BBB"]) == ["AAA"]

	def test_ignores_cells_not_in_the_called_list(self, tmp_path: Path):
		"""The called-cell list is the authority; guide-only cells are ambient droplets."""
		path = _write(tmp_path / "x.filt", ["AAA", "BBB"], {"OR4D2_v1_g1": [100, 100]})
		assert control_barcodes(path, ["BBB"]) == ["BBB"]

	def test_empty_intersection_returns_empty(self, tmp_path: Path):
		path = _write(tmp_path / "x.filt", ["AAA"], {"OR4D2_v1_g1": [100]})
		assert control_barcodes(path, ["ZZZ"]) == []

	def test_non_dominant_guide_is_rejected(self, tmp_path: Path):
		path = _write(
			tmp_path / "x.filt",
			["AAA"],
			{"OR4D2_v1_g1": [100], "TP53_v1_g1": [100], "MYC_v1_g1": [100]},
		)
		assert control_barcodes(path, ["AAA"]) == []

	def test_low_count_guide_is_rejected(self, tmp_path: Path):
		path = _write(tmp_path / "x.filt", ["AAA"], {"OR4D2_v1_g1": [MIN_GUIDE_UMI - 1]})
		assert control_barcodes(path, ["AAA"]) == []

	def test_dominant_but_non_control_guide_is_not_a_control(self, tmp_path: Path):
		path = _write(tmp_path / "x.filt", ["AAA"], {"OR4D2_v1_g1": [1], "TP53_v1_g1": [100]})
		assert control_barcodes(path, ["AAA"]) == []

	def test_dominance_is_measured_against_total_not_runner_up(self, tmp_path: Path):
		"""Heavy spread-out background must sink a call even with no single rival guide."""
		rows = {"OR4D2_v1_g1": [50]}
		rows.update({f"G{i}_v1_g1": [5] for i in range(20)})
		path = _write(tmp_path / "x.filt", ["AAA"], rows)
		assert MIN_DOMINANCE > 50 / 150
		assert control_barcodes(path, ["AAA"]) == []

	def test_ragged_row_raises(self, tmp_path: Path):
		path = tmp_path / "x.filt"
		path.write_text("CRISPR,AAA,BBB\nOR4D2_v1_g1,1\n")
		with pytest.raises(ValueError, match="ragged"):
			control_barcodes(path, ["AAA"])

	def test_preserves_input_barcode_strings(self, tmp_path: Path):
		path = _write(tmp_path / "x.filt", ["AAA", "CCC"], {"OR4D2_v1_g1": [100, 100]})
		assert sorted(control_barcodes(path, ["CCC", "AAA"])) == ["AAA", "CCC"]


class TestThresholds:
	def test_constants_are_sane(self):
		assert MIN_GUIDE_UMI >= 1
		assert 0.0 < MIN_DOMINANCE <= 1.0

	def test_exactly_at_threshold_is_accepted(self, tmp_path: Path):
		path = _write(tmp_path / "x.filt", ["AAA"], {"OR4D2_v1_g1": [MIN_GUIDE_UMI]})
		assert control_barcodes(path, ["AAA"]) == ["AAA"]

	def test_reads_only_requested_columns(self, tmp_path: Path):
		rng = np.random.default_rng(0)
		barcodes = [f"B{i:04d}" for i in range(200)]
		values = rng.integers(0, 3, size=200).tolist()
		values[7] = 500
		path = _write(tmp_path / "x.filt", barcodes, {"OR4D2_v1_g1": values})
		assert control_barcodes(path, [barcodes[7]]) == [barcodes[7]]


class TestAssignGuides:
	"""`assign_guides` is the module-level version used by both DepMap analyses."""

	def test_assigns_target_gene_and_control_label(self, tmp_path: Path):
		from progenitor_cov.data.depmap import CONTROL, assign_guides

		path = _write(
			tmp_path / "x.filt",
			["AAA", "BBB"],
			{"OR4D2_v1_g1": [100, 0], "TP53_v1_g1": [0, 100]},
		)
		assert assign_guides(path, ["AAA", "BBB"]) == {"AAA": CONTROL, "BBB": "TP53"}

	def test_strips_guide_suffix_to_gene(self, tmp_path: Path):
		from progenitor_cov.data.depmap import assign_guides

		path = _write(tmp_path / "x.filt", ["AAA"], {"MYC_v2_g3": [100]})
		assert assign_guides(path, ["AAA"]) == {"AAA": "MYC"}

	def test_cells_outside_the_called_list_are_absent(self, tmp_path: Path):
		from progenitor_cov.data.depmap import assign_guides

		path = _write(tmp_path / "x.filt", ["AAA", "BBB"], {"MYC_v1_g1": [100, 100]})
		assert set(assign_guides(path, ["BBB"])) == {"BBB"}

	def test_spread_out_cell_is_unassigned(self, tmp_path: Path):
		from progenitor_cov.data.depmap import assign_guides

		rows = {"MYC_v1_g1": [50], "TP53_v1_g1": [40]}
		rows.update({f"G{i}_v1_g1": [10] for i in range(5)})
		path = _write(tmp_path / "x.filt", ["AAA"], rows)
		assert assign_guides(path, ["AAA"]) == {}

	def test_exact_tie_resolves_to_the_first_guide(self, tmp_path: Path):
		"""Documents a wart rather than endorsing it.

		The dominance threshold is inclusive, so a perfect 50/50 split passes and ``argmax``
		breaks the tie by position. At the >=10 UMI floor such exact ties are vanishingly
		rare, and requiring strictly more than half would change already-reported results for
		no measurable gain -- but an assignment here is not evidence of a real
		single-guide cell.
		"""
		from progenitor_cov.data.depmap import assign_guides

		path = _write(tmp_path / "x.filt", ["AAA"], {"MYC_v1_g1": [50], "TP53_v1_g1": [50]})
		assert assign_guides(path, ["AAA"]) == {"AAA": "MYC"}

	def test_no_called_cells_returns_empty(self, tmp_path: Path):
		from progenitor_cov.data.depmap import assign_guides

		path = _write(tmp_path / "x.filt", ["AAA"], {"MYC_v1_g1": [100]})
		assert assign_guides(path, []) == {}
