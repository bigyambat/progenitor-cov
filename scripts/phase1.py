#!/usr/bin/env python
"""Phase 1 driver: fetch the benchmark, extract control cells, verify both.

Usage::

	python scripts/phase1.py track-a                  # labels, gene axis, folds (762 MB)
	python scripts/phase1.py track-b --context rpe1   # one context's control cells
	python scripts/phase1.py track-b                  # every context with a local screen
	python scripts/phase1.py status                   # what exists so far

Track B needs the raw screen downloaded to ``data/raw/<context>.h5ad`` first; see
``progenitor_cov.data.controls.SOURCES`` for the URLs and the module docstring for why we
download rather than range-read.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

from progenitor_cov.data.artifacts import FOLDS, REGIMES, fetch_preprocessed, fetch_splits
from progenitor_cov.data.benchmark import Benchmark
from progenitor_cov.data.controls import (
	SOURCES,
	extract_controls,
	save_controls,
	validate_against_ctrl_means,
)

logger = logging.getLogger("phase1")

DATA = Path("data")
RAW = DATA / "raw"
CONTROLS = DATA / "controls"

#: Agreement with PIE's published ctrl_means below which we refuse to persist an extraction.
#: Observed on a correct run: pearson 1.00000000, max|d| 5.1e-05 (float32 rounding).
GATE_MIN_PEARSON = 0.9999999
GATE_MAX_ABS_DIFF = 1e-3


def _benchmark() -> Benchmark:
	return Benchmark(DATA / "pie_preprocessed")


def track_a(args: argparse.Namespace) -> int:
	"""Fetch and verify labels, gene axis and folds."""
	logger.info("fetching preprocessed labels ...")
	fetch_preprocessed(DATA)
	logger.info("fetching fold definitions ...")
	fetch_splits(DATA, regimes=REGIMES)

	bench = _benchmark()
	print(bench)
	if bench.n_genes != 6642:
		print(f"FAIL: expected 6642 genes, got {bench.n_genes}", file=sys.stderr)
		return 1

	sizes = []
	for fold in bench.folds(DATA / "pie_splits", "unseen_ctx"):
		print(
			f"  {fold.held_out:7s} train={fold.train.size:5d} "
			f"val={fold.val.size:4d} test={fold.test.size:4d}"
		)
		sizes.append(fold.test.size)
	lo, hi = min(sizes), max(sizes)
	ok = lo >= 867 and hi <= 983
	print(f"\nunseen-ctx test sizes {lo}-{hi} (paper states 867-983): {'OK' if ok else 'MISMATCH'}")
	return 0 if ok else 1


def track_b(args: argparse.Namespace) -> int:
	"""Extract control cells for one or every context, gated on PIE's ctrl_means."""
	bench = _benchmark()
	wanted = [args.context] if args.context else list(SOURCES)
	failures = 0

	for name in wanted:
		raw = RAW / f"{name}.h5ad"
		if not raw.exists():
			logger.warning("%s: %s not found, skipping (download it first)", name, raw)
			continue
		out = CONTROLS / f"{name}.npz"
		if out.exists() and not args.overwrite:
			logger.info("%s: %s exists, skipping (use --overwrite)", name, out)
			continue

		start = time.time()
		result = extract_controls(SOURCES[name], bench.genes, local_path=raw)
		ctx_id = bench.meta["context_to_id"][name]
		report = validate_against_ctrl_means(
			result["matrix"], result["present"], bench.ctrl_means[ctx_id]
		)
		passed = (
			report["pearson"] >= GATE_MIN_PEARSON and report["max_abs_diff"] <= GATE_MAX_ABS_DIFF
		)
		print(
			f"{name:7s} cells={result['n_control_cells']:6d} "
			f"genes={int(result['present'].sum())}/{bench.n_genes} "
			f"{time.time() - start:.0f}s"
		)
		print(
			f"        GATE pearson={report['pearson']:.8f} "
			f"max|d|={report['max_abs_diff']:.2e} -> {'PASS' if passed else 'FAIL'}"
		)
		if not passed:
			failures += 1
			print(f"        refusing to save {name}: extraction does not match ctrl_means")
			continue
		path = save_controls(result, out)
		print(f"        saved {path} ({path.stat().st_size / 1e6:.0f} MB)")

	return 1 if failures else 0


def status(args: argparse.Namespace) -> int:
	"""Report which artifacts exist."""
	pre = DATA / "pie_preprocessed" / "meta.json"
	print(f"track A  labels   : {'present' if pre.exists() else 'MISSING'}")
	splits = DATA / "pie_splits"
	n_splits = len(list(splits.rglob("*.json"))) if splits.exists() else 0
	print(f"track A  splits   : {n_splits} files (expect {len(REGIMES) * len(FOLDS) * 3})")
	print("track B  controls :")
	for name in SOURCES:
		raw = RAW / f"{name}.h5ad"
		out = CONTROLS / f"{name}.npz"
		raw_s = f"{raw.stat().st_size / 1e9:.1f} GB" if raw.exists() else "-"
		if out.exists():
			with np.load(out) as handle:
				cells = int(handle["n_control_cells"])
			done = f"{cells} cells, {out.stat().st_size / 1e6:.0f} MB"
		else:
			done = "MISSING"
		print(f"  {name:8s} raw={raw_s:>8s}  extracted={done}")
	return 0


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("-v", "--verbose", action="store_true")
	sub = parser.add_subparsers(dest="command", required=True)

	sub.add_parser("track-a", help="fetch and verify labels, gene axis and folds")

	b = sub.add_parser("track-b", help="extract control cells")
	b.add_argument("--context", choices=sorted(SOURCES), help="default: every available")
	b.add_argument("--overwrite", action="store_true")

	sub.add_parser("status", help="report which artifacts exist")

	args = parser.parse_args()
	logging.basicConfig(
		level=logging.DEBUG if args.verbose else logging.INFO,
		format="%(message)s",
	)
	return {"track-a": track_a, "track-b": track_b, "status": status}[args.command](args)


if __name__ == "__main__":
	raise SystemExit(main())
