"""The cell ontology used for hierarchical covariance shrinkage.

Why this exists
---------------
A covariance matrix over ``G = 6,642`` genes has ~22M free parameters, estimated from
``O(10^4)`` control cells per context. The sample estimate is severely rank-deficient, so each
context borrows strength from its parent node in a lineage tree:

.. math::
	\\Sigma_c = \\lambda_c \\hat{\\Sigma}_c + (1 - \\lambda_c)\\, \\Sigma_{parent(c)}

This is the "progenitor-conditioned" idea stated as an estimator rather than a training
curriculum. The shrinkage weight :func:`shrinkage_weight` grows with the number of control
cells, so a well-sampled context trusts its own estimate and a sparse one leans on its lineage.

Scope limit, stated plainly
---------------------------
This is a *coarse* ontology over immortalized cell lines and stem cell lines grouped by tissue
of origin. It is **not** a differentiation trajectory. The only public CRISPRi perturbation
data with a true progenitor-to-differentiated series is the X-Atlas/Pisces iPSC Multi-Diff
screen, which is unreleased (see PLAN.md §3). Claims made from this tree must be about
lineage-grouped shrinkage, not about development.

In the primary four-context benchmark each parent has exactly two children, so a held-out
context has exactly one sibling to borrow from. That is the weakest useful test of the idea,
and is why the eight-context extension in PLAN.md §7.2 matters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

ROOT = "root"


@dataclass(frozen=True)
class Context:
	"""One cellular context (a cell line) and its position in the tree.

	``cellosaurus`` is intentionally left empty: accessions must be verified against
	Cellosaurus before they appear in a manuscript, and an unverified identifier is worse
	than a missing one.
	"""

	name: str
	parent: str
	description: str
	in_primary: bool = False
	cellosaurus: str = ""


CONTEXTS: dict[str, Context] = {
	# -- hematopoietic ------------------------------------------------------------------
	"k562": Context(
		name="k562",
		parent="hematopoietic",
		description="Chronic myeloid leukemia, erythroleukemic",
		in_primary=True,
	),
	"jurkat": Context(
		name="jurkat",
		parent="hematopoietic",
		description="T-cell acute lymphoblastic leukemia",
		in_primary=True,
	),
	# -- epithelial ---------------------------------------------------------------------
	"rpe1": Context(
		name="rpe1",
		parent="epithelial",
		description="hTERT-immortalized retinal pigment epithelium, non-cancerous",
		in_primary=True,
	),
	"hepg2": Context(
		name="hepg2",
		parent="epithelial",
		description="Hepatocellular carcinoma / hepatoblastoma",
		in_primary=True,
	),
	"hct116": Context(
		name="hct116",
		parent="epithelial",
		description="Colorectal carcinoma",
	),
	"hek293t": Context(
		name="hek293t",
		parent="epithelial",
		description="Embryonic kidney, SV40 large T antigen",
	),
	# -- pluripotent --------------------------------------------------------------------
	"h1": Context(
		name="h1",
		parent="pluripotent",
		description="H1 human embryonic stem cells",
	),
	"kolf2_1j": Context(
		name="kolf2_1j",
		parent="pluripotent",
		description="KOLF2.1J human induced pluripotent stem cells",
	),
}

#: Internal nodes, child -> parent. Every lineage hangs off ``root``.
NODE_PARENTS: dict[str, str] = {
	"hematopoietic": ROOT,
	"epithelial": ROOT,
	"pluripotent": ROOT,
}


def parent_of(name: str) -> str | None:
	"""The parent node of a context or internal node; ``None`` for the root."""
	if name == ROOT:
		return None
	if name in CONTEXTS:
		return CONTEXTS[name].parent
	if name in NODE_PARENTS:
		return NODE_PARENTS[name]
	raise KeyError(f"unknown ontology node {name!r}")


def path_to_root(name: str) -> list[str]:
	"""``[name, parent, ..., root]``. Used to walk shrinkage targets upward."""
	path = [name]
	current: str | None = name
	while (current := parent_of(current)) is not None:
		path.append(current)
	return path


def children_of(node: str, *, primary_only: bool = False) -> list[str]:
	"""Context names directly under ``node``, sorted."""
	names = [
		c.name for c in CONTEXTS.values() if c.parent == node and (c.in_primary or not primary_only)
	]
	return sorted(names)


def siblings_of(name: str, *, primary_only: bool = False) -> list[str]:
	"""Contexts sharing a parent with ``name``, excluding it.

	These are the contexts a held-out context can borrow covariance structure from without
	using any of its own perturbation responses.
	"""
	return [n for n in children_of(parent_of(name) or ROOT, primary_only=primary_only) if n != name]


def primary_contexts() -> list[str]:
	"""The four Replogle-Nadig cell lines."""
	return sorted(c.name for c in CONTEXTS.values() if c.in_primary)


def shrinkage_weight(n_cells: int, n_genes: int, *, kappa: float = 1.0) -> float:
	"""Weight :math:`\\lambda_c \\in (0, 1)` placed on a context's own covariance estimate.

	Uses the ratio of cells to genes, the quantity that actually governs how badly a sample
	covariance is conditioned:

	.. math::
		\\lambda = \\frac{n / p}{\\kappa + n / p}

	With ``n == kappa * p`` the weight is 0.5. Larger ``kappa`` shrinks harder toward the
	parent. This is a deliberately simple default; PLAN.md ablation A3 compares it against a
	cross-validated weight, and against no hierarchy at all.
	"""
	if n_cells < 0:
		raise ValueError(f"n_cells must be non-negative, got {n_cells}")
	if n_genes <= 0:
		raise ValueError(f"n_genes must be positive, got {n_genes}")
	if kappa <= 0:
		raise ValueError(f"kappa must be positive, got {kappa}")
	ratio = n_cells / n_genes
	return float(ratio / (kappa + ratio))


@dataclass
class OntologyView:
	"""The tree restricted to an available set of contexts.

	Restricting matters because a held-out context's parent must be pooled from *training*
	contexts only. Constructing a view over the training contexts makes that structural
	rather than something a caller has to remember.
	"""

	available: frozenset[str]
	_by_parent: dict[str, list[str]] = field(default_factory=dict, init=False)

	def __post_init__(self) -> None:
		unknown = sorted(self.available - set(CONTEXTS))
		if unknown:
			raise KeyError(f"unknown contexts: {unknown}")
		grouped: dict[str, list[str]] = {}
		for name in sorted(self.available):
			grouped.setdefault(CONTEXTS[name].parent, []).append(name)
		self._by_parent = grouped

	def pool_members(self, name: str) -> list[str]:
		"""Available contexts whose covariance forms the shrinkage target for ``name``.

		Prefers siblings under the same parent; falls back to every available context when
		the lineage has no other member, which is the honest behaviour for a lineage of one.
		"""
		parent = CONTEXTS[name].parent if name in CONTEXTS else ROOT
		members = [n for n in self._by_parent.get(parent, []) if n != name]
		if members:
			return members
		return sorted(n for n in self.available if n != name)

	def is_lineage_isolated(self, name: str) -> bool:
		"""True when ``name`` has no available sibling, so pooling falls back to the root."""
		parent = CONTEXTS[name].parent if name in CONTEXTS else ROOT
		return not [n for n in self._by_parent.get(parent, []) if n != name]
