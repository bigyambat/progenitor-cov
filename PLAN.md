# ProgenitorCov — Technical Plan

**Hierarchically-shrunk, context-conditioned gene covariance for predicting perturbation
responses in unseen cellular contexts.**

Status: plan, pending approval. No code written yet.
Last updated: 2026-12-21

---

## 1. The claim

Every leading perturbation model predicts approximately the *cross-context average* response to a
knockdown. The context-specific component — the entire point of a virtual cell — is missing.

Arc's [Virtual Cell Challenge 2026 wrap-up](https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up)
(2026-11-19), measuring the top ten entries on validation lines:

> Among the genes that respond significantly to a knockdown in a given line, the cosine similarity
> between the predicted responses to a target in different lines ranged from **0.77 to 0.89**,
> compared with **0.55 for the measured responses**... the line-specific component of the response
> that the models did predict was small (**a slope of 0.02 to 0.13**, compared with 1.02 for a
> replicate).

Meanwhile, the current best model for unseen-context generalization,
[PIE](https://doi.org/10.64898/2026.10.02.756297) (Arc, 2026-10), represents a cellular context as:

1. a text embedding of the cell line's Cellosaurus entry, and
2. **the control-cell mean expression per gene** ("Control Mean Evidence ... It is always present").

PIE's own exact-Shapley ablation shows the context channels contribute almost nothing: of the 0.184
AUPRC gain from all five input groups on unseen contexts, Same-pert Evidence and Perturbation
Knowledge Sources account for **0.169**.

**The untried channel is the second moment.**
[CIPHER](https://pmc.ncbi.nlm.nih.gov/articles/PMC12363937/) (2025) showed, via linear response
theory, that baseline gene–gene covariance in unperturbed cells governs transcriptome-wide
perturbation outcomes:

$$\Delta X = \Sigma u$$

and that zeroing the off-diagonals while **retaining per-gene variances** degrades prediction
**11-fold**. Gene–gene correlations also transferred across independent studies of the same cell
type. No perturbation-prediction model conditions on $\Sigma_c$.

### Hypothesis (falsifiable)

> The context-specific residual that SOTA leaves on the table is recoverable from the target
> context's baseline gene–gene covariance, which is measurable without performing a single
> perturbation. Conditioning a prediction head on a hierarchically-shrunk, low-rank estimate of
> $\Sigma_c$ will (a) raise the context-specificity slope $\beta$ materially above the 0.02–0.13
> band, and (b) improve DE-set metrics on held-out contexts.

### Where "lineage" enters

Not as training-data ordering — that framing was wrong. $\Sigma_c$ for $G$ genes has $G(G+1)/2$ free
parameters estimated from $O(10^4)$ control cells: hopelessly rank-deficient. The fix is a
**hierarchical prior over a cell ontology**, where each context shrinks toward its parent node:

$$\Sigma_c = \lambda_c \hat{\Sigma}_c + (1-\lambda_c)\, \Sigma_{\mathrm{parent}(c)}$$

Rare or shallowly-sequenced contexts borrow regulatory wiring from their lineage ancestor. That is
progenitor-conditioned covariance, stated as an estimator rather than a curriculum.

---

## 2. Scope decisions (locked)

| Decision | Choice |
|---|---|
| Deliverable | Methods paper / bioRxiv preprint with a public benchmark table |
| Compute | MacBook + Google Colab Pro ($20/mo) |
| Lineage scope | Coarse cell-line ontology on public data (see §3.3) |
| Architecture | Hybrid: meta-analytic consensus + neural covariance-conditioned correction |
| Primary benchmark | Replogle–Nadig leave-one-cell-line-out, PIE's protocol |

**Honest limitation, stated up front.** The only public CRISPRi perturbation data with a true
progenitor→differentiated trajectory is the X-Atlas/Pisces iPSC Multi-Diff screen (5.1M cells, 10
differentiating cell types). It is **not released** — the HuggingFace repo holds 24.3 kB of README
and license, and the [release-timeline issue](https://github.com/Xaira-Therapeutics/X-Cell/issues/3)
has been open since April 2026 without an answer. What we can build is a three-level ontology over
cell lines. The hierarchical-shrinkage machinery is tested honestly; the developmental-trajectory
claim is not made.

---

## 3. Data

### 3.1 Primary benchmark corpus (Replogle–Nadig)

PIE's reported shape: four cell lines, **611,211 cells**, **6,642 genes**, 1,259–1,273 training
perturbations per fold. This is small enough to work with end-to-end on Colab.

| Source | Contexts | Access | License |
|---|---|---|---|
| Replogle et al. 2022 | K562 (gwps + essential), RPE1 | [Zenodo 13350497](https://zenodo.org/records/13350497) (scPerturb h5ad, 11.5 GB) or [Figshare+ 20029387](https://plus.figshare.com/articles/dataset/_/20029387) (incl. small pseudobulk files) | CC BY 4.0 |
| Nadig et al. 2025 | HepG2, Jurkat | GEO `GSE264667` (408K cells) | open |

Convenience loaders exist in [`pertpy`](https://pertpy.scverse.org/) (`pertpy.data.replogle_2022_*`).

### 3.2 Secondary corpus (8-context extension, §7.2)

| Source | Contexts | Access |
|---|---|---|
| VCC 2025 | H1 hESC (~300K cells) | `gs://arc-institute-virtual-cell-atlas/virtual-cell-challenge/` |
| Nourreddine et al. 2026 | KOLF2.1J iPSC (2.8M cells) | [Figshare+ 27261219](https://plus.figshare.com/articles/dataset/_/27261219), CC BY 4.0. Use the 43.5 GB `KOLF_Strong_Perturbations.h5ad`, not the 176 GB full atlas |
| X-Atlas/Orion | HCT116, HEK293T | public |

**Not usable:** X-Atlas/Pisces (unreleased), Nourreddine raw FASTQs (restricted — KOLF2.1J
Y-chromosome reads require Jackson Labs permission).

### 3.3 The ontology

```
root
├── pluripotent ──── H1 (hESC), KOLF2.1J (iPSC)          [secondary corpus]
├── hematopoietic ── K562 (CML, erythroleukemic), Jurkat (T-ALL)
└── epithelial ───── RPE1 (retinal), HepG2 (hepatocyte), HCT116 (colorectal), HEK293T (kidney)
```

In the primary 4-context benchmark each parent has exactly two children, so leave-one-context-out
leaves each held-out context with exactly one sibling. That is the weakest possible test of
hierarchical shrinkage and is precisely why the 8-context extension matters.

### 3.4 Preprocessing — two tracks

**Revised 2026-12-21.** PIE's source is public at [arcinstitute/pie](https://github.com/arcinstitute/pie),
and it publishes both its preprocessed labels and its exact fold definitions on HuggingFace,
pinned to commit hashes in `configs/experiment/replogle_wdataset.yaml`. We consume those directly
rather than re-deriving them. This makes our numbers *directly* comparable to the published
results instead of approximately comparable, and removes risk R3 entirely.

Re-deriving labels ourselves would mean bit-exactly reproducing CP10k + log1p normalization, a
5-CPM-per-cell gene filter, and a Wilcoxon rank-sum test run through `gpudge` — which is
**CUDA-only with no CPU fallback**. Any drift in any step silently moves every metric.

**Track A — labels, gene axis, folds (done, 762 MB).**

| Artifact | Source |
|---|---|
| Preprocessed labels | `arcinstitute/PIE_replogle_nadig_essential@d4b7b6b` |
| Fold definitions | `arcinstitute/PIE_splits@396ab95` |

Gives `lfc_true` (N,G), `delta_p` (N,G), `fdr` (N,G), `tested` (N,G), `ctrl_means` (C,G),
plus the gene vocabulary and the train/val/test perturbation lists for all 3 regimes × 4 folds.

**Track B — control cells.** The upstream artifact stores only the control **mean** per
context. Covariance needs the cells. This is the one thing we derive ourselves, and it is
exactly the gap the project exists to fill.

- `controls/{context}.npz` — control single-cell matrix, CP10k + log1p, on the benchmark's
  6,642-gene axis. The only single-cell data we keep (~40 MB/context).
- `cov/{context}_r{r}.npz` — $W_c \in \mathbb{R}^{G \times r}$, $d_c \in \mathbb{R}^{G}$.

**Done 2026-12-21.** All four contexts extracted and verified:

| Context | Source | Raw | Control cells | Genes found | Agreement with `ctrl_means` |
|---|---|---|---|---|---|
| k562 | scPerturb Zenodo `ReplogleWeissman2022_K562_essential.h5ad` | 1.5 GB | 10,691 / 310,385 | 6,640 / 6,642 | r = 1.00000000, max \|Δ\| 8.9e−05 |
| rpe1 | scPerturb Zenodo `ReplogleWeissman2022_rpe1.h5ad` | 1.2 GB | 11,485 / 247,914 | 6,640 / 6,642 | r = 1.00000000, max \|Δ\| 5.1e−05 |
| hepg2 | GEO `GSE264667_hepg2_raw_singlecell_01.h5ad` | 5.6 GB | 4,976 / 145,473 | 6,642 / 6,642 | r = 1.00000000, max \|Δ\| 2.4e−07 |
| jurkat | GEO `GSE264667_jurkat_raw_singlecell_01.h5ad` | 9.4 GB | 12,013 / 262,956 | 6,642 / 6,642 | r = 1.00000000, max \|Δ\| 2.4e−07 |

**17 GB of downloads, not the ~3 GB first estimated** — the Nadig screens are raw single-cell.
They reduce to 144 MB of cached controls.

**39,165 control cells over 6,642 genes, and no context has more cells than genes.** HepG2 is
the binding constraint at 4,976 cells: its empirical covariance has rank ≤ 4,975 out of 6,642,
so $\hat\Sigma_c$ is singular in *every* context. This is not a setback — it is the
quantitative case for the method. An unregularized per-context covariance is not even defined
here, which is why Stage 0 is low-rank-plus-diagonal and Stage 1 shrinks toward an ontology
parent. It also sets the scale for $r$: with ~5k cells, $r = 256$ is already generous.

Three findings from implementing this, all recorded because they cost real time:

1. **Range-reading control cells does not work.** It looks like an obvious win (controls are
   ~5% of each screen, every host serves range requests, `X` is dense float32). But these
   files are gzip-chunked at **(969, 69)** — a chunk spans 969 cells but only 69 genes — so
   reading one cell across ~8.7k genes touches ~127 chunks and decompresses ~34 MB. Scattered
   control cells cost more than the whole file. The fix is one chunk-aligned sequential pass:
   RPE1 went from >15 min (killed) to **23 s**.
2. **Normalization is subset-then-normalize, not normalize-then-subset.** Each cell's CP10k
   total is summed over the 6,642 benchmark genes only. Getting this backwards leaves a
   near-constant −0.128 log-space offset (Pearson 0.99984); the correct order reproduces
   PIE's `ctrl_means` at **Pearson 1.00000000, max |Δ| 5.1e−05**.
3. **Gene symbols are not unique, and the benchmark axis encodes the duplicates.** HepG2 has
   two rows named `HSPA14`; PIE's axis carries `HSPA14` *and* `HSPA14-1`, i.e.
   `anndata.var_names_make_unique()`. A plain `{symbol: index}` map keeps the last duplicate
   and never matches the suffixed name, so one gene silently takes the wrong column and
   another goes to zero. Two genes in 6,642 — enough to move max |Δ| to 0.086, and invisible
   without a reference to check against.

The through-line: all three were *silent* corruptions that left a plausible-looking matrix.
The Pearson-vs-`ctrl_means` gate caught every one. It stays in the pipeline as a hard
precondition — `scripts/phase1.py` refuses to persist an extraction that fails it.

**Track B gate:** an extraction is only persisted if its control-cell mean reproduces PIE's
published `ctrl_means` for that context. This checks cell selection, normalization and gene
mapping simultaneously — all three must be right for the means to line up.

---

## 4. Method

A sample is a (context $c$, perturbation $p$) pair. For every measured gene $g$ we predict the DE
call $y_{cpg}$, the log fold change $\ell_{cpg}$, and the pseudobulk delta $\Delta_{cpg}$ — the same
three labels and the same losses as PIE, so the numbers are directly comparable.

### Stage 0 — Context covariance operator

From the control cells of context $c$ (available even for a held-out context), estimate

$$\Sigma_c \approx W_c W_c^\top + D_c, \qquad W_c \in \mathbb{R}^{G \times r},\ r \in \{8..256\}$$

Three issues, each an ablation axis:

1. **Shot noise.** Raw count covariance has a Poisson-inflated diagonal. Correct it
   (subtract estimated per-gene sampling variance) or use analytic Pearson residuals. CIPHER's
   handling is the reference.
2. **Shrinkage.** Ledoit–Wolf toward a scaled identity, probabilistic PCA, or truncated SVD.
3. **Hierarchical pooling.** $\lambda_c$ chosen by cell count (James–Stein style) or by
   cross-validation on held-in contexts. $\Sigma_{\mathrm{parent}}$ is the precision-weighted pool of
   that node's training-context estimates — a held-out context never contributes to its own parent.

### Stage 1 — Consensus transfer (statistical floor)

For each perturbation $p$, a DerSimonian–Laird random-effects meta-analysis across training contexts
that measured $p$, yielding a consensus $\bar{\ell}_{pg}$, its standard error, and the
between-context heterogeneity $\tau^2_{pg}$. This is a stronger version of the `perturbation mean`
baseline and is essentially what Illumina's first-place CellularAI algorithm does.

### Stage 2 — Linear-response propagation (physics floor)

Invert CIPHER in the training contexts to recover a context-independent perturbation force, then
propagate it through the *target* context's wiring:

$$\hat{u}_p = \hat\Sigma^{+}_{\mathrm{train}}\, \bar{\ell}_p \qquad\longrightarrow\qquad
\hat{\ell}^{\mathrm{LR}}_{c,p} = \Sigma_c\, \hat{u}_p$$

With the low-rank form, $\Sigma_c \hat u_p = W_c (W_c^\top \hat u_p) + D_c \hat u_p$ — an
$O(Gr)$ operation, never materializing $\Sigma_c$. This is a parameter-free predictor and the
sharpest test of the physics on its own.

### Stage 3 — ProgenitorCov-Net (the learned correction)

**Per-gene input channels.** The novelty is the first two:

| Channel | Content | New? |
|---|---|---|
| Context wiring | $w_{cg} \in \mathbb{R}^r$ (gene $g$'s loading in $\Sigma_c$), $d_{cg}$, $\mu_{cg}$ | **yes** (PIE has $\mu$ only) |
| Linear response | $(\Sigma_c \hat u_p)_g$ from Stage 2 | **yes** |
| Target wiring | $w_{c,\mathrm{target}(p)} \in \mathbb{R}^r$ — the knocked-down gene's loading *in the test context* | **yes** |
| Consensus | $\bar{\ell}_{pg}$, $\tau^2_{pg}$, SE, $n$ contexts, up/down fractions | = PIE Same-pert |
| Same-context | response stats for other perturbations in $c$ | = PIE Same-context (correctly empty for held-out $c$) |
| Prior knowledge | ESM2, STRING, GO on the target gene | = PIE Knowledge Sources (optional, phase 2) |

**Trunk — attention in the module basis.** Rather than attending over $G = 6{,}642$ gene tokens,
project into the $r$ eigengene modules of $\Sigma_c$, run a small bidirectional transformer over
those $r$ tokens, and decode back to genes via $W_c$. The context's covariance literally *defines*
the token basis, so the architecture is context-conditioned by construction. CIPHER's finding that
genome-wide responses propagate through roughly three dominant modes is the justification that small
$r$ suffices. Cost is $O(r^2)$ attention instead of $O(G^2)$ — this is what makes it a Colab model.

**Heads and losses (mirroring PIE so scores are comparable):**
- DE: two logits, cross-entropy with inverse-class-frequency weighting
- LFC: scalar, Huber ($\kappa=1$) + zero-margin sign hinge, target gene down-weighted
- $\Delta$: two-hot binned cross-entropy over 17 bins (13 when RPE1 is held out)

**Gated residual output.**

$$\hat{\ell}_{c,p} = \bar{\ell}_p + g_\theta(\cdot) \odot \mathrm{Net}_\theta(\cdot)$$

The learned gate lets the model fall back to consensus where evidence is weak — the same
defensive structure the third-place X-team used, and the reason we should not lose to the baseline
we build on.

---

## 5. Evaluation

### 5.1 Primary — Replogle–Nadig LOCO, unseen contexts

Four folds, each holding out one cell line. Metrics via
[`cell-eval2`](https://github.com/ArcInstitute/cell-eval2) (AUPRC, Jaccard, DE direction accuracy,
Spearman LFC, Spearman effect size, Discrimination Score L1).

Published numbers to beat, **unseen contexts** (PIE Fig. 2):

| Model | AUPRC | Spearman LFC | Spearman effect size |
|---|---|---|---|
| PIE, all inputs removed (ablation floor) | 0.238 | — | — |
| Rhaister-O (strongest prior baseline) | 0.344 | 0.591 | **0.741** |
| **PIE (current SOTA)** | **0.424** | **0.664** | 0.734 |
| ProgenitorCov — target | **> 0.45** | **> 0.68** | ≥ 0.74 |

Jointly unseen context *and* perturbation (PIE: AUPRC 0.239, Disc-L1 0.643; context mean: 0.088,
0.502) is reported as a secondary regime.

### 5.2 Headline secondary — the context-specificity slope

This is the paper's money figure and measures the thing the field admits it is missing. After
removing the cross-context mean response, regress predicted on measured:

$$(\hat{\ell}_{c,p} - \bar{\ell}_p) \;\sim\; \beta \,(\ell_{c,p} - \bar{\ell}_p)$$

restricted to genes significantly responding in $c$. Reference points from Arc's own analysis:
**0.02–0.13 for the VCC 2026 top ten; 1.02 for an experimental replicate.** Target: $\beta > 0.3$.
Also report cross-line cosine similarity of predicted responses against the 0.55 measured / 0.91–0.95
replicate anchors.

### 5.2b Harness validation — measured 2026-12-21

Baselines fitted strictly on each fold's training rows, scored on `unseen_ctx` (3,712 test
rows over four folds):

| Model | AUPRC | ρ LFC | ρ n-sig | ρ effect (per-row) |
|---|---|---|---|---|
| `global_mean` | 0.2349 | 0.3504 | — (undefined) | 0.2161 |
| `pert_mean` | 0.2533 | 0.5865 | 0.7021 | 0.2234 |
| `context_shift` | 0.2533 | 0.4895 | 0.7021 | 0.2234 |
| *PIE, all inputs removed* \* | *0.238* | | | |
| *Rhaister-O* \* | *0.344* | *0.591* | *0.741* | |
| *PIE (SOTA)* \* | *0.424* | *0.664* | *0.734* | |

\* published, same splits and preprocessing, not re-run here.

**Three independent anchors say the harness is correct.** `global_mean` scores 0.2349 against
PIE's published all-inputs-removed floor of 0.238 — the right comparison, because a model with
every informative input ablated *is* a global mean. `pert_mean` reaches ρ LFC 0.5865 against
Rhaister-O's 0.591, and ρ n-sig 0.7021 against 0.741/0.734. Three different metrics landing
close to three independently published numbers is not coincidence; AUPRC, both Spearmans and
the fold definitions are all behaving.

Metric definitions were taken from [`cell-eval`](https://github.com/ArcInstitute/cell-eval)
source, not inferred:

- **ρ LFC** = `DESpearmanLFC`: per perturbation, Spearman of log2FC restricted to genes
  significant in the *real* data. This is what our masked row-wise Spearman computes.
- **ρ n-sig** = `DESpearmanSignificant`: *"Spearman correlation on number of significant DE
  genes"* — count significant genes per perturbation, correlate those counts **across
  perturbations**. This is the column published as "Spearman effect size".

**ρ n-sig is nearly uninformative and should not be a headline target.** It asks how
*disruptive* each perturbation is, not which genes move — a far easier question. A
perturbation-mean baseline already scores 0.702 where SOTA scores 0.734, so the whole column
spans ~0.03. Our own per-row, per-gene effect correlation (ρ effect ≈ 0.22) is the honest
measure of whether a model knows *which* genes respond, and is reported alongside it.

Three further consistency checks passed:

- On `unseen_pert` and `unseen_ctx_pert`, `pert_mean` scores *identically* to `global_mean`.
  That must happen — a held-out perturbation has no training row to average — and confirms
  the fold construction and the fallback path.
- `global_mean`'s ρ magnitude is undefined, not zero: it emits one vector for every row, so
  its effect magnitude is constant and the rank correlation genuinely does not exist.
- `context_shift` does not beat `pert_mean` on AUPRC. Adding the target context's control
  *mean* buys nothing. That is the first direct evidence for the project's premise — the
  first moment is already saturated, which is why the second moment is the thing to try.

**Resolved 2026-12-21.** The published "Spearman effect size" column was initially
unreproducible: ~0.74 for every model where our per-row per-gene correlation gave ~0.22. The
suspicion that it aggregated across perturbations was right, but the first guess (L2 magnitude
of the response, 0.683) was the wrong statistic. Reading `cell-eval` source settled it:
`DESpearmanSignificant` correlates the *number of significant genes* across perturbations,
which reproduces 0.7021. The lesson is logged rather than quietly fixed — a metric that merely
lands in the right range is not the same as the right metric.

### 5.3 Baselines we re-run ourselves

Published numbers are not reproducible splits. Re-run in-protocol: context mean, perturbation mean,
meta-analytic consensus (our Stage 1), linear response (our Stage 2), and
[State](https://github.com/ArcInstitute/State) (public weights and code). Report PIE and Rhaister-O
as published numbers with an explicit protocol caveat.

---

## 5.4 Stage 0 results — measured 2026-12-21

### Rank selection answers A4 early, and the plan was wrong

Held-out log-likelihood on a 20% split of each context's control cells (one SVD per context,
truncated — `LowRankCovariance.truncate`):

| Context | Train cells | Best rank | Variance explained |
|---|---|---|---|
| hepg2 | 3,981 | **32** | 12.0% |
| jurkat | 9,610 | **32** | 8.7% |
| k562 | 8,553 | **32** | 7.5% |
| rpe1 | 9,188 | **16** | 9.6% |

Every context turns over at **rank 16–32**, and likelihood degrades sharply beyond it — rank
512 is worse than rank 1. This refutes this document's earlier assumption that "with ~5k
cells, $r = 256$ is already generous"; 256 is well into the over-fitting regime. **Set
$r = 32$.** The sweep is also strikingly insensitive to sample size: jurkat has 2.4× hepg2's
cells and lands on the same rank, which suggests the optimum reflects the spectrum of the
biology rather than the amount of data. A4 is therefore answered before the net exists, which
is the right order.

The low explained variance (7.5–12%) is itself informative: control-cell expression is
dominated by near-independent per-gene variation, and the shared structure the method relies
on is a thin layer on top of it.

### The "reproduce CIPHER's 11× collapse" gate was ill-posed — replaced

That gate cannot be run as written, for a structural reason. CIPHER's ablation zeroes
off-diagonals while keeping variances; but under linear response a *diagonal* $\Sigma$ predicts
**exactly zero** response in every gene except the knockdown target. The ablated model has no
off-target signal at all, so the ratio is degenerate rather than 11×. (Posing it instead as
gene imputation within control cells gives 1.06×, which measures something else entirely and
should not be reported as a CIPHER replication.)

**Replacement gate — linear response against measured responses.** A CRISPRi knockdown of gene
$p$ is $u = -e_p$, so linear response predicts $-\Sigma_c[:, p]$, the covariance column of the
targeted gene. This is directly falsifiable against measured `delta_p` with no fitting at all.
Spearman over genes, excluding the target's own trivially-predicted knockdown:

| Context | Rows | Correct column | Diagonal | **Wrong** column | Ratio |
|---|---|---|---|---|---|
| hepg2 | 1,253 | 0.0918 | 0.0 | 0.0177 | 5.20× |
| jurkat | 1,439 | 0.0853 | 0.0 | 0.0356 | 2.40× |
| k562 | 1,314 | 0.0550 | 0.0 | 0.0275 | 2.00× |
| rpe1 | 1,453 | 0.1651 | 0.0 | 0.0952 | 1.73× |
| **mean** | | **0.0993** | **0.0** | **0.0440** | **2.3×** |

Two conclusions, and they point in opposite directions:

1. **The signal is real and target-specific.** The correct covariance column beats a wrong
   column from the *same* matrix by 1.7–5.2×. That control matters more than the headline
   number: it rules out "covariance columns merely look like responses". Parameter-free
   linear response, with no training whatsoever, extracts genuine perturbation-specific
   structure from control cells alone.
2. **It is far too weak to compete on its own.** ρ ≈ 0.10, against `pert_mean`'s ρ LFC of
   0.59. Stage 2 alone will not approach the baseline, let alone SOTA. The covariance channel
   has to enter as a *conditioning input* to a learned head (Stage 3), not as a standalone
   predictor. The plan already assumed this; it is now measured rather than assumed.

Note this control varies the **target gene within a context**, so it is not yet ablation A2,
which swaps $\Sigma$ between *contexts*.

### A2 — the kill criterion — **PASSED**, 2026-12-21

Every measured response scored under every context's covariance. If $\Sigma_{c'}$ predicted
$c$'s responses as well as $\Sigma_c$ does, the gain would be "covariance is a useful prior"
rather than "this cell line's wiring differs", and the project would be dead.

| Response context | own ρ | best other | gap vs mean of others | own best? |
|---|---|---|---|---|
| hepg2 | **0.0918** | 0.0916 (rpe1) | +0.0163 | yes |
| jurkat | **0.0853** | 0.0609 (hepg2) | +0.0266 | yes |
| k562 | 0.0550 | 0.0620 (rpe1) | −0.0045 | **no** |
| rpe1 | **0.1651** | 0.1279 (hepg2) | +0.0553 | yes |

**Paired over 5,457 responses: mean gap +0.0244, 95% CI [+0.0214, +0.0274], own wins 60.3% of
rows.** The interval excludes zero, so the covariance channel carries genuinely
context-specific information. Relative to each context's own ρ the effect is large — rpe1
+0.0553 on 0.1651 is a third of the total signal.

Two honest caveats:

- **k562 fails individually** (−0.0045; rpe1's $\Sigma$ predicts k562's responses slightly
  better than k562's own). k562 also has the weakest own-signal (ρ 0.0550) and the lowest
  explained variance (7.5%). Whether this is noise or something real about the K562 screen is
  an open question, and it is the obvious thing for a reviewer to probe.
- This is A2 on the **parameter-free** linear-response predictor, which is the cleanest
  possible form of the test — no model to absorb the difference. It must be re-run on the
  trained network before the paper claims it holds there too.

### A3 — hierarchical vs flat shrinkage — **FAILED**, 2026-12-21

Each context shrunk toward two targets built without it: its **ontology siblings**, and a
**flat** mean of all three other contexts. λ swept 0 → 1, best λ reported.

| Context | no shrinkage | flat | hierarchical | best λ | hier − own | hier − flat |
|---|---|---|---|---|---|---|
| hepg2 | 0.0918 | 0.0948 | **0.0969** | 0.5 | +0.0051 | +0.0021 |
| jurkat | 0.0853 | **0.0856** | 0.0853 | 1.0 | +0.0000 | −0.0003 |
| k562 | 0.0550 | **0.0681** | 0.0631 | 0.4 | +0.0081 | −0.0050 |
| rpe1 | **0.1651** | 0.1651 | 0.1651 | 1.0 | +0.0000 | −0.0001 |

**Mean gain of hierarchical over flat: −0.0008.** The cell ontology earns nothing. Flat
pooling is as good or better in three of four contexts.

Three things follow, and the first two are more useful than the headline:

1. **Shrinkage works, but only where the estimate is weak.** hepg2 (λ\* = 0.5) and k562
   (λ\* = 0.4) gain; jurkat and rpe1 select λ = 1.0 and decline to shrink at all. That is
   textbook behaviour for a shrinkage estimator and a good sign the machinery is correct —
   contexts with enough signal keep their own covariance.
2. **It explains and largely repairs the k562 anomaly from A2.** k562's own ρ of 0.0550 rises
   to 0.0681 under flat shrinkage, a 24% gain. But flat *beats* hierarchical for k562
   (0.0681 vs 0.0631), meaning its hematopoietic sibling jurkat is **not** its most useful
   partner — rpe1 is, exactly as the A2 table showed. The ontology actively mis-routes k562.
3. **The test is underpowered by construction, and this must not be oversold as a refutation
   of lineage structure in general.** Four contexts in two lineages gives each context exactly
   *one* sibling, so "hierarchical" degenerates to "use the one other line in my lineage" and
   "flat" to "average the other three". There is no depth for a tree to exploit. A3 is a fair
   verdict on *this* ontology with *these* four cell lines, and nothing more.

**Consequence for the project.** The ontology was the stated mechanism by which "lineage"
entered — and the source of the name. On this data it is not carrying weight. Either drop the
hierarchy in favour of a learned pooling weight over all available contexts (which flat
shrinkage already approximates, and which A2 shows is worth doing at all), or obtain contexts
with real lineage depth.

### Getting lineage depth — surveyed 2026-12-21

| Dataset | Lineage structure | Perturbations | Status |
|---|---|---|---|
| X-Atlas/Pisces **iPSC Multi-Diff** | **10 annotated cell types** after exit from pluripotency, one experiment | 12,175 | **unreleased** |
| GEO **GSE250378** (Sun 2026) | iPSC → NPC → neuron, **days 0 / 2 / 4** | 87 | public, 7.0 GB |
| GEO **GSE142078** (Lalli 2020) | NDD genes through neuronal differentiation | ~13 | public, 100 MB |
| GEO GSE150062 (Wu 2022) | neural induction, **day 8 only** | 240 | public, single stage |

X-Atlas/Pisces iPSC Multi-Diff is the ideal dataset and remains out of reach: the HuggingFace
repo is a 24.3 kB placeholder, the release-timeline issue has been open since 2026-04 with no
answer, and — the detail that settles it — **the announced "coming soon" upload list does not
include Multi-Diff at all** (it covers Orion HCT116/HEK293T, HepG2/iPSC validation subsets,
and Jurkat). Planning around it would be planning around a maybe.

**GSE250378 is the viable route**: CROP-seq CRISPRi over 87 autism genes sampled at three
stages of cortical neurogenesis, 86.6K cells, with non-targeting controls at each stage — so
Σ is estimable per stage and the same perturbations are measured across stages. That is the
structure A3 actually needs: a progenitor→differentiated axis rather than four unrelated
cancer lines.

Its limits should be stated up front. 87 perturbations (vs 1,857 here), three closely-spaced
timepoints, and a CROP-seq gene panel that will not match PIE's 6,642-gene axis. It therefore
cannot join the PIE benchmark; it is a **separate companion experiment** whose only job is to
answer whether hierarchical shrinkage beats flat pooling when a real lineage axis exists.
Scoped as such, a negative result there would be genuinely decisive for the lineage claim,
and a positive one would restore the hierarchy on honest evidence.

A caveat on the numbers: λ is selected on the same responses it is scored on, which flatters
every row equally. The *comparison* between flat and hierarchical is unaffected, since both
get the same advantage, but the absolute gains are optimistic.

**Methodological note, recorded because it nearly produced the opposite conclusion.** The
first version of this test compared own against the *best* of the three other contexts, per
row. The maximum of several noisy estimates is upward-biased, so that statistic reported a
deficit (−0.0308, "A2 FAILED") even though the own-covariance is the best column in three of
four rows. Contrasting against the *mean* of the others is unbiased and reverses the verdict.
A biased comparator is exactly the kind of error that would have killed a live hypothesis on
a statistical artefact.

---

## 5.5 Stage 3 results — first learned model, measured 2026-12-21

### The model

The smallest thing that could possibly work, deliberately: the perturbation consensus plus a
**single fitted scalar** on the standardized linear-response channel,
$\hat{y}_{c,p} = \bar{y}_p + w \cdot \mathrm{std}(-\Sigma_c[:, p])$, one scalar per output
head (DE score, LFC, Δp). Three free parameters in total. It cannot win by capacity or by
tuning. Code in `progenitor_cov/evaluate/models.py`, driver `scripts/model.py`.

`w` is fitted on residuals against a **leave-one-out** consensus. With the plain consensus a
training row contributes to the target it is fitted against, the residual is shrunk toward
zero by construction, and `w` is biased downward. Test rows use the full training consensus.
Pinned by `tests/test_models.py::TestLeaveOneOut`.

### Results, `unseen_ctx`, rank 32

| model | AUPRC | ρ LFC | ρ eff | ρ n-sig |
|---|---|---|---|---|
| global_mean | 0.2349 | 0.3504 | 0.2161 | — |
| pert_mean | 0.2533 | 0.5865 | 0.2234 | 0.7021 |
| context_shift | 0.2533 | 0.4895 | 0.2234 | 0.7021 |
| **cov_model** | **0.3427** | **0.5937** | **0.2269** | **0.7295** |
| A1 diagonal only | 0.2916 | 0.5866 | 0.2234 | 0.7234 |
| A2 swapped context | 0.3364 | 0.5902 | 0.2235 | 0.7298 |

AUPRC +0.0894 over `pert_mean` (+35% relative), from three parameters. That lands on
Rhaister-O's published 0.344 and closes roughly half the distance to PIE's 0.424.

### Two caveats that the headline number hides

**1. A third of the gain is the knocked-down gene itself.** The target gene is truly DE in
95.5% of rows, and the channel's entry at the target is $-\mathrm{var}(p)$ — a large
magnitude that ranks it first. Excluding the target gene from the AUPRC: `pert_mean` 0.1966,
`cov_model` 0.2535. So the gain splits +0.0319 "the knocked-down gene goes down" and
**+0.0569 genuine off-target structure**. A1 agrees from the other direction: killing the
off-diagonal costs 0.3427 → 0.2916.

**2. Only 17.5% of the gain is context-specific.** Contrasting own covariance against the
*mean* of the three wrong ones (the unbiased comparator, per §5.4):

| | AUPRC | gain over `pert_mean` |
|---|---|---|
| own covariance | 0.3412 | +0.0888 |
| wrong covariance | 0.3256 | +0.0732 |
| **own − wrong** | **+0.0156** | 95% CI [+0.0140, +0.0172] |

A2 **passes** on the trained model — the CI excludes zero — but it passes weakly. Five sixths
of what the covariance channel buys is gene–gene structure shared across all four cell lines
(co-expression modules that are not context-specific at all); only one sixth is the
context-specificity this project is premised on. The parameter-free A2 (+0.0244) did not
reveal this because it had no consensus to compare against and so could not separate "the
covariance helps" from "*this* covariance helps".

### What this means for the thesis

The honest reading: **conditioning on covariance works; conditioning on the *right context's*
covariance is a small effect.** The project's central claim is not refuted, but on four
immortalized cell lines its measured size is +0.0156 AUPRC, not the bulk of +0.0888. This is
consistent with A3's failure — four lines spanning two lineages simply do not differ much.
It raises the stakes on the GSE250378 differentiation series (§5.4, "Getting lineage depth"):
genuinely distinct differentiation states are where the context-specific share should grow,
and if it does not grow there, the premise is in real trouble.

### The gain does not survive the harder regimes

Same model, all three regimes, with ablations:

| regime | pert_mean AUPRC | cov_model AUPRC | pert_mean ρ LFC | cov_model ρ LFC | A1 diag-only ρ LFC |
|---|---|---|---|---|---|
| `unseen_ctx` | 0.2533 | **0.3427** | 0.5865 | 0.5937 | 0.5866 |
| `unseen_pert` | 0.2643 | 0.2670 | 0.3795 | 0.4973 | **0.5053** |
| `unseen_ctx_pert` | 0.2341 | 0.2366 | 0.3457 | 0.4635 | **0.4659** |

In both unseen-perturbation regimes `pert_mean` collapses onto `global_mean` exactly, as it
must — there are no training rows for the held-out perturbation, so the consensus falls back
to the global average. The covariance channel is then the *only* perturbation-specific
signal available, and it lifts ρ LFC by ~0.118. But **the diagonal-only ablation does it
slightly better** (0.5053 vs 0.4973; 0.4659 vs 0.4635). The entire unseen-perturbation gain
is "the knocked-down gene goes down", and the off-diagonal structure is a small net
*liability* there. AUPRC gains are +0.0027 and +0.0025 — nothing.

So the headline 0.3427 is specific to `unseen_ctx`, the one regime where a consensus exists
for the covariance to correct. That is worth stating plainly rather than quoting the best
regime.

### Capacity is not the bottleneck

`RidgeResidual` generalizes the scalar to seven features — the channel, two nonlinear
transforms of it (signed-sqrt, cubed), the context's control mean and log-variance, an
interaction, and a bias — fitted by ridge on blockwise-accumulated normal equations (the full
design matrix would be ~2 TB). Setting all but channel and bias to zero recovers the scalar
model exactly, pinned by `test_first_feature_is_the_scalar_models_channel`.

| model | AUPRC | ρ LFC | ρ n-sig |
|---|---|---|---|
| pert_mean | 0.2533 | 0.5865 | 0.7021 |
| scalar (1 feature) | 0.3427 | **0.5937** | **0.7295** |
| ridge (7 features) | **0.3466** | 0.5867 | 0.7267 |
| ridge, A2 swapped | 0.3346 | 0.5867 | 0.7274 |

Seven times the parameters buys **+0.0039 AUPRC and a *worse* ρ LFC**. Capacity is not what
is limiting this model, which is direct evidence against "add a bigger network" as the next
move: a deep head would be optimizing against the same exhausted signal. (One encouraging
detail: ridge's A2 gap is 0.0120 versus the scalar's 0.0063 — adding the context's own first
and second moments as explicit features did increase the context-specific share, which is the
only lever here that moved it in the right direction.)

### What this means for the thesis

The honest reading: **conditioning on covariance works; conditioning on the *right context's*
covariance is a small effect; and more capacity does not help.** Taken with A3's failure, the
consistent story is that four immortalized cell lines do not differ enough for
context-specificity to be worth much, and no amount of modelling will manufacture that
difference. The binding constraint is biological diversity in the training corpus, not
architecture.

This puts essentially the whole weight of the project on the GSE250378 differentiation series
(§5.4): genuinely distinct differentiation states are where the context-specific share should
grow. If it does not grow there, the premise is refuted and that is the paper.

A2's **share** must be reported alongside every future improvement, not just its
significance: a larger model that raised AUPRC by absorbing more context-*invariant*
co-expression would improve the headline and weaken the thesis.

---

## 5.6 GSE250378 — acquired and inspected, 2026-12-21

`GSE250378_RAW.tar` (7.48 GB) downloaded from GEO and verified. Contents are exactly 18
files — 3 timepoints × 3 libraries × 2 assays:

| timepoint | libraries | 10X transcriptome | guide amplicon (`pcr`) |
|---|---|---|---|
| D0 | Lib1–3 | GSM7978114–116 | GSM7978117–119 |
| D2 | Lib1–3 | GSM7978120–122 | GSM7978123–125 |
| D4 | Lib1–3 | GSM7978126–128 | GSM7978129–131 |

The guide library has **91 features: 87 ASD target genes plus 4 non-targeting controls**
(`NTC_5404`, `NTC_3083`, `NTC_5406`, `NTC_5408`). Non-targeting cells therefore exist at every
timepoint, which is the precondition for estimating $\Sigma_{D0}, \Sigma_{D2}, \Sigma_{D4}$
— three genuine differentiation states rather than four immortalized lines.

### The guide files carry no perturbation assignment

Each `pcr` file is a raw CSR count matrix of ~400K barcodes × 91 guides with `obs` containing
only `barcode`. Guide assignment is ours to make, and it is not a detail — the called cell
count spans two orders of magnitude across plausible thresholds:

| min UMI | ≥0% dominant | ≥30% | ≥50% | ≥80% |
|---|---|---|---|---|
| 1 | 3,411,988 | 2,811,261 | 2,510,399 | 1,998,137 |
| 2 | 1,438,628 | 837,901 | 537,039 | 24,777 |
| 3 | 977,717 | 376,990 | 76,128 | 7,022 |
| 5 | 589,143 | 109,318 | **27,589** | 3,822 |
| 10 | 344,042 | 43,670 | 8,172 | 493 |

The published count is **86,600**. No threshold on the guide library alone reproduces it, and
3.4M "cells" from ~1.2M barcodes shows the amplicon data is mostly ambient background. The
conclusion is methodological: **the cell set must be defined by the 10X transcriptome**
(cell-containing droplets), with guides assigned only within those barcodes. Calling guides
from the amplicon library in isolation — the obvious shortcut — is wrong, and would have
silently produced a corpus with a large ambient-droplet contamination.

A first strict pass (≥5 UMI, ≥50% dominant) gives 483 / 610 / 800 non-targeting cells at
D0 / D2 / D4. Even if the transcriptome intersection raises these severalfold, they are one to
two orders of magnitude below the 10–12K control cells per context in the Replogle corpus.
Rank-32 covariance on a few thousand cells is where §5.4's shrinkage result becomes load-bearing:
A3 failed on four well-estimated contexts, but shrinkage is precisely what rescues *weak*
estimates (hepg2 λ\*=0.5, k562 λ\*=0.4), so it should be re-tested here rather than assumed dead.

### Dominant-guide assignment does not work here, and two shortcuts are dead ends

The 10X files are **raw droplet matrices**: 1,948,274 barcodes × 61,541 features for D0_Lib1,
with `var/gene_name` in the legacy categorical layout (39,624 categories for 61,541 ids, so
duplicate symbols exist and `_make_unique` applies here too). Barcodes match the amplicon
library **as-is** — 327,365 of 408,277 amplicon barcodes are present, and log transcriptome
UMI correlates with log guide UMI at **+0.878**, so the two assays are correctly paired (no
reverse-complement convention issue).

But in genuine cells (≥1000 transcriptome UMI, n=67,330):

| statistic | median | q75 |
|---|---|---|
| total guide UMI | 100 | 144 |
| **top guide's share** | **0.053** | 0.069 |
| guides with ≥2 UMI | 26 | 40 |

The top guide holds ~5% of a cell's guide counts, spread over ~26 guides. Uniform background
across 91 guides would be 1.1%, so there is real ~5× enrichment, but nothing resembling a
clean dominant guide. A `top/total ≥ 0.5` rule keeps 176 of 67,330 cells. **Dominance-based
assignment is unusable on this corpus**; the amplicon library has heavy ambient/index-hopping
background.

Two shortcuts were checked and both fail:

- **The 10X files do not contain the guide features.** `NTC_5404` and friends are absent from
  `var/gene_name` (the only "NTC" hit is the gene *KNTC1*). The amplicon file is the sole
  guide source.
- **The published DE table is unusable.** `GSE250378_ASDCROP_Differential_Expression.tsv.gz`
  is `baseMean, log2FoldChange, lfcSE, stat, pvalue, padj, gene, knockdown` — with **no
  timepoint column**, so it is pooled over D0/D2/D4 and cannot answer a context-specificity
  question. It is also **truncated at source**: the file is served complete at its advertised
  20,873,216 bytes but the gzip stream ends early, yielding 401,389 rows covering only 24 of
  the 87 knockdowns.

### A background-aware caller is feasible

Testing the top guide against a per-cell uniform background (expected = total/91) on the same
67,330 cells:

| criterion | cells assigned | % |
|---|---|---|
| top/second ≥ 2 | 7,197 | 10.7% |
| top/second ≥ 3 | 3,075 | 4.6% |
| Poisson *p* < 1e−3 | 21,837 | 32.4% |
| Poisson *p* < 1e−6 | 5,458 | 8.1% |

Against an expectation of ~10,000 cells per library (86,600 / 9), the stricter criteria land
within a factor of two. **Guide assignment is feasible with a background model**, which is
what the next step must implement — not a dominance threshold.

With 4 NTC guides of 91 (~4.4%), this implies only ~250–320 non-targeting cells per library.
Two options for $\Sigma$, and the choice should be *measured* rather than assumed: estimate
from NTC cells only (clean but noisy), or from all real cells at a timepoint (far better
conditioned, slightly contaminated by perturbation-induced variance). Compare the two by
subspace overlap before committing.

### Pipeline built and run — the ambient-profile caller works

Implemented in `progenitor_cov/data/neuro.py`. Across all nine libraries at
(−log₁₀p ≥ 3, margin ≥ 2):

| timepoint | assigned cells | non-targeting | NTC share |
|---|---|---|---|
| D0 | 35,447 | 2,184 | 6.2% |
| D2 | 31,978 | 2,034 | 6.4% |
| D4 | 34,697 | 2,301 | 6.6% |
| **total** | **102,122** | 6,519 | — |

102,122 against the published 86,600 — within 18% for an independent reimplementation. Two
independent checks that the caller is sane: the NTC share is stable at 6.2–6.6% against a true
4.4% (4 of 91 guides) *without the method being told which guides are controls*, and all 91
guides are represented. 6,421 of the 6,642 PIE-axis genes carry signal in this corpus.

### Both Σ questions, measured

Subspace overlap = mean cosine of the top-8 principal angles between rank-32 factor spans.
(First attempt returned exactly 1.000 everywhere — `factors.T` is 32×6,642, so QR
orthonormalized the wrong dimension and produced a 32×32 orthogonal matrix whose singular
values are 1 by construction. A metric that returns a perfect score is a bug report.)

**NTC-only vs all-cells:** 0.968 / 0.956 / 0.967 at D0 / D2 / D4 (0.940 / 0.920 / 0.943 when
subsampled to equal *n*). Perturbation-induced variance barely moves the subspace, so **all
real cells are a sound, far better-conditioned substitute for control-only Σ** on this corpus.

### ❌ The decisive comparison fails: differentiation states are *less* distinct than cell lines

Using separation = (within-context split-half floor) − (between-context overlap), which
normalizes for the fact that the two corpora have different noise floors:

| corpus | between | floor | **separation** |
|---|---|---|---|
| Replogle cell lines | 0.837 | 0.954 | **+0.116** |
| GSE250378 D0/D2/D4 | 0.858 | 0.934 | **+0.076** |

Per-pair, the cell lines separate at 0.818–0.869; the timepoints at 0.823–0.898.

**This is the opposite of the premise.** Four immortalized lines — liver, T-cell,
erythroleukemia, retinal epithelium — are far more distinct in covariance structure than three
points in a *four-day* window of one differentiation trajectory. GSE250378 therefore supplies
**less** context diversity than the corpus we already had, and the 17.5% context-specific share
should be expected to *shrink* here, not grow.

The strategic error is now visible: "lineage depth" was conflated with "context diversity". A
differentiation time course is a fine test of whether Σ *tracks* a trajectory, but it is a weak
test of context-specificity, because adjacent timepoints are nearly the same context. The
experiment that would actually test the premise needs genuinely distinct **cell types** —
X-Atlas/Pisces iPSC Multi-Diff (10 types) — which remains unreleased (§5.4).

### Next steps for this corpus

1. Extract the nine 10X files, take the cell-containing barcodes as the cell set.
2. Intersect with guide calls; assign perturbation per cell within real droplets only.
3. Map onto a shared gene axis; CP10k + log1p **after** subsetting (§3.4).
4. Fit $\Sigma_{D0}, \Sigma_{D2}, \Sigma_{D4}$ on non-targeting cells.
5. Re-run A2 as a *share*: is the context-specific fraction larger across differentiation
   states than the 17.5% measured across cell lines? **This single number is now the
   project's decisive experiment.**

---

## 5.7 DepMap 16-line panel — the context-diversity screen, 2026-12-21

After GSE250378 failed (§5.6), the search was for a corpus with genuinely distinct **cell
types** rather than timepoints. The DepMap Perturb-seq pilot is the best public fit: 16
Cas9 cancer lines across **11 lineages**, an identical 100-gene CRISPR library in every line
(200 guides, 10 olfactory-receptor negative controls), already cell-filtered with per-line
CRISPR and GEX matrices. 3.17 GB, figshare `10.6084/m9.figshare.33273600`.

### A cheap screening test, which should have existed before GSE250378

`scripts/depmap_screen.py` measures, on **control cells only**:

	separation = (within-context split-half overlap) − (between-context overlap)

on rank-32 factor spans. No perturbation responses, no DE calls — it costs minutes, and it is
the number that decides whether a corpus can support the thesis at all. Running it first would
have saved the entire GSE250378 excursion.

### Separation is strongly sample-size dependent — compare at matched floors

This is the methodological point that makes the comparison meaningful. Re-measuring Replogle
at reduced cell counts:

| cells per context | floor | between | separation |
|---|---|---|---|
| 500 | 0.537 | 0.529 | +0.008 |
| 1,000 | 0.690 | 0.623 | +0.067 |
| 1,500 | 0.767 | 0.684 | +0.082 |
| **2,500** | **0.844** | 0.742 | **+0.102** |
| 5,000 | 0.916 | 0.805 | +0.111 |
| all (~11k) | 0.954 | 0.837 | +0.117 |

Separation shrinks toward zero as estimates get noisier, so **any cross-corpus comparison must
be made at a matched floor**. Quoting a raw separation without its floor is meaningless.

### Result: DepMap is *not* more context-diverse than Replogle

14 of 16 lines yielded ≥200 control cells (450–2,544 each; KYSE450 and UMRC3 gave none).

| corpus | contexts | floor | between | separation |
|---|---|---|---|---|
| Replogle, matched *n*=2,500 | 4 | 0.844 | 0.742 | **+0.102** |
| **DepMap** | **14** | **0.844** | 0.753 | **+0.091** |
| GSE250378 timepoints | 3 | 0.934 | 0.858 | +0.076 |

The floors coincide at 0.844, making this an unusually clean comparison: **14 cancer lines
spanning 11 lineages separate slightly *less* than 4 immortalized lines.** HepG2, Jurkat,
K562 and RPE1 — liver, T-cell, erythroleukemia, retinal epithelium — are about as
context-diverse as public perturbation data gets.

### Lineage structure is weak here too

Within-lineage vs between-lineage overlap, the direct test of whether an ontology carries
signal: 0.764 (n=3 pairs: Kidney 0.778, Bowel 0.768, Cervix 0.746) vs 0.752 (n=88).
**Lineage signal = +0.011**, badly underpowered but consistent with A3's failure on Replogle.

### Conclusion: the 17.5% is not a data-availability artifact

Two independent corpora were tested as potential rescues and neither is more context-diverse
than the data already in hand. The small context-specific share measured in §5.5 should
therefore be treated as **a property of mammalian expression covariance, not of our sample**.
That is a stronger and more defensible claim than the original thesis, because it is now
supported by three corpora rather than asserted from one.

DepMap remains worth using, but for **statistical power rather than diversity**: 14 contexts
give 91 context pairs against Replogle's 6, which would tighten the A2 share confidence
interval substantially and give LOCO far more folds.

### A2 on 14 contexts — a null result, and the power argument does not survive it

`progenitor_cov/data/depmap.py` + `scripts/depmap_a2.py` build pseudobulk responses (14 lines,
85–90 targets each, 1,064 measured responses) and repeat the §5.5 protocol: LOCO, consensus
plus one scalar on the standardized linear-response channel, weight fitted against a
leave-one-out consensus, wrong-context comparator always the *mean* of others.

| metric | consensus | own Σ | wrong Σ | own − wrong |
|---|---|---|---|---|
| Spearman LFC (top 100 genes) | 0.4027 | 0.4026 | 0.4027 | −0.0001 [−0.0004, +0.0002] |
| Ranking (AUPRC analogue) | 0.1284 | 0.1284 | 0.1283 | +0.0001 [+0.0000, +0.0002] |

**The covariance channel adds nothing measurable on this corpus** (gain ±0.0001). The share is
undefined — the 112% the script prints for the ranking metric is a ratio over a numerically
zero denominator and must not be quoted.

This is a null result, not a refutation of §5.5, and the likely reason is noise rather than
biology. Every input is an order of magnitude thinner than Replogle's: Σ comes from 450–4,000
control cells (rank-32 explains only 13.5–46% of variance, versus well-conditioned estimates
on 10–12K cells), responses are crude pseudobulk differences over 10–100 cells per target with
no DE modelling, and there are ~90 targets rather than thousands. **More contexts bought less
power, not more** — the product of 14 noisy estimates is weaker than 4 good ones.

Two honest caveats on this specific test:

1. The responses here are our own pseudobulk, not the paper's SCEPTRE output. The rigorous
   version would use `processed.zip`'s SCEPTRE results, which were not downloaded.
2. Because this corpus has no DE calls, the AUPRC analogue is defined by thresholding true
   |LFC|, which is not the same object as cell-eval's `DESpearmanLFC` over genes significant
   in real data. The Replogle numbers remain the ones measured against the published metric.

**Conclusion.** DepMap is not a usable validation corpus for the A2 share at this depth. The
17.5% from §5.5 stands as the project's measurement, and the §5.7 screen stands as evidence
that no better *public* corpus exists — but it has not been independently replicated, and the
write-up must say so.

### The rigorous replication, with the authors' SCEPTRE statistics — same null, and now explained

Caveat 1 above has been discharged. `processed.zip` was downloaded and
`scripts/depmap_a2_sceptre.py` repeats the test on the published statistics rather than our
pseudobulk: `zscore_matrix.csv` (SCEPTRE z-scores, 22,966 genes × 1,440 line-target columns)
and `fdr_matrix.csv`, which supplies **real DE calls** — so AUPRC is measured against genuine
significance rather than a threshold on |effect|. 6,621 of the 6,642 benchmark genes are
present.

| metric | consensus | own Σ | wrong Σ | own − wrong |
|---|---|---|---|---|
| AUPRC (real DE calls) | 0.3202 | 0.3204 | 0.3202 | +0.0002 [−0.0000, +0.0005] |
| Spearman over significant genes | 0.7258 | 0.7260 | 0.7257 | +0.0003 [−0.0001, +0.0008] |

**The null replicates.** The covariance channel moves nothing (+0.0002) with properly computed
responses and real DE labels, so §5.7's result was not an artifact of our preprocessing. The
printed shares (98.8%, 189.1%) are again ratios over numerically zero denominators and must
not be quoted.

**Why this corpus cannot test A2, and it is the experimental design rather than the depth.**
Consensus alone reaches **ρ = 0.726** here against **0.587** on Replogle. The DepMap library
was chosen for *fitness* effects — common essentials, selective dependencies, high-variance
dependencies — and the responses that are large enough to analyse are the strongly
reproducible ones. Only 53 targets and 206 rows survive the "≥10 DE genes, present in ≥2
lines" requirement, and those surviving targets are enriched for Strong dependencies (12 of
41, 29%) relative to the targets that fail it (6 of 55, 11%). Selective dependencies — the
context-dependent ones, which are exactly what A2 needs — produce DE in too few lines to form
a cross-context consensus at all, so they are filtered out by the very requirement that makes
the test well-posed.

In short: **a near-perfect consensus leaves no residual for a covariance correction to
explain.** A corpus can only test context-specificity if its perturbations actually behave
differently across contexts *and* are measurable in enough contexts to build a consensus.
DepMap's design puts those two requirements in direct conflict.

This is now a settled negative, and the write-up should present it as a constraint on what
public data can currently answer rather than as a weakness of the method.

---

## 6. Ablations — the actual scientific content

| # | Ablation | What it tests | Kill criterion |
|---|---|---|---|
| A1 | ~~$\Sigma_c \to \mathrm{diag}(\Sigma_c)$~~ **done** | CIPHER's 11× test, replicated inside a model | Off-diagonal is worth +0.0511 AUPRC (0.3427 → 0.2916) |
| A2 | ~~$\Sigma_c$ swapped for another context's $\Sigma$~~ **passed twice, weakly** | Whether the gain is context-*specific* or just "covariance is nice" | ⚠️ parameter-free +0.0244; **on the fitted model +0.0156, but only 17.5% of the total gain** |
| A3 | ~~Flat vs hierarchical shrinkage~~ **failed** | Whether lineage pooling helps | ❌ hierarchical − flat = −0.0008; ontology earns nothing on 4 lines |
| A4 | ~~Rank sweep~~ **done** | Is the ~3-mode claim right? | Answered: optimum is $r = 16$–$32$, not 256 |
| A5 | Shot-noise correction on/off | Estimator robustness | — |
| A6 | Linear-response feature on/off | Does the physics prior carry weight once the net exists? | — |
| A7 | Consensus only (no neural correction) | How much the learned part actually adds | If ≈ full model, report as a negative result |

A2 decides whether this project is real. It was run in week 1, before the neural module exists,
on the parameter-free linear-response predictor -- the cleanest form of the test, with no model
to absorb the difference. It passed. It was then repeated on the fitted model (§5.5) and passed
again, but at only 17.5% of the total covariance gain. **A2 must be reported as a share, not
just a significance test**: a larger model that raises AUPRC by absorbing more context-*invariant*
co-expression structure would make the headline better and the thesis worse.

---

## 7. Phasing

### 7.1 Core (weeks 1–8)

| Week | Deliverable | Gate |
|---|---|---|
| 1–2 | ~~Track A: labels, gene axis, folds~~ **done** | ✅ `num_genes == 6642`; unseen-ctx test sets 867/978/884/983 match the paper's stated 867–983 range |
| 1–2 | Track B: control cells → covariance inputs | Control cells land on the same 6,642-gene axis |
| 3 | ~~Covariance estimators + rank selection~~ **done** | ✅ $r=32$ by held-out likelihood; linear response beats a wrong column 2.3× |
| 4 | Stages 1–2 + **ablation A2** | **Go/no-go: wrong-context $\Sigma$ must underperform correct $\Sigma$** |
| 5–7 | ProgenitorCov-Net, training loop, `cell-eval2` integration | Beats consensus floor on ≥1 fold |
| 8 | Full 4-fold LOCO + ablations A1, A3–A7 | Benchmark table complete |

### 7.2 Extension (weeks 9–10)

Add H1, KOLF2.1J, HCT116, HEK293T → 8 contexts, 3-level ontology with 2–4 children per node. This is
where hierarchical shrinkage has something real to borrow, and where a positive A3 result would
actually mean something.

### 7.3 Writeup (weeks 11–12)

Preprint + public repo. Target venue: bioRxiv, then a methods journal or the ML-for-biology workshop
circuit.

---

## 8. Compute feasibility

The numbers work out comfortably, which is the single best thing about this project:

- $\Sigma_c$ at $G = 6{,}642$: 44M entries, **176 MB fp32**. Never materialized at inference — the
  low-rank form is $O(Gr)$.
- Truncated SVD of a control matrix (~$10^4$–$10^5$ cells × 6,642 genes) fits in Colab RAM.
- PIE itself converges in **1,518–2,631 optimizer steps** at lr $10^{-4}$. ProgenitorCov-Net attends
  over $r \le 256$ tokens rather than 6,642 genes, so it is strictly cheaper.
- Estimated **15–30 min/run on a T4**; 4 folds × ~20 configs ≈ 80 runs ≈ 20–40 GPU-hours total,
  spread over the project. Within Colab Pro.

The binding constraint is **download bandwidth and Drive storage**, not GPU. Mitigation: pull the
large h5ad files once, extract control cells and pseudobulk immediately, delete the originals.

---

## 9. Risks

| # | Risk | Mitigation |
|---|---|---|
| R1 | Too few control cells for stable $\Sigma$ at high $r$ | Rank sweep A4; hierarchical pooling; low-rank + diagonal form. Falsified by A2. |
| R2 | 4 contexts is a trivial ontology — shrinkage has nothing to borrow | §7.2 extension to 8 contexts |
| R3 | ~~Cannot reproduce PIE's exact folds~~ **closed 2026-12-21** | PIE's code and pinned split/label artifacts are public; we consume them directly and verified the test-set sizes against the paper |
| R4 | Covariance signal is confounded with batch/depth | Regress out gemgroup/batch before covariance; A2 is the clean control |
| R5 | Colab session limits / preemption | Checkpoint every N steps to Drive; keep per-run wall time under 30 min |
| R6 | Scooped — the field is moving monthly (PIE Oct, State Aug, VCC Nov) | Covariance conditioning is unclaimed as of Dec 2026; move fast, preprint early. Re-check the literature at week 6. |

**Negative results are publishable here.** If A2 shows context-specific covariance carries no
transferable signal, that directly contradicts the implication of CIPHER's cross-study transfer
result and is worth reporting given how confidently the field now asserts covariance is
"non-negotiable."

---

## 10. Repository layout (proposed)

```
progenitor-cov/
├── PLAN.md
├── pyproject.toml
├── progenitor_cov/
│   ├── data/          # download, harmonize, pseudobulk, cache
│   ├── ontology.py    # the cell-ontology tree + shrinkage weights
│   ├── covariance/    # estimators: svd, ledoit_wolf, ppca, hierarchical, shot-noise
│   ├── baselines/     # context mean, perturbation mean, consensus, linear response
│   ├── model/         # ProgenitorCov-Net: channels, module-basis trunk, heads, gate
│   ├── eval/          # cell-eval2 wrapper, context-specificity slope
│   └── splits.py      # LOCO fold definitions, published for reproducibility
├── notebooks/         # Colab entry points, one per phase
└── results/           # benchmark tables, figures
```

---

## 11. Open questions for later

- Does $\Sigma$ estimated from *perturbed* cells (pooled across knockdowns) beat $\Sigma$ from
  controls alone? More cells, but contaminated by the effects we are predicting.
- Can $\hat{u}_p$ be made context-dependent without losing the transfer property that makes the
  method work?
- Does the module basis learned from $\Sigma_c$ align with known pathway structure (GO enrichment on
  the top eigengenes)? A strong interpretability figure if so.
