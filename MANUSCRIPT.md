# Context-conditioned gene covariance predicts perturbation responses, but context-*specific* covariance is a small and bounded effect

**A pre-registered-style methods study with negative and positive results across three public Perturb-seq corpora.**

Status: research record, 2026-12-22. Code and data-processing pipelines at the project repository. 178 automated tests passing. All statistics below were computed from the data and are reproducible from the cited scripts.

---

## Abstract

State-of-the-art perturbation-response models predict approximately the cross-context *average* response to a genetic knockdown; the context-specific component—the central promise of a "virtual cell"—is largely missing. We tested whether that residual is recoverable from a quantity measurable without performing a single perturbation: the baseline gene–gene covariance matrix $\Sigma_c$ of unperturbed control cells in the target context. Grounding the approach in linear-response theory ($\Delta X = \Sigma_c\,u$), we built a low-rank-plus-diagonal estimator of $\Sigma_c$, a leave-one-context-out evaluation harness validated against three independently published numbers, and a deliberately minimal predictor.

We report three findings. **(1) Conditioning on covariance works.** A three-parameter model—perturbation consensus plus one fitted scalar on the standardized linear-response channel—raises area under the precision–recall curve (AUPRC) for differential-expression (DE) recovery from $0.2533$ to $0.3427$ on held-out contexts ($+0.0894$, $+35\%$ relative), matching the strongest published prior baseline. **(2) Context-*specific* covariance is a small effect.** Swapping in the wrong cell line's covariance retains most of the gain; only $17.5\%$ of the improvement is attributable to using the *correct* context ($+0.0156$ AUPRC, $95\%$ CI $[+0.0140, +0.0172]$). **(3) The small effect is a property of the biology, not of data availability.** Three corpora—four immortalized cell lines (Replogle–Nadig), a three-stage neuronal differentiation series (GSE250378), and a 16-line cancer panel spanning 11 lineages (DepMap)—were measured for context diversity with a sample-size-matched subspace-separation statistic; none exceeds the four cell lines already in hand, and a lineage ontology earns essentially nothing in any of them. We conclude that context-conditioned covariance is a genuine and cheap conditioning signal, that its context-specific component is real but bounded at current data scales, and that establishing a larger effect requires perturbation atlases with genuinely distinct cell *types*—which remain unreleased.

---

## 1. Introduction

### 1.1 The gap in current models

Arc Institute's [Virtual Cell Challenge 2026 wrap-up](https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up) quantified the problem directly. Across the top ten entries, among genes responding significantly to a knockdown, the cosine similarity between predicted responses to the same target in different cell lines ranged from $0.77$ to $0.89$, against $0.55$ for the *measured* responses. The line-specific component the models captured corresponded to a regression slope of $0.02$–$0.13$, versus $1.02$ for an experimental replicate. In words: the models predict the average and miss the context.

The current best model for unseen-context generalization, [PIE](https://doi.org/10.64898/2026.10.02.756297) (Arc, 2026), represents a cellular context by (i) a text embedding of the cell line's Cellosaurus entry and (ii) the **control-cell mean expression per gene**. PIE's own exact-Shapley ablation shows these context channels contribute little: of the $0.184$ AUPRC gain from all five input groups on unseen contexts, same-perturbation evidence and perturbation knowledge sources account for $0.169$. The context channels—the first moment of the control distribution—are nearly saturated.

### 1.2 The untried signal: the second moment

[CIPHER](https://pmc.ncbi.nlm.nih.gov/articles/PMC12363937/) (2025) showed via linear-response theory that baseline gene–gene covariance in unperturbed cells governs transcriptome-wide perturbation outcomes,

$$\Delta X = \Sigma\, u,$$

and that zeroing the off-diagonals *while retaining per-gene variances* degraded prediction $11$-fold; gene–gene correlations also transferred across independent studies of the same cell type. No perturbation-prediction model conditions on the context-specific covariance $\Sigma_c$. That is the signal we test.

### 1.3 Falsifiable hypothesis

> The context-specific residual that SOTA leaves on the table is recoverable from the target context's baseline gene–gene covariance $\Sigma_c$, measurable without any perturbation. Conditioning a prediction head on a low-rank estimate of $\Sigma_c$ will (a) raise the context-specificity slope above the $0.02$–$0.13$ band, and (b) improve DE-set metrics on held-out contexts.

A knockdown of gene $p$ under CRISPRi is the input $u = -e_p$, so linear response predicts the response vector

$$\hat{r}_{c,p} = -\,\Sigma_c[:,\,p],$$

the covariance column of the targeted gene—a **parameter-free, directly falsifiable** prediction.

### 1.4 Design philosophy

Every claim below is gated by a pre-specified kill criterion (§6). The decisive one is **ablation A2**: if the *wrong* context's covariance predicts a held-out context's responses as well as the correct one, then any gain is "covariance is a useful prior," not "this cell line's wiring differs," and the thesis is dead. We report A2 not merely as a significance test but as a **share** of the total covariance gain, because a model can raise its headline by absorbing context-*invariant* co-expression structure while the context-specific thesis gets *weaker*.

---

## 2. Data and preprocessing

### 2.1 Primary benchmark (Replogle–Nadig)

Four immortalized cell lines, $611{,}211$ cells, $G = 6{,}642$ genes, following PIE's protocol.

| Context | Lineage | Source | Control cells | Agreement with published `ctrl_means` |
|---|---|---|---|---|
| K562 | erythroleukemia | [scPerturb / Zenodo 13350497](https://zenodo.org/records/13350497) | $10{,}691$ | $r = 1.00000000$, $\max|\Delta| = 8.9\times10^{-5}$ |
| RPE1 | retinal epithelium | scPerturb / Zenodo | $11{,}485$ | $r = 1.00000000$, $\max|\Delta| = 5.1\times10^{-5}$ |
| HepG2 | hepatocyte | GEO `GSE264667` | $4{,}976$ | $r = 1.00000000$, $\max|\Delta| = 2.4\times10^{-7}$ |
| Jurkat | T lymphoblast | GEO `GSE264667` | $12{,}013$ | $r = 1.00000000$, $\max|\Delta| = 2.4\times10^{-7}$ |

Labels, gene axis, and leave-one-context-out (LOCO) folds were consumed directly from PIE's pinned HuggingFace artifacts (`PIE_replogle_nadig_essential@d4b7b6b`, `PIE_splits@396ab95`), making our numbers *directly* comparable rather than approximately so. Control single cells—the one artifact the upstream pipeline does not publish, and exactly the quantity the project needs—were re-extracted from raw screens ($17$ GB of downloads reducing to $144$ MB of cached controls).

**The regime is fundamentally rank-deficient.** $\Sigma_c$ has $G(G+1)/2 \approx 2.2\times10^{7}$ free parameters; every context has **fewer control cells than genes**, so the empirical covariance $\hat{\Sigma}_c$ is singular in all four (rank $\le n-1$). HepG2 is the binding constraint at $4{,}976$ cells. An unregularized per-context covariance is not even defined here—which is the quantitative motivation for the low-rank-plus-diagonal estimator (§4.1).

Three *silent* data-corruption failures were found and fixed during extraction, each of which left a plausible-looking matrix and was caught only by the reproduction gate below:

1. **Chunk-aligned reading.** The h5ad files are gzip-chunked at $(969, 69)$; scattered control-cell reads decompress $\sim34$ MB per cell. A single chunk-aligned sequential pass took RPE1 from $>15$ min (killed) to $23$ s.
2. **Normalization order.** CP10k must be computed *after* subsetting to the $6{,}642$-gene axis. The reversed order leaves a near-constant $-0.128$ log-space offset (Pearson $0.99984$); the correct order reproduces `ctrl_means` at Pearson $1.00000000$.
3. **Non-unique gene symbols.** HepG2 carries two rows named `HSPA14`; the benchmark axis encodes `HSPA14` and `HSPA14-1` via `anndata.var_names_make_unique()`. A naïve `{symbol: index}` map silently sends one gene to the wrong column and another to zero—two genes in $6{,}642$, enough to move $\max|\Delta|$ to $0.086$.

**Reproduction gate.** An extraction is persisted only if its control-cell mean reproduces the published `ctrl_means` at Pearson $\ge 1 - 10^{-7}$ and $\max|\Delta| \le 10^{-3}$. This jointly validates cell selection, normalization, and gene mapping.

### 2.2 Companion corpus 1 — GSE250378 (neuronal differentiation)

[GSE250378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250378) (Sun et al., 2026): CROP-seq CRISPRi over $87$ autism-risk genes at three stages of cortical neurogenesis (days D0/D2/D4), $86{,}600$ cells, with $4$ non-targeting-control guides of $91$ total. Three genuine differentiation states with controls at each—the structure a lineage test requires. $7.48$ GB.

### 2.3 Companion corpus 2 — DepMap Perturb-seq pilot (16 cancer lines)

[DepMap Perturb-seq pilot](https://doi.org/10.64898/2026.08.24.746802) (Broad, 2026; figshare `10.6084/m9.figshare.33273600`): $16$ Cas9 cancer lines spanning **$11$ lineages**, an identical $100$-gene CRISPR library in every line ($200$ guides, $10$ olfactory-receptor negative controls). Kidney (×3), Cervix (×2), Bowel (×2), and Esophagus/Stomach (×2) give repeated lineages—the structure absent from the four Replogle lines. The authors also publish SCEPTRE differential-expression statistics ($z$-scores and FDRs over $22{,}966$ genes × $1{,}440$ line–target columns).

---

## 3. Evaluation harness and its validation

### 3.1 Metrics

All metrics follow [`cell-eval`](https://github.com/ArcInstitute/cell-eval), with definitions taken from source rather than inferred:

- **AUPRC** — area under the precision–recall curve for recovering the true DE gene set of a perturbation, ranking genes by predicted $|$effect$|$.
- **$\rho_{\mathrm{LFC}}$** (`DESpearmanLFC`) — per perturbation, Spearman correlation of $\log_2$ fold change restricted to genes significant in the *real* data.
- **$\rho_{\text{n-sig}}$** (`DESpearmanSignificant`) — Spearman correlation, *across* perturbations, of the number of significant DE genes per perturbation. (Published as "Spearman effect size.")

We adopt a **NaN-not-zero** convention: an undefined correlation (e.g. a perturbation with no positives) is recorded as undefined, never as a failed score of $0$.

### 3.2 Three independent anchors confirm the harness

Baselines fitted strictly on each fold's training rows, scored on the `unseen_ctx` regime ($3{,}712$ test rows over four folds):

| Model | AUPRC | $\rho_{\mathrm{LFC}}$ | $\rho_{\text{n-sig}}$ | Published anchor |
|---|---|---|---|---|
| `global_mean` | $0.2349$ | $0.3504$ | — | PIE all-inputs-removed floor $= 0.238$ |
| `pert_mean` | $0.2533$ | $0.5865$ | $0.7021$ | Rhaister-O $\rho_{\mathrm{LFC}} = 0.591$; $\rho_{\text{n-sig}} = 0.741$ |
| `context_shift` | $0.2533$ | $0.4895$ | $0.7021$ | — |

Three different statistics landing on three independently published numbers is not coincidence: AUPRC, both Spearman variants, and the fold definitions are all behaving correctly. Two further consistency checks passed: on `unseen_pert` and `unseen_ctx_pert`, `pert_mean` collapses *exactly* onto `global_mean` (a held-out perturbation has no training row to average); and `context_shift`—which adds the target context's control mean—does **not** beat `pert_mean` on AUPRC, the first direct evidence that the first moment is saturated and the second moment is the thing to try.

> **Methodological note.** The published "Spearman effect size" was initially unreproducible ($\sim0.74$ published vs $\sim0.22$ for our per-row per-gene correlation). The first guess—$L_2$ magnitude aggregation ($0.683$)—landed in the right range but was the wrong statistic; reading `cell-eval` source identified `DESpearmanSignificant` ($0.7021$). *Landing in the right range is not the same as being the right metric.*

---

## 4. Methods

### 4.1 Low-rank-plus-diagonal covariance estimator (Stage 0)

From the control cells of context $c$ (available even for a held-out context), estimate

$$\Sigma_c \approx W_c W_c^\top + D_c, \qquad W_c \in \mathbb{R}^{G \times r},\quad D_c \ \text{diagonal},\ D_c \succ 0.$$

$W_c$ comes from a randomized truncated SVD (Halko et al., power iterations with re-orthonormalization) of the centered control matrix, with factor scaling $W_c = \big(\mathrm{right}\cdot s / \sqrt{n-1}\big)$. The diagonal is set so that **per-gene variances are reproduced exactly**:

$$D_c = \mathrm{diag}(\hat\Sigma_c) - \mathrm{diag}(W_c W_c^\top), \qquad D_c \ge \varepsilon = 10^{-6}.$$

This is deliberate: CIPHER's ablation zeroes off-diagonals while *keeping* variances, so replicating it requires an estimator whose variances are correct by construction, isolating correlation structure. The matrix is never densified ($176$ MB in fp32); $\Sigma_c u$ is applied in $O(Gr)$, and the log-likelihood uses the Woodbury identity

$$\Sigma_c^{-1} = D_c^{-1} - D_c^{-1}W_c\big(I_r + W_c^\top D_c^{-1} W_c\big)^{-1}W_c^\top D_c^{-1}, \qquad \log\det\Sigma_c = \log\det D_c + \log\det\big(I_r + W_c^\top D_c^{-1} W_c\big).$$

**Hierarchical shrinkage toward a cell ontology** (Stage 1):

$$\Sigma_c = \lambda_c\,\hat\Sigma_c + (1-\lambda_c)\,\Sigma_{\mathrm{parent}(c)},$$

implemented in factored form by concatenating $\sqrt{\lambda_c}\,W_c$ with $\sqrt{1-\lambda_c}\,W_{\mathrm{parent}}$. A held-out context never contributes to its own parent. Pooling averages *estimates*, not cells, so that between-context mean differences cannot manufacture spurious correlation.

### 4.2 Linear-response channel (Stage 2)

For a knockdown of gene $p$, the parameter-free response prediction is the standardized negative covariance column

$$f_{c,p} = \mathrm{std}\big(-\Sigma_c[:,\,p]\big) = \mathrm{std}\big(-W_c W_c^\top e_p - D_c\, e_p\big),$$

computed in $O(Gr)$ without materializing $\Sigma_c$.

### 4.3 The minimal learned model (Stage 3)

Deliberately the smallest thing that could work: the perturbation consensus plus a **single fitted scalar** per output head on the linear-response channel,

$$\hat{y}_{c,p} = \bar{y}_p + w \cdot f_{c,p},$$

for each of DE score, LFC, and pseudobulk $\Delta$ — three free parameters total. It cannot win by capacity or tuning; it can only win if $\Sigma_c$ carries signal the consensus lacks.

**Leave-one-out consensus during fitting.** The weight $w$ is fit by least squares on training residuals $y_{c,p} - \bar{y}_{p}^{(-c,p)}$, where the consensus $\bar{y}_p^{(-c,p)}$ **excludes the row being fit**. With the plain consensus, a training row contributes to its own target, the residual shrinks toward zero by construction, and $w$ is biased downward. Test rows use the full training consensus.

$$w = \frac{\sum_{(c,p)\in\text{train}} \big(y_{c,p} - \bar{y}_p^{(-c,p)}\big)\cdot f_{c,p}}{\sum_{(c,p)\in\text{train}} f_{c,p}\cdot f_{c,p}}.$$

### 4.4 The context-diversity screen

To decide whether a corpus can support the thesis *before* any modelling, we measure—on control cells only—the **separation**

$$\text{sep} = \underbrace{\overline{\mathrm{ov}}(\Sigma_c^{(1)}, \Sigma_c^{(2)})}_{\text{within-context, split-half floor}} \;-\; \underbrace{\overline{\mathrm{ov}}(\Sigma_c, \Sigma_{c'})}_{\text{between-context}},$$

where $\mathrm{ov}(A,B)$ is the mean cosine of the top-$8$ principal angles between the rank-$32$ factor spans of two covariance estimates,

$$\mathrm{ov}(A,B) = \frac{1}{8}\sum_{k=1}^{8} \sigma_k\big(Q_A^\top Q_B\big), \qquad Q_A = \mathrm{orth}(W_A),\ Q_B = \mathrm{orth}(W_B).$$

A corpus helps the thesis only if contexts are more distinct from each other than from their own resampling noise (large separation). Crucially, separation is **strongly sample-size dependent** (§5.5), so cross-corpus comparisons are only valid at a matched within-context floor.

---

## 5. Results

### 5.1 Rank selection and the parameter-free physics floor (Stage 0)

Held-out log-likelihood on a $20\%$ split selects rank $r \in \{16, 32\}$ for every context (HepG2 $32$, Jurkat $32$, K562 $32$, RPE1 $16$); rank $512$ is *worse* than rank $1$. We set $r = 32$. The optimum is insensitive to sample size (Jurkat has $2.4\times$ HepG2's cells, same rank), suggesting it reflects the spectrum of the biology. Explained variance is low ($7.5$–$12.0\%$): control expression is dominated by near-independent per-gene variation, with shared structure a thin layer on top.

The parameter-free linear-response prediction (§4.2), scored by Spearman over genes and excluding the trivially-predicted target knockdown:

| Context | Correct column $\Sigma_c[:,p]$ | Wrong column (same matrix) | Ratio |
|---|---|---|---|
| HepG2 | $0.0918$ | $0.0177$ | $5.20\times$ |
| Jurkat | $0.0853$ | $0.0356$ | $2.40\times$ |
| K562 | $0.0550$ | $0.0275$ | $2.00\times$ |
| RPE1 | $0.1651$ | $0.0952$ | $1.73\times$ |
| **mean** | $\mathbf{0.0993}$ | $\mathbf{0.0440}$ | $\mathbf{2.3\times}$ |

The signal is real and target-specific ($1.7$–$5.2\times$ over a wrong column from the same matrix), ruling out "covariance columns merely look like responses." But at $\rho \approx 0.10$ it is far too weak to compete with `pert_mean` ($\rho_{\mathrm{LFC}} = 0.59$): covariance must enter as a *conditioning input*, not a standalone predictor.

### 5.2 The minimal model matches the strongest prior baseline (Stage 3)

`unseen_ctx`, $r = 32$:

| Model | AUPRC | $\rho_{\mathrm{LFC}}$ | $\rho_{\text{n-sig}}$ |
|---|---|---|---|
| `global_mean` | $0.2349$ | $0.3504$ | — |
| `pert_mean` | $0.2533$ | $0.5865$ | $0.7021$ |
| `context_shift` | $0.2533$ | $0.4895$ | $0.7021$ |
| **cov_model (3 params)** | $\mathbf{0.3427}$ | $\mathbf{0.5937}$ | $\mathbf{0.7295}$ |
| A1: diagonal-only | $0.2916$ | $0.5866$ | $0.7234$ |
| A2: swapped-context $\Sigma$ | $0.3364$ | $0.5902$ | $0.7298$ |
| *Rhaister-O (published)* | *$0.344$* | *$0.591$* | *$0.741$* |
| *PIE (published SOTA)* | *$0.424$* | *$0.664$* | *$0.734$* |

A three-parameter model gains $+0.0894$ AUPRC over `pert_mean` ($+35\%$ relative), landing on Rhaister-O's published $0.344$ and closing roughly half the distance to PIE. Ablation **A1** (zero the off-diagonal) costs $0.3427 \to 0.2916$, replicating CIPHER's logic inside a predictor: the correlation structure is worth $+0.0511$ AUPRC.

### 5.3 Decomposing the gain — two caveats the headline hides

**(a) A third of the gain is the knocked-down gene itself.** The target gene is truly DE in $95.5\%$ of rows, and $f_{c,p}$'s entry at the target is $-\mathrm{Var}(p)$, a large value that ranks it first. Excluding the target gene from AUPRC: `pert_mean` $0.1966$, `cov_model` $0.2535$. So the gain splits into $+0.0319$ ("the knocked-down gene goes down") and $\mathbf{+0.0569}$ of genuine off-target structure.

**(b) Only $17.5\%$ of the gain is context-*specific* (ablation A2).** Contrasting own covariance against the **mean** of the three wrong contexts (an unbiased comparator; the maximum of noisy estimates is upward-biased and once reversed this verdict):

| | AUPRC | gain over `pert_mean` |
|---|---|---|
| own covariance | $0.3412$ | $+0.0888$ |
| wrong covariance | $0.3256$ | $+0.0732$ |
| **own $-$ wrong** | — | $\mathbf{+0.0156}$, $95\%$ CI $[+0.0140, +0.0172]$ |

$$\text{context-specific share} = \frac{0.0156}{0.0888} \approx 17.5\%.$$

A2 **passes**—the CI excludes zero—but weakly. Five-sixths of what the covariance channel buys is gene–gene structure *shared* across all four cell lines; one-sixth is the context-specificity the project is premised on. The parameter-free A2 ($+0.0244$) could not reveal this because, lacking a consensus baseline, it could not separate "covariance helps" from "*this* covariance helps."

### 5.4 The gain is regime-specific, and capacity is not the bottleneck

| regime | `pert_mean` AUPRC | cov_model AUPRC | A1 diag-only $\rho_{\mathrm{LFC}}$ |
|---|---|---|---|
| `unseen_ctx` | $0.2533$ | $\mathbf{0.3427}$ | $0.5866$ |
| `unseen_pert` | $0.2643$ | $0.2670$ | $\mathbf{0.5053}$ |
| `unseen_ctx_pert` | $0.2341$ | $0.2366$ | $\mathbf{0.4659}$ |

In both unseen-perturbation regimes the AUPRC gain collapses to $\sim +0.003$, and the diagonal-only ablation *beats* the full model on $\rho_{\mathrm{LFC}}$—there the entire effect is "the knocked-down gene goes down" and the off-diagonal is a net liability. The headline $0.3427$ is specific to `unseen_ctx`, the one regime where a cross-context consensus exists for the covariance to correct.

Generalizing the scalar to a seven-feature ridge model (channel, signed-sqrt and cubic transforms, control mean, log-variance, interaction, bias; fitted on blockwise-accumulated normal equations because the dense design matrix would be $\sim2$ TB) buys only $+0.0039$ AUPRC and a *worse* $\rho_{\mathrm{LFC}}$. **Capacity is not the limiting factor**; a deeper network would optimize against the same exhausted signal. One directional clue: the ridge's A2 gap ($0.0120$) exceeds the scalar's ($0.0063$), so adding the context's own first and second moments as explicit features is the only lever that increased the context-specific share.

### 5.5 Context-diversity screen across three corpora

**Separation is strongly sample-size dependent** (Replogle, re-measured at reduced $n$):

| cells per context | within-context floor | between-context | separation |
|---|---|---|---|
| $500$ | $0.537$ | $0.529$ | $+0.008$ |
| $1{,}000$ | $0.690$ | $0.623$ | $+0.067$ |
| $\mathbf{2{,}500}$ | $\mathbf{0.844}$ | $0.742$ | $\mathbf{+0.102}$ |
| $5{,}000$ | $0.916$ | $0.805$ | $+0.111$ |
| all ($\sim11$k) | $0.954$ | $0.837$ | $+0.117$ |

Any cross-corpus comparison must therefore hold the floor fixed. At matched floors:

| corpus | contexts | within-context floor | between-context | **separation** |
|---|---|---|---|---|
| Replogle (matched $n=2{,}500$) | $4$ | $0.844$ | $0.742$ | $\mathbf{+0.102}$ |
| **DepMap (16-line)** | $14$ | $0.844$ | $0.753$ | $\mathbf{+0.091}$ |
| GSE250378 (differentiation) | $3$ | $0.934$ | $0.858$ | $+0.076$ |

**Neither companion corpus is more context-diverse than the four Replogle lines.** Fourteen cancer lines spanning $11$ lineages separate slightly *less* than four immortalized lines at an identical floor. For the differentiation series this is intuitive in hindsight: three points in a four-day window are nearly the same context, so a time course tests whether $\Sigma$ *tracks* a trajectory, not whether distinct contexts differ. The strategic error was conflating "lineage depth" with "context diversity."

**Lineage ontology earns almost nothing.** On Replogle (A3), the gain of hierarchical over flat shrinkage is $-0.0008$; shrinkage helps only where the estimate is weak (HepG2 $\lambda^\star = 0.5$, K562 $\lambda^\star = 0.4$) while well-estimated contexts decline to shrink ($\lambda^\star = 1.0$). On DepMap, within-lineage overlap ($0.764$, $n = 3$ pairs) barely exceeds between-lineage ($0.752$, $n = 88$)—a lineage signal of $+0.011$. Both tests are underpowered but consistent: four contexts in two lineages give each exactly one sibling, and DepMap's repeated lineages are few.

### 5.6 Rigorous replication on DepMap confirms a bounded effect

Repeating ablation A2 on the DepMap panel—$14$ contexts, $91$ context pairs versus Replogle's $6$—using the authors' published SCEPTRE statistics and *real* DE calls (not a threshold on $|$effect$|$):

| metric | consensus | own $\Sigma$ | wrong $\Sigma$ | own $-$ wrong |
|---|---|---|---|---|
| AUPRC (real DE) | $0.3202$ | $0.3204$ | $0.3202$ | $+0.0002$, $95\%$ CI $[-0.0000, +0.0005]$ |
| $\rho$ over significant genes | $0.7258$ | $0.7260$ | $0.7257$ | $+0.0003$, $95\%$ CI $[-0.0001, +0.0008]$ |

The covariance channel adds nothing measurable ($\pm 0.0002$). This is a **null result with a mechanistic explanation**, not an artifact of preprocessing (the authors' own statistics give the same answer). Consensus alone reaches $\rho = 0.726$ here versus $0.587$ on Replogle: the DepMap library was chosen for *fitness* effects, so the responses large enough to pass the "$\ge10$ DE genes in $\ge 2$ lines" requirement are the strongly reproducible, context-*independent* ones (surviving targets are $29\%$ Strong dependencies vs $11\%$ among those filtered out). The selective dependencies—the context-dependent responses A2 needs—appear in too few lines to form a cross-context consensus. **A near-perfect consensus leaves no residual for a covariance correction to explain**, and the design puts the two requirements of the test in direct conflict.

> Where a model's gain is numerically zero, the "share" ratio is undefined; spuriously large printed shares ($98.8\%$, $189.1\%$, $112\%$) are ratios over a $\sim0$ denominator and are explicitly **not** quoted as results.

---

## 6. Pre-specified ablations and their verdicts

| # | Ablation | Tests | Verdict |
|---|---|---|---|
| **A1** | $\Sigma_c \to \mathrm{diag}(\Sigma_c)$ | CIPHER's off-diagonal test, inside a predictor | **Done.** Off-diagonal worth $+0.0511$ AUPRC ($0.3427 \to 0.2916$) |
| **A2** | Swap $\Sigma_c$ for another context's | Gain context-*specific* or just "covariance is nice"? | **Passes weakly.** $+0.0156$ AUPRC, $17.5\%$ of total gain; null on DepMap |
| **A3** | Flat vs hierarchical shrinkage | Does lineage pooling help? | **Fails.** hierarchical $-$ flat $= -0.0008$; ontology earns nothing |
| **A4** | Rank sweep | Is the $\sim$3-mode claim right? | **Done.** Optimum $r = 16$–$32$, not $256$ |
| A5 | Shot-noise correction on/off | Estimator robustness | pending |
| A6 | Linear-response feature on/off | Does the physics prior carry weight once a net exists? | partially (A1) |
| A7 | Consensus only (no neural correction) | How much the learned part adds | pending |

A2 is the project's load-bearing test, and the lesson is a reporting standard: **A2 must be reported as a share, not only a significance test.** A larger model that raised AUPRC by absorbing more context-*invariant* co-expression would improve the headline while weakening the thesis.

---

## 7. Discussion

Three claims are now supported by evidence rather than assertion.

1. **Context-conditioned covariance is a genuine, cheap conditioning signal.** A three-parameter model built on $\Sigma_c$ matches the strongest published prior baseline on unseen-context DE recovery ($0.3427$ vs Rhaister-O $0.344$), and the off-diagonal structure demonstrably carries the gain (A1). This is achievable from control cells alone, with no perturbation data for the target context.

2. **Context-*specific* covariance is real but bounded.** Only $17.5\%$ of the covariance gain on Replogle derives from using the *correct* context's wiring; the remainder is shared co-expression structure. The confidence interval excludes zero, so the effect is genuine—but it is small.

3. **The bound is a property of the biology at current data scales, not a limitation of our sample.** Two further corpora, selected specifically to increase context diversity, do not exceed the four cell lines already available when compared at a matched noise floor; and a lineage ontology earns essentially nothing in any of the three. This converts a one-corpus assertion into a three-corpus measurement.

**Relation to prior work.** CIPHER's $11$-fold off-diagonal ablation is reproduced qualitatively inside a predictor (A1), and its claim that covariance governs responses is upheld (A1, §5.1). What this study adds is the *context-conditioning* question CIPHER did not test: covariance helps, but swapping cell lines costs little, so the field's implicit hope that per-context covariance encodes large context-specific effects is not borne out at $\le 16$ immortalized contexts. This is a quantitative boundary on a widely asserted idea, and—given how confidently covariance is now called "non-negotiable"—a result worth reporting whichever way it had turned out.

**Limitations.** (i) The context-specific share is measured against the published cell-eval metric on Replogle only; the DepMap replication is a null whose cause (consensus saturation) is understood but which does not independently confirm the $17.5\%$. (ii) The learned model is intentionally minimal; a module-basis transformer (§8) has not been trained, though §5.4 shows added capacity does not help on current data. (iii) The one corpus that would decisively test the premise—genuinely distinct differentiating cell *types* with shared perturbations—does not yet exist publicly.

---

## 8. Forward plan

### 8.1 Immediate (model completion on existing data)

- **Module-basis trunk (Stage 3 full).** Project per-gene channels into the $r$ eigengene modules of $\Sigma_c$, run a small bidirectional transformer over $r \le 32$ tokens, decode to genes via $W_c$. Cost $O(r^2)$, not $O(G^2)$. Train the gated residual head $\hat{\ell}_{c,p} = \bar{\ell}_p + g_\theta(\cdot)\odot \mathrm{Net}_\theta(\cdot)$ and **re-run A2 as a share on the trained network**—the key open check, since a learned head could preserve or average away context-specificity.
- **Secondary metric, the context-specificity slope.** After removing the cross-context mean, regress predicted on measured residuals restricted to genes significant in $c$:
  $$\big(\hat{\ell}_{c,p} - \bar{\ell}_p\big) \sim \beta\,\big(\ell_{c,p} - \bar{\ell}_p\big),$$
  and report $\beta$ against the published anchors ($0.02$–$0.13$ for VCC top-ten; $1.02$ for a replicate). Target $\beta > 0.3$.
- **Remaining ablations** A5 (shot-noise correction) and A7 (consensus-only), to bound how much the learned part adds.

### 8.2 Contingent on data release

- **X-Atlas/Pisces iPSC Multi-Diff** ($10$ annotated differentiating cell types, $12{,}175$ perturbations) is the ideal test of the premise and the hierarchical estimator; it remains unreleased (HuggingFace placeholder; release-timeline issue open since 2026-04; not on the announced upload list). The context-diversity screen (§4.4) should be run on it *first*, before any modelling, as a one-number go/no-go.
- **DepMap for power, with a better response model.** The SCEPTRE $z$-score matrix exists; a corpus whose perturbations are selected for *context-dependence* (rather than fitness) would resolve the A2 share far more tightly than Replogle's six context pairs.

### 8.3 Reporting standard, adopted

Every future improvement reports the **A2 share** alongside the headline metric. A gain that raises AUPRC by absorbing context-invariant structure is a weaker result than its headline suggests, and the share is the only statistic that distinguishes the two.

---

## 9. Reproducibility

- **Estimator:** `progenitor_cov/covariance.py` (low-rank + diagonal, Woodbury likelihood, hierarchical shrinkage).
- **Metrics / harness:** `progenitor_cov/evaluate/metrics.py`, `harness.py`, validated against sklearn/scipy and three published numbers.
- **Models:** `progenitor_cov/evaluate/models.py` (`LinearResponseResidual`, `RidgeResidual`), `scripts/model.py`.
- **Companion corpora:** `progenitor_cov/data/neuro.py` (GSE250378 ambient-profile guide caller), `progenitor_cov/data/depmap.py`, `scripts/depmap_screen.py`, `scripts/depmap_a2.py`, `scripts/depmap_a2_sceptre.py`.
- **Tests:** $178$ passing, with explicit regression tests for every silent-corruption failure mode encountered (normalization order, non-unique symbols, barcode-intersection ordering, subspace-overlap dimension, leave-one-out consensus, block-size invariance).
- All random procedures seeded; all confidence intervals are bootstrap ($10{,}000$ resamples) over scored rows.

---

## References

1. Arc Institute. [Virtual Cell Challenge 2026 wrap-up](https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up). 2026.
2. Arc Institute. [PIE: Perturbation Inference Engine](https://doi.org/10.64898/2026.10.02.756297). 2026.
3. [CIPHER: covariance and linear-response prediction of perturbation outcomes](https://pmc.ncbi.nlm.nih.gov/articles/PMC12363937/). 2025.
4. Replogle et al. Genome-wide Perturb-seq. [Zenodo 13350497](https://zenodo.org/records/13350497) (scPerturb). 2022.
5. Nadig et al. Perturb-seq in HepG2 and Jurkat. GEO [`GSE264667`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667). 2025.
6. Sun et al. CROP-seq of autism-risk genes across cortical neurogenesis. GEO [`GSE250378`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250378). 2026.
7. Broad Institute. [Dissecting context-dependent cancer vulnerabilities using Perturb-seq](https://doi.org/10.64898/2026.08.24.746802); data [figshare 10.6084/m9.figshare.33273600](https://doi.org/10.6084/m9.figshare.33273600). 2026.
8. Arc Institute. [`cell-eval`](https://github.com/ArcInstitute/cell-eval) metric definitions.
9. Halko, Martinsson, Tropp. Finding structure with randomness: randomized algorithms for matrix decompositions. *SIAM Review* 53(2), 2011.
