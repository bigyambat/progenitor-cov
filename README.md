# ProgenitorCov

**Hierarchically-shrunk, context-conditioned gene covariance for predicting perturbation responses
in unseen cellular contexts.**

> Status: planning. See [`PLAN.md`](PLAN.md) for the full technical plan. No implementation yet.

---

## The problem

Every leading single-cell perturbation model predicts approximately the *cross-context average*
response to a gene knockdown. The context-specific component — the entire point of a virtual cell —
is largely missing.

Arc Institute's [Virtual Cell Challenge 2026 wrap-up](https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up)
(Nov 2026), analysing the top ten entries:

> the line-specific component of the response that the models did predict was small (**a slope of
> 0.02 to 0.13**, compared with 1.02 for a replicate)

Meanwhile the current best model for unseen-context generalization,
[PIE](https://doi.org/10.64898/2026.10.02.756297), represents a cellular context as a text embedding
of its Cellosaurus entry plus **control-cell mean expression**. Its own Shapley ablation shows those
context channels are nearly inert.

## The idea

Condition on the **second moment**, not just the mean.

[CIPHER](https://pmc.ncbi.nlm.nih.gov/articles/PMC12363937/) showed via linear response theory that
baseline gene–gene covariance in unperturbed cells governs transcriptome-wide perturbation outcomes,

$$\Delta X = \Sigma u$$

and that zeroing the off-diagonals — while keeping per-gene variances — degrades prediction
**11-fold**. No perturbation-prediction model currently conditions on $\Sigma_c$.

ProgenitorCov combines a meta-analytic consensus transfer (the statistical floor, mirroring what won
VCC 2026) with a neural correction conditioned on a **low-rank, hierarchically-shrunk estimate of the
target context's covariance**. Because $\Sigma_c$ is rank-deficient from $O(10^4)$ control cells,
each context shrinks toward its parent in a cell ontology:

$$\Sigma_c = \lambda_c \hat{\Sigma}_c + (1-\lambda_c)\,\Sigma_{\mathrm{parent}(c)}$$

That is the "progenitor-conditioned" part — stated as an estimator, not a training curriculum.

## Benchmark

Replogle–Nadig leave-one-cell-line-out (K562, RPE1, HepG2, Jurkat), following PIE's protocol and
scored with [`cell-eval2`](https://github.com/ArcInstitute/cell-eval2).

| Model | AUPRC | Spearman LFC | Spearman effect size |
|---|---|---|---|
| Rhaister-O | 0.344 | 0.591 | **0.741** |
| PIE (SOTA) | **0.424** | **0.664** | 0.734 |
| ProgenitorCov — target | > 0.45 | > 0.68 | ≥ 0.74 |

Headline secondary metric: the **context-specificity slope** $\beta$, measuring the thing the field
admits it is missing (0.02–0.13 for VCC 2026's top ten; 1.02 for an experimental replicate).

## Falsification

Ablation **A2** — swap $\Sigma_c$ for a different context's covariance. If performance does not drop,
the covariance channel carries no context-specific signal and the central hypothesis is dead. This is
scheduled before the neural module is built.

## Data

All public: [Replogle 2022](https://zenodo.org/records/13350497) (CC BY 4.0),
[Nadig 2025](https://www.nature.com/articles/s41588-025-02169-3) (GEO `GSE264667`), with a secondary
corpus adding H1 hESC, KOLF2.1J iPSC, HCT116 and HEK293T.

## License

TBD.
