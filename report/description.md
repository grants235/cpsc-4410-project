---
title: Verifiable explanation faithfulness
subtitle: A German Credit case study
---

## Problem

An applicant can read the reasons on a denial notice but cannot ordinarily check how a confidential model used the corresponding attributes. This project tests three claims. Direct access to verification scores can disclose a model. A reference applicant can change the reasons for a fixed decision. A proof tied to a fixed model and reference could support independent checks with less disclosure.

## What counts as a faithful reason?

Let $s(x)$ denote the logit after shifting the approval threshold to zero. Each categorical attribute is one group, so changing a category replaces every corresponding indicator. For baseline $b$, define $d_j=s(x_{j \leftarrow b})-s(x)$. The lender reports the $k$ largest effects with stable index order.

Comprehensiveness requires the joint reset to improve the score by at least 0.5, or in the flip variant to reach approval. Sufficiency requires a nonpositive score when only the reported groups retain the applicant's values. Dominance compares the smallest selected effect with the largest omitted effect and separately checks that the selected minimum is nonnegative. Weak inequalities admit ties. Values mode discloses selected effects and the interaction gap $s(b)-s(x)-\sum_j d_j$.

E1 compares an encoded zero, training mean, typical profile, approved mean and approved medoid. It measures overlap, rank correlation, criterion passage and sensitive attribute frequency. E2 compares regulator choice with a single constrained lender choice and an applicant-specific search over 2,000 candidates. A successful removal must pass all criteria. An infeasible global search falls back to the mean and records infeasibility. Distances and real-row membership describe plausibility.

## What changed when the baseline changed?

OpenML credit-g version 1 contains 1,000 records. The stratified split reserved 700 for training, 150 for validation and 150 for testing. Training produced 61 encoded columns. Adjusting the bias gave each model a 70% validation approval rate. Test AUC was 0.756 for logistic regression, 0.763 for the width-16 network and 0.762 for the width-64 network. Test accuracy was 68.7%, 72.0% and 70.7% respectively. The corresponding numbers of denials were 44, 49 and 41.

Across baseline pairs the mean reason-set Jaccard similarity was 0.694. Personal status appeared in 16.0% of notices under the approved mean and 30.6% under the approved medoid. The stronger hypothesis that changing the baseline mattered more than changing the model was unsupported. For the 46 applicants denied by at least two models, at four reasons the mean overlap was 0.689 when changing baseline and 0.652 when changing model. A 2,000-draw paired applicant bootstrap gave an interval of approximately [-0.010, 0.083] for the difference. These comparisons hold the baseline name fixed across models, so model-dependent approved references can still vary.

E2 counted each applicant, model and reason count separately. Under the mean reference, age appeared nine times and personal status 48 times. Per-applicant search removed the target and passed all tests in every affected case. Global search did so for nine age cases and 45 personal-status cases. Every selected global reference was a training row. These searches use the evaluation cohort to choose a reference and therefore measure an in-sample possibility, not generalization to future applicants. Foreign-worker status never appeared under the mean, leaving its conditional removal rate undefined. It did appear under the zero reference. Binding the reference restricts subsequent changes while leaving room for manipulation at selection time.

## Disclosure

For a linear score, $d_j=w_j^T(b_j-x_j)$. A scalar feature with a nonzero change reveals its coefficient by division. A categorical reset gives one equation for a group. Stacking queried rows with an intercept identifies the model only at full column rank. Rare categories may keep that condition from holding. The experiment records rank and coefficient error. The completeness gap vanishes by additivity.

E3 compares 23 queried points per notice with increasingly restricted public outputs. Slack reports including the original score imply reset scores algebraically. Values also recover individual reset scores. Pass bits give weaker constraints. The surrogate uses a subset of these constraints, so its agreement measures one attack's success. It cannot bound all possible disclosure.

The first 200 denied training and validation examples left two encoded columns unobserved. Despite 4,600 queried scores, the design had rank 60 of 62. The recovered model agreed with 98.7% of test decisions. A separate coverage experiment greedily selected ten real rows spanning all encoded columns. With 230 scores the design had full rank and coefficient error below $3 \times 10^{-14}$. Nine selected rows were approvals. This second experiment assumes that queries can extend beyond ordinary denial notices.

In E3, reason IDs plus slacks reached 98% agreement for logistic regression at 200 notices. Revealing effects added little in that setting. The bits-only attack achieved just 29.3%, close to simply predicting denial for everyone. Its training data are selected for denials, and this weak attack does not establish privacy. The experiment explicitly includes the logit in slack mode. Its findings cannot be transferred directly to systems that omit the logit.

## Protocol and implementation

The regulator fixes thresholds, group definitions and a policy. B0 includes a public reference. B1 binds the reference with the model parameters. B2 permits a new reference per notice and serves as an attack control. The lender publishes a parameter digest before applications arrive. The applicant verifies the proof and checks the commitment, quantized input fields, reason mask, public reference where applicable, decision and criterion outputs. A mathematically valid proof can still describe a failed criterion.

The circuit evaluates stacked resets in one model call. It penalizes excluded entries before reducing the maximum, avoiding an in-circuit sort. The cost control uses a single score. C1 and C2 use three. Dominance uses 23 and the gap diagnostic adds the baseline score. Fixed-point rounding can flip a comparison near zero. The soundness experiment compares decoded outputs with independent double-precision calculations.

## Evidence and limits

EZKL 23.0.5 compiled the native comparisons and reductions. Hashed parameters and polynomial commitments both compiled in a toy probe. The measured protocol uses a deterministic hash. A locally generated testing SRS supported these KZG experiments because the managed shell could not download the public SRS. The party generating a reference string must be trusted in this setting. These measurements cannot demonstrate a secure production ceremony.

The trained models were evaluated on 150 held-out examples and 50 validation examples under 96 configurations. All 19,200 comparisons passed. Decisions and criterion bits matched exactly. Continuous outputs were checked with an absolute tolerance of $10^{-5}$.

E4 tests the original applicant, decision, baseline, model hash and reasons as well as proof integrity. Its agreement metric requires all five fields to agree for one applicant. E5 records three setups, proofs and verifications per configuration. The benchmark and proof tests shared the same machine during this evaluation. Load and memory pressure affect wall times, and the ratios are descriptive. Setup timing covers key generation separately from calibration. The following tables report the coverage of each experiment.

The course connection is the division between commitment binding (Chapters 2 and 6), knowledge soundness and zero knowledge (Chapters 4, 5 and 11), and the PLONK-style constraints and KZG commitments used through Halo2 (Chapters 8 and 9). Lookup constraints support nonlinear operations. The intended argument assumes a trusted circuit and verification key. A deterministic hash can permit guessing. Proof privacy also leaves public explanation leakage intact.

A policy maker still has to justify the baseline and the criteria. Passing these checks cannot establish legal adequacy. Future work could sample committed reference sets with Fiat–Shamir challenges, hide applications from the lender with homomorphic encryption (Chapter 17), or explore folding and sum-check for larger models (Chapters 14 and 15).
