# Project status

Run `make status` for counts from the latest saved checkpoints.

| Stage | Evidence | Status |
| --- | --- | --- |
| M0 | Python 3.11.9 under .venv, EZKL 23.0.5, toy proof verified. Comparison, reduction, hashed and polycommit probes compiled. | Passed with a locally generated testing SRS. The download route was blocked by managed DNS. |
| M1 | All 1,000 German Credit rows loaded. Three trained models and metrics under artifacts/models. | Passed |
| M2 | 96 configurations on 200 rows. All 19,200 comparisons passed with no boundary exceptions. | Passed |
| M3 | LogReg and MLP_S in B0 and B1, field binding, 20 LogReg proofs checked against floating point. | Passed |
| M4 | All four slow tests passed in 21 minutes 33 seconds. Sixteen fast tests passed after the identity fix. The toy proof was rerun. | Passed |
| M5 | E1–E3 measured, including 2,000 candidates per model, matched comparisons and a rank diagnostic. | Complete |
| M6 | E4 tampering and fixed-point agreement, E5 setup and proving costs. | 800/800 expected rejections. All 288 benchmark repetitions completed. |
| M7 | Revised report, first draft, AI-use statement, CSV analysis, figures and PDF. | Three-page IEEE-style paper compiled. Acceptance checks passed. |

The testing SRS is unsuitable for a production deployment. The commitment is deterministic. The optional C5 extension covers plaintext averaging only. The extra dataset and hand-written Fiat–Shamir extension are outside the required milestones.


The final reference replay matched all 600 model-regime-applicant records. The previous measurements and draft are retained locally in artifacts/pre-identity. Replaying the saved inputs verified all 80 E4 proofs and all 600 witness outputs. The fixed-point proof graphs were unchanged. Costs are measurements on a shared machine.
The managed workspace denied writing .git, so this folder is delivered as a source tree and ZIP without Git history.
