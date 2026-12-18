# Proving an Explanation Faithful in Zero Knowledge

A lender that denies someone credit has to explain why. This project builds a system in which the lender proves, in zero knowledge, that its stated reasons are *faithful* to its model — without revealing the model's weights or the reference profile those reasons are checked against.

**Read the report:** [`report/paper.pdf`](report/paper.pdf) (source: [`report/paper.tex`](report/paper.tex)). It covers the motivation, the protocol, the circuit, and all the experiments; this file just gets the code running.

**Headline result:** committing to a reference profile only guarantees that a lender was *consistent*, not that the profile was *reasonable*. A lender who searches for a single favorable profile to commit to in advance can still omit a sensitive attribute from 45 of 48 affected explanations — almost as often as a lender with no commitment at all (48 of 48).

## Layout

- `zkfaith/` — plaintext layer (data, models, baselines, criteria), the circuit module, the EZKL proof pipeline, and the protocol/attack code.
- `scripts/` — one driver per experiment (`run_e1_sensitivity.py` … `run_e5_cost.py`), plus `make_figures.py` and `paper_assets.py`, which build the report's figures.
- `tests/` — plaintext and circuit tests (fast) plus proof tests (slow, marked `zk`).
- `configs/` — dataset, seeds, thresholds, and criteria-set configuration.
- `results/` — CSVs, figures, and `summary.md` written by the experiment drivers.
- `report/` — the paper and its figures.

## Reproducing

```sh
make install                # create .venv, install pinned dependencies
make test                   # fast plaintext and circuit tests
make test-zk                # slow proof tests
make experiments            # E1-E5
make figures report paper   # regenerate figures, summary.md, and the paper
```

`make reproduce` runs the full sequence from a clean checkout. The proof experiments (E4-E5) are slow and use real disk and memory; `make plaintext` reruns just E1-E3 if that's all you need.

By default, `make` generates a local, non-production KZG reference string (`ZKFAITH_SRS=local-test`); set `ZKFAITH_SRS=download` to use a real one. `artifacts/` holds trained models, keys, and proofs — it's gitignored and should never be distributed, since it contains the model weights and reference profiles the report's proofs are built around.

`PROGRESS.md` tracks milestone status.
