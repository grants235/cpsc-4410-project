"""Fail closed on incomplete grids, unexpected attack outcomes or low agreement."""

from itertools import product
from pathlib import Path
import pandas as pd
from zkfaith.config import load, sets
from .run_e4_tamper import agreement_summary


def validate(bits, attacks, runs, c):
    models = ["LogReg", "MLP_S"]
    regimes = ["B0", "B1"]
    cases = set(product(models, regimes))
    keys = ["model", "regime", "applicant"]
    summary = agreement_summary(bits)
    if (
        set(zip(summary.model, summary.regime)) != cases
        or not (summary.applicants == 150).all()
    ):
        raise ValueError("Missing full-test agreement measurements")
    if (
        not bits.groupby(keys)
        .field.apply(
            lambda fields: sorted(fields) == ["c1", "c2", "c3", "positive", "y"]
        )
        .all()
    ):
        raise ValueError("Missing or duplicated circuit fields")
    if not (summary.agreement >= 0.99).all():
        raise ValueError(
            "Below 99% applicant agreement. See results/e4_disagreements.csv"
        )
    counts = attacks.groupby(keys[:2]).applicant.nunique()
    expected = {
        "fake_reasons",
        "mask_edit",
        "wrong_decision",
        "replay",
        "bad_count",
        "nonbinary",
        "model_swap",
        "baseline_swap",
        "corruption",
        "instance_edit",
    }
    if (
        set(counts.index) != cases
        or not (counts == 20).all()
        or not attacks.groupby(keys)
        .attack.apply(lambda a: len(a) == len(expected) and set(a) == expected)
        .all()
    ):
        raise ValueError("Incomplete tampering grid")
    if not (attacks.observed == attacks.expected).all():
        raise ValueError("Unexpected tampering result")
    cols = ["model", "criteria", "k", "mode", "regime", "rep"]
    grid = set(product(c.models, sets(), c.ks, ["slack", "bits"], regimes, range(3)))
    if (
        len(runs) != len(grid)
        or set(runs[cols].itertuples(index=False, name=None)) != grid
    ):
        raise ValueError("Incomplete benchmark grid")
    if (
        not (
            runs[
                [
                    "setup",
                    "prove",
                    "verify",
                    "peak_rss",
                    "proof_bytes",
                    "logrows",
                    "rows",
                ]
            ]
            > 0
        )
        .all()
        .all()
    ):
        raise ValueError("Invalid cost measurement")
    return summary


def main():
    def read(name):
        return pd.read_csv(Path("results") / (name + ".csv"))

    checks = read("circuit_checks")
    if checks.failed.any() or checks.boundary.any() or len(checks) != 19200:
        raise ValueError("Incomplete or failed float checks")
    raw, audited = read("e4_agreement"), read("e4_audit")
    pd.testing.assert_frame_equal(
        raw, audited, check_exact=False, rtol=1e-12, atol=1e-12
    )
    print(validate(raw, read("e4_tamper"), read("e5_runs"), load()))


if __name__ == "__main__":
    main()
