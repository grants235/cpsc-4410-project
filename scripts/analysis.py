"""Matched comparisons generated from E1 records."""

from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from .common import save


def compare(e):
    rows = []
    for (app, k), frame in e.groupby(["applicant", "k"]):
        for a, b in combinations(frame.itertuples(), 2):
            if (a.model == b.model) == (a.baseline == b.baseline):
                continue
            x, y = [set(str(r.reasons).split()) for r in (a, b)]
            rows.append(
                dict(
                    applicant=app,
                    k=k,
                    change="baseline" if a.model == b.model else "model",
                    model_a=a.model,
                    model_b=b.model,
                    baseline_a=a.baseline,
                    baseline_b=b.baseline,
                    jaccard=len(x & y) / len(x | y),
                    verdict_changed=(a.c1, a.c2, a.c3) != (b.c1, b.c2, b.c3),
                )
            )
    return pd.DataFrame(rows)


def bootstrap(frame, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for k, part in frame.groupby("k"):
        for metric in ("jaccard", "verdict_changed"):
            paired = (
                part.groupby(["applicant", "change"])[metric].mean().unstack().dropna()
            )
            if not {"model", "baseline"} <= set(paired):
                continue
            diff = (paired.baseline - paired.model).to_numpy()
            draws = rng.choice(diff, size=(2000, len(diff))).mean(1)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            rows.append(
                dict(
                    k=k,
                    metric=metric,
                    applicants=len(paired),
                    baseline=paired.baseline.mean(),
                    model=paired.model.mean(),
                    difference=diff.mean(),
                    low=lo,
                    high=hi,
                )
            )
    return pd.DataFrame(rows)


def main():
    from zkfaith.config import load

    r = compare(pd.read_csv(Path("results/e1_sensitivity.csv")))
    save("e1_matched", r)
    save("e1_intervals", bootstrap(r, load().seed))


if __name__ == "__main__":
    main()
