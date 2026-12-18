from itertools import combinations
import numpy as np
from scipy.stats import kendalltau
from zkfaith.attacks import evaluate
from zkfaith.data import SENSITIVE
from .common import cases, save


def main():
    rows, pairs = [], []
    for c, name, model, X, groups, G, B, tr, v, t, ids in cases():
        for k in c.ks:
            outcomes = {a: evaluate(model, X[ids], B[a], G, k, c) for a in c.baselines}
            for i, app in enumerate(ids):
                meta = dict(model=name, k=k, applicant=app)
                for a, (d, m, tie, passed) in outcomes.items():
                    rows.append(
                        dict(
                            **meta,
                            baseline=a,
                            tie=tie[i],
                            reasons=" ".join(str(j) for j in np.flatnonzero(m[i])),
                            c1=passed[i, 0],
                            c2=passed[i, 1],
                            c3=passed[i, 2],
                            **{
                                n: m[i, j]
                                for j, (n, _) in enumerate(groups)
                                if n in SENSITIVE
                            },
                        )
                    )
                for a, b in combinations(outcomes, 2):
                    d, m = outcomes[a][:2]
                    e, n = outcomes[b][:2]
                    intersection = m[i] @ n[i]
                    pairs.append(
                        dict(
                            **meta,
                            a=a,
                            b=b,
                            jaccard=intersection / (2 * k - intersection),
                            kendall=kendalltau(d[i], e[i]).statistic,
                        )
                    )
    save("e1_sensitivity", rows)
    save("e1_pairs", pairs)


if __name__ == "__main__":
    main()
