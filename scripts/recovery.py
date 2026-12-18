"""Separate coverage diagnostic, leaving the random-order E3 sample unchanged."""

import numpy as np
from .common import cases, save
from zkfaith.attacks import query_extraction, recover_linear
from zkfaith.explain import score, honest_reasons, occlusion_effects


def main():
    c, name, model, X, groups, G, B, tr, v, t, ids = next(cases())
    assert name == "LogReg"
    model.double()
    b = B["zero"].astype(float)
    pool = X[np.r_[tr, v]].astype(float)
    denied = pool[score(model, pool) < 0]
    truth = np.r_[model.weight.detach().numpy().ravel(), model.bias.item()]
    rows = []
    for k in c.ks:
        for label, x in [("denied", denied[:200]), ("coverage", pool)]:
            if label == "coverage":
                # Greedily select real rows spanning all observed encoded columns.
                missing = np.ones(G.shape[1], bool)
                selected = []
                while missing.any():
                    row = x[np.count_nonzero(x[:, missing], axis=1).argmax()]
                    if not row[missing].any():
                        break
                    selected.append(row)
                    missing &= row == 0
                x = np.array(selected)
            m, _ = honest_reasons(occlusion_effects(model, x, b, G), k)
            pts, y = query_extraction(lambda a: score(model, a), x, b, G, m)
            w, rank = recover_linear(pts, y)
            rows.append(
                dict(
                    model=name,
                    k=k,
                    sample=label,
                    applicants=len(x),
                    approved=int((score(model, x) >= 0).sum()),
                    queries=len(pts),
                    rank=rank,
                    parameters=len(w),
                    error=np.linalg.norm(w - truth),
                    missing_columns=" ".join(str(i) for i in np.flatnonzero(~x.any(0))),
                )
            )
    save("e3_recovery", rows)


if __name__ == "__main__":
    main()
