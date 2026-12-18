import numpy as np
from zkfaith.explain import score, honest_reasons, occlusion_effects
from zkfaith.criteria import reference
from zkfaith.attacks import (
    query_extraction,
    recover_linear,
    output_extraction,
    surrogate,
)
from .common import cases, save


def main():
    rows = []
    for c, name, model, X, groups, G, B, tr, v, t, ids in cases():
        model.double()
        pool = X[np.r_[tr, v]].astype(float)
        x = pool[score(model, pool) < 0][:200]
        test = X[t].astype(float)
        truth = score(model, test) >= 0
        # B0 zero allows independent changes even in one-hot columns.
        b = B["zero"].astype(float)
        for k in c.ks:
            m, _ = honest_reasons(occlusion_effects(model, x, b, G), k)
            r = reference(model, x, b, m, G, c.tau_c, c.tau_s, c.c1_mode)
            notices = [
                (
                    a,
                    b,
                    G,
                    mask,
                    s,
                    r["c1"].slack[i],
                    r["c2"].slack[i],
                    r["values"][i],
                    c,
                )
                for i, (a, mask, s) in enumerate(zip(x, m, score(model, x)))
            ]
            points, scores = query_extraction(lambda a: score(model, a), x, b, G, m)
            linear = name == "LogReg"
            first = None
            if linear:
                true = np.r_[
                    model.weight.detach().numpy().flatten(), model.bias.detach().numpy()
                ]
                for i in range(1, len(x) + 1):
                    end = i * (len(G) + 3)
                    w, rank = recover_linear(points[:end], scores[:end])
                    if rank == len(true):
                        first = i
                        break
            for n in (10, 50, 100, 200):
                if n > len(x):
                    continue
                end = n * (len(G) + 3)
                for mode in ("query", "values_slack", "ids_slack", "ids_bits"):
                    a, y = (
                        (points[:end], scores[:end])
                        if mode == "query"
                        else output_extraction(notices[:n], mode)
                    )
                    estimate = surrogate(a, y, linear, c.seed).predict(test)
                    error = rank = None
                    if linear and mode == "query":
                        w, rank = recover_linear(a, y)
                        error = np.linalg.norm(w - true)
                        estimate = test @ w[:-1] + w[-1]
                    rows.append(
                        dict(
                            model=name,
                            k=k,
                            n=n,
                            mode=mode,
                            baseline="zero",
                            points=len(a),
                            agreement=((estimate >= 0) == truth).mean(),
                            rank=rank,
                            error=error,
                            first_full_rank=first if mode == "query" else None,
                        )
                    )
    save("e3_disclosure", rows)


if __name__ == "__main__":
    main()
