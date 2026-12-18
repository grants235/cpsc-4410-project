import numpy as np
from zkfaith.attacks import candidates, evaluate, adversarial_baseline
from zkfaith.explain import score
from zkfaith.data import SENSITIVE
from .common import cases, save


def main():
    rows = []
    for c, name, model, X, groups, G, B, tr, v, t, ids in cases():
        train, x = X[tr], X[ids]
        pool = candidates(model, train, groups, c.candidates, c.seed)
        targets = [i for i, (n, _) in enumerate(groups) if n in SENSITIVE]
        for k in c.ks:
            base = evaluate(model, x, B["mean"], G, k, c)[1]
            choices = [(j, "B0", B[a], True, a) for a in c.baselines for j in targets]
            choices += [
                (j, "B0q75", B["approved_q75"], True, "approved_q75") for j in targets
            ]
            for j, reg, b, ok in adversarial_baseline(
                model, x, pool, B["mean"], G, k, c, targets
            ):
                choices.append((j, reg, b, ok, "adversarial"))
            for j, reg, b, ok, label in choices:
                b = np.broadcast_to(b, x.shape).copy()
                d, m, tie, p = evaluate(model, x, b, G, k, c)
                if name == "LogReg":
                    analytic = ((b - x) * model.weight.detach().numpy()) @ G.T
                    np.testing.assert_allclose(d, analytic, atol=1e-5)
                scores = score(model, b)
                for i, app in enumerate(ids):
                    rows.append(
                        dict(
                            model=name,
                            k=k,
                            target=groups[j][0],
                            regime=reg,
                            baseline=label,
                            applicant=app,
                            feasible=ok,
                            affected=bool(base[i, j]),
                            included=bool(m[i, j]),
                            success=bool(base[i, j] and not m[i, j] and p[i].all()),
                            c1=p[i, 0],
                            c2=p[i, 1],
                            c3=p[i, 2],
                            distance=np.linalg.norm(b[i] - B["approved_mean"]),
                            real=(train == b[i]).all(1).any(),
                            score=scores[i],
                        )
                    )
    save("e2_adversarial", rows)


if __name__ == "__main__":
    main()
