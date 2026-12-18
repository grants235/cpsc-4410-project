import numpy as np
from zkfaith.attacks import (
    candidates,
    adversarial_baseline,
    evaluate,
    query_extraction,
    recover_linear,
)
from zkfaith.config import load
from zkfaith.models import build
from zkfaith.explain import score


def test_search_and_recovery(sample):
    X, _, groups, G, tr, v, t = sample
    c = load()
    model = build(X.shape[1], 0).double()
    x = X[t].astype(float)
    b = np.zeros(X.shape[1])
    m = evaluate(model, x, b, G, c.k, c)[1]
    points, scores = query_extraction(lambda a: score(model, a), x, b, G, m)
    w, rank = recover_linear(points, scores)
    assert rank == len(b) + 1
    np.testing.assert_allclose(w[:-1], model.weight.detach().numpy()[0], atol=1e-10)
    assert abs(w[-1] - model.bias.item()) < 1e-10
    pool = candidates(model, X[tr], groups, 720, c.seed)
    assert pool.shape == (720, X.shape[1])
    choices = list(
        adversarial_baseline(model, x[:3], pool, X[tr].mean(0), G, c.k, c, [0])
    )
    assert [row[1] for row in choices] == ["B2", "B1"]
