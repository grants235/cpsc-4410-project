import numpy as np
from zkfaith.baselines import standard
from zkfaith.models import build
from zkfaith.explain import score


def test_standard(sample):
    X, _, groups, G, tr, *_ = sample
    model = build(X.shape[1], 0)
    b = standard(model, X[tr], groups)
    assert len(b) == 5
    assert (X[tr] == b["approved_medoid"]).all(1).any()
    assert score(model, b["approved_medoid"]) >= 0
    np.testing.assert_allclose(b["mean"], X[tr].mean(0))
    assert all(b["typical"][j].sum() == 1 for _, j in groups if len(j) > 1)
