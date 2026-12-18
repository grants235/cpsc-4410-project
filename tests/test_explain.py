import numpy as np
from zkfaith.explain import honest_reasons, reset, format_notice


def test_reset(sample):
    X, _, _, G, *_ = sample
    assert np.array_equal(reset(X, X[0], np.zeros(20), G), X)
    assert np.all(reset(X, X[0], np.ones(20), G) == X[0])
    m, tie = honest_reasons(np.array([1, 3, 1]), 2)
    assert tie and list(m) == [1, 1, 0]
    assert format_notice(False, m, None, ["a", "b", "c"]) == "Denied because of a, b"
