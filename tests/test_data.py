import numpy as np
import pandas as pd
from zkfaith.data import encode


def test_data(sample):
    X, y, g, G, tr, v, t = sample
    assert G.shape == (20, 46) and X.dtype == np.float32
    assert list(map(len, [tr, v, t])) == [700, 150, 150]
    assert np.all(G.sum(0) == 1)
    a, n, _ = encode(pd.DataFrame(dict(a=[1, 3, 99], b=["x", "y", "z"])), [0, 1])
    assert a[-1].tolist() == [97, 0, 0] and "b_z" not in n
