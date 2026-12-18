import numpy as np
import pandas as pd
import pytest
import torch
from zkfaith.config import load
from zkfaith.data import encode, attribute_groups, split


@pytest.fixture(scope="session")
def sample():
    c = load()
    torch.set_num_threads(1)
    torch.manual_seed(c.seed)
    r = np.random.default_rng(c.seed)
    df = pd.DataFrame({f"x{i}": r.normal(size=1000) for i in range(7)})
    for i in range(13):
        df[f"cat{i}"] = r.choice(["a", "b", "c"], 1000)
    y = (df.x0 + df.x1 + r.normal(size=1000) > 0).to_numpy(dtype=np.float32)
    tr, v, t = split(y, c.seed)
    X, names, groups = encode(df, tr)
    return X, y, groups, attribute_groups(groups), tr, v, t
