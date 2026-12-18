from pathlib import Path
import pandas as pd
import torch
from zkfaith.config import load
from zkfaith.data import load_credit_g, encode, split, attribute_groups
from zkfaith.models import train
from zkfaith.baselines import standard
from zkfaith.explain import score


def cases():
    torch.set_num_threads(1)
    c = load()
    df, y = load_credit_g()
    indices = split(y, c.seed)
    tr, v, t = indices
    X, _, groups = encode(df, tr)
    G = attribute_groups(groups)
    for name in c.models:
        model = train(name, X, y, indices, c)
        baselines = standard(model, X[tr], groups)
        denied = t[score(model, X[t]) < 0]
        yield c, name, model, X, groups, G, baselines, tr, v, t, denied


def save(name, rows):
    Path("results").mkdir(exist_ok=True)
    tmp = Path(f"results/{name}.csv.tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(Path(f"results/{name}.csv"))
