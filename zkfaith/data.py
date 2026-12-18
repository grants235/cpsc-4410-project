import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SENSITIVE = {"age", "foreign_worker", "personal_status"}


def load_credit_g():
    d = fetch_openml(name="credit-g", version=1, data_home="data", as_frame=True)
    return d.data, (d.target == "good").to_numpy(dtype=np.float32)


def split(y, seed):
    train, rest = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=y[rest], random_state=seed
    )
    return train, val, test


def attribute_groups(groups):
    G = np.zeros((len(groups), sum(len(j) for _, j in groups)), np.float32)
    for i, (_, j) in enumerate(groups):
        G[i, j] = 1
    return G


def encode(df, fit_on):
    blocks, names, groups = [], [], []
    for name in df:
        numeric = name in df.select_dtypes(include="number")
        enc = (
            StandardScaler()
            if numeric
            else OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        )
        col = df[[name]]
        enc.fit(col.iloc[fit_on])
        block = enc.transform(col)
        groups.append((name, list(range(len(names), len(names) + block.shape[1]))))
        names.extend(enc.get_feature_names_out())
        blocks.append(block)
    return np.hstack(blocks).astype("float32"), names, groups
