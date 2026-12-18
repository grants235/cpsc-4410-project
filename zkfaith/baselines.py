import numpy as np
from .explain import score


def standard(model, train, groups):
    approved = train[score(model, train) >= 0]
    if not len(approved):
        raise ValueError("No approved training examples")
    center = approved.mean(0)
    typical = np.median(train, axis=0)
    for _, j in groups:
        if len(j) > 1:
            typical[j] = 0
            typical[j[train[:, j].sum(0).argmax()]] = 1
    q75 = np.quantile(approved, 0.75, axis=0).astype(train.dtype)
    for _, j in groups:
        if len(j) > 1:
            q75[j] = 0
            q75[j[approved[:, j].sum(0).argmax()]] = 1
    return dict(
        zero=np.zeros_like(center),
        mean=train.mean(0),
        typical=typical,
        approved_mean=center,
        approved_medoid=approved[np.linalg.norm(approved - center, axis=1).argmin()],
        approved_q75=q75,
    )
