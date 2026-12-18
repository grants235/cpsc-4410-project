import numpy as np
import torch


@torch.no_grad()
def score(model, x):
    return (
        model(torch.as_tensor(x, dtype=next(model.parameters()).dtype))
        .squeeze(-1)
        .numpy()
    )


def reset(x, b, m, G):
    mask = m @ G
    return x * (1 - mask) + b * mask


def occlusion_effects(model, x, b, G):
    points = x[..., None, :] * (1 - G) + np.asarray(b)[..., None, :] * G
    # Identical profiles have identical model scores even if the BLAS
    # kernels for a batch and a single row accumulate in different orders.
    difference = score(model, points) - score(model, x)[..., None]
    return np.where(np.all(points == x[..., None, :], axis=-1), 0.0, difference)


def honest_reasons(delta, k):
    if not 0 < k < delta.shape[-1]:
        raise ValueError("Invalid k")
    idx = np.argsort(-delta, axis=-1, kind="stable")
    m = np.zeros_like(delta)
    np.put_along_axis(m, idx[..., :k], 1, axis=-1)
    border = np.take_along_axis(delta, idx[..., k - 1 : k + 1], axis=-1)
    return m, border[..., 0] == border[..., 1]


def format_notice(y, m, values, names):
    if y:
        return "Approved"
    return "Denied because of " + ", ".join(
        names[i] + ("" if values is None else f" ({values[i]:+.4f})")
        for i in np.flatnonzero(m)
    )
