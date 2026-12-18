import copy
import json
from pathlib import Path
import torch
from torch import nn
from sklearn.metrics import roc_auc_score


def build(d, width):
    if not width:
        return nn.Linear(d, 1)
    return nn.Sequential(
        nn.Linear(d, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, 1),
    )


def train(name, X, y, indices, c):
    torch.manual_seed(c.seed)
    tr, v, t = indices
    model = build(X.shape[1], c.models[name])
    opt = torch.optim.Adam(model.parameters(), lr=c.lr)
    x, target = torch.tensor(X), torch.tensor(y[:, None])
    loss = nn.BCEWithLogitsLoss()
    best = float("inf")
    for epoch in range(c.epochs):
        opt.zero_grad()
        loss(model(x[tr]), target[tr]).backward()
        opt.step()
        with torch.no_grad():
            value = loss(model(x[v]), target[v]).item()
        if value < best:
            best, when, state = value, epoch, copy.deepcopy(model.state_dict())
        elif epoch - when >= c.patience:
            break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        scores = model(x[v]).flatten().sort().values
        i = len(v) - round(0.7 * len(v))
        threshold = scores[i - 1 : i + 1].mean()
        (model if isinstance(model, nn.Linear) else model[-1]).bias.sub_(threshold)
        s = model(x[t]).flatten().numpy()
        metrics = dict(
            auc=roc_auc_score(y[t], s),
            accuracy=float(((s >= 0) == y[t]).mean()),
            approval=float((model(x[v]) >= 0).float().mean()),
            threshold=threshold.item(),
            epoch=when + 1,
            config=vars(c),
        )
    p = Path("artifacts/models")
    p.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), p / f"{name}.pt")
    (p / f"{name}.json").write_text(json.dumps(metrics, indent=2))
    return model
