from dataclasses import replace
import json
import numpy as np
from zkfaith.models import train
from zkfaith.config import load
from zkfaith.explain import score


def test_training(sample, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X, y, _, _, tr, v, t = sample
    # Config is loaded from the repository before changing working directory.
    from pathlib import Path

    c = replace(load(Path(__file__).parents[1] / "configs/default.yaml"), epochs=12)
    for name in c.models:
        model = train(name, X, y, (tr, v, t), c)
        metrics = json.loads((tmp_path / f"artifacts/models/{name}.json").read_text())
        assert 0 <= metrics["auc"] <= 1 and np.mean(score(model, X[v]) >= 0) == 0.7
