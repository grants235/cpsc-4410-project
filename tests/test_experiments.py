from dataclasses import replace
import pandas as pd
from zkfaith.models import build
from zkfaith.config import load
from zkfaith.baselines import standard
from zkfaith.explain import score


def test_plaintext_pipeline(sample, tmp_path, monkeypatch):
    from scripts import (
        run_e1_sensitivity as e1,
        run_e2_adversarial as e2,
        run_e3_disclosure as e3,
        make_figures,
    )

    X, y, groups, G, tr, v, t = sample
    groups = list(groups)
    for i, n in enumerate(["age", "foreign_worker", "personal_status"]):
        groups[i] = (n, groups[i][1])
    c = replace(load(), ks=[2], candidates=710)
    model = build(X.shape[1], 0)
    b = standard(model, X[tr], groups)
    ids = t[score(model, X[t]) < 0][:5]
    monkeypatch.chdir(tmp_path)

    def cases():
        yield c, "LogReg", model, X, groups, G, b, tr, v, t, ids

    for stage in (e1, e2, e3):
        monkeypatch.setattr(stage, "cases", cases)
        stage.main()
    make_figures.main()
    assert len(pd.read_csv("results/e1_pairs.csv")) == 50
    assert len(pd.read_csv("results/e2_adversarial.csv")) == 105
    assert (tmp_path / "results/figures/e3_disclosure.pdf").exists()
