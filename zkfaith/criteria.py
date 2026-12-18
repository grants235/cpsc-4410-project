from dataclasses import dataclass
from copy import deepcopy
import numpy as np
from .explain import reset, score, occlusion_effects


@dataclass
class CriterionResult:
    slack: np.ndarray

    @property
    def passed(self):
        return self.slack >= 0


def reference(model, x, b, m, G, tau_c=0.5, tau_s=0, c1_mode="margin"):
    model = deepcopy(model).double()
    x, b, m, G = [np.asarray(a, dtype=float) for a in (x, b, m, G)]
    s = score(model, x)
    d = occlusion_effects(model, x, b, G)
    low = np.where(m, d, np.inf).min(-1)
    high = np.where(m, -np.inf, d).max(-1)
    r = score(model, reset(x, b, m, G))
    return dict(
        y=s >= 0,
        score=s,
        c1=CriterionResult(r if c1_mode == "flip" else r - s - tau_c),
        c2=CriterionResult(-score(model, reset(x, b, 1 - m, G)) - tau_s),
        c3=CriterionResult(low - high),
        positive=CriterionResult(low),
        values=d * m,
        gap=score(model, b) - s - d.sum(-1),
    )


def distributional(model, x, references, m, G, **kwargs):
    rows = [reference(model, x, b, m, G, **kwargs) for b in references]
    d = np.mean(
        [
            occlusion_effects(
                deepcopy(model).double(), np.asarray(x, float), np.asarray(b, float), G
            )
            for b in references
        ],
        axis=0,
    )
    low = np.where(m, d, np.inf).min(-1)
    return {
        **{
            key: CriterionResult(np.mean([r[key].slack for r in rows], axis=0))
            for key in ("c1", "c2")
        },
        "c3": CriterionResult(low - np.where(m, -np.inf, d).max(-1)),
        "positive": CriterionResult(low),
    }
