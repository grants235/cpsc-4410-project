from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass(frozen=True)
class Config:
    dataset: str
    seed: int
    k: int
    ks: list
    tau_c: float
    tau_s: float
    c1_mode: str
    L: float
    models: dict
    baselines: list
    epochs: int
    patience: int
    lr: float
    candidates: int
    tolerance: float


def load(path="configs/default.yaml"):
    c = Config(**yaml.safe_load(Path(path).read_text()))
    if (
        c.dataset != "credit-g"
        or c.c1_mode not in ("margin", "flip")
        or c.k not in c.ks
        or not all(0 < k < 20 for k in c.ks)
        or min(c.epochs, c.patience, c.lr, c.L, c.tolerance) <= 0
        or c.candidates < 700
    ):
        raise ValueError("Invalid experiment configuration")
    return c


def sets():
    return [
        yaml.safe_load(p.read_text())["criteria"]
        for p in sorted(Path("configs/criteria").glob("*.yaml"))
    ]
