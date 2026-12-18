"""Exercise full-size plaintext experiments without writing research results."""

from contextlib import chdir
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import (
    common,
    run_e1_sensitivity,
    run_e2_adversarial,
    run_e3_disclosure,
    make_figures,
)


def synthetic():
    rng = np.random.default_rng(common.load().seed)
    df = pd.DataFrame(
        rng.normal(size=(1000, 7)), columns=["age"] + [f"x{i}" for i in range(6)]
    )
    for i, name in enumerate(
        ["foreign_worker", "personal_status"] + [f"cat{i}" for i in range(11)]
    ):
        df[name] = rng.choice(list("abcd")[: 2 + i % 3], len(df))
    y = df.age + df.x0 + (df.personal_status == "b") + rng.normal(size=len(df)) > -0.5
    return df, y.to_numpy(dtype=np.float32)


def main():
    out = Path("artifacts/synthetic")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree("configs", out / "configs", dirs_exist_ok=True)
    original = common.load_credit_g
    try:
        common.load_credit_g = synthetic
        with chdir(out), threadpool_limits(limits=1):
            for stage in (
                run_e1_sensitivity,
                run_e2_adversarial,
                run_e3_disclosure,
                make_figures,
            ):
                print("Synthetic", stage.__name__, flush=True)
                stage.main()
            p = Path("results/summary.md")
            p.write_text("# Synthetic software check only\n\n" + p.read_text())
            for file in sorted(Path("results").glob("*.csv")):
                df = pd.read_csv(file)
                assert set(df.model) == set(common.load().models)
                assert set(df.k) == set(common.load().ks)
                print(file, len(df))
    finally:
        common.load_credit_g = original


if __name__ == "__main__":
    main()
