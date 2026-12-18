"""Verify every stored E5 proof against its retained settings and key."""

import pandas as pd
from pathlib import Path
from .common import save
from zkfaith import zk


def main():
    rows = pd.read_csv("results/e5_runs.csv")
    if len(rows) != 288:
        raise ValueError("Expected 288 proof files")
    checks = []
    for r in rows.itertuples():
        proof = Path(r.proof_path)
        directory = Path(r.settings).parent
        valid = zk.verify(proof, directory)
        if not valid or proof.stat().st_size != r.proof_bytes:
            raise ValueError(f"Proof verification failed: {proof}")
        checks.append(
            dict(
                model=r.model,
                k=r.k,
                criteria=r.criteria,
                mode=r.mode,
                regime=r.regime,
                rep=r.rep,
                proof_path=r.proof_path,
                verified=valid,
            )
        )
    save("e5_verified", checks)
    print(len(checks), "saved benchmark proofs verified")


if __name__ == "__main__":
    main()
