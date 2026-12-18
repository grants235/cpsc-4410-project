from itertools import product
from pathlib import Path
import os
from zkfaith.zk import srs_mode
import pandas as pd

from zkfaith.protocol import Regulator, Lender
from .common import cases, save


def main():
    checkpoint = Path("results/e5_runs.csv")
    rows = []
    if os.environ.get("ZKFAITH_RESUME") == "1" and checkpoint.exists():
        rows = pd.read_csv(checkpoint).to_dict("records")
        if any(r["srs_mode"] != srs_mode() for r in rows):
            raise ValueError("Cannot resume across different SRS modes")
    keys = ["model", "criteria", "k", "mode", "regime"]
    for c, name, model, X, groups, G, B, tr, v, t, ids in cases():
        b = B["approved_medoid"]
        for criteria, k, mode, regime in product(
            ["inference", "c12", "c123", "c1234"], c.ks, ("slack", "bits"), ("B0", "B1")
        ):
            policy = Regulator().publish(c, k, criteria, mode, regime, b)
            lender = Lender(name, model, G, b, policy)
            # Benchmark the direct scalar formula specified for C4.
            lender.module.stable_gap = False
            for rep in range(3):
                job = (name, criteria, k, mode, regime, rep)
                if any(tuple(row[a] for a in keys + ["rep"]) == job for row in rows):
                    continue
                print("Benchmark", job, flush=True)
                pub = lender.setup(X[v], fresh=True)
                proof = lender.respond(X[ids[0]]).proof
                metrics = {**lender.bench, **proof.timings}
                metrics["peak_rss"] = max(
                    lender.bench["peak_rss"], proof.timings["peak_rss"]
                )
                rows.append(
                    dict(
                        model=name,
                        criteria=criteria,
                        k=k,
                        mode=mode,
                        regime=regime,
                        rep=rep,
                        applicant=ids[0],
                        proof_path=str(proof.path),
                        **metrics,
                    )
                )
                save("e5_runs", rows)
                # The next timed setup generates another proving key. Preserve vk and proofs.
                (pub.directory / "pk").unlink()
                (pub.directory / "ready").unlink(missing_ok=True)
                if rep == 2:
                    summarize(rows, keys)


def summarize(rows, keys):
    med = pd.DataFrame(rows).groupby(keys, as_index=False).median(numeric_only=True)
    control = med[med.criteria == "inference"].drop(columns="criteria")
    by = [k for k in keys if k != "criteria"]
    med = med.merge(control[by + ["prove"]].rename(columns={"prove": "control"}), on=by)
    med["overhead"] = med.prove / med.control
    save("e5_cost", med)


if __name__ == "__main__":
    main()
