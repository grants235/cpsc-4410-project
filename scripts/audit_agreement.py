"""Re-evaluate all E4 predictions directly from the saved witnesses and proofs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from .common import cases, save
from .run_e4_tamper import agreement_summary
from zkfaith import zk
from zkfaith.circuit import FIELDS, export_onnx
from zkfaith.protocol import Lender, Regulator
from zkfaith.criteria import reference


def main(refresh=False):
    records = pd.read_csv("results/e4_agreement.csv")
    measurements = []
    for c, name, model, X, groups, G, B, tr, v, t, ids in cases():
        if name == "MLP_M":
            continue
        b = B["approved_medoid"]
        for regime in ("B0", "B1"):
            block = records[(records.model == name) & (records.regime == regime)]
            if set(block.applicant) != set(t) or block.settings.nunique() != 1:
                raise ValueError("Expected the full test set for a single circuit")
            directory = Path(block.settings.iloc[0]).parent
            settings = zk.read(directory / "settings.json")
            policy = Regulator().publish(c, c.k, "c123", "bits", regime, b)
            lender = Lender(name, model, G, b, policy)
            with TemporaryDirectory() as folder:
                onnx = Path(folder) / "check.onnx"
                export_onnx(lender.module, onnx, fixed_point=True)
                if onnx.read_bytes() != (directory / "model.onnx").read_bytes():
                    raise ValueError("Stored circuit differs from the proof graph")
            for app, rows in block.groupby("applicant", sort=False):
                path = Path(rows.source.iloc[0])
                m = lender.mask(X[app])
                args = lender.module.inputs(X[app], m, b)
                witness = zk.read(path.with_name("witness.json"))
                if zk.encode(args, settings) != sum(witness["inputs"], []):
                    raise ValueError("Witness does not bind the current inputs")
                outputs = zk.decode(witness["outputs"][0], settings, 5)
                if path.name == "proof.json":
                    if not zk.verify(path, directory):
                        raise ValueError("Invalid proof")
                    np.testing.assert_array_equal(
                        zk.decode(zk.fields(path), settings, 5), outputs
                    )
                ref = reference(model, X[app], b, m, G, c.tau_c, c.tau_s, c.c1_mode)
                for field, actual in zip(("y", *FIELDS["c123"]), outputs, strict=True):
                    (item,) = rows[rows.field == field].to_dict("records")
                    if item["actual"] != actual:
                        raise ValueError("Saved output changed")
                    slack = float(ref["score"] if field == "y" else ref[field].slack)
                    expected = int(slack >= 0)
                    measurements.append(
                        dict(
                            item,
                            actual=actual,
                            expected=expected,
                            slack=slack,
                            match=actual == expected,
                        )
                    )
            print(name, regime, "checked", len(block) // 5, "records", flush=True)
    df = pd.DataFrame(measurements)
    save("e4_audit", df)
    save("e4_audited_by_model", agreement_summary(df))
    if refresh:
        save("e4_agreement", df)
        save("e4_by_model", agreement_summary(df))
        save("e4_disagreements", df[~df.match])
    print(agreement_summary(df))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Regenerate agreement CSVs from the saved proof and witness outputs.",
    )
    main(parser.parse_args().refresh)
