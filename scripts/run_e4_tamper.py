import os
from pathlib import Path
import pandas as pd
from zkfaith import zk
from zkfaith.bench import Bench
from zkfaith.protocol import Regulator, Lender, Applicant
from zkfaith.attacks import tamper, swapped_lenders
from zkfaith.criteria import reference
from zkfaith.circuit import FIELDS
from .common import cases, save


def agreement_summary(bits):
    per_notice = bits.groupby(["model", "regime", "applicant"]).match.all()
    return (
        per_notice.groupby(level=[0, 1])
        .agg(["size", "mean"])
        .reset_index()
        .rename(columns={"size": "applicants", "mean": "agreement"})
    )


def checkpoint(name):
    path = Path(f"results/{name}.csv")
    if os.getenv("ZKFAITH_RESUME") == "1" and path.exists():
        rows = pd.read_csv(path)
        if not (rows.srs_mode == zk.srs_mode()).all():
            raise ValueError("Inconsistent reference strings")
        return rows.to_dict("records")
    return []


def main():
    attacks, bits = checkpoint("e4_tamper"), checkpoint("e4_agreement")
    for c, name, model, X, groups, G, B, tr, v, t, ids in cases():
        if name == "MLP_M":
            continue
        b = B["approved_medoid"]
        for regime in ("B0", "B1"):
            policy = Regulator().publish(c, c.k, "c123", "bits", regime, b)
            lender = Lender(name, model, G, b, policy)
            pub = lender.setup(X[v])
            swaps = swapped_lenders(lender)
            settings = zk.read(pub.directory / "settings.json")

            def done(rows):
                return {
                    r["applicant"]
                    for r in rows
                    if r["model"] == name and r["regime"] == regime
                }

            scored, attacked = done(bits), done(attacks)
            for app in t:
                if app in scored and (app not in ids[:20] or app in attacked):
                    continue
                x = X[app]
                meta = dict(
                    model=name,
                    regime=regime,
                    applicant=app,
                    k=c.k,
                    baseline="approved_medoid",
                    srs_mode=zk.srs_mode(),
                    ezkl=settings["version"],
                    settings=str(pub.directory / "settings.json"),
                    logrows=settings["run_args"]["logrows"],
                )
                m = lender.mask(x)
                if app in ids[:20]:
                    print("Tamper", name, regime, app, flush=True)
                    notice = lender.respond(x, m)
                    z = notice.outputs
                    source = notice.proof.path
                else:
                    # Agreement requires circuit evaluation only. Save the actual
                    # fixed-point witness for each additional test applicant.
                    folder = zk.witness(
                        pub.directory, lender.module.inputs(x, m, b), Bench()
                    )
                    source = folder / "witness.json"
                    z = zk.decode(zk.read(source)["outputs"][0], settings, pub.count)
                if app not in scored:
                    ref = reference(model, x, b, m, G, c.tau_c, c.tau_s, c.c1_mode)
                    expected = [ref["y"]] + [ref[key].passed for key in FIELDS["c123"]]
                    for key, bit, value in zip(
                        ("y", *FIELDS["c123"]), expected, z, strict=True
                    ):
                        bits.append(
                            dict(
                                **meta,
                                field=key,
                                expected=int(bit),
                                actual=value,
                                match=bit == value,
                                source=str(source),
                                slack=float(ref["score"])
                                if key == "y"
                                else ref[key].slack,
                            )
                        )
                    save("e4_agreement", bits)
                if app in ids[:20] and app not in attacked:
                    other = X[t[0] if app != t[0] else t[1]]
                    for attack, bad, subject, want in tamper(
                        lender, x, other, notice, swaps
                    ):
                        got = Applicant().verify(bad, subject, pub).reason
                        attacks.append(
                            dict(
                                **meta,
                                attack=attack,
                                expected=want,
                                observed=got,
                                match=want == got,
                                proof_path=str(bad.proof.path),
                            )
                        )
                    save("e4_tamper", attacks)
            frame = pd.DataFrame(bits)
            save("e4_by_model", agreement_summary(frame))
            save("e4_disagreements", frame[~frame.match])


if __name__ == "__main__":
    main()
