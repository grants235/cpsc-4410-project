"""Summarize atomic checkpoints without interrupting a running experiment."""

from pathlib import Path
import pandas as pd


def main():
    root = Path("results")

    def csv(name):
        p = root / (name + ".csv")
        return pd.read_csv(p) if p.is_file() else pd.DataFrame()

    for file in ("e1_sensitivity", "e2_adversarial", "e3_disclosure"):
        print(file, len(csv(file)), "rows")
    t = csv("e4_tamper")
    if len(t):
        print(f"E4 tampering {len(t)}/800, {sum(~t.match)} unexpected outcomes")
        print(t.groupby(["model", "regime"]).match.agg(["size", "sum"]))
    b = csv("e4_agreement")
    if len(b):
        joint = b.groupby(["model", "regime", "applicant"]).match.all()
        print(f"E4 agreement {len(joint)}/600, {sum(~joint)} disagreements")
    audit = csv("e4_audit")
    if len(audit) and audit.source.tolist() == b.source.tolist():
        joint = audit.groupby(["model", "regime", "applicant"]).match.all()
        print(f"E4 audited agreement {int(joint.sum())}/{len(joint)}")
    runs = csv("e5_runs")
    if len(runs):
        groups = runs.groupby(
            ["model", "criteria", "k", "mode", "regime"]
        ).rep.nunique()
        print(
            f"E5 {len(runs)}/288 repetitions, {sum(groups == 3)}/96 configurations complete"
        )
        print(
            runs.groupby(["model", "criteria"]).prove.agg(["size", "median"]).round(2)
        )


if __name__ == "__main__":
    main()
