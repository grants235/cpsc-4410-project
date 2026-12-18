"""Create compact figures and fill only completed result cells in the paper."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root = Path("results")
out = Path("report")


def read(name):
    p = root / (name + ".csv")
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def plot(ax, x, y, label, i):
    ax.plot(
        x,
        y,
        ["o-", "s--", "^-.", "D:"][i],
        ms=3,
        lw=1.0,
        label=label,
        color=["#063859", "#bd4d14", "#247865", "#674e90"][i],
    )


def main():
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )
    e3 = read("e3_disclosure")
    fig, ax = plt.subplots(figsize=(3.45, 1.86), layout="constrained")
    for i, (key, label) in enumerate(
        [
            ("query", "Direct queries"),
            ("values_slack", "Signed margins"),
            ("ids_slack", "IDs + margins"),
            ("ids_bits", "IDs + bits"),
        ]
    ):
        r = e3[(e3.model == "MLP_S") & (e3.k == 4) & (e3["mode"] == key)]
        plot(ax, r.n, r.agreement * 100, label, i)
    ax.set(
        xticks=[10, 50, 100, 200],
        ylim=(20, 100),
        ylabel="Agreement (%)",
        xlabel="Denial notices",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=2, fontsize=6.3, loc="center", framealpha=1, columnspacing=1)
    fig.savefig(out / "disclosure.pdf")
    plt.close(fig)
    a, b, c = read("e4_tamper"), read("e4_agreement"), read("e5_cost")
    lines = []
    for model, label in [("LogReg", "Linear"), ("MLP_S", "Small MLP")]:
        for regime in ("B0", "B1"):
            f = a[(a.model == model) & (a.regime == regime)] if len(a) else a
            z = b[(b.model == model) & (b.regime == regime)] if len(b) else b
            attack = f"{int(f.match.sum())}/200" if len(f) == 200 else "pending"
            agree = (
                f"{int(z.groupby('applicant').match.all().sum())}/150"
                if len(z) == 750
                else "pending"
            )
            lines.append(f"{label} & {regime} & {attack} & {agree} " + r"\\")
    (out / "soundness.tex").write_text("\n".join(lines) + "\n")
    if len(c) == 96:
        fig, ax = plt.subplots(figsize=(3.45, 1.65), layout="constrained")
        for i, (name, label) in enumerate(
            [("LogReg", "Linear"), ("MLP_S", "Small MLP"), ("MLP_M", "Medium MLP")]
        ):
            d = c[
                (c.model == name)
                & (c.k == 4)
                & (c.regime == "B1")
                & (c["mode"] == "bits")
            ]
            v = d.set_index("criteria").loc[["inference", "c12", "c123", "c1234"]]
            plot(ax, np.arange(4), v.prove, label, i)
        ax.set(
            yscale="log",
            xticks=range(4),
            xticklabels=["Score", "C1–2", "C1–3", "C1–4"],
            ylabel="Proving time (s)",
        )
        ax.set_yticks([1, 3, 10, 30, 60], labels=["1", "3", "10", "30", "60"])
        ax.grid(axis="y", alpha=0.25)
        ax.legend(
            ncol=3,
            frameon=False,
            fontsize=6.3,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
        )
        fig.savefig(out / "cost.pdf")
        plt.close(fig)
        (out / "cost-figure.tex").write_text(
            r"\includegraphics[width=\linewidth]{cost.pdf}"
        )
    else:
        (
            out / "cost-figure.tex"
        ).write_text(r"""\fbox{\parbox[c][1.28in][c]{.93\linewidth}{\centering
        \textit{Figure pending}\\[4pt] Median proving time for each model,\\
        from inference alone through C4.\\[4pt]
        \footnotesize The figure will appear when all 96 configurations have three measurements.}}""")


if __name__ == "__main__":
    main()
