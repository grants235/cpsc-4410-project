from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root = Path("results")


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(root / "figures" / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def table(df):
    cols = list(df.columns)
    lines = [cols, ["---"] * len(cols), *df.round(4).values.tolist()]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def main():
    (root / "figures").mkdir(parents=True, exist_ok=True)

    def read(name):
        return pd.read_csv(root / f"{name}.csv")

    e1 = read("e1_sensitivity")
    pairs = read("e1_pairs")
    e2 = read("e2_adversarial")
    e3 = read("e3_disclosure")
    lines = [
        "# Experimental results",
        "Rates pool applicant rows across both k settings unless grouped.",
        f"Mean reason overlap was {pairs.jaccard.mean():.3f}. Mean Kendall correlation was {pairs.kendall.mean():.3f}.",
    ]
    names = list(e1.baseline.unique())
    models = list(e1.model.unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(5 * len(models), 5), squeeze=False
    )
    for ax, model in zip(axes[0], models):
        mat = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
        for (a, b), value in (
            pairs[pairs.model == model].groupby(["a", "b"]).jaccard.mean().items()
        ):
            mat.loc[a, b] = mat.loc[b, a] = value
        ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
        ax.set(
            xticks=range(len(names)),
            yticks=range(len(names)),
            yticklabels=names,
            title=model,
        )
        ax.set_xticklabels(names, rotation=50, ha="right")
        for i, j in np.ndindex(mat.shape):
            val = mat.iloc[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color="white" if val > 0.6 else "black",
            )
    save(fig, "e1_overlap")
    for name, cols in [
        ("pass", ["c1", "c2", "c3"]),
        ("sensitive", ["age", "personal_status", "foreign_worker"]),
    ]:
        ax = (
            e1.groupby("baseline")[cols]
            .mean()
            .plot.bar(rot=25, ylim=(0, 1), ylabel="Fraction of denials")
        )
        save(ax.figure, "e1_" + name)
    e2["choice"] = np.where(e2.regime == "B0", "B0 " + e2.baseline, e2.regime)
    ax = (
        e2.groupby(["target", "choice"])
        .included.mean()
        .unstack()
        .plot.bar(rot=0, ylabel="Fraction including target")
    )
    ax.legend(bbox_to_anchor=(1, 1))
    save(ax.figure, "e2_target")
    lines += [
        "## Baseline manipulation",
        "Removal and passage among affected applicants",
        table(
            e2[e2.affected].groupby(["target", "choice"]).success.mean().reset_index()
        ),
    ]
    fig, axes = plt.subplots(
        1, len(models), figsize=(5 * len(models), 4), squeeze=False
    )
    for ax, name in zip(axes[0], models):
        e3[e3.model == name].groupby(["n", "mode"]).agreement.mean().unstack().plot(
            ax=ax, marker="o", ylim=(0, 1.05), title=name, ylabel="Agreement"
        )
    save(fig, "e3_disclosure")
    lines += [
        "## Held-out agreement at the largest query budget",
        table(
            e3[e3.n == e3.n.max()]
            .groupby(["model", "mode"])
            .agreement.mean()
            .reset_index()
        ),
    ]
    if (root / "e3_recovery.csv").exists():
        recovery = read("e3_recovery")
        lines += [
            "## Logistic identifiability",
            table(
                recovery[
                    [
                        "sample",
                        "k",
                        "applicants",
                        "approved",
                        "rank",
                        "parameters",
                        "error",
                    ]
                ]
            ),
        ]
    if (root / "e4_tamper.csv").exists():
        e4 = read("e4_tamper")
        bits = read("e4_agreement")
        per_app = bits.groupby(["model", "regime", "applicant"]).match.all()
        lines += [
            "## Soundness",
            f"Coverage is {len(e4)}/800 tampering cases and {len(per_app)}/600 model-regime-applicant combinations. All fields agreed for {per_app.mean():.3%} of these combinations.",
            table(per_app.groupby(level=[0, 1]).agg(["size", "mean"]).reset_index()),
            f"{e4.match.sum()} of {len(e4)} attacks matched expectations. Field agreement was {bits.match.mean():.3%}.",
            table(
                e4.groupby(["attack", "expected", "observed"])
                .size()
                .reset_index(name="count")
            ),
        ]
    else:
        lines.append("E4 results unavailable.")
    if (root / "e5_cost.csv").exists():
        cost = read("e5_cost")
        ax = (
            cost.groupby(["criteria", "model"])
            .prove.median()
            .unstack()
            .reindex(["inference", "c12", "c123", "c1234"])
            .plot(marker="o", logy=True, ylabel="Median proving time (seconds)")
        )
        save(ax.figure, "e5_cost")
        lines += [
            "## Median proof costs",
            f"Coverage is {len(cost)}/96 configurations. Times are in seconds. Overhead is relative to matched inference.",
            table(
                cost.groupby(["model", "criteria"])[
                    ["prove", "verify", "proof_bytes", "overhead"]
                ]
                .median()
                .reset_index()
            ),
        ]
    else:
        lines.append("E5 results unavailable.")
    (root / "summary.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
