"""Do two models flag the same children? Agreement of the predicted risks on the test folds.

    python analysis/flag_overlap.py <new_output_dir> --model "Logistic regression=x.csv,..." \
        --model "STraTS=a.csv,..." [--fraction 0.10]

--model as in calibration_dca.py (per-child prediction files, one per fold); exactly two models,
sharing test children and labels per fold. Only the test rows are used.

Per fold: Spearman correlation of the two models' predicted risks; each model flags its
ceil(fraction x N) highest risks (as pr_roc_curves.py top_fraction.csv); the children are split
into flagged by both, by the first only, by the second only, by neither, with the children with
the outcome in each group. Deciles: within each fold, each model's risks are cut into tenths
(1 = lowest), and the children counted per pair of deciles, summed over the folds.

Writes (aggregate only; counts below 3 shown as "<3" in the CSVs and left blank in the figure):
  flag_overlap_folds.csv   per fold and group: n, n_outcome; Spearman per fold
  flag_overlap.csv         the groups summed over the folds, with precision (share with the outcome)
                           and the share of all children with the outcome caught
  decile_crosstab.csv      decile of the first model, decile of the second, n, n_outcome
  fig_flag_overlap.tif/.pdf  A: children per pair of deciles; B: flagged children by group
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import figures  # noqa: E402
from calibration_dca import check_same_children, load_model  # noqa: E402

COLOR = {"a": "#0072B2", "b": "#CC79A7"}  # as pr_roc_curves.py


def small(n):
    return "<3" if 0 < n < 3 else str(int(n))


def flagged(p, fraction):
    out = np.zeros(len(p), bool)
    out[np.argsort(-p, kind="stable")[:int(np.ceil(fraction * len(p)))]] = True
    return out


def deciles(p):
    r = pd.Series(p).rank(method="first").values
    return np.minimum((10 * (r - 1) / len(p)).astype(int) + 1, 10)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_dir")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--fraction", type=float, default=0.10)
    ap.add_argument("--allow_different_children", action="store_true")
    a = ap.parse_args()
    if len(a.model) != 2:
        sys.exit("give exactly two --model")
    if os.path.exists(a.output_dir):
        sys.exit(f"{a.output_dir} already exists; give a new folder name.")
    loaded = {}
    for spec in a.model:
        name, files = spec.split("=", 1)
        paths = sorted(f for pattern in files.split(",") for f in glob.glob(pattern.strip()))
        if not paths:
            sys.exit(f"{name}: no files match {files}")
        loaded[name.strip()] = load_model(name.strip(), paths)
    loaded = check_same_children(loaded, a.allow_different_children)
    (na, da), (nb, db) = loaded.items()
    key = ["fold", "ts_id"]
    m = da[da["split"] == "test"][key + ["label", "probability"]].merge(
        db[db["split"] == "test"][key + ["label", "probability"]], on=key, suffixes=("_a", "_b"))
    if (m["label_a"] != m["label_b"]).any():
        sys.exit("labels differ between the models")
    os.makedirs(a.output_dir)

    groups = ["both", f"{na} only", f"{nb} only", "neither"]
    fold_rows, cross = [], []
    for fold, t in m.groupby("fold", sort=True):
        y = t["label_a"].values
        fa, fb = flagged(t["probability_a"].values, a.fraction), flagged(t["probability_b"].values, a.fraction)
        rho = spearmanr(t["probability_a"], t["probability_b"]).correlation
        for g, mask in zip(groups, (fa & fb, fa & ~fb, ~fa & fb, ~fa & ~fb)):
            fold_rows.append({"fold": fold, "group": g, "n": int(mask.sum()), "n_outcome": int(y[mask].sum()),
                              "spearman": rho})
        cross.append(pd.DataFrame({"decile_a": deciles(t["probability_a"].values),
                                   "decile_b": deciles(t["probability_b"].values), "y": y}))
    folds = pd.DataFrame(fold_rows)
    total = folds.groupby("group", sort=False)[["n", "n_outcome"]].sum().reindex(groups)
    all_outcome = int(m["label_a"].sum())
    total["precision"] = total["n_outcome"] / total["n"]
    total["share_of_outcomes"] = total["n_outcome"] / all_outcome
    cx = pd.concat(cross).groupby(["decile_a", "decile_b"]).agg(n=("y", "size"), n_outcome=("y", "sum")).reset_index()

    def masked(df):
        df = df.copy()
        for c in ("n", "n_outcome"):
            df[c] = df[c].map(small)
        return df
    masked(folds).to_csv(os.path.join(a.output_dir, "flag_overlap_folds.csv"), index=False)
    masked(total.reset_index()).to_csv(os.path.join(a.output_dir, "flag_overlap.csv"), index=False)
    masked(cx).to_csv(os.path.join(a.output_dir, "decile_crosstab.csv"), index=False)

    rho_mean = folds.drop_duplicates("fold")["spearman"].mean()
    flagged_a = total.loc[["both", f"{na} only"], "n"].sum()
    print(f"Spearman of the risks (fold mean) {rho_mean:.3f}")
    print(f"top {a.fraction:.0%}: {total.at['both', 'n'] / flagged_a:.1%} of the children flagged by {na} "
          f"are also flagged by {nb}")
    print(masked(total.reset_index()).to_string(index=False))

    figures.style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(figures.MAX_WIDTH_IN, 3.0), gridspec_kw={"width_ratios": [1, 1.1]})
    grid = cx.pivot(index="decile_b", columns="decile_a", values="n").reindex(index=range(1, 11), columns=range(1, 11))
    show = grid.where(grid >= 3)
    im = ax1.imshow(show.values, origin="lower", cmap="Blues", extent=(0.5, 10.5, 0.5, 10.5))
    ax1.set_xticks(range(1, 11))
    ax1.set_yticks(range(1, 11))
    ax1.set_xlabel(f"Risk decile, {na}")
    ax1.set_ylabel(f"Risk decile, {nb}")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03).set_label("Children (all test folds)")
    ax1.text(0.03, 0.97, f"Spearman {rho_mean:.2f}", transform=ax1.transAxes, ha="left", va="top", fontsize=7,
             bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    # B: flagged children
    show_groups = groups[:3]
    x = np.arange(len(show_groups))
    colors = ["0.35", COLOR["a"], COLOR["b"]]
    ax2.bar(x, total.loc[show_groups, "n"], color=colors, width=0.62)
    for xi, g in zip(x, show_groups):
        n, k = total.at[g, "n"], total.at[g, "n_outcome"]
        ax2.text(xi, n, f"{small(n)} children\n{small(k)} with the outcome\n({k / n:.0%})" if n else "",
                 ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Flagged by both", f"{na}\nonly", f"{nb}\nonly"])
    ax2.set_ylabel(f"Children in the top {a.fraction:.0%} (all test folds)")
    ax2.set_ylim(0, total.loc[show_groups, "n"].max() * 1.35)
    for ax, letter in ((ax1, "A"), (ax2, "B")):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.12, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout()
    figures.save(fig, os.path.join(a.output_dir, "fig_flag_overlap"))
    print(f"written to {a.output_dir}")


if __name__ == "__main__":
    main()
