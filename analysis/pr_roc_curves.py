"""Mean precision-recall and ROC curves over the test folds.

    python analysis/pr_roc_curves.py <new_output_dir> --model "STraTS=a.csv,b.csv,..." \
        --model "Logistic regression=x.csv,..." [...] [--allow_different_children] [--band]

--model as in calibration_dca.py (per-child prediction files, one per fold; columns
henkilotunnus, fold, split, label, probability); only the test rows are used, with the
raw probabilities (a recalibration within a fold does not change the curves). The models
must share test children and labels per fold (as calibration_dca.py).

Per fold, the curves are computed on that fold's test children and then averaged over the
folds on a common grid (the fold-mean curve, matching the fold-mean metrics in the text):
  precision-recall: step-wise, as average precision: at recall r, the precision at the
    highest threshold whose recall reaches r (no linear interpolation between points,
    which would overstate precision); the no-skill line is the mean prevalence of the folds.
  ROC: true-positive rate interpolated linearly on the false-positive-rate grid (the
    trapezoid rule of AUROC); the no-skill line is the diagonal.
The legend gives each model's fold-mean AUPRC (average precision) and AUROC.
--band: shade the range (min to max) of the five folds' curves.
--reference "Name=files" (repeatable, e.g. the models on the time-fixed covariates
only): drawn in grey behind the models, the i-th reference with the line style of the i-th model;
in the same output files as the models. --pr_ymax: upper limit of the precision axis (default 1).
--mark F: a marker on each model's curves at the mean sensitivity and precision (A) and the mean
false-positive rate and sensitivity (B) when the fraction F of children with the highest risk is
flagged (the mean over the folds of top_fraction.csv; F one of 0.05, 0.10, 0.20).

Writes (aggregate only, no identifiers): pr_roc_curves.tif/.pdf (A: precision-recall,
B: ROC, PLOS format), pr_curves.tif/.pdf and roc_curves.tif/.pdf (single panels),
curves_mean.csv (model, curve, x, mean, min, max over the folds), fold_metrics.csv
(model, fold, N, children with the outcome, prevalence, AUPRC, AUROC) and top_fraction.csv:
per model, fold and fraction (5, 10, 20%), the children flagged (the highest predicted risks of
the fold's test children, ceil(fraction x N), ties broken by file order), the children with the
outcome among them, sensitivity (share of all children with the outcome caught), precision and
lift (precision / prevalence); rows with fold "mean" give the mean over the folds.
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
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

import figures  # noqa: E402
from calibration_dca import check_same_children, load_model  # noqa: E402

GRID = np.linspace(0, 1, 501)
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#000000"]  # Okabe-Ito
LINESTYLES = ["-", (0, (5, 2)), (0, (1, 1.5)), "-", (0, (5, 1.5, 1, 1.5)), (0, (3, 3)), "-"]
REFERENCE_COLOR = "0.6"


def pr_on_grid(y, p, grid=GRID):
    """Step-wise precision at each recall of the grid (see the module docstring)."""
    precision, recall, _ = precision_recall_curve(y, p)
    precision, recall = precision[::-1], recall[::-1]  # recall ascending, threshold descending
    idx = np.searchsorted(recall, grid, side="left")    # first point that reaches the recall
    return precision[np.minimum(idx, len(recall) - 1)]


def roc_on_grid(y, p, grid=GRID):
    fpr, tpr, _ = roc_curve(y, p)
    out = np.interp(grid, fpr, tpr)
    out[0] = 0.0
    return out


FRACTIONS = (0.05, 0.10, 0.20)


def top_fraction(y, p, fraction):
    """Flag the ceil(fraction x N) children with the highest risk (stable order for ties)."""
    n_flag = int(np.ceil(fraction * len(y)))
    flagged = np.argsort(-p, kind="stable")[:n_flag]
    caught = int(y[flagged].sum())
    return {"fraction": fraction, "n_flagged": n_flag, "n_caught": caught,
            "sensitivity": caught / y.sum(), "precision": caught / n_flag,
            "lift": (caught / n_flag) / y.mean(), "fpr": (n_flag - caught) / (len(y) - y.sum())}


def fold_curves(test):
    """Per fold: metrics and the two curves on the grid."""
    rows, pr, roc, top = [], [], [], []
    for fold, t in test.groupby("fold", sort=True):
        y, p = t["label"].values, t["probability"].values
        rows.append({"fold": fold, "n": len(t), "n_outcome": int(y.sum()), "prevalence": y.mean(),
                     "auprc": average_precision_score(y, p), "auroc": roc_auc_score(y, p)})
        pr.append(pr_on_grid(y, p))
        roc.append(roc_on_grid(y, p))
        top += [dict(fold=fold, **top_fraction(y, p, f)) for f in FRACTIONS]
    return pd.DataFrame(rows), np.array(pr), np.array(roc), pd.DataFrame(top)


def draw(ax, kind, results, prevalence, band, references=None, pr_ymax=1.0, mark=None, values=True):
    """results / references: name -> (metrics, pr, roc, top); references in grey, behind the models.
    Returns the legend handles in two groups: models and marker; references and no skill (values: with
    the fold-mean AUPRC or AUROC and the prevalence in the labels)."""
    key = "AUPRC" if kind == "pr" else "AUROC"
    label = lambda name, metrics: f"{name} ({key} {metrics[key.lower()].mean():.3f})" if values else name
    models, refs, extra = [], [], []
    for i, (name, (metrics, pr, roc, _)) in enumerate((references or {}).items()):
        curves = pr if kind == "pr" else roc
        refs += ax.plot(GRID, curves.mean(0), color=REFERENCE_COLOR, lw=1.2, ls=LINESTYLES[i % len(LINESTYLES)],
                        label=label(name, metrics), zorder=2)
    for i, (name, (metrics, pr, roc, top)) in enumerate(results.items()):
        curves = pr if kind == "pr" else roc
        color = COLORS[i % len(COLORS)]
        if band:
            ax.fill_between(GRID, curves.min(0), curves.max(0), color=color, alpha=0.12, lw=0)
        models += ax.plot(GRID, curves.mean(0), color=color, lw=1.6, ls=LINESTYLES[i % len(LINESTYLES)],
                          label=label(name, metrics), zorder=3)
        if mark is not None:
            t = top[np.isclose(top["fraction"], mark)].mean(numeric_only=True)
            x, y = (t["sensitivity"], t["precision"]) if kind == "pr" else (t["fpr"], t["sensitivity"])
            ax.plot(x, y, "o", ms=5, mfc="white", mec=color, mew=1.4, zorder=4)
    if mark is not None:
        models += ax.plot([], [], "o", ms=5, mfc="white", mec="0.3", mew=1.2,
                          label=f"Top {mark:.0%} of predicted risk flagged")
    if kind == "pr":
        extra.append(ax.axhline(prevalence, color="0.5", lw=1, ls="--",
                                label=f"No skill (prevalence {prevalence:.3f})" if values else "No skill"))
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_ylim(0, pr_ymax)
    else:
        extra += ax.plot([0, 1], [0, 1], color="0.5", lw=1, ls="--", label="No skill")
        ax.set_xlabel("False-positive rate (1 - specificity)")
        ax.set_ylabel("True-positive rate (sensitivity)")
        ax.set_ylim(0, 1)
    ax.set_xlim(0, 1)
    return models, refs + extra


def style():
    figures.style()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output_dir")
    p.add_argument("--model", action="append", required=True, help='"Name=file1,file2,..." (globs allowed)')
    p.add_argument("--allow_different_children", action="store_true")
    p.add_argument("--band", action="store_true", help="shade the range of the fold curves")
    p.add_argument("--reference", action="append", default=[],
                   help='"Name=file1,file2,..." drawn in grey (e.g. covariates only)')
    p.add_argument("--pr_ymax", type=float, default=1.0, help="upper limit of the precision axis")
    p.add_argument("--mark", type=float, choices=FRACTIONS, help="mark the top fraction flagged on the curves")
    a = p.parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f"{a.output_dir} already exists; give a new folder name.")
    loaded, reference_names = {}, []
    for spec in a.model + a.reference:
        name, files = spec.split("=", 1)
        paths = sorted(f for pattern in files.split(",") for f in glob.glob(pattern.strip()))
        if not paths:
            sys.exit(f"{name}: no files match {files}")
        if name.strip() in loaded:
            sys.exit(f"{name.strip()}: given twice")
        loaded[name.strip()] = load_model(name.strip(), paths)
        if spec in a.reference:
            reference_names.append(name.strip())
        print(f"{name.strip()}: {len(paths)} files")
    loaded = check_same_children(loaded, a.allow_different_children)
    os.makedirs(a.output_dir)

    results, metric_rows, curve_rows, top_rows = {}, [], [], []
    for name, df in loaded.items():
        metrics, pr, roc, top = fold_curves(df[df["split"] == "test"])
        metric_rows.append(metrics.assign(model=name))
        mean = top.drop(columns="fold").groupby("fraction", as_index=False).mean().assign(fold="mean")
        top_rows += [top.assign(model=name), mean.assign(model=name)]
        t10 = mean[np.isclose(mean["fraction"], 0.10)].iloc[0]
        results[name] = (metrics, pr, roc, top)
        print(f"{name}: top 10% catches {t10['sensitivity']:.1%} of the children with the outcome "
              f"(precision {t10['precision']:.3f}, lift {t10['lift']:.2f})")
        for kind, curves in (("precision_recall", pr), ("roc", roc)):
            curve_rows.append(pd.DataFrame({"model": name, "curve": kind, "x": GRID, "mean": curves.mean(0),
                                            "min": curves.min(0), "max": curves.max(0)}))
        print(f"{name}: fold-mean AUPRC {metrics['auprc'].mean():.3f}, AUROC {metrics['auroc'].mean():.3f}")
    fold_metrics = pd.concat(metric_rows)[["model", "fold", "n", "n_outcome", "prevalence", "auprc", "auroc"]]
    fold_metrics.to_csv(os.path.join(a.output_dir, "fold_metrics.csv"), index=False)
    pd.concat(curve_rows).to_csv(os.path.join(a.output_dir, "curves_mean.csv"), index=False)
    cols = ["model", "fold", "fraction", "n_flagged", "n_caught", "sensitivity", "precision", "lift", "fpr"]
    pd.concat(top_rows)[cols].to_csv(os.path.join(a.output_dir, "top_fraction.csv"), index=False)
    prevalence = next(iter(results.values()))[0]["prevalence"].mean()  # metrics of the first model
    references = {n: results.pop(n) for n in reference_names}
    opts = dict(references=references, pr_ymax=a.pr_ymax, mark=a.mark)

    style()
    # one legend under both panels, models left, references right (without the values, which differ
    # between the panels; they are in fold_metrics.csv)
    n_left = len(results) + (a.mark is not None)
    rows = max(n_left, len(references) + 1) if references else -(-(n_left + 1) // 3)
    legend_in = 0.17 * rows + 0.15
    height = 3.6 + legend_in
    fig, axes = plt.subplots(1, 2, figsize=(figures.MAX_WIDTH_IN, height))
    for ax, kind, letter in ((axes[0], "pr", "A"), (axes[1], "roc", "B")):
        left, right = draw(ax, kind, results, prevalence, a.band, values=False, **opts)
        ax.text(-0.14, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
    if references:
        blank = plt.Line2D([], [], lw=0)
        left, right = left + [blank] * (rows - len(left)), right + [blank] * (rows - len(right))
        handles, ncol = left + right, 2
    else:
        handles, ncol = left + right, 3
    fig.legend(handles, [h.get_label() if h.get_label()[:1] != "_" else "" for h in handles],
               loc="lower center", ncol=ncol, frameon=False, handlelength=2.6, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, legend_in / height, 1, 1))
    figures.save(fig, os.path.join(a.output_dir, "pr_roc_curves"))
    for kind, base in (("pr", "pr_curves"), ("roc", "roc_curves")):
        style()
        fig, ax = plt.subplots(figsize=(figures.COLUMN_WIDTH_IN, 3.8))
        left, right = draw(ax, kind, results, prevalence, a.band, **opts)
        ax.legend(left + right, [h.get_label() for h in left + right], frameon=False,
                  loc="upper right" if kind == "pr" else "lower right", handlelength=2.6)
        fig.tight_layout()
        figures.save(fig, os.path.join(a.output_dir, base))
    print(f"written to {a.output_dir}")


if __name__ == "__main__":
    main()
