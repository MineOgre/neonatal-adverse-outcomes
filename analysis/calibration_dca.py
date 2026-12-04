"""Calibration, decision curves and paired bootstrap of per-child test predictions.

    python analysis/calibration_dca.py <new_output_dir> --model "STraTS=a.csv,b.csv,..." \
        --model "Random Forest=x.csv,..." [...] [--n_bootstrap 1000] [--allow_different_children]
        [--recalibrate platt]

Each --model gives a name and the per-child prediction files of that model
(one per fold): predictions.csv of strats/train.py (STraTS) or the _predictions.csv
files of baselines/retrain.py; columns henkilotunnus, fold, split, label,
probability. Test rows are evaluated; validation rows are used to fit the
Platt / isotonic recalibration of the same fold.

Every model must have the same test children and the same labels in each
fold; otherwise the script stops and prints the counts
(--allow_different_children: evaluate only the children all models share
with the same label).

Outputs (no identifiers): calibration_table.csv/.tex (per model and
calibration: N, prevalence, AUROC, AP, Brier, scaled Brier, calibration
intercept and slope from the joint fit y ~ a + b logit(p),
calibration-in-the-large (intercept with the slope fixed at 1), ECE),
reliability_bins.csv, reliability_diagram.tif/.pdf, dca_raw.csv, dca_platt.csv (decision curves
of the Platt-recalibrated probabilities; the curves of the class-weighted raw
probabilities are not interpretable as risks),
decision_curve_raw/platt/isotonic.tif/.pdf (no titles inside: they go in the caption), per_fold_test_metrics.csv,
paired_bootstrap_summary.csv (children resampled within each fold; metric
'auprc' is average precision (the AUPRC reported) and 'auprc_trapezoid' the
trapezoid-rule area; plain metrics are fold means, 'pooled_<metric>' the
metric on all test children together (pooled out-of-fold estimate), from
the same draws; 'observed' = the value on the actual data, the point
estimate to report; 'mean' = bootstrap mean; p = 2 x the smaller share of
replicate differences on one side of 0, an approximate bootstrap p-value)
and paired_bootstrap_by_fold.csv. The pooled values compare scores of five
separately trained models on one scale; --recalibrate platt first maps each
fold's test probabilities with a Platt fit on that fold's validation rows
(kept fixed in the bootstrap). It does not change the order within a fold,
so the fold means stay the same and only the pooled values change. The
bootstrap counts how often each child is drawn instead of building each
resample (weighted_scores; same values as scikit-learn on the resample,
much faster).
"""
import argparse
import glob
import os
import sys
import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score  # noqa: E402

import figures  # noqa: E402

PROB_EPS = 1e-6
N_BINS = 10
PT_MIN = 0.01
PT_MAX = 0.30
METRICS = ("auroc", "auprc", "auprc_trapezoid")  # auprc = average precision
POOLED = tuple(f"pooled_{m}" for m in METRICS)  # all test children together (out-of-fold)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), PROB_EPS, 1.0 - PROB_EPS)
    return np.log(p) - np.log(1.0 - p)


def wilson_interval(k: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return np.nan, np.nan
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return float(np.clip(center - margin, 0, 1)), float(np.clip(center + margin, 0, 1))


def unregularized_logreg() -> LogisticRegression:
    try:
        return LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000)
    except TypeError:
        return LogisticRegression(penalty="none", solver="lbfgs", max_iter=2000)


class PlattCalibrator:
    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        x = logit(p).reshape(-1, 1)
        self.model_ = unregularized_logreg()
        self.model_.fit(x, np.asarray(y).ravel())
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        x = logit(p).reshape(-1, 1)
        return self.model_.predict_proba(x)[:, 1]


class IsotonicCalibrator:
    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.model_.fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(self.model_.predict(np.asarray(p, dtype=float)), dtype=float)


def recalibrate_by_fold(
    test_df: pd.DataFrame,
    val_df: pd.DataFrame,
    method: str,
) -> pd.DataFrame:
    """Fit calibrator on each fold's validation rows; apply to that fold's test rows."""
    if method == "raw":
        out = test_df.copy()
        out["probability"] = out["probability"].astype(float)
        out["calibration"] = "raw"
        return out

    calib_cls = {"platt": PlattCalibrator, "isotonic": IsotonicCalibrator}[method]
    parts = []
    folds = sorted(test_df["fold"].unique())
    for fold in folds:
        te = test_df[test_df["fold"] == fold]
        va = val_df[val_df["fold"] == fold] if not val_df.empty else val_df
        if va.empty or va["label"].nunique() < 2:
            warnings.warn(
                f"No usable validation rows for fold={fold}, method={method}; "
                "leaving test probabilities uncalibrated for this fold."
            )
            rec = te.copy()
            rec["calibration"] = method
            parts.append(rec)
            continue
        calib = calib_cls().fit(va["probability"].values, va["label"].values)
        rec = te.copy()
        rec["probability"] = calib.predict(te["probability"].values)
        rec["calibration"] = method
        parts.append(rec)
    return pd.concat(parts, ignore_index=True)


def recalibrate_test_rows(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """The model's rows with each fold's test probabilities Platt-recalibrated on that fold's
    validation rows (row order kept). The slope must be positive, so the order of the children
    within a fold, and with it every fold's AUROC and AUPRC, stays the same; only the pooled
    values change (the folds' scores are put on one scale)."""
    if method == "raw":
        return df
    out = df.copy()
    for fold in sorted(df["fold"].unique()):
        te = (df["split"] == "test") & (df["fold"] == fold)
        va = df[(df["split"] == "val") & (df["fold"] == fold)]
        if va["label"].nunique() < 2:
            raise SystemExit(f"fold {fold}: no validation rows with both labels to fit {method} on")
        calib = PlattCalibrator().fit(va["probability"].values, va["label"].values)
        if calib.model_.coef_[0, 0] <= 0:
            raise SystemExit(f"fold {fold}: {method} slope {calib.model_.coef_[0, 0]:.3f} is not positive")
        out.loc[te, "probability"] = calib.predict(df.loc[te, "probability"].values)
    return out


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def scaled_brier(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    brier = brier_score(y, p)
    prev = float(np.mean(y))
    brier_ref = prev * (1.0 - prev)
    if brier_ref <= 0:
        return np.nan
    return float(1.0 - brier / brier_ref)


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    y = np.asarray(y).ravel()
    if np.unique(y).size < 2:
        return np.nan, np.nan
    x = logit(p).reshape(-1, 1)
    model = unregularized_logreg()
    model.fit(x, y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def reliability_bins(
    y: np.ndarray,
    p: np.ndarray,
    n_bins: int = N_BINS,
    strategy: str = "quantile",
) -> pd.DataFrame:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    n = len(y)
    if n == 0:
        return pd.DataFrame()

    if strategy == "quantile":
        qs = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(p, qs))
        if edges.size < 3:
            edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.linspace(0, 1, n_bins + 1)

    rows = []
    for i in range(len(edges) - 1):
        left, right = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            mask = (p >= left) & (p <= right)
        else:
            mask = (p >= left) & (p < right)
        n_bin = int(mask.sum())
        if n_bin == 0:
            continue
        yb, pb = y[mask], p[mask]
        k = float(yb.sum())
        lo, hi = wilson_interval(k, n_bin)
        rows.append(
            {
                "bin": i,
                "edge_left": left,
                "edge_right": right,
                "n": n_bin,
                "mean_predicted": float(pb.mean()),
                "observed_rate": float(yb.mean()),
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y: np.ndarray,
    p: np.ndarray,
    n_bins: int = N_BINS,
    strategy: str = "uniform",
) -> float:
    bins = reliability_bins(y, p, n_bins=n_bins, strategy=strategy)
    if bins.empty:
        return np.nan
    n = len(y)
    return float((bins["n"] / n * (bins["observed_rate"] - bins["mean_predicted"]).abs()).sum())


def decision_curve(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n = len(y)
    prev = y.mean()
    rows = []
    for pt in thresholds:
        treat = p >= pt
        tp = np.sum(treat & (y == 1))
        fp = np.sum(treat & (y == 0))
        nb = tp / n - (fp / n) * (pt / (1.0 - pt))
        nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
        rows.append(
            {
                "threshold": float(pt),
                "net_benefit": float(nb),
                "treat_all": float(nb_all),
                "treat_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


def discrimination(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    y = np.asarray(y)
    p = np.asarray(p)
    if np.unique(y).size < 2:
        return np.nan, np.nan
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def auprc_trapezoid(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the precision-recall curve by the trapezoid rule, as strats/evaluate.py."""
    if np.unique(y).size < 2:
        return np.nan
    precision, recall, _ = precision_recall_curve(y, p)
    return float(auc(recall, precision))


def scores(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    """AUROC, average precision ('auprc') and trapezoid AUPRC."""
    auroc, ap = discrimination(y, p)
    return {"auroc": auroc, "auprc": ap, "auprc_trapezoid": auprc_trapezoid(y, p)}


def sort_order(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Order of the children by probability (high to low) and the last child of each tie group."""
    order = np.argsort(-p, kind="mergesort")
    last = np.r_[p[order][1:] != p[order][:-1], True]
    return order, last


def weighted_scores(y: np.ndarray, w: np.ndarray, order: np.ndarray, last: np.ndarray) -> Dict[str, float]:
    """scores() with each child counted w times (bootstrap counts), without building the resample.

    Same values as scikit-learn on the resampled children, ties included: a
    tie group of children drawn 0 times only repeats the previous curve point,
    which adds no area.
    """
    yw, nw = (w * y)[order], (w * (1 - y))[order]
    tp, fp = np.cumsum(yw)[last], np.cumsum(nw)[last]
    pos, neg = tp[-1], fp[-1]
    if pos == 0 or neg == 0:
        return {m: np.nan for m in METRICS}
    tpr = np.concatenate(([0.0], tp / pos))
    fpr = np.concatenate(([0.0], fp / neg))
    auroc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))
    seen = tp + fp  # 0 before the first child drawn; those points are left out
    precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
    ap = float(np.sum((tpr[1:] - tpr[:-1]) * precision))
    r = np.concatenate(([0.0], tp[seen > 0] / pos))
    pr = np.concatenate(([1.0], precision[seen > 0]))
    trapezoid = float(np.sum((r[1:] - r[:-1]) * (pr[1:] + pr[:-1]) / 2))
    return {"auroc": auroc, "auprc": ap, "auprc_trapezoid": trapezoid}


def calibration_in_the_large(y: np.ndarray, p: np.ndarray) -> float:
    """Intercept of y ~ a + offset(logit(p)): 0 when the mean predicted risk is right."""
    y = np.asarray(y, dtype=float).ravel()
    if np.unique(y).size < 2:
        return np.nan
    offset = logit(p)
    # maximum likelihood: the intercept at which the mean recalibrated risk equals the event rate
    score = lambda a: float(np.mean(expit(a + offset)) - np.mean(y))  # noqa: E731
    lo, hi = -1.0, 1.0
    while score(lo) > 0:
        lo *= 2
    while score(hi) < 0:
        hi *= 2
    return float(brentq(score, lo, hi, xtol=1e-12))


def metrics_row(model: str, calibration: str, y: np.ndarray, p: np.ndarray) -> dict:
    intercept, slope = calibration_slope_intercept(y, p)
    auroc, auprc = discrimination(y, p)
    return {
        "model": model,
        "calibration": calibration,
        "n": int(len(y)),
        "prevalence": float(np.mean(y)),
        "auroc": auroc,
        "auprc": auprc,
        "auprc_trapezoid": auprc_trapezoid(y, p),
        "brier": brier_score(y, p),
        "scaled_brier": scaled_brier(y, p),
        "intercept": intercept,
        "slope": slope,
        "ece_uniform": expected_calibration_error(y, p, strategy="uniform"),
        "ece_quantile": expected_calibration_error(y, p, strategy="quantile"),
        "calibration_in_the_large": calibration_in_the_large(y, p),
    }


def set_style() -> None:
    figures.style()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})


def plot_reliability(
    panels: List[Tuple[str, pd.DataFrame, pd.DataFrame]],
    out_path: str,
    n_bins: int,
    strategy: str,
) -> None:
    set_style()
    n_panels = len(panels)
    cols = min(n_panels, 3)
    rows = (n_panels + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(figures.MAX_WIDTH_IN, 2.5 * rows), sharex=True, sharey=True,
                             squeeze=False)
    for ax in axes.flat[n_panels:]:
        ax.axis("off")
    axes = axes.flat[:n_panels]
    top = 0.0
    for i, ax in enumerate(axes):
        ax.plot([0, 1], [0, 1], color="0.5", lw=1, ls="--", zorder=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        if i % cols == 0:
            ax.set_ylabel("Observed event rate")
        name, raw_df, cal_df = panels[i]
        raw_bins = reliability_bins(raw_df["label"].values, raw_df["probability"].values, n_bins, strategy)
        ax.errorbar(
            raw_bins["mean_predicted"],
            raw_bins["observed_rate"],
            yerr=[
                raw_bins["observed_rate"] - raw_bins["ci_low"],
                raw_bins["ci_high"] - raw_bins["observed_rate"],
            ],
            fmt="o",
            ms=5,
            color="#1f4e79",
            ecolor="#1f4e79",
            capsize=2,
            label="Raw",
        )
        if cal_df is not None and not cal_df.empty:
            cal_bins = reliability_bins(cal_df["label"].values, cal_df["probability"].values, n_bins, strategy)
            ax.plot(
                cal_bins["mean_predicted"],
                cal_bins["observed_rate"],
                "s",
                ms=5,
                color="#c45c26",
                label="Isotonic (val-fold)",
            )
        ax.set_title(name)
        top = max(top, raw_bins["ci_high"].max(), raw_bins["mean_predicted"].max())
        if i == 0:
            ax.legend(frameon=False, loc="upper left")
    lim = min(1.0, np.ceil(top * 10 + 0.5) / 10)  # zoom to the range the bins cover
    axes[0].set_xlim(0, lim)
    axes[0].set_ylim(0, lim)
    fig.tight_layout()
    figures.save(fig, out_path[: -len(".pdf")])


def plot_dca(
    series: List[Tuple[str, pd.DataFrame]],
    treat_all: pd.DataFrame,
    out_path: str,
) -> None:
    set_style()
    colors = ["#0072B2", "#56B4E9", "#009E73", "#CC79A7", "#D55E00"]  # Okabe-Ito, colour-blind safe
    fig, ax = plt.subplots(figsize=(figures.COLUMN_WIDTH_IN, 3.5))
    ax.plot(treat_all["threshold"], treat_all["treat_none"], color="0.4", lw=1, label="Treat none")
    ax.plot(treat_all["threshold"], treat_all["treat_all"], color="0.4", lw=1, ls="--", label="Treat all")
    for i, (name, dc) in enumerate(series):
        ax.plot(dc["threshold"], dc["net_benefit"], color=colors[i % len(colors)], lw=1.5, label=name)
    ax.set_xlim(PT_MIN, PT_MAX)
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlabel("Threshold probability $p_t$")
    ax.set_ylabel("Net benefit")
    ax.set_ylim(bottom=max(ax.get_ylim()[0], -0.05))  # treat all / uncalibrated curves fall far below 0
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    figures.save(fig, out_path[: -len(".pdf")])


def _slug(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


def write_latex_table(df: pd.DataFrame, path: str) -> None:
    show = df.copy()
    fmt = {
        "n": lambda x: f"{int(x)}",
        "brier": lambda x: f"{x:.3f}",
        "scaled_brier": lambda x: f"{x:.3f}",
        "intercept": lambda x: f"{x:.2f}",
        "slope": lambda x: f"{x:.2f}",
        "ece_uniform": lambda x: f"{x:.3f}",
    }
    cols = ["model", "calibration", "n", "brier", "scaled_brier", "intercept", "slope", "ece_uniform"]
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\hline",
        r"Model & Calibration & $N$ & Brier & Scaled Brier & Intercept & Slope & ECE \\",
        r"\hline",
    ]
    for _, row in show.iterrows():
        vals = [str(row["model"]), str(row["calibration"])]
        for c in cols[2:]:
            vals.append(fmt[c](row[c]) if pd.notna(row[c]) else "---")
        lines.append(" & ".join(vals) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def fold_metrics_from_wide(wide: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    rows = []
    for fold, sub in wide.groupby("fold"):
        y = sub["label"].values
        row = {"fold": fold, "n": int(len(sub)), "prevalence": float(np.mean(y))}
        for name in names:
            col = f"p_{_slug(name)}"
            if col not in sub.columns:
                continue
            for metric, v in scores(y, sub[col].values).items():
                row[f"{metric}_{_slug(name)}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def _percentile_p(samples: np.ndarray) -> float:
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return np.nan
    p_pos = float(np.mean(samples > 0))
    p_neg = float(np.mean(samples < 0))
    return float(min(1.0, 2.0 * min(p_pos, p_neg)))


def paired_bootstrap(
    wide: pd.DataFrame,
    names: Sequence[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Resample test children within each fold; average fold metrics; CI on paired deltas."""
    rng = np.random.RandomState(seed)
    folds = sorted(wide["fold"].unique())
    slug_names = [(name, f"p_{_slug(name)}") for name in names if f"p_{_slug(name)}" in wide.columns]
    if len(slug_names) < 2:
        raise ValueError("Need at least two models with overlapping test IDs for paired bootstrap.")

    fold_frames = {fold: wide[wide["fold"] == fold].reset_index(drop=True) for fold in folds}
    labels = {fold: fold_frames[fold]["label"].values.astype(float) for fold in folds}
    orders = {(fold, col): sort_order(fold_frames[fold][col].values) for fold in folds for _, col in slug_names}
    pooled_y = np.concatenate([labels[fold] for fold in folds])
    pooled_orders = {col: sort_order(np.concatenate([fold_frames[fold][col].values for fold in folds]))
                     for _, col in slug_names}
    replicate_rows = []
    skipped = 0
    for b in range(n_bootstrap):
        fold_values = {(name, m): [] for name, _ in slug_names for m in METRICS}
        weights = []
        ok = True
        for fold in folds:
            y = labels[fold]
            n = len(y)
            w = np.bincount(rng.choice(n, size=n, replace=True), minlength=n).astype(float)
            weights.append(w)
            if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
                ok = False
                break
            for name, col in slug_names:
                s = weighted_scores(y, w, *orders[fold, col])
                if not all(np.isfinite(v) for v in s.values()):
                    ok = False
                    break
                for m in METRICS:
                    fold_values[(name, m)].append(s[m])
            if not ok:
                break
        if not ok:
            skipped += 1
            continue
        rec = {"replicate": b}
        w_all = np.concatenate(weights)
        for name, col in slug_names:
            for m in METRICS:
                rec[f"{m}_{_slug(name)}"] = float(np.mean(fold_values[(name, m)]))
            for m, v in weighted_scores(pooled_y, w_all, *pooled_orders[col]).items():
                rec[f"pooled_{m}_{_slug(name)}"] = v
        replicate_rows.append(rec)

    if skipped:
        warnings.warn(f"Paired bootstrap skipped {skipped}/{n_bootstrap} replicates (single-class draws).")
    reps = pd.DataFrame(replicate_rows)
    if reps.empty:
        return pd.DataFrame(), reps

    summary_rows = []
    for metric in METRICS + POOLED:
        for name, _ in slug_names:
            col = f"{metric}_{_slug(name)}"
            vals = reps[col].values
            summary_rows.append(
                {
                    "metric": metric,
                    "comparison": name,
                    "mean": float(np.mean(vals)),
                    "ci_low": float(np.percentile(vals, 2.5)),
                    "ci_high": float(np.percentile(vals, 97.5)),
                    "p_value": np.nan,
                    "n_bootstrap": int(len(vals)),
                }
            )
        for i, (a, _) in enumerate(slug_names):
            for bname, _ in slug_names[i + 1 :]:
                delta = reps[f"{metric}_{_slug(a)}"].values - reps[f"{metric}_{_slug(bname)}"].values
                summary_rows.append(
                    {
                        "metric": metric,
                        "comparison": f"{a} - {bname}",
                        "mean": float(np.mean(delta)),
                        "ci_low": float(np.percentile(delta, 2.5)),
                        "ci_high": float(np.percentile(delta, 97.5)),
                        "p_value": _percentile_p(delta),
                        "n_bootstrap": int(len(delta)),
                    }
                )
    return pd.DataFrame(summary_rows), reps


def paired_bootstrap_by_fold(
    wide: pd.DataFrame,
    names: Sequence[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Paired bootstrap separately in each fold (no averaging across folds)."""
    rng = np.random.RandomState(seed)
    slug_names = [(name, f"p_{_slug(name)}") for name in names if f"p_{_slug(name)}" in wide.columns]
    if len(slug_names) < 2:
        raise ValueError("Need at least two models with overlapping test IDs for paired bootstrap.")

    summary_rows = []
    replicate_rows = []
    for fold in sorted(wide["fold"].unique()):
        sub = wide[wide["fold"] == fold].reset_index(drop=True)
        n = len(sub)
        y_obs = sub["label"].values
        prev = float(np.mean(y_obs))
        observed = {}
        for name, col in slug_names:
            for metric, v in scores(y_obs, sub[col].values).items():
                observed[(name, metric)] = v

        y = y_obs.astype(float)
        orders = {col: sort_order(sub[col].values) for _, col in slug_names}
        recs = []
        skipped = 0
        for b in range(n_bootstrap):
            w = np.bincount(rng.choice(n, size=n, replace=True), minlength=n).astype(float)
            if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
                skipped += 1
                continue
            rec = {"fold": fold, "replicate": b}
            ok = True
            for name, col in slug_names:
                s = weighted_scores(y, w, *orders[col])
                if not all(np.isfinite(v) for v in s.values()):
                    ok = False
                    break
                for m in METRICS:
                    rec[f"{m}_{_slug(name)}"] = s[m]
            if not ok:
                skipped += 1
                continue
            recs.append(rec)
        if skipped:
            warnings.warn(
                f"Fold {fold}: skipped {skipped}/{n_bootstrap} replicates (single-class draws)."
            )
        reps_fold = pd.DataFrame(recs)
        replicate_rows.append(reps_fold)
        if reps_fold.empty:
            continue
        for metric in METRICS:
            for name, _ in slug_names:
                col = f"{metric}_{_slug(name)}"
                vals = reps_fold[col].values
                summary_rows.append(
                    {
                        "fold": fold,
                        "n": n,
                        "prevalence": prev,
                        "metric": metric,
                        "comparison": name,
                        "observed": observed[(name, metric)],
                        "mean": float(np.mean(vals)),
                        "ci_low": float(np.percentile(vals, 2.5)),
                        "ci_high": float(np.percentile(vals, 97.5)),
                        "p_value": np.nan,
                        "n_bootstrap": int(len(vals)),
                    }
                )
            for i, (a, _) in enumerate(slug_names):
                for bname, _ in slug_names[i + 1 :]:
                    delta = reps_fold[f"{metric}_{_slug(a)}"].values - reps_fold[f"{metric}_{_slug(bname)}"].values
                    obs_delta = observed[(a, metric)] - observed[(bname, metric)]
                    summary_rows.append(
                        {
                            "fold": fold,
                            "n": n,
                            "prevalence": prev,
                            "metric": metric,
                            "comparison": f"{a} - {bname}",
                            "observed": obs_delta,
                            "mean": float(np.mean(delta)),
                            "ci_low": float(np.percentile(delta, 2.5)),
                            "ci_high": float(np.percentile(delta, 97.5)),
                            "p_value": _percentile_p(delta),
                            "n_bootstrap": int(len(delta)),
                        }
                    )
    reps = pd.concat(replicate_rows, ignore_index=True) if replicate_rows else pd.DataFrame()
    return pd.DataFrame(summary_rows), reps


def observed_fold_means(wide: pd.DataFrame, names: Sequence[str]) -> Dict[Tuple[str, str], float]:
    """Mean over folds of each model's AUROC / AP / trapezoid AUPRC on the actual test children,
    and the same metrics pooled over all test children ('pooled_...')."""
    folds = fold_metrics_from_wide(wide, names)
    observed = {(name, metric): float(folds[f"{metric}_{_slug(name)}"].mean())
                for name in names for metric in METRICS}
    for name in names:
        for metric, v in scores(wide["label"].values, wide[f"p_{_slug(name)}"].values).items():
            observed[(name, f"pooled_{metric}")] = v
    return observed


def add_observed(summary: pd.DataFrame, observed: Dict[Tuple[str, str], float]) -> pd.DataFrame:
    def value(row):
        if " - " in row["comparison"]:
            a, b = row["comparison"].split(" - ", 1)
            return observed[(a, row["metric"])] - observed[(b, row["metric"])]
        return observed[(row["comparison"], row["metric"])]
    summary = summary.copy()
    summary.insert(2, "observed", summary.apply(value, axis=1))
    return summary


def load_model(name: str, files: List[str]) -> pd.DataFrame:
    parts = [pd.read_csv(f) for f in files]
    df = pd.concat(parts, ignore_index=True)
    need = {"henkilotunnus", "fold", "split", "label", "probability"}
    if need - set(df.columns):
        raise SystemExit(f"{name}: files lack {sorted(need - set(df.columns))}")
    df = df[df["split"].isin(["val", "test"])].copy()
    df["ts_id"] = df["henkilotunnus"].astype(str)
    df["fold"] = df["fold"].astype(int).astype(str)
    df["label"] = df["label"].astype(int)
    df["model"] = name
    dup = df.duplicated(subset=["fold", "split", "ts_id"]).sum()
    if dup:
        raise SystemExit(f"{name}: {dup} children appear twice in the same fold and split")
    return df[["model", "fold", "split", "ts_id", "label", "probability"]]


def check_same_children(loaded: Dict[str, pd.DataFrame], allow_different: bool) -> Dict[str, pd.DataFrame]:
    names = list(loaded)
    ok = True
    keys = {n: loaded[n][loaded[n]["split"] == "test"].set_index(["fold", "ts_id"])["label"] for n in names}
    ref = names[0]
    for n in names[1:]:
        for fold in sorted(set(keys[ref].index.get_level_values(0)) | set(keys[n].index.get_level_values(0))):
            a = keys[ref][keys[ref].index.get_level_values(0) == fold]
            b = keys[n][keys[n].index.get_level_values(0) == fold]
            both = a.index.intersection(b.index)
            differ = int((a.loc[both] != b.loc[both]).sum())
            if len(both) != len(a) or len(both) != len(b) or differ:
                ok = False
                print(f"fold {fold}: {ref} {len(a)} test children, {n} {len(b)}, shared {len(both)}, "
                      f"labels differing {differ}")
    if ok:
        return loaded
    if not allow_different:
        raise SystemExit("The models were not evaluated on the same children/labels (above). "
                         "Fix the inputs, or use --allow_different_children to keep only shared children.")
    shared = None  # (fold, child) present in every model with the same label
    for n in names:
        idx = {(f, c, int(lab)) for (f, c), lab in keys[n].items()}
        shared = idx if shared is None else shared & idx
    shared = {(f, c) for f, c, _ in shared}
    for n in names:
        df = loaded[n]
        test = df["split"] == "test"
        keep = ~test | pd.Series(list(zip(df["fold"], df["ts_id"])), index=df.index).isin(shared)
        loaded[n] = df[keep]
        print(f"{n}: kept {int((keep & test).sum())} shared test children")
    return loaded


def wide_table(loaded: Dict[str, pd.DataFrame], names: Sequence[str]) -> pd.DataFrame:
    wide = None
    for name in names:
        t = loaded[name][loaded[name]["split"] == "test"]
        part = t[["fold", "ts_id", "label", "probability"]].rename(columns={"probability": f"p_{_slug(name)}"})
        wide = part if wide is None else wide.merge(part.drop(columns="label"), on=["fold", "ts_id"], how="inner")
    # rows in the order of the first model's files (the bootstrap draws row numbers)
    return wide.reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("output_dir")
    p.add_argument("--model", action="append", required=True, help='"Name=file1,file2,..." (globs allowed)')
    p.add_argument("--n_bins", type=int, default=N_BINS)
    p.add_argument("--bin_strategy", default="quantile", choices=["quantile", "uniform"])
    p.add_argument("--n_bootstrap", type=int, default=1000)
    p.add_argument("--bootstrap_seed", type=int, default=42)
    p.add_argument("--allow_different_children", action="store_true")
    p.add_argument("--recalibrate", default="raw", choices=["raw", "platt"],
                   help="test probabilities used for the bootstrap and per-fold metrics (platt: fitted per fold "
                        "on validation; changes only the pooled values)")
    a = p.parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f"{a.output_dir} already exists; give a new folder name.")
    loaded = {}
    for spec in a.model:
        name, files = spec.split("=", 1)
        paths = sorted(f for pattern in files.split(",") for f in glob.glob(pattern.strip()))
        if not paths:
            sys.exit(f"{name}: no files match {files}")
        loaded[name.strip()] = load_model(name.strip(), paths)
        print(f"{name.strip()}: {len(paths)} files")
    loaded = check_same_children(loaded, a.allow_different_children)
    os.makedirs(a.output_dir)
    names = list(loaded)
    out = a.output_dir

    metrics, bins_all, dca_raw, dca_iso, dca_platt, panels, treat_all = [], [], [], [], [], [], None
    for name in names:
        df = loaded[name]
        test, val = df[df["split"] == "test"], df[df["split"] == "val"]
        raw = recalibrate_by_fold(test, val, "raw")
        platt = recalibrate_by_fold(test, val, "platt")
        iso = recalibrate_by_fold(test, val, "isotonic")
        for cal_name, cal in (("raw", raw), ("platt", platt), ("isotonic", iso)):
            y, pr = cal["label"].values, cal["probability"].values
            metrics.append(metrics_row(name, cal_name, y, pr))
            b = reliability_bins(y, pr, n_bins=a.n_bins, strategy=a.bin_strategy)
            b.insert(0, "calibration", cal_name)
            b.insert(0, "model", name)
            bins_all.append(b)
        thresholds = np.linspace(PT_MIN, PT_MAX, 60)
        dc = decision_curve(raw["label"].values, raw["probability"].values, thresholds)
        dc.insert(0, "model", name)
        dca_raw.append((name, dc))
        di = decision_curve(iso["label"].values, iso["probability"].values, thresholds)
        di.insert(0, "model", name)
        dca_iso.append((name, di))
        dp = decision_curve(platt["label"].values, platt["probability"].values, thresholds)
        dp.insert(0, "model", name)
        dca_platt.append((name, dp))
        treat_all = dc if treat_all is None else treat_all
        panels.append((name, raw, iso))
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(os.path.join(out, "calibration_table.csv"), index=False)
    write_latex_table(metrics_df, os.path.join(out, "calibration_table.tex"))
    pd.concat(bins_all, ignore_index=True).to_csv(os.path.join(out, "reliability_bins.csv"), index=False)
    pd.concat([dc for _, dc in dca_raw], ignore_index=True).to_csv(os.path.join(out, "dca_raw.csv"), index=False)
    plot_reliability(panels, os.path.join(out, "reliability_diagram.pdf"), n_bins=a.n_bins, strategy=a.bin_strategy)
    plot_dca(dca_raw, treat_all, os.path.join(out, "decision_curve_raw.pdf"))
    plot_dca(dca_iso, treat_all, os.path.join(out, "decision_curve_isotonic.pdf"))
    pd.concat([dc for _, dc in dca_platt], ignore_index=True).to_csv(os.path.join(out, "dca_platt.csv"), index=False)
    plot_dca(dca_platt, treat_all, os.path.join(out, "decision_curve_platt.pdf"))

    wide = wide_table({n: recalibrate_test_rows(loaded[n], a.recalibrate) for n in names}, names)
    print(f"bootstrap on {a.recalibrate} test probabilities")
    fold_metrics_from_wide(wide, names).to_csv(os.path.join(out, "per_fold_test_metrics.csv"), index=False)
    if len(names) > 1 and a.n_bootstrap > 0:
        observed = observed_fold_means(wide, names)
        summary, _ = paired_bootstrap(wide, names, n_bootstrap=a.n_bootstrap, seed=a.bootstrap_seed)
        add_observed(summary, observed).to_csv(os.path.join(out, "paired_bootstrap_summary.csv"), index=False)
        by_fold, _ = paired_bootstrap_by_fold(wide, names, n_bootstrap=a.n_bootstrap, seed=a.bootstrap_seed)
        by_fold.to_csv(os.path.join(out, "paired_bootstrap_by_fold.csv"), index=False)
    print(metrics_df[["model", "calibration", "n", "auroc", "auprc", "auprc_trapezoid", "brier", "slope",
                      "calibration_in_the_large"]].round(4).to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
