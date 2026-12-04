"""Supporting-information figures and tables from exported aggregate files (no patient-level data).

    python analysis/si_from_exports.py curves <curves_mean.csv> <fold_metrics.csv> <out_base>
    python analysis/si_from_exports.py calibration <reliability_bins.csv> <dca_platt.csv> <out_base>
    python analysis/si_from_exports.py importance <importance_by_model.csv> <variable_labels.csv> <out.tex>
    python analysis/si_from_exports.py top_fraction <top_fraction.csv> <out.tex>
    python analysis/si_from_exports.py pooled <paired_bootstrap_summary.csv> <out.tex>
    python analysis/si_from_exports.py differences <paired_bootstrap_summary.csv> <out.tex>

curves        S1 Fig: precision-recall and ROC curves, mean over the five test folds with the range (min to
              max) of the fold curves shaded (curves_mean.csv of pr_roc_curves.py); AUPRC/AUROC in the legend
              = fold means.
calibration   S2 Fig: reliability of the Platt-recalibrated predictions, one panel per model, pooled over the
              test folds, with 95% CIs of the observed rate (reliability_bins.csv of calibration_dca.py, rows
              "platt"); last panel: decision curves of the same predictions (dca_platt.csv).
pooled        S5 Table: pooled out-of-fold AUPRC and AUROC with 95% CIs and the paired differences (pooled_*
              rows).
top_fraction  sensitivity, precision and lift when the top 5/10/20% are flagged, mean over the folds (not in
              the article; the Results give the top 10% and 20%).
differences   S6 Table: all six paired differences of the four main models (fold mean; auprc = average
              precision, and auroc rows), 95% CI, two-sided p and Benjamini-Hochberg adjusted p over the six,
              per metric (as in the Results); STraTS with pretraining left out (ladder only).
importance    S7 Table: perturbation importance and LOO attribution of every variable for logistic regression
              and STraTS (importance_by_model.csv of model_agreement.py), sorted by STraTS perturbation rank.
Figures: <out_base>.pdf and .tif (figures.py). Tables: LaTeX longtable/tabular rows in a standalone file
that inputs si_preamble (as the other S*_table.tex files).
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import figures  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#0072B2", "#56B4E9", "#009E73", "#CC79A7", "#D55E00"]  # Okabe-Ito, as calibration_dca.py


def style():
    figures.style()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})


def curves(curves_csv, metrics_csv, out_base):
    c = pd.read_csv(curves_csv)
    m = pd.read_csv(metrics_csv)
    models = list(dict.fromkeys(c["model"]))
    prevalence = m.groupby("fold")["prevalence"].first().mean()
    style()
    fig, axes = plt.subplots(1, 2, figsize=(figures.MAX_WIDTH_IN, 3.6))
    for ax, kind, metric in ((axes[0], "precision_recall", "auprc"), (axes[1], "roc", "auroc")):
        for i, name in enumerate(models):
            d = c[(c["model"] == name) & (c["curve"] == kind)]
            color = COLORS[i % len(COLORS)]
            ax.fill_between(d["x"], d["min"], d["max"], color=color, alpha=0.15, lw=0)
            value = m.loc[m["model"] == name, metric].mean()
            ax.plot(d["x"], d["mean"], color=color, lw=1.5,
                    label=f"{name} ({'AUPRC' if metric == 'auprc' else 'AUROC'} {value:.3f})")
        if kind == "precision_recall":
            ax.axhline(prevalence, color="0.5", lw=1, ls="--", label=f"No skill (prevalence {prevalence:.3f})")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.legend(frameon=False, loc="upper right")
        else:
            ax.plot([0, 1], [0, 1], color="0.5", lw=1, ls="--", label="No skill")
            ax.set_xlabel("False-positive rate (1 - specificity)")
            ax.set_ylabel("True-positive rate (sensitivity)")
            ax.legend(frameon=False, loc="lower right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    for ax, letter in zip(axes, "AB"):
        ax.text(-0.14, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout()
    figures.save(fig, out_base)


def calibration(bins_csv, dca_csv, out_base):
    b = pd.read_csv(bins_csv)
    b = b[b["calibration"] == "platt"]
    dca = pd.read_csv(dca_csv)
    models = list(dict.fromkeys(b["model"]))
    style()
    fig, axes = plt.subplots(2, 3, figsize=(figures.MAX_WIDTH_IN, 5.0))
    axes = axes.ravel()
    top = max(b["ci_high"].max(), b["mean_predicted"].max())
    lim = min(1.0, np.ceil(top * 10 + 0.5) / 10)
    for i, name in enumerate(models):
        ax = axes[i]
        d = b[b["model"] == name]
        ax.plot([0, lim], [0, lim], color="0.5", lw=1, ls="--", zorder=0)
        ax.errorbar(d["mean_predicted"], d["observed_rate"],
                    yerr=[d["observed_rate"] - d["ci_low"], d["ci_high"] - d["observed_rate"]],
                    fmt="o", ms=4, color=COLORS[i % len(COLORS)], capsize=2, lw=1)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(name)
        ax.set_xlabel("Mean predicted probability")
        if i % 3 == 0:
            ax.set_ylabel("Observed rate")
    ax = axes[len(models)]
    first = dca[dca["model"] == models[0]]
    ax.plot(first["threshold"], first["treat_none"], color="0.4", lw=1, label="Flag none")
    ax.plot(first["threshold"], first["treat_all"], color="0.4", lw=1, ls="--", label="Flag all")
    for i, name in enumerate(models):
        d = dca[dca["model"] == name]
        ax.plot(d["threshold"], d["net_benefit"], color=COLORS[i % len(COLORS)], lw=1.2, label=name)
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlim(dca["threshold"].min(), dca["threshold"].max())
    ax.set_ylim(bottom=max(ax.get_ylim()[0], -0.02))
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curves")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    for j in range(len(models) + 1, len(axes)):
        axes[j].axis("off")
    for ax, letter in zip(axes[:len(models) + 1], "ABCDEF"):
        ax.text(-0.22, 1.05, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout()
    figures.save(fig, out_base)


def tex_doc(label, body):
    return ("\\documentclass[10pt]{article}\n\\input{si_preamble}\n\n\\begin{document}\n"
            f"\\renewcommand{{\\thetable}}{{{label}}}\n\n{body}\n\\end{{document}}\n")


def esc(s):
    return str(s).replace("\\", "").replace("%", "\\%").replace("&", "\\&").replace("_", "\\_").replace("#", "\\#")


SOURCES = {"diagnosis": "Diagnosis", "lab": "Laboratory", "childmed": "Medication", "mom": "Maternal medication",
           "growth": "Growth", "ward": "Ward stay", "demog": "Covariate"}


def importance_name(v, labels, codes):
    """Label from variable_labels.csv; else the official ICD-10/ATC name with the code (code_names.csv);
    else the variable name as in the data without its source suffix (laboratory tests: HUS abbreviation)."""
    if v in labels:
        return labels[v]
    if v in codes and isinstance(codes[v][1], str) and codes[v][1]:
        return f"{codes[v][1]} ({codes[v][0]})"
    stem, _, kind = v.rpartition("_")
    if kind == "lab":  # the data has "P -AFOS" for P-AFOS
        return re.sub(r"\s+-", "-", stem.strip())
    return stem.strip() if kind in SOURCES else v


def importance(importance_csv, labels_csv, out_tex):
    d = pd.read_csv(importance_csv)
    labels = pd.read_csv(labels_csv).drop_duplicates("variable").set_index("variable")["label"].to_dict()
    names_csv = os.path.join(os.path.dirname(labels_csv), "code_names.csv")
    codes = {}
    if os.path.exists(names_csv):
        c = pd.read_csv(names_csv)
        codes = {r.variable: (r.code, r.name) for r in c.itertuples()}
    d["name"] = [importance_name(v, labels, codes) for v in d["variable"]]
    d["kind"] = [SOURCES.get(v.rpartition("_")[2], "Covariate") if k == "time-dependent" else "Covariate"
                 for v, k in zip(d["variable"], d["kind"])]
    d = d.sort_values("perturbation_rank_STraTS")
    lr, st = "Logistic regression", "STraTS"
    rows = []
    for _, r in d.iterrows():
        cells = [esc(r["name"]), esc(r["kind"])]
        for method in ("perturbation", "loo"):
            for model in (lr, st):
                cells += [f"{r[f'{method}_{model}']:.4f}", f"{int(r[f'{method}_rank_{model}'])}"]
        rows.append(" & ".join(cells) + " \\\\")
    head = ("Variable & Source & \\multicolumn{2}{c}{Perturbation, LR} & \\multicolumn{2}{c}{Perturbation, STraTS} & "
            "\\multicolumn{2}{c}{LOO, LR} & \\multicolumn{2}{c}{LOO, STraTS} \\\\\n"
            " & & Drop & Rank & Drop & Rank & Mean |$I$| & Rank & Mean |$I$| & Rank \\\\")
    body = ("\\small\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{longtable}{>{\\raggedright\\arraybackslash}p{7.0cm} l rr rr rr rr}\n"
            "\\caption{\\textbf{Perturbation importance and LOO attribution of all variables for logistic regression "
            "and STraTS.} Sorted by the perturbation rank of STraTS. Diagnoses are named by their ICD-10 "
            "three-character category (WHO titles), medications by their ATC code (WHO ATC names), and laboratory "
            "tests by the abbreviation of the hospital laboratory.}\\\\\n\\toprule\n" + head + "\n\\midrule\n\\endfirsthead\n"
            "\\toprule\n" + head + "\n\\midrule\n\\endhead\n\\bottomrule\n\\endlastfoot\n"
            + "\n".join(rows) + "\n\\end{longtable}\n")
    open(out_tex, "w").write(tex_doc("S7", "\\begin{landscape}\n" + body + "\\end{landscape}"))
    print(f"S7 Table: {len(d)} variables -> {out_tex}")


def top_fraction(top_csv, out_tex):
    d = pd.read_csv(top_csv)
    models = list(dict.fromkeys(d["model"]))
    mean = d.groupby(["model", "fraction"])[["sensitivity", "precision", "lift"]].mean()
    rows = []
    for f in sorted(d["fraction"].unique()):
        for i, name in enumerate(models):
            r = mean.loc[(name, f)]
            first = f"{int(round(100 * f))}\\%" if i == 0 else ""
            rows.append(f"{first} & {name} & {r.sensitivity:.3f} & {r.precision:.3f} & {r.lift:.2f} \\\\")
        rows.append("\\addlinespace")
    body = ("\\begin{table}[!ht]\n\\centering\n\\caption{\\textbf{Flagging the children with the highest predicted "
            "risk.}}\n\\begin{tabular}{llrrr}\n\\toprule\nFlagged & Model & Sensitivity & Precision & Lift \\\\\n"
            "\\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\par\\vspace{0.3em}\n"
            "{\\small Mean over the five test folds. Lift = precision / prevalence of the fold.}\n\\end{table}\n")
    open(out_tex, "w").write(tex_doc("", body))
    print(f"top fraction: {len(models)} models x {d['fraction'].nunique()} fractions -> {out_tex}")


def fmt_p(p):
    if pd.isna(p):
        return ""
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def pooled(summary_csv, out_tex):
    d = pd.read_csv(summary_csv)
    out = []
    for metric, name in (("pooled_auprc", "AUPRC"), ("pooled_auroc", "AUROC")):
        x = d[d["metric"] == metric]
        single = x[~x["comparison"].str.contains(" - ")]
        pairs = x[x["comparison"].str.contains(" - ")]
        out.append(f"\\multicolumn{{3}}{{l}}{{\\textbf{{{name}}}}} \\\\")
        for r in single.itertuples():
            out.append(f"{r.comparison} & {r.observed:.3f} ({r.ci_low:.3f}--{r.ci_high:.3f}) & \\\\")
        out.append("\\addlinespace")
        out.append(f"\\multicolumn{{3}}{{l}}{{\\textit{{Paired differences, {name}}}}} \\\\")
        for r in pairs.itertuples():
            out.append(f"{r.comparison.replace(' - ', ' $-$ ')} & {r.observed:.3f} ({r.ci_low:.3f} to "
                       f"{r.ci_high:.3f}) & {fmt_p(r.p_value)} \\\\")
        out.append("\\addlinespace")
    body = ("\\begin{table}[!ht]\n\\centering\n\\caption{\\textbf{Pooled out-of-fold performance.}}\n"
            "\\begin{tabular}{lll}\n\\toprule\nModel or comparison & Estimate (95\\% CI) & $p$ \\\\\n\\midrule\n"
            + "\n".join(out[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\par\\vspace{0.3em}\n"
            "{\\small Test predictions of the five folds pooled into one set (17{,}970 children). 95\\% CIs and "
            "two-sided $p$ values from 5{,}000 paired bootstrap replicates, resampling the test children within "
            "each fold; $p$ values not adjusted for multiple comparisons.}\n\\end{table}\n")
    open(out_tex, "w").write(tex_doc("S5", body))
    print(f"S5 Table -> {out_tex}")


def signed(x):
    t = f"{x:.3f}"
    return "$-$" + t[1:] if t.startswith("-") else t


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(ranked, 1)
    return out


def differences(summary_csv, out_tex):
    d = pd.read_csv(summary_csv)
    out = []
    for metric, name in (("auprc", "AUPRC"), ("auroc", "AUROC")):
        x = d[(d["metric"] == metric) & d["comparison"].str.contains(" - ")
              & ~d["comparison"].str.contains("pretrained")]
        if len(x) != 6:
            sys.exit(f"{metric}: expected 6 comparisons, found {len(x)}")
        adj = bh(x["p_value"].values)
        out.append(f"\\multicolumn{{4}}{{l}}{{\\textbf{{{name}}}}} \\\\")
        for r, a in zip(x.itertuples(), adj):
            out.append(f"{r.comparison.replace(' - ', ' $-$ ')} & {signed(r.observed)} ({signed(r.ci_low)} to "
                       f"{signed(r.ci_high)}) & {fmt_p(r.p_value)} & {fmt_p(a)} \\\\")
        out.append("\\addlinespace")
    body = ("\\begin{table}[!ht]\n\\centering\n\\caption{\\textbf{Differences between the models.}}\n"
            "\\begin{tabular}{llll}\n\\toprule\nComparison & Difference (95\\% CI) & $p$ & Adjusted $p$ \\\\\n"
            "\\midrule\n" + "\n".join(out[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\par\\vspace{0.3em}\n"
            "{\\small Difference = first model minus second, mean over the five test folds. 95\\% CIs and two-sided "
            "$p$-values from 5{,}000 paired bootstrap replicates, resampling the test children within each fold; "
            "$p$-values adjusted with the Benjamini--Hochberg procedure over the six comparisons, separately for "
            "each metric.}\n\\end{table}\n")
    open(out_tex, "w").write(tex_doc("S6", body))
    print(f"S6 Table -> {out_tex}")


if __name__ == "__main__":
    a = sys.argv[1:]
    cmds = {"curves": (curves, 3), "calibration": (calibration, 3), "importance": (importance, 3),
            "top_fraction": (top_fraction, 2), "pooled": (pooled, 2), "differences": (differences, 2)}
    if not a or a[0] not in cmds or len(a) - 1 != cmds[a[0]][1]:
        sys.exit(__doc__)
    cmds[a[0]][0](*a[1:])
