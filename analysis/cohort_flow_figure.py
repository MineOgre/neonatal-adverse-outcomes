"""Fig 1: cohort selection flow diagram (numbers as in the Study cohort section of the manuscript).

    python analysis/cohort_flow_figure.py <out_base>      # writes <out_base>.pdf and .tif

The counts are aggregates from data_processing/cohort_selection.py (log of the rebuilt cohort); they are
written here once, so the figure and the text can be checked against each other.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import figures  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

# (cohort box text, exclusion box text or None)
STEPS = [
    ("Children treated on a neonatal ward or with\nmaternal medication exposure, HUS 2009–2024\nN = 42,959",
     "Younger than seven years at data extraction\nn = 21,841"),
    ("N = 21,118",
     "Implausible gestational age, missing maternal\nlinkage, invalid outcome date or no birth weight\nn = 31"),
    ("N = 21,087",
     "No recorded clinical contact after day 90\nn = 2,421"),
    ("N = 18,666",
     "Younger than seven years and 100 days\nat data retrieval\nn = 664"),
    ("N = 18,002",
     "First outcome record within the first 90 days\nn = 32"),
    ("Final cohort\nN = 17,970",
     None),
]
FINAL = ("Adverse outcome by age seven\nn = 1,022 (5.7%)",
         "No adverse outcome\nn = 16,948\n(incl. 460 with a first outcome\nrecord only after age seven)")


def box(ax, x, y, w, h, text, bold=False, fc="white"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec="0.2", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=8, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="0.2"))


def main(out_base):
    figures.style()
    fig, ax = plt.subplots(figsize=(figures.MAX_WIDTH_IN, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.06, 1)
    ax.axis("off")
    xc, xe, wc, we = 0.27, 0.73, 0.40, 0.44
    ys = [0.93, 0.78, 0.63, 0.48, 0.33, 0.18]
    for i, (text, excl) in enumerate(STEPS):
        h = 0.085 if i == 0 else 0.055
        box(ax, xc, ys[i], wc, h, text, bold=(i == len(STEPS) - 1), fc="#eef3f8" if i == len(STEPS) - 1 else "white")
        if i + 1 < len(STEPS):
            top = ys[i] - h / 2
            nh = 0.085 if i + 1 == 0 else 0.055
            arrow(ax, xc, top, xc, ys[i + 1] + nh / 2)
        if excl:
            ymid = (ys[i] + ys[i + 1]) / 2
            box(ax, xe, ymid, we, 0.075, excl)
            ax.plot([xc, xe - we / 2], [ymid, ymid], color="0.2", lw=0.8)
            arrow(ax, xe - we / 2 - 0.02, ymid, xe - we / 2, ymid)
    yb, hb = 0.01, 0.10
    for x, text in ((0.17, FINAL[0]), (0.50, FINAL[1])):
        box(ax, x, yb, 0.30, hb, text)
        arrow(ax, xc, ys[-1] - 0.0275, x, yb + hb / 2)
    figures.save(fig, out_base)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
