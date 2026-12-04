"""Fig 3 of the article (agreement between the predictors of logistic regression and STraTS) from the
outputs of scripts/04_interpretability.sh (aggregates only). Three panels stacked, Arial 8 pt, panel letters
bold 10 pt.

    python figures/make_fig3.py <interpretability_dir> <output_dir>

  A  drop in test AUPRC when all variables of one data source are removed, or the ten time-fixed covariates
     are permuted together (row 'source:demog'); logistic regression blue, STraTS pink:
       lr_global_effects/global_effects_test.csv, global_effects/global_effects_test.csv
  B  share of the top k variables (perturbation importance and LOO attribution) that are in both models' top k,
     k = 1..50, over all 511 variables (ranks with ties broken by order), and the share expected by chance, k/511:
       model_agreement/importance_by_model.csv
  C  perturbation importance rank in the two models (log scales), for the variables with a nonzero logistic
     regression coefficient in at least one fold; filled: in both top 20, open: in one top 20; Spearman
     correlation and weighted Kendall's tau (scipy weightedtau: hyperbolic weights, averaged over both rankings)
     of the perturbation importance over these variables:
       lr_coefficients/lr_coefficients_variables.csv
Source labels come from analysis/variable_labels.csv; the ward source is labelled "Treatment time in hospital".
Writes Fig3_agreement.pdf, Fig3_agreement.tif (600 dpi, LZW, RGB) and Fig3_agreement_preview.png.
"""
import argparse
import io
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import spearmanr, weightedtau  # noqa: E402

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'font.size': 8,
    'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})
BLUE, PINK = '#0072B2', '#CC79A7'
LR, ST = 'Logistic regression', 'STraTS'
SOURCES = ['diagnosis', 'lab', 'childmed', 'ward', 'growth', 'mom']
TOP = 20
KMAX = 50
# axes boxes in points (left, top, right, bottom; y from the top of the page) of the 23 Nov PDF
BOX = {'A': (84.828125, 13.3763427734375, 354.75811767578125, 118.87847900390625),
       'B': (84.828125, 177.18032836914062, 354.75811767578125, 266.857177734375),
       'C': (84.828125, 325.1590270996094, 354.75811767578125, 457.0367126464844)}
CANVAS = (440.0, 500.0)  # points; larger than the figure, the tight crop removes the rest
OFFSET = (70.0, 6.0)     # where the 23 Nov page's top-left corner sits on the canvas
BORDER = 2 / 72          # inches, as analysis/figures.py


def drop(path, row):
    g = pd.read_csv(path).set_index('variable')
    return -float(g.at[row, 'mean_delta'])


def add_axes(fig, key):
    x0, y0, x1, y1 = BOX[key]
    w, h = CANVAS
    return fig.add_axes([(x0 + OFFSET[0]) / w, 1 - (y1 + OFFSET[1]) / h, (x1 - x0) / w, (y1 - y0) / h])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inputs')
    p.add_argument('out')
    a = p.parse_args()
    f = a.inputs
    os.makedirs(a.out, exist_ok=True)

    labels = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'variable_labels.csv')
    names = pd.read_csv(labels).set_index('variable')['label'].to_dict()
    names['ward'] = 'Treatment time in hospital'
    names['covariates'] = 'Time-fixed covariates'
    lr_ge = os.path.join(f, 'lr_global_effects', 'global_effects_test.csv')
    st_ge = os.path.join(f, 'global_effects', 'global_effects_test.csv')
    src = pd.DataFrame({s: (drop(lr_ge, f'source:{s}'), drop(st_ge, f'source:{s}')) for s in SOURCES},
                       index=['lr', 'st']).T
    src.loc['covariates'] = (drop(lr_ge, 'source:demog'), drop(st_ge, 'source:demog'))

    imp = pd.read_csv(os.path.join(f, 'model_agreement', 'importance_by_model.csv'))
    imp = imp.set_index('variable')
    coef = pd.read_csv(os.path.join(f, 'lr_coefficients', 'lr_coefficients_variables.csv')).set_index('variable')
    n = len(imp)

    fig = plt.figure(figsize=(CANVAS[0] / 72, CANVAS[1] / 72))

    # A: data sources, sorted by the larger drop, largest at the top
    ax = add_axes(fig, 'A')
    order = src.max(axis=1).sort_values(ascending=True).index
    yy = np.arange(len(order))
    for yi, s in zip(yy, order):
        ax.plot([src.at[s, 'lr'], src.at[s, 'st']], [yi, yi], color='0.8', lw=1.5, zorder=1)
    for k, color, name in (('lr', BLUE, LR), ('st', PINK, ST)):
        ax.scatter(src.loc[order, k], yy, s=28, color=color, zorder=2, edgecolor='white', lw=0.8, label=name)
    ax.set_yticks(yy)
    ax.set_yticklabels([names.get(s, s) for s in order])
    ax.axvline(0, color='0.6', lw=0.6)
    ax.set_xlabel('Drop in AUPRC when the\nwhole source is perturbed')
    ax.legend(frameon=False, loc='lower right', handletextpad=0.2)
    axes = [ax]

    # B: share of the top k in both models' top k
    ax = add_axes(fig, 'B')
    ks = np.arange(1, KMAX + 1)
    for m, ls, lab in (('perturbation', '-', 'Perturbation'), ('loo', '--', 'Leave one out')):
        ra = imp[f'{m}_{LR}'].rank(ascending=False, method='first')
        rb = imp[f'{m}_{ST}'].rank(ascending=False, method='first')
        share = [((ra <= k) & (rb <= k)).sum() / k for k in ks]
        ax.plot(ks, share, color='0.2', ls=ls, lw=1.2, label=lab)
    ax.plot(ks, ks / n, color='0.55', ls=':', lw=1, label='Chance')
    ax.set_ylim(0, 1)
    ax.set_xlim(1, KMAX)
    ax.set_xlabel('Top k variables')
    ax.set_ylabel("Share in both models' top k")
    ax.legend(frameon=False, loc='upper center', ncol=3)
    axes.append(ax)

    # C: rank against rank, variables with a nonzero logistic regression coefficient in at least one fold
    ax = add_axes(fig, 'C')
    nz = coef.loc[imp.index, 'folds_nonzero'].values > 0
    sub = imp[nz]
    ta = set(imp[f'perturbation_{LR}'].nlargest(TOP).index)
    tb = set(imp[f'perturbation_{ST}'].nlargest(TOP).index)
    in_union = sub.index.isin(ta | tb)
    shared = sub.index.isin(ta & tb)
    ra, rb = sub[f'perturbation_rank_{LR}'], sub[f'perturbation_rank_{ST}']
    ax.scatter(ra[~in_union], rb[~in_union], s=5, color='0.6', edgecolor='none')
    ax.scatter(ra[in_union & ~shared], rb[in_union & ~shared], s=12, facecolor='white', edgecolor='0.3', lw=0.7)
    ax.scatter(ra[shared], rb[shared], s=14, color='0.15', edgecolor='none')
    ax.plot([1, n], [1, n], color='0.55', lw=0.7, ls=':')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.8, n * 1.3)
    ax.set_ylim(0.8, n * 1.3)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel(f'Rank in {LR.lower()}')
    ax.set_ylabel(f'Rank in {ST}')
    rho = spearmanr(sub[f'perturbation_{LR}'], sub[f'perturbation_{ST}']).correlation
    wtau = weightedtau(sub[f'perturbation_{LR}'].values, sub[f'perturbation_{ST}'].values)[0]
    ax.text(0.03, 0.97, f'Spearman {rho:.2f}\nWeighted \u03c4 {wtau:.2f}', transform=ax.transAxes, ha='left', va='top')
    axes.append(ax)

    for ax, letter in zip(axes, 'ABC'):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', ha='right')

    base = os.path.join(a.out, 'Fig3_agreement')
    fig.savefig(base + '.pdf', bbox_inches='tight', pad_inches=BORDER)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=600, bbox_inches='tight', pad_inches=BORDER, facecolor='white')
    img = Image.open(buf).convert('RGB')
    img.save(base + '.tif', compression='tiff_lzw', dpi=(600, 600))
    fig.savefig(base + '_preview.png', dpi=200, bbox_inches='tight', pad_inches=BORDER, facecolor='white')
    plt.close(fig)
    print('A (logistic regression/STraTS): ' + ', '.join(f'{s} {src.at[s, "lr"]:.4f}/{src.at[s, "st"]:.4f}' for s in order[::-1]))
    print(f'C: {int(nz.sum())} variables, {int(shared.sum())} in both top {TOP}, {int((in_union & ~shared).sum())} in one; '
          f'Spearman {rho:.4f}, weighted tau {wtau:.4f}')
    print(f'written {base}.pdf/.tif ({img.size[0]} x {img.size[1]} px)')


if __name__ == '__main__':
    main()
