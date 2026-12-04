"""Figs 4 and 5 of the article from the outputs of scripts/04_interpretability.sh (aggregates only).

    python figures/make_fig4_fig5.py <interpretability_dir> <output_dir>

Reads, in <interpretability_dir>:
  model_agreement/importance_by_model.csv              perturbation drop, rank, LOO direction
  global_effects/global_effects_test.csv               STraTS, incl. the grouped phenobarbital row
  lr_global_effects/global_effects_test.csv            logistic regression, the same
  value_effects_report/value_effects_summary.csv       STraTS value effects (log-odds)
  lr_value_effects_report/value_effects_summary.csv    logistic regression value effects
  lr_coefficients/lr_coefficients_variables.csv        folds with a nonzero logistic regression coefficient

Arrows in Fig 4: the direction of the mean LOO attribution for time-dependent variables, the sign of the
median value effect for time-fixed covariates, none for gender (no order), and none where the variable has
no effect in the model (zero coefficient in every fold, or a median value effect of zero). Italics: both
models have a direction and the directions differ. Layout: Arial 8 pt, Okabe-Ito blue and pink.
Writes Fig4_importance and Fig5_value_effects as .pdf, .tif (600 dpi, LZW, RGB) and _preview.png.
"""
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.linewidth': 1.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
    'axes.unicode_minus': True,
})
BLUE, PINK, GREY, GRID = '#0072B2', '#CC79A7', '#555555', '#e3e3e3'
LR, ST = 'Logistic regression', 'STraTS'
GROUPED = 'N03AA02_childmed + S -Fenob_lab'

# ---------------------------------------------------------------- Fig 4 rows (in the order of the figure)
FIG4 = [
    ('In both top 20', [
        ('Q90_diagnosis', 'Down syndrome (Q90)'),
        ('P91_diagnosis', 'Other disturbances of cerebral status of newborn (P91)'),
        ('Z01_diagnosis', 'Encounters for examinations or investigations (Z01)'),
        ('gender_code_demog', 'Gender'),
        ('P52_diagnosis', 'Intracranial haemorrhage of newborn (P52)'),
        ('Q04_diagnosis', 'Other congenital malformations of brain (Q04)'),
        ('P94_diagnosis', 'Disorders of muscle tone of newborn (P94)'),
        ('Q87_diagnosis', 'Congenital malformation syndromes (Q87)'),
        ('cB-HCO3-St_lab', 'cB-HCO3 (standard)'),
    ]),
    ("Only in logistic regression's top 20", [
        ('N03AA02_childmed', 'Phenobarbital (medication)'),
        ('P -LupusAk_lab', 'P-LupusAk'),
        ('in_hospital_ward', 'Treatment time in hospital (days)'),
        ('Pt-Hiki-R_lab', 'Pt-Hiki-R'),
        ('S -FSH_lab', 'S-FSH'),
        ('Q17_diagnosis', 'Other congenital malformations of ear (Q17)'),
        ('S -EPO_lab', 'S-EPO'),
        ('fP-PTH_lab', 'fP-PTH'),
        ('A10AB01_childmed', 'Insulin (human)'),
        ('P70_diagnosis', 'Transitory disorders of carbohydrate metabolism (P70)'),
        ('N03A_mom', 'Maternal antiepileptics (N03A)'),
    ]),
    ("Only in STraTS's top 20", [
        ('apgar_5min_demog', 'Apgar score (5 min)'),
        ('S -Fenob_lab', 'Phenobarbital (serum)'),
        ('birth_weight_demog', 'Birth weight'),
        ('birth_height_demog', 'Birth length'),
        ('gestational_days_demog', 'Gestational age'),
        ('N03AX14_childmed', 'Levetiracetam'),
        ('apgar_10min_demog', 'Apgar score (10 min)'),
        ('P -CRP_lab', 'P-CRP'),
        ('E -MCHC_lab', 'E-MCHC'),
        ('Z50_diagnosis', 'Care involving use of rehabilitation procedures (Z50)'),
        ('apgar_1min_demog', 'Apgar score (1 min)'),
    ]),
    ('Removed together', [
        (GROUPED, 'Phenobarbital (medication) + Phenobarbital (serum)'),
    ]),
]
FIG4_NOTE = [
    'Numbers: importance rank in each model; >n, perturbing the variable did not lower the AUPRC.',
    '↑/↓: having the variable (time-dependent variables) or a higher value (time-fixed covariates) '
    'raises/lowers the predicted risk.',
    "Italics: the models' directions differ.",
    'Removed together: both variables removed at once (not ranked with the single variables).',
]
NOMINAL = {'gender_code_demog', 'delivery_type_code_demog'}

# ---------------------------------------------------------------- Fig 5 rows (in the order of the figure)
FIG5 = [
    ('Presence: with vs without', [
        ('Q90_diagnosis', 'Down syndrome (Q90)'),
        ('Q04_diagnosis', 'Other congenital malformations of brain (Q04)'),
        ('P52_diagnosis', 'Intracranial haemorrhage of newborn (P52)'),
        ('Z76_diagnosis', 'Persons encountering health services in other circumstances (Z76)'),
        ('Z50_diagnosis', 'Care involving use of rehabilitation procedures (Z50)'),
        ('S -MypnAbM_lab', 'S-MypnAbM'),
    ]),
    ('Continuous: 90th vs 10th percentile', [
        ('S -Fenob_lab', 'Phenobarbital (serum)'),
        ('gestational_days_demog', 'Gestational age'),
        ('birth_height_demog', 'Birth length'),
        ('birth_weight_demog', 'Birth weight'),
        ('A10AB01_childmed', 'Insulin (human)'),
        ('cB-Bil_lab', 'cB-Bil'),
        ('birth_head_circumference_demog', 'Head circumference at birth'),
        ('P -CRP-O_lab', 'P-CRP-O'),
        ('B -Leuk_lab', 'Leukocytes (B-Leuk)'),
        ('aB-Hb_lab', 'aB-Hb'),
        ('uA-pCO2_lab', 'uA-pCO2'),
        ('P -AT3._lab', 'P-AT3.'),
    ]),
    ('Categorical: highest vs lowest category', [
        ('apgar_5min_demog', 'Apgar score (5 min)'),
        ('apgar_10min_demog', 'Apgar score (10 min)'),
        ('gender_code_demog', 'Gender'),
        ('number_of_fetuses_demog', 'Number of fetuses'),
        ('apgar_1min_demog', 'Apgar score (1 min)'),
        ('U -Amfet-O_lab', 'U-Amfet-O'),
        ('delivery_type_code_demog', 'Delivery type'),
    ]),
]


def load(inp):
    j = lambda *p: os.path.join(inp, *p)  # noqa: E731
    imp = pd.read_csv(j('model_agreement', 'importance_by_model.csv')).set_index('variable')
    ge = {LR: pd.read_csv(j('lr_global_effects', 'global_effects_test.csv')).set_index('variable'),
          ST: pd.read_csv(j('global_effects', 'global_effects_test.csv')).set_index('variable')}
    ve = {LR: pd.read_csv(j('lr_value_effects_report', 'value_effects_summary.csv')).set_index('variable'),
          ST: pd.read_csv(j('value_effects_report', 'value_effects_summary.csv')).set_index('variable')}
    coef = pd.read_csv(j('lr_coefficients', 'lr_coefficients_variables.csv')).set_index('variable')
    return imp, ge, ve, coef


def direction(var, model, imp, ve, coef):
    if var == GROUPED or var in NOMINAL:
        return 0
    if var.endswith('_demog'):  # time-fixed covariate: sign of the median value effect
        v = float(ve[model].loc[var, 'median_delta_logit'])
        return 0 if abs(v) < 1e-6 else int(np.sign(v))
    if model == LR and var in coef.index and int(coef.loc[var, 'folds_nonzero']) == 0:
        return 0  # zero coefficient in every fold: no effect, no direction
    return int(imp.loc[var, f'loo_direction_{model}'])


def fig4(imp, ge, ve, coef, out):
    npos = {m: int((imp[f'perturbation_{m}'] > 0).sum()) for m in (LR, ST)}
    rows, heads, y = [], [], 0.0
    for gi, (head, items) in enumerate(FIG4):
        y = 0.0 if gi == 0 else y + 1.55
        heads.append((y, head))
        y += 1.06
        for k, (var, label) in enumerate(items):
            if k:
                y += 1.0
            rows.append((y, var, label))
    drops, notes, dirs = {}, {}, {}
    for _, var, _ in rows:
        for m in (LR, ST):
            if var == GROUPED:
                d, txt = -float(ge[m].loc[var, 'mean_delta']), ''
            else:
                d = float(imp.loc[var, f'perturbation_{m}'])
                txt = str(int(imp.loc[var, f'perturbation_rank_{m}'])) if d > 0 else f'>{npos[m]}'
            dr = direction(var, m, imp, ve, coef)
            dirs[(var, m)] = dr
            drops[(var, m)] = max(d, 0.0)
            arrow = {1: '↑ ', -1: '↓ ', 0: ''}[dr]
            notes[(var, m)] = (arrow + txt) if txt else ''
    xmax = 1.22 * max(drops.values())
    ybot = rows[-1][0] + 0.81

    fig = plt.figure(figsize=(7.256, 7.042))
    # axes positions of the figure layout (fractions of the figure size)
    bottom, height = 0.15361, 0.81663
    axl = fig.add_axes([0.004365, bottom, 0.28280, height])
    axs = fig.add_axes([0.71284, bottom, 0.28303, height])
    for ax, m, col in ((axl, LR, BLUE), (axs, ST, PINK)):
        ys = [r[0] for r in rows]
        ax.barh(ys, [drops[(r[1], m)] for r in rows], height=0.7, color=col, zorder=2)
        ax.set_ylim(ybot, -0.67)
        ax.set_xlim((xmax, 0) if m == LR else (0, xmax))
        ax.set_xticks([0, 0.006, 0.012])
        ax.set_xticklabels(['0.000', '0.006', '0.012'])
        ax.grid(axis='x', color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        for s in ('left', 'right', 'top'):
            ax.spines[s].set_visible(False)
        ax.set_xlabel('Drop in AUPRC when perturbed', fontsize=8, labelpad=4)
        ax.tick_params(axis='x', labelsize=8, length=3.5)
        for yy, var, _ in rows:
            t = notes[(var, m)]
            if t:
                ax.annotate(t, (drops[(var, m)], yy), xytext=(-2.5 if m == LR else 2.5, 0),
                            textcoords='offset points', ha='right' if m == LR else 'left',
                            va='center', fontsize=8, color='#333333')
    tr = blended_transform_factory(fig.transFigure, axl.transData)
    xc = 0.5
    for yy, var, label in rows:
        dl, ds = dirs[(var, LR)], dirs[(var, ST)]
        italic = dl != 0 and ds != 0 and dl != ds
        axl.text(xc, yy, label, transform=tr, ha='center', va='center', fontsize=8,
                 style='italic' if italic else 'normal', clip_on=False)
    for yy, head in heads:
        axl.text(xc, yy, head, transform=tr, ha='center', va='center', fontsize=8,
                 fontweight='bold', color=GREY, clip_on=False)
    fig.text(0.28716, 0.98775, LR, ha='right', va='center', fontsize=9, fontweight='bold', color=BLUE)
    fig.text(0.71284, 0.98775, ST, ha='left', va='center', fontsize=9, fontweight='bold', color=PINK)
    for i, line in enumerate(FIG4_NOTE):
        fig.text(xc, 0.0632 - i * 0.01728, line, ha='center', va='center', fontsize=8, color=GREY)
    save(fig, out, 'Fig4_importance')
    return {var: (notes[(var, LR)], notes[(var, ST)]) for _, var, _ in rows}


def fig5(ve, out):
    rows, heads, y = [], [], 0.0
    for gi, (head, items) in enumerate(FIG5):
        if gi:
            y += 1.885
        heads.append((y - 0.8, head))
        for k, (var, label) in enumerate(items):
            if k:
                y += 1.0
            rows.append((y, var, label))
    vals = []
    for _, var, _ in rows:
        for m in (LR, ST):
            r = ve[m].loc[var]
            vals += [r['q25_delta_logit'], r['q75_delta_logit'], r['median_delta_logit']]
    lo, hi = min(vals), max(vals)
    pad = 0.05 * (hi - lo)

    fig = plt.figure(figsize=(7.31, 6.125))
    ax = fig.add_axes([0.4675, 0.0636, 0.529, 0.9316])
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(rows[-1][0] + 0.765, -1.42)
    ax.axvline(0, color='#808080', linewidth=0.8, zorder=1)
    ax.set_xticks([-1, 0, 1, 2])
    ax.grid(axis='x', color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ('right', 'top'):
        ax.spines[s].set_visible(False)
    for m, col, off in ((LR, BLUE, -0.17), (ST, PINK, 0.17)):
        for yy, var, _ in rows:
            r = ve[m].loc[var]
            ax.plot([r['q25_delta_logit'], r['q75_delta_logit']], [yy + off] * 2, color=col, alpha=0.6,
                    linewidth=2.2, solid_capstyle='butt', zorder=2)
            ax.plot([r['median_delta_logit']], [yy + off], 'o', color=col, markersize=4.6,
                    markeredgecolor='white', markeredgewidth=0.8, zorder=3)
    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels([r[2] for r in rows], fontsize=8)
    ax.tick_params(axis='both', labelsize=8, length=3.5)
    for yy, head in heads:
        ax.text(0, yy, head, transform=blended_transform_factory(ax.transAxes, ax.transData), ha='left',
                va='center', fontsize=8, fontweight='bold', color=GREY, zorder=5,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.5))
    ax.set_xlabel('Change in log-odds of the predicted risk (median and IQR over children)', fontsize=8)
    handles = [Line2D([], [], marker='o', linestyle='', color=c, markersize=4.6, markeredgecolor='white',
                      markeredgewidth=0.8, label=lab) for c, lab in ((BLUE, LR), (PINK, ST))]
    ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(0.994, -0.0015), frameon=False, fontsize=8,
              handletextpad=0.6)
    save(fig, out, 'Fig5_value_effects')


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + '.pdf'), facecolor='white')
    tif = os.path.join(out, name + '.tif')
    fig.savefig(tif, dpi=600, facecolor='white', pil_kwargs={'compression': 'tiff_lzw'})
    from PIL import Image
    im = Image.open(tif)
    if im.mode != 'RGB':  # PLOS: RGB without alpha
        im.convert('RGB').save(tif, compression='tiff_lzw', dpi=(600, 600))
    fig.savefig(os.path.join(out, name + '_preview.png'), dpi=275.6, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    inp, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    imp, ge, ve, coef = load(inp)
    notes = fig4(imp, ge, ve, coef, out)
    fig5(ve, out)
    for var, (a, b) in notes.items():
        print(f'{var:32s} LR {a:>9s}   STraTS {b:>9s}')
