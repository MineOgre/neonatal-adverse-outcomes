"""Summary table and figure of value-dependent effects, pooled over runs.

    python analysis/value_effects_report.py <new_output_dir> <value_effects_dir> [<value_effects_dir> ...]
        [--split test] [--names names.csv] [--exclude Q90_diagnosis]

Each value_effects_dir is an output folder of value_effects.py (normally one
run per fold, so every child is counted once). Children are pooled across
the folders. Per variable:

  continuous   delta = logit at Q90 - logit at Q10
  categorical  delta = logit at the highest - at the lowest category
  presence     delta = logit with the variable - without it
  N            children pooled
  consistency  max(share > 0, share < 0) of the per-child slope (continuous,
               categorical) or delta (presence), with its direction
  delta logit  median (IQR), and its 25th and 75th percentiles; delta risk: median
               (IQR) of the change in predicted probability, in percentage points;
               OR = exp(median delta logit)

Writes value_effects_summary.csv, value_effects_table.tex and
value_effect_probability.tif/.pdf (median change in risk, bar from the 25th
to the 75th percentile; the
x-axis is linear within +-1 percentage point and logarithmic beyond, so large
and small effects are both visible). --exclude leaves variables out of the
figure only.
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figures  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('output_dir')
    p.add_argument('effect_dirs', nargs='+')
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--names', default=None, help='CSV with columns variable,label')
    p.add_argument('--exclude', default='', help='comma-separated variables left out of the figure')
    return p.parse_args()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def iqr(x):
    return float(np.quantile(x, 0.75) - np.quantile(x, 0.25))


def pooled(dirs, split):
    """{variable: (kind, DataFrame of all children)}."""
    found = {}
    for d in dirs:
        for path in glob.glob(os.path.join(d, f'value_effects_{split}_*.csv')):
            var = os.path.basename(path)[len(f'value_effects_{split}_'):-4]
            found.setdefault(('dose', var), []).append(pd.read_csv(path))
        for path in glob.glob(os.path.join(d, f'presence_effect_{split}_*.csv')):
            var = os.path.basename(path)[len(f'presence_effect_{split}_'):-4].rsplit('_', 1)[0]  # drop fold
            found.setdefault(('presence', var), []).append(pd.read_csv(path))
    out = {}
    for (kind, var), parts in found.items():
        df = pd.concat(parts, ignore_index=True)
        if kind == 'dose':
            kind = 'categorical' if any(c.startswith('logit@cat_') for c in df.columns) else 'continuous'
        out[var] = (kind, df)
    return out


def summarise(var, kind, df):
    if kind == 'presence':
        delta = -df['delta_logit'].values  # with - without
        dprob = sigmoid(df['baseline_logit'].values) - sigmoid(df['ablated_logit'].values)
        direction = delta
    else:
        cols = [c for c in df.columns if c.startswith('logit@')]
        if kind == 'continuous':
            lo = 'logit@q10' if 'logit@q10' in cols else cols[0]
            hi = 'logit@q90' if 'logit@q90' in cols else cols[-1]
        else:
            lo, hi = cols[0], cols[-1]
        delta = (df[hi] - df[lo]).values
        dprob = sigmoid(df[hi].values) - sigmoid(df[lo].values)
        direction = df['slope_logit_per_unit'].values
    pos, neg = float((direction > 0).mean()), float((direction < 0).mean())
    return {'variable': var, 'type': kind, 'n': len(df),
            'consistency': max(pos, neg), 'direction': 'pos' if pos >= neg else 'neg',
            'frac_pos': pos, 'frac_neg': neg,
            'median_delta_logit': float(np.median(delta)), 'iqr_delta_logit': iqr(delta),
            'q25_delta_logit': float(np.quantile(delta, 0.25)), 'q75_delta_logit': float(np.quantile(delta, 0.75)),
            'odds_ratio': float(np.exp(np.median(delta))),
            'median_delta_risk_pp': 100 * float(np.median(dprob)), 'iqr_delta_risk_pp': 100 * iqr(dprob),
            'q25_delta_risk_pp': 100 * float(np.quantile(dprob, 0.25)),
            'q75_delta_risk_pp': 100 * float(np.quantile(dprob, 0.75))}


def latex_table(summary, names):
    lines = [r'\begin{tabular}{l r c r r r}', r'\toprule',
             r'Variable & N & Consist. & $\Delta$ logit & $\Delta$ risk (pp) & OR \\', r'\midrule']
    for kind, title in (('categorical', 'Categorical/ordinal/binary variables'),
                        ('continuous', 'Continuous variables'), ('presence', 'Presence variables')):
        sub = summary[summary['type'] == kind]
        if sub.empty:
            continue
        lines.append(r'\multicolumn{6}{l}{\textbf{' + title + r'}} \\')
        for _, r in sub.iterrows():
            label = names.get(r['variable'], r['variable']).replace('_', r'\_')
            lines.append(f"{label} & {r['n']:,} & {100 * r['consistency']:.0f}\\% {r['direction']} & "
                         f"{r['median_delta_logit']:.2f} ({r['iqr_delta_logit']:.2f}) & "
                         f"{r['median_delta_risk_pp']:.2f} ({r['iqr_delta_risk_pp']:.2f}) & "
                         f"{r['odds_ratio']:.2f} \\\\")
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    return '\n'.join(lines + [r'\end{tabular}']) + '\n'


def plot(summary, names, path_base):
    s = summary.sort_values('median_delta_risk_pp').reset_index(drop=True)
    figures.style()
    fig, ax = plt.subplots(figsize=(figures.MAX_WIDTH_IN, min(0.25 * len(s) + 1.4, figures.MAX_HEIGHT_IN)))
    colours = {'categorical': '#4c72b0', 'continuous': '#dd8452', 'presence': '#55a868'}
    for y, r in s.iterrows():
        ax.plot([r['q25_delta_risk_pp'], r['q75_delta_risk_pp']], [y, y], color=colours[r['type']], lw=2, alpha=0.7)
        ax.plot(r['median_delta_risk_pp'], y, 'o', color=colours[r['type']], ms=8)
    ax.axvline(0, color='0.3', ls='--', lw=1)
    ax.set_xscale('symlog', linthresh=1.0)
    ax.margins(x=0.05)
    lo, hi = ax.get_xlim()
    ticks = [t for t in (-100, -30, -10, -3, -1, -0.5, 0, 0.5, 1, 3, 10, 30, 100) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{t:g}' for t in ticks])
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels([names.get(v, v) for v in s['variable']])
    ax.set_xlabel('Change in predicted risk, percentage points (dot: median; bar: 25th-75th percentile)')
    ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=c, label={
        'categorical': 'lowest -> highest category', 'continuous': 'Q10 -> Q90',
        'presence': 'absent -> present'}[k]) for k, c in colours.items() if k in set(s['type'])],
        loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False)
    fig.tight_layout()
    figures.save(fig, path_base)


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    os.makedirs(a.output_dir)
    names = pd.read_csv(a.names).set_index('variable')['label'].to_dict() if a.names else {}
    rows = [summarise(var, kind, df) for var, (kind, df) in sorted(pooled(a.effect_dirs, a.split).items())]
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(a.output_dir, 'value_effects_summary.csv'), index=False)
    with open(os.path.join(a.output_dir, 'value_effects_table.tex'), 'w') as f:
        f.write(latex_table(summary, names))
    exclude = {v.strip() for v in a.exclude.split(',') if v.strip()}
    plot(summary[~summary['variable'].isin(exclude)], names, os.path.join(a.output_dir, 'value_effect_probability'))
    print(f'{len(summary)} variables summarised in {a.output_dir}')


if __name__ == '__main__':
    main()
