"""Cohort-level variable importance from the ablation results of several runs.

    python analysis/global_effects.py <output_dir> <ablation_dir> [<ablation_dir> ...]
        [--split test] [--metric auprc] [--top 15] [--names names.csv]

Each ablation_dir is an output folder of ablation.py (variable_ablation.csv
and run_info.json, which gives the fold and run).

For every run: delta = metric after ablation - metric of the unchanged model.
Deltas are averaged over the runs (seeds) of a fold, giving one value per
fold. Across folds: mean, SD, median, IQR, min, max, the number of folds
with a decrease, an exact two-sided sign-flip permutation test and
Benjamini-Hochberg q-values, computed separately for sources, time-fixed
covariates (demo:) and the other variables. With 5 folds the smallest
possible p-value is 2/32 = 0.0625, so no variable can reach q < 0.05; the
fold range is the more useful measure of variability.

Also writes shortlist_<split>.txt, the variables for value_effects.py
(--variables "$(cat shortlist_test.txt)"): the --shortlist time-dependent
variables with the largest mean decrease among those that decreased in every
fold, then every covariate.

Writes global_effects_<split>.csv and global_effect_<split>.tif/.pdf (sources,
covariates and time-dependent variables; dot = mean over folds, whiskers =
range over folds; colour = mean change >= 2%, 1-2% or < 1% of the mean
baseline). --names: CSV with columns variable,label for readable names.
"""
import argparse
import json
import os
import sys
from math import comb

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figures  # noqa: E402

COLOURS = {'strong': '#c0392b', 'moderate': '#e8956b', 'weak': '#b3b3b3'}


def bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values (as statsmodels multipletests 'fdr_bh')."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    out = np.empty_like(q)
    out[order] = q
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('output_dir')
    p.add_argument('ablation_dirs', nargs='+')
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--metric', default='auprc', choices=['auprc', 'average_precision', 'auroc'])
    p.add_argument('--top', type=int, default=15, help='time-dependent variables shown')
    p.add_argument('--shortlist', type=int, default=15, help='time-dependent variables for value effects')
    p.add_argument('--names', default=None)
    return p.parse_args()


def shortlist(summary, n):
    var = summary[(summary['family'] == 'variable') & (summary['n_negative_folds'] == summary['n_folds'])
                  & ~summary['variable'].str.contains(' + ', regex=False)]  # pair ablations are not variables
    covariates = summary.loc[summary['family'] == 'demographic', 'variable'].str.replace('^demo:', '', regex=True)
    return list(var.head(n)['variable']) + sorted(covariates)


def read_runs(dirs):
    frames = []
    for d in dirs:
        with open(os.path.join(d, 'run_info.json')) as f:
            info = json.load(f)
        df = pd.read_csv(os.path.join(d, 'variable_ablation.csv'))
        df['fold'], df['run'] = int(info['fold']), str(info['run'])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def fold_deltas(df, split, metrics):
    """One row per (variable, fold): the change averaged over the fold's runs."""
    df = df[df['split'] == split]
    base = df[df['variable'] == '__baseline__'].set_index(['fold', 'run'])[metrics]
    rows = df[df['variable'] != '__baseline__'].copy()
    for m in metrics:
        rows['delta_' + m] = rows[m].values - base.loc[list(zip(rows['fold'], rows['run'])), m].values
    out = rows.groupby(['variable', 'fold'])[['delta_' + m for m in metrics]].mean().reset_index()
    baseline = base.groupby(level='fold').mean().mean()  # mean over folds of the fold means
    return out, baseline


def signflip_p(values):
    """Exact two-sided sign-flip permutation p-value for mean zero (zeros dropped)."""
    vals = values[np.isfinite(values)]
    vals = vals[vals != 0]
    n = len(vals)
    if n == 0:
        return 1.0
    if n > 16:
        raise ValueError('exact test written for at most 16 folds')
    t_obs = abs(vals.sum())
    sums = np.array([0.0])
    for a in np.abs(vals):
        sums = np.concatenate((sums + a, sums - a))
    return float(min(1.0, max(0.0, np.mean(np.abs(sums) >= t_obs))))


def sign_test_p(pos, neg):
    n = pos + neg
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(max(pos, neg), n + 1)) / 2.0 ** n)


def family(variable):
    v = str(variable)
    return 'source' if v.startswith('source:') else 'demographic' if v.startswith('demo:') else 'variable'


def summarise(obs, metric):
    rows = []
    for variable, sub in obs.groupby('variable'):
        d = sub['delta_' + metric]
        p = signflip_p(d.values) if len(d) >= 2 else np.nan
        if len(d) >= 2 and not np.isfinite(p):
            p = sign_test_p(int((d > 0).sum()), int((d < 0).sum()))
        row = {'variable': variable, 'family': family(variable),
               'mean_delta': d.mean(), 'std_delta': d.std(ddof=1) if len(d) > 1 else 0.0,
               'median_delta': d.median(), 'iqr_delta': d.quantile(0.75) - d.quantile(0.25),
               'min_delta': d.min(), 'max_delta': d.max(),
               'n_folds': sub['fold'].nunique(), 'n_negative_folds': int((d < 0).sum()), 'p_value': p}
        for other in [c for c in obs.columns if c.startswith('delta_') and c != 'delta_' + metric]:
            row['mean_' + other] = sub[other].mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    out['q_value'] = np.nan
    for fam in ('source', 'demographic', 'variable'):
        ok = (out['family'] == fam) & out['p_value'].notna()
        if ok.any():
            out.loc[ok, 'q_value'] = bh_qvalues(out.loc[ok, 'p_value'].values)
    return out.sort_values('mean_delta').reset_index(drop=True)


def band(relative):
    return 'strong' if relative <= -0.02 else 'moderate' if relative <= -0.01 else 'weak'


def plot(summary, baseline, metric, top, names, path_base):
    sections = [('Source ablation', summary[summary['family'] == 'source']),
                ('Time-fixed covariates (permutation)', summary[summary['family'] == 'demographic']),
                ('Time-dependent variables', summary[summary['family'] == 'variable'].head(top))]
    sections = [(t, s) for t, s in sections if len(s)]
    n = sum(len(s) + 1 for _, s in sections)
    figures.style()
    fig, ax = plt.subplots(figsize=(figures.MAX_WIDTH_IN, min(0.21 * n + 1.3, figures.MAX_HEIGHT_IN)))
    y, labels, ticks = 0, [], []
    for k, (title, sub) in enumerate(sections):
        if k:
            ax.axhline(y - 0.5, color='0.4', lw=1)
        ax.text(0.01, y, title, transform=ax.get_yaxis_transform(), va='center', fontweight='bold')
        y += 1
        for _, r in sub.iterrows():
            c = COLOURS[band(r['mean_delta'] / baseline)]
            ax.plot([r['min_delta'], r['max_delta']], [y, y], color=c, lw=2, alpha=0.8)
            ax.plot(r['mean_delta'], y, 'o', color=c, ms=9)
            short = str(r['variable']).replace('demo:', '').replace('source:', '')
            labels.append(names.get(r['variable'], names.get(short, short)))
            ticks.append(y)
            y += 1
    ax.axvline(0, color='0.3', ls='--', lw=1.2)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(y - 0.4, -0.7)  # top to bottom
    ax.set_xlabel(f'Change in {metric.upper()} after ablation / permutation \n(mean over folds; whiskers: fold range)')
    secondary = ax.secondary_xaxis('top', functions=(lambda x: 100 * x / baseline, lambda p: p * baseline / 100))
    secondary.set_xlabel(f'% of mean baseline {metric.upper()} ({baseline:.3f})')
    ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=COLOURS[b], label=t) for b, t in
                       (('strong', 'decrease >= 2%'), ('moderate', '1-2%'), ('weak', '< 1%'))],
              loc='lower left', frameon=True)
    fig.tight_layout()
    figures.save(fig, path_base)


def main():
    a = parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    out_csv = os.path.join(a.output_dir, f'global_effects_{a.split}.csv')
    if os.path.exists(out_csv):
        sys.exit(f'{out_csv} already exists.')
    df = read_runs(a.ablation_dirs)
    metrics = [m for m in ('auprc', 'auroc', 'average_precision') if m in df.columns]
    obs, baseline = fold_deltas(df, a.split, metrics)
    summary = summarise(obs, a.metric)
    summary['mean_delta_pct_of_baseline'] = 100 * summary['mean_delta'] / baseline[a.metric]
    summary.to_csv(out_csv, index=False)
    with open(os.path.join(a.output_dir, f'shortlist_{a.split}.txt'), 'w') as f:
        f.write(','.join(shortlist(summary, a.shortlist)) + '\n')
    names = pd.read_csv(a.names).set_index('variable')['label'].to_dict() if a.names else {}
    plot(summary, baseline[a.metric], a.metric, a.top, names, os.path.join(a.output_dir, f'global_effect_{a.split}'))
    print(f'{len(summary)} variables; baseline {a.metric} {baseline[a.metric]:.4f}; wrote {out_csv}')


if __name__ == '__main__':
    main()
