"""LOO attribution summary and figures, pooled over runs (normally one per fold).

    python analysis/loo_report.py <new_output_dir> <loo_dir> [<loo_dir> ...] [--top 20] [--names names.csv]

Each loo_dir is an output folder of loo_attribution.py. Variables are matched
by name across runs (folds can have different variables).

Per variable (time-dependent and covariates together):
  mean_abs     mean over runs of the run's mean |delta| over its children
               (children without the variable count as 0), as in the paper's I_j
  mean_signed  the same for delta itself (direction)
  sd_children  SD of delta over all pooled children
  sd_runs      SD over runs of the run's mean |delta|

Writes loo_summary.csv and two figures (.tif/.pdf) for the --top variables:
  loo_importance: bar = mean_abs with whisker = sd_children (the same
    measure for every variable),
    circle = mean_signed on the upper axis;
  loo_importance_split: the same in two panels, (A) mean_abs bars and
    (B) mean_signed with its own zero line;
  loo_beeswarm: one point per child (time-dependent variables: only the
    children who have the variable), colour = the child's value within the
    variable (5th-95th percentile scaled to 0-1; time-dependent variables:
    the child's mean value).
"""
import argparse
import json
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
    p.add_argument('loo_dirs', nargs='+')
    p.add_argument('--top', type=int, default=20)
    p.add_argument('--names', default=None, help='CSV with columns variable,label')
    return p.parse_args()


def load(dirs):
    """{variable: {'kind', 'runs': [(deltas, values)]}} over all runs."""
    out = {}
    for d in dirs:
        z = np.load(os.path.join(d, 'loo_values.npz'), allow_pickle=True)
        with open(os.path.join(d, 'run_info.json')) as f:
            info = json.load(f)
        if info.get('data_fold', info['fold']) != info['fold']:
            print(f'WARNING {d}: model of fold {info["fold"]} explained on data of fold {info["data_fold"]}')
        for kind, key, vals, names in (('time-dependent', 'per_variable', 'variable_values', 'variable_names'),
                                       ('covariate', 'per_demographic', 'demographic_values', 'demographic_names')):
            deltas, values = z[key], z[vals]  # read once (each z[...] reads the whole array again)
            for j, name in enumerate(z[names]):
                entry = out.setdefault(str(name), {'kind': kind, 'runs': []})
                entry['runs'].append((deltas[:, j].copy(), values[:, j].copy()))
    return out


def summarise(pooled):
    rows = []
    for name, e in pooled.items():
        per_run_abs = [np.mean(np.abs(dl)) for dl, _ in e['runs']]
        per_run_signed = [np.mean(dl) for dl, _ in e['runs']]
        all_d = np.concatenate([dl for dl, _ in e['runs']])
        rows.append({'variable': name, 'kind': e['kind'], 'n_runs': len(e['runs']), 'n_children': len(all_d),
                     'n_with_effect': int((all_d != 0).sum()),
                     'mean_abs': float(np.mean(per_run_abs)), 'mean_signed': float(np.mean(per_run_signed)),
                     'sd_children': float(np.std(all_d)),
                     'sd_runs': float(np.std(per_run_abs, ddof=1)) if len(per_run_abs) > 1 else 0.0})
    return pd.DataFrame(rows).sort_values('mean_abs', ascending=False).reset_index(drop=True)


def plot_importance(top, names, path_base):
    figures.style()
    fig, ax = plt.subplots(figsize=(figures.MAX_WIDTH_IN, min(0.3 * len(top) + 1.4, figures.MAX_HEIGHT_IN)))
    y = np.arange(len(top))
    colours = ['#f5a623' if k == 'covariate' else '#4a7fb5' for k in top['kind']]
    ax.barh(y, top['mean_abs'], xerr=top['sd_children'], color=colours, alpha=0.85, edgecolor='black',
            linewidth=0.5, capsize=3, error_kw={'elinewidth': 1, 'ecolor': '0.3'})
    ax.set_yticks(y)
    ax.set_yticklabels([names.get(v, v) for v in top['variable']])
    ax.invert_yaxis()
    ax.set_xlabel('Mean |LOO attribution| (logit; whisker: SD over children)')
    top_ax = ax.twiny()
    signed = top['mean_signed'].values
    top_ax.scatter(signed, y, s=60, facecolors='none',
                   edgecolors=np.where(signed >= 0, '#1f77b4', '#d62728'), linewidths=1.2, zorder=5)
    lim = 1.1 * max(abs(signed).max(), 1e-6)
    top_ax.set_xlim(-lim, lim)
    top_ax.axvline(0, color='0.5', ls='--', lw=1)
    top_ax.set_xlabel('Mean signed LOO attribution (circles)')
    ax.set_ylim(len(top) - 0.5, -0.5)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color='#4a7fb5', label='Time-dependent variable'),
                       plt.Rectangle((0, 0), 1, 1, color='#f5a623', label='Time-fixed covariate'),
                       plt.Line2D([], [], marker='o', ls='', mfc='none', mec='#1f77b4', label='Positive mean'),
                       plt.Line2D([], [], marker='o', ls='', mfc='none', mec='#d62728', label='Negative mean')],
              loc='lower right')
    fig.tight_layout()
    figures.save(fig, path_base)


def plot_importance_split(top, names, path_base):
    """The same numbers as plot_importance, in two panels with their own axes."""
    figures.style()
    fig, (ax, ax2) = plt.subplots(1, 2, sharey=True, gridspec_kw={'width_ratios': [3, 2]},
                                  figsize=(figures.MAX_WIDTH_IN, min(0.3 * len(top) + 1.4, figures.MAX_HEIGHT_IN)))
    y = np.arange(len(top))
    colours = ['#f5a623' if k == 'covariate' else '#4a7fb5' for k in top['kind']]
    ax.barh(y, top['mean_abs'], xerr=top['sd_children'], color=colours, alpha=0.85, edgecolor='black',
            linewidth=0.5, capsize=3, error_kw={'elinewidth': 1, 'ecolor': '0.3'})
    ax.set_xlim(left=0)
    ax.set_yticks(y)
    ax.set_yticklabels([names.get(v, v) for v in top['variable']])
    ax.set_ylim(len(top) - 0.5, -0.5)
    ax.set_xlabel('Mean |LOO attribution|\n(logit; whisker: SD over children)')
    ax.set_title('(A) Size')
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color='#4a7fb5', label='Time-dependent variable'),
                       plt.Rectangle((0, 0), 1, 1, color='#f5a623', label='Time-fixed covariate')],
              loc='lower right')
    signed = top['mean_signed'].values
    ax2.hlines(y, 0, signed, color='0.6', lw=1)
    ax2.scatter(signed, y, s=30, color=np.where(signed >= 0, '#1f77b4', '#d62728'), zorder=5)
    lim = 1.1 * max(abs(signed).max(), 1e-6)
    ax2.set_xlim(-lim, lim)
    ax2.axvline(0, color='0.3', ls='--', lw=1)
    ax2.set_xlabel('Mean signed LOO attribution\n(logit; > 0: raises predicted risk)')
    ax2.set_title('(B) Direction')
    ax2.tick_params(axis='y', length=0)
    fig.tight_layout()
    figures.save(fig, path_base)


def plot_beeswarm(top, pooled, names, path_base, seed=0):
    rng = np.random.default_rng(seed)
    figures.style()
    fig, ax = plt.subplots(figsize=(figures.MAX_WIDTH_IN, min(0.3 * len(top) + 1.4, figures.MAX_HEIGHT_IN)))
    for y, name in enumerate(top['variable']):
        e = pooled[name]
        d = np.concatenate([dl for dl, _ in e['runs']])
        v = np.concatenate([val for _, val in e['runs']])
        keep = np.isfinite(v) if e['kind'] == 'time-dependent' else np.ones(len(d), bool)
        d, v = d[keep], v[keep]
        if not len(d):
            continue
        lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
        if hi <= lo:
            lo, hi = np.nanmin(v), np.nanmax(v)
        jitter = y + rng.uniform(-0.3, 0.3, len(d))
        if hi <= lo:  # the same value for every child: nothing to colour by, drawn in grey
            ax.scatter(d, jitter, color='0.45', s=4, alpha=0.8, linewidths=0)
            continue
        sc = ax.scatter(d, jitter, c=np.clip((v - lo) / (hi - lo), 0, 1), cmap='RdBu_r', vmin=0, vmax=1,
                        s=4, alpha=0.8, linewidths=0)
    ax.axvline(0, color='0.3', ls='--', lw=0.8)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([names.get(v, v) for v in top['variable']])
    ax.set_ylim(len(top) - 0.5, -0.5)
    ax.set_xlabel('LOO attribution (logit; one point per child)')
    fig.colorbar(sc, ax=ax, pad=0.01).set_label('Value within the variable (low to high)')
    fig.tight_layout()
    figures.save(fig, path_base)


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    os.makedirs(a.output_dir)
    names = pd.read_csv(a.names).set_index('variable')['label'].to_dict() if a.names else {}
    pooled = load(a.loo_dirs)
    summary = summarise(pooled)
    summary.to_csv(os.path.join(a.output_dir, 'loo_summary.csv'), index=False)
    top = summary.head(a.top)
    plot_importance(top, names, os.path.join(a.output_dir, 'loo_importance'))
    plot_importance_split(top, names, os.path.join(a.output_dir, 'loo_importance_split'))
    plot_beeswarm(top, pooled, names, os.path.join(a.output_dir, 'loo_beeswarm'))
    print(f'{len(summary)} variables from {len(a.loo_dirs)} runs; figures for the top {len(top)}')


if __name__ == '__main__':
    main()
