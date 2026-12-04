"""Agreement of the variable importance rankings between the splits, between logistic regression and
STraTS, and between the two importance methods: the rank correlations and top-k overlaps of the Results.

    python analysis/ranking_agreement.py <new_output_dir>
        --strats-ablation <dir> [<dir> ...] --lr-ablation <dir> [<dir> ...]
        --strats-loo <dir> [<dir> ...] --lr-loo <dir> [<dir> ...]
        --lr-coefficients lr_coefficients_variables.csv [--split test] [--top 20]

Inputs, one analysed run per split: for STraTS the output folders of ablation.py and loo_attribution.py,
for logistic regression those of baselines/importance.py (fold_<k>), and the
lr_coefficients_variables.csv of lr_coefficients.py.

Importance of a variable in one split: perturbation = drop in test average precision when the variable
is removed (time-dependent) or permuted (covariate), as in global_effects.py; LOO = mean |delta| over the
split's test children, as in loo_report.py. Over the splits: the mean of the split values (global_effects.py
mean_delta, loo_report.py mean_abs, the values of model_agreement.py). Variables: those with both measures
in both models (data sources and variables perturbed together left out).

Comparisons:
  splits   two splits of the same model and measure (every pair; mean, min and max over the pairs)
  models   logistic regression vs STraTS, by each measure, on the means over the splits
  methods  perturbation vs LOO within each model, on the means over the splits
Statistics: Spearman correlation; weighted Kendall's tau (scipy.stats.weightedtau: hyperbolic weights, so
pairs of highly ranked variables count most, averaged over the weights from each of the two rankings;
Vigna 2015, doi:10.1145/2736277.2741088); the number of variables in both top-k lists. Each over all
variables (set 'all') and over the variables with a non-zero logistic regression coefficient in at least
one split (set 'nonzero_lr'; logistic regression gives every other variable the same zero importance).
The article reports the correlations over 'nonzero_lr' and the top-20 overlaps over 'all'.

Writes ranking_agreement_pairs.csv (one row per comparison and pair) and ranking_agreement.csv (mean, min
and max over the pairs). Aggregates only.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, weightedtau

import global_effects
import loo_report

LR, ST = 'Logistic regression', 'STraTS'
METRIC = 'average_precision'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('output_dir')
    p.add_argument('--strats-ablation', dest='strats_ablation', nargs='+', required=True)
    p.add_argument('--lr-ablation', dest='lr_ablation', nargs='+', required=True)
    p.add_argument('--strats-loo', dest='strats_loo', nargs='+', required=True)
    p.add_argument('--lr-loo', dest='lr_loo', nargs='+', required=True)
    p.add_argument('--lr-coefficients', dest='lr_coefficients', required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--top', default='20')
    return p.parse_args()


def perturbation_by_split(dirs, split):
    """Variables x splits: drop in average precision (global_effects.py's delta with the sign turned)."""
    obs, _ = global_effects.fold_deltas(global_effects.read_runs(dirs), split, [METRIC])
    obs = obs[~obs['variable'].str.startswith(('source:', 'group:'))
              & ~obs['variable'].str.contains(' + ', regex=False)].copy()
    obs['variable'] = obs['variable'].str.replace('^demo:', '', regex=True)
    return -obs.pivot_table(index='variable', columns='fold', values='delta_' + METRIC)


def loo_by_split(dirs):
    """Variables x splits: mean |delta| over the split's test children (mean over runs if a split has more)."""
    per_split = {}
    for d in dirs:
        with open(os.path.join(d, 'run_info.json')) as f:
            fold = int(json.load(f)['fold'])
        entries = loo_report.load([d])
        per_split.setdefault(fold, []).append(
            pd.Series({v: float(np.mean(np.abs(e['runs'][0][0]))) for v, e in entries.items()}))
    return pd.DataFrame({k: pd.concat(v, axis=1).mean(axis=1) for k, v in sorted(per_split.items())})


def agreement(x, y, ks):
    """Agreement of two importance vectors (larger = more important) over the variables both have."""
    y = y.reindex(x.index)
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    rx = list(x.sort_values(ascending=False, kind='mergesort').index)
    ry = list(y.sort_values(ascending=False, kind='mergesort').index)
    out = {'n_variables': len(x), 'spearman': spearmanr(x, y)[0], 'weighted_tau': weightedtau(x.values, y.values)[0]}
    for k in ks:
        out[f'top{k}_shared'] = len(set(rx[:k]) & set(ry[:k])) if k <= len(x) else np.nan
    return out


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    ks = [int(k) for k in a.top.split(',')]
    imp = {(LR, 'perturbation'): perturbation_by_split(a.lr_ablation, a.split),
           (ST, 'perturbation'): perturbation_by_split(a.strats_ablation, a.split),
           (LR, 'loo'): loo_by_split(a.lr_loo),
           (ST, 'loo'): loo_by_split(a.strats_loo)}
    shared = None
    for (model, measure), t in imp.items():
        print(f'{model}, {measure}: {t.shape[0]} variables, splits {list(t.columns)}')
        shared = t.index if shared is None else shared.intersection(t.index)
    splits = sorted(set.intersection(*[set(t.columns) for t in imp.values()]))
    coef = pd.read_csv(a.lr_coefficients).set_index('variable')
    nonzero = set(coef.index[coef['folds_nonzero'] > 0])
    sets = {'all': shared, 'nonzero_lr': pd.Index([v for v in shared if v in nonzero])}
    print(', '.join(f'{name}: {len(vs)} variables' for name, vs in sets.items()) + f'; splits {splits}')

    rows = []
    for set_name, vs in sets.items():
        sub = {k: t.loc[vs, splits] for k, t in imp.items()}
        means = {k: t.mean(axis=1) for k, t in sub.items()}
        for (model, measure), t in sub.items():
            for s1, s2 in itertools.combinations(splits, 2):
                rows.append({'set': set_name, 'comparison': 'splits', 'model': model, 'measure': measure,
                             'pair': f'{s1}-{s2}', **agreement(t[s1], t[s2], ks)})
        for measure in ('perturbation', 'loo'):
            rows.append({'set': set_name, 'comparison': 'models', 'model': f'{LR} vs {ST}', 'measure': measure,
                         'pair': 'means', **agreement(means[(LR, measure)], means[(ST, measure)], ks)})
        for model in (LR, ST):
            rows.append({'set': set_name, 'comparison': 'methods', 'model': model, 'measure': 'perturbation vs loo',
                         'pair': 'means', **agreement(means[(model, 'perturbation')], means[(model, 'loo')], ks)})

    pairs = pd.DataFrame(rows)
    stats = ['spearman', 'weighted_tau'] + [f'top{k}_shared' for k in ks]
    g = pairs.groupby(['set', 'comparison', 'model', 'measure'], sort=False)
    summary = g.agg(n_pairs=('pair', 'size'), n_variables=('n_variables', 'max'))
    for s in stats:
        summary[s], summary[f'{s}_min'], summary[f'{s}_max'] = g[s].mean(), g[s].min(), g[s].max()
    summary = summary.reset_index()
    os.makedirs(a.output_dir)
    pairs.to_csv(os.path.join(a.output_dir, 'ranking_agreement_pairs.csv'), index=False)
    summary.to_csv(os.path.join(a.output_dir, 'ranking_agreement.csv'), index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(summary[['set', 'comparison', 'model', 'measure', 'n_pairs', 'n_variables'] + stats]
              .round(3).to_string(index=False))


if __name__ == '__main__':
    main()
