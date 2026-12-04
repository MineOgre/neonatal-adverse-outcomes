"""Agreement of two models' variable importance (e.g. logistic regression vs STraTS),
measure by measure.

    python analysis/model_agreement.py <new_output_dir>
        --a NAME GLOBAL_EFFECTS_DIR LOO_REPORT_DIR --b NAME GLOBAL_EFFECTS_DIR LOO_REPORT_DIR
        [--value-effects-a summary.csv --value-effects-b summary.csv]
        [--split test] [--top 5,10,20] [--direction-top 50] [--top-only 20]

Each model's inputs are the outputs of global_effects.py (global_effects_<split>.csv)
and loo_report.py (loo_summary.csv). For STraTS: analysis/ablation.py + loo_attribution.py;
for the baselines: baselines/importance.py. Aggregates only.

Importance, over the variables both models have (sources and groups left out):
  perturbation  drop in the metric when the variable is removed (time-dependent) or
                permuted (covariate), mean over folds (-mean_delta)
  loo           mean |delta| over all children (loo_report.py mean_abs)
Per measure: Spearman correlation, weighted Kendall's tau (scipy weightedtau: the top
ranks count most) and share of the top-k in common, for all variables and for the
time-dependent ones only.
The correlations over the variables with a non-zero logistic regression coefficient, and
between the splits: ranking_agreement.py.

Direction, per variable: LOO mean_signed (mean over all children of full - without;
for a time-dependent variable the sign of having the record). Covariates are left
out of this: setting a covariate to its mean moves children on both sides in
opposite directions, so the mean is near 0 whatever the effect (e.g. sex); their
direction comes from the value effects (--value-effects-a/-b, value_effects_report.py
summaries: the 'direction' column), compared over the variables both summaries have.
Agreement is reported for the --direction-top variables ranked highest by LOO in
either model (small effects have an unreliable sign) and for all.

--top-only N: also the same statistics over only the variables in the
top N of either model, per measure (set 'topN_union'; most of the 500+ variables have
near-zero importance in both models, so their order is mostly noise), and the
direction over the top N by LOO of either model.

Writes importance_by_model.csv (one row per variable: each model's value and rank
per measure, LOO direction), agreement_summary.csv and direction_agreement.csv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, weightedtau


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('output_dir')
    p.add_argument('--a', nargs=3, required=True, metavar=('NAME', 'GLOBAL_EFFECTS_DIR', 'LOO_REPORT_DIR'))
    p.add_argument('--b', nargs=3, required=True, metavar=('NAME', 'GLOBAL_EFFECTS_DIR', 'LOO_REPORT_DIR'))
    p.add_argument('--value-effects-a', dest='ve_a', default=None)
    p.add_argument('--value-effects-b', dest='ve_b', default=None)
    p.add_argument('--split', default='test')
    p.add_argument('--top', default='5,10,20')
    p.add_argument('--direction-top', dest='direction_top', type=int, default=50)
    p.add_argument('--top-only', dest='top_only', type=int, default=None)
    return p.parse_args()


def read_model(global_dir, loo_dir, split):
    """One row per variable: kind, perturbation, loo, loo_signed."""
    ge = pd.read_csv(os.path.join(global_dir, f'global_effects_{split}.csv'))
    ge = ge[ge['family'] != 'source']
    ge = ge[~ge['variable'].str.contains(' + ', regex=False)]
    pert = pd.Series(-ge['mean_delta'].values, index=ge['variable'].str.replace('^demo:', '', regex=True))
    loo = pd.read_csv(os.path.join(loo_dir, 'loo_summary.csv')).set_index('variable')
    out = pd.DataFrame({'kind': loo['kind'], 'loo': loo['mean_abs'], 'loo_signed': loo['mean_signed']})
    out['perturbation'] = pert
    return out


def ranking_rows(x, y, label, measure, ks):
    rx = list(x.sort_values(ascending=False).index)
    ry = list(y.sort_values(ascending=False).index)
    rho, pval = spearmanr(x, y)
    rows = [(measure, label, 'n_variables', len(x)), (measure, label, 'spearman', rho),
            (measure, label, 'spearman_p', pval), (measure, label, 'weighted_tau', weightedtau(x.values, y.values)[0])]
    rows += [(measure, label, f'top{k}_shared', len(set(rx[:k]) & set(ry[:k])) / k) for k in ks if k <= len(x)]
    return rows


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    ks = [int(k) for k in a.top.split(',')]
    (na, ga, la), (nb, gb, lb) = a.a, a.b
    A, B = read_model(ga, la, a.split), read_model(gb, lb, a.split)
    common = A.index.intersection(B.index)
    for name, m in ((na, A), (nb, B)):
        only = m.index.difference(common)
        if len(only):
            print(f'{len(only)} variables only in {name}, left out: {", ".join(sorted(only)[:8])}'
                  + (' ...' if len(only) > 8 else ''))
    A, B = A.loc[common], B.loc[common]
    kinds = A['kind']
    if not (kinds == B['kind']).all():
        sys.exit('the two models disagree on which variables are covariates')

    measures = ['perturbation', 'loo']
    table = pd.DataFrame({'kind': kinds})
    rows = []
    for m in measures:
        ok = A[m].notna() & B[m].notna()
        table[f'{m}_{na}'], table[f'{m}_{nb}'] = A[m], B[m]
        table[f'{m}_rank_{na}'] = A[m].rank(ascending=False, method='min')
        table[f'{m}_rank_{nb}'] = B[m].rank(ascending=False, method='min')
        rows += ranking_rows(A.loc[ok, m], B.loc[ok, m], 'all', m, ks)
        td = ok & (kinds == 'time-dependent')
        rows += ranking_rows(A.loc[td, m], B.loc[td, m], 'time-dependent', m, ks)
        if a.top_only:
            n = a.top_only
            union = ok & A.index.isin(set(A.loc[ok, m].nlargest(n).index) | set(B.loc[ok, m].nlargest(n).index))
            rows += ranking_rows(A.loc[union, m], B.loc[union, m], f'top{n}_union', m,
                                 [k for k in ks if k <= n])

    # direction: time-dependent variables by LOO mean_signed
    table[f'loo_direction_{na}'] = np.sign(A['loo_signed'])
    table[f'loo_direction_{nb}'] = np.sign(B['loo_signed'])
    td = kinds == 'time-dependent'
    top = set(A.loc[td, 'loo'].nlargest(a.direction_top).index) | set(B.loc[td, 'loo'].nlargest(a.direction_top).index)
    directions = []
    for v in table.index[td]:
        sa, sb = table.at[v, f'loo_direction_{na}'], table.at[v, f'loo_direction_{nb}']
        directions.append({'variable': v, 'source': 'loo', f'direction_{na}': sa, f'direction_{nb}': sb,
                           f'loo_{na}': A.at[v, 'loo'], f'loo_{nb}': B.at[v, 'loo'], 'in_top': v in top,
                           'agree': (sa == sb) if sa != 0 and sb != 0 else np.nan})
    if a.ve_a and a.ve_b:
        va = pd.read_csv(a.ve_a).set_index('variable')
        vb = pd.read_csv(a.ve_b).set_index('variable')
        for v in va.index.intersection(vb.index):
            if v in table.index and kinds.get(v) == 'covariate':
                directions.append({'variable': v, 'source': 'value_effects', f'direction_{na}': va.at[v, 'direction'],
                                   f'direction_{nb}': vb.at[v, 'direction'], 'in_top': True,
                                   'agree': va.at[v, 'direction'] == vb.at[v, 'direction']})
    directions = pd.DataFrame(directions)
    sets = [('all', directions), (f'top{a.direction_top}', directions[directions['in_top']])]
    if a.top_only:
        n = a.top_only
        top_n = set(A.loc[td, 'loo'].nlargest(n).index) | set(B.loc[td, 'loo'].nlargest(n).index)
        directions[f'in_top{n}'] = directions['variable'].isin(top_n) & (directions['source'] == 'loo')
        sets.append((f'top{n}', directions[directions[f'in_top{n}']]))
    for label, sub in sets:
        decided = sub['agree'].dropna().astype(bool)  # numpy bools in an object column: sum() would be OR
        rows += [('direction', label, 'n_compared', len(decided)), ('direction', label, 'n_agree', int(decided.sum())),
                 ('direction', label, 'share_agree', decided.mean() if len(decided) else np.nan)]

    os.makedirs(a.output_dir)
    sort = f'{measures[0]}_rank_{na}'
    table.sort_values(sort).rename_axis('variable').to_csv(os.path.join(a.output_dir, 'importance_by_model.csv'))
    directions.to_csv(os.path.join(a.output_dir, 'direction_agreement.csv'), index=False)
    summary = pd.DataFrame(rows, columns=['measure', 'set', 'statistic', 'value'])
    summary.to_csv(os.path.join(a.output_dir, 'agreement_summary.csv'), index=False)
    with pd.option_context('display.width', 120):
        print(summary.pivot_table(index=['measure', 'set'], columns='statistic', values='value', sort=False)
              .round(3).to_string())


if __name__ == '__main__':
    main()
