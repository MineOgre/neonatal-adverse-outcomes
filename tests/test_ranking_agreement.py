"""Checks of analysis/ranking_agreement.py on made-up importance outputs.

    python tests/test_ranking_agreement.py <new_dir>

Writes, for five splits, the folders of the two models as analysis/ablation.py, analysis/loo_attribution.py
and baselines/importance.py write them (variable_ablation.csv with test and validation rows, loo_values.npz,
run_info.json) and an lr_coefficients_variables.csv, runs ranking_agreement.py and checks: (1) every
statistic equals the one computed directly from the made-up importances of each split (test rows only) and
from their means over the splits; (2) two splits with the same ranking agree perfectly; (3) with the same
top 10 and the rest in reverse order, Spearman is low and the weighted tau high; (4) the set 'nonzero_lr'
holds only the variables with a non-zero logistic regression coefficient.
"""
import itertools
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, weightedtau

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, '..', 'analysis', 'ranking_agreement.py')
LR, ST = 'Logistic regression', 'STraTS'
SPLITS = [1, 2, 3, 4, 5]

out = sys.argv[1]
if os.path.exists(out):
    sys.exit(f'{out} exists')
rng = np.random.RandomState(0)
time_dep = [f'v{i:02d}_lab' for i in range(26)]
covariates = [f'c{i}_demog' for i in range(4)]
variables = time_dep + covariates
n = len(variables)
steps = np.arange(n, 0, -1) / 100
# STraTS: the same ranking in every split; logistic regression: the same top 10 as STraTS, the other
# 20 in reverse order, plus noise that differs between the splits
st_base = pd.Series(steps, index=variables)
lr_base = pd.Series(steps, index=variables[:10] + variables[10:][::-1]).reindex(variables)
truth = {(ST, 'perturbation'): pd.DataFrame({s: st_base for s in SPLITS}),
         (ST, 'loo'): pd.DataFrame({s: st_base.rank() / 1000 for s in SPLITS}),
         (LR, 'perturbation'): pd.DataFrame({s: lr_base + rng.normal(0, 0.03, n) for s in SPLITS}),
         (LR, 'loo'): pd.DataFrame({s: (lr_base + rng.normal(0, 0.05, n)).abs() for s in SPLITS})}
zero_coef = time_dep[18:]  # no logistic regression coefficient in any split


def write_ablation(d, s, imp):
    os.makedirs(d, exist_ok=True)
    names = ['demo:' + v if v in covariates else v for v in imp.index]
    rows = []
    for split, base in (('test', 0.40), ('validation', 0.45)):
        noise = 0 if split == 'test' else rng.uniform(-0.2, 0.2, n)  # validation rows must not be used
        rows += [{'split': split, 'variable': '__baseline__', 'average_precision': base}]
        rows += [{'split': split, 'variable': v, 'average_precision': x}
                 for v, x in zip(names, base - imp.values + noise)]
        rows += [{'split': split, 'variable': 'source:lab', 'average_precision': base - 0.3},
                 {'split': split, 'variable': 'v00_lab + v01_lab', 'average_precision': base - 0.4}]
    pd.DataFrame(rows).to_csv(os.path.join(d, 'variable_ablation.csv'), index=False)
    with open(os.path.join(d, 'run_info.json'), 'w') as f:
        json.dump({'fold': s, 'run': 1}, f)


def write_loo(d, s, imp, n_children=40):
    os.makedirs(d, exist_ok=True)
    signs = rng.choice([-1.0, 1.0], size=(n_children, n))  # |delta| = importance for every child
    deltas = signs * imp.values
    td, cv = [variables.index(v) for v in time_dep], [variables.index(v) for v in covariates]
    np.savez(os.path.join(d, 'loo_values.npz'),
             per_variable=deltas[:, td], variable_values=rng.normal(size=(n_children, len(td))),
             variable_names=np.array(time_dep),
             per_demographic=deltas[:, cv], demographic_values=rng.normal(size=(n_children, len(cv))),
             demographic_names=np.array(covariates))
    with open(os.path.join(d, 'run_info.json'), 'w') as f:
        json.dump({'fold': s, 'run': 1}, f)


for s in SPLITS:
    write_ablation(os.path.join(out, 'strats_ablation', f'fold_{s}_run_1'), s, truth[(ST, 'perturbation')][s])
    write_loo(os.path.join(out, 'strats_loo', f'fold_{s}_run_1'), s, truth[(ST, 'loo')][s])
    write_ablation(os.path.join(out, 'lr_importance', f'fold_{s}'), s, truth[(LR, 'perturbation')][s])
    write_loo(os.path.join(out, 'lr_importance', f'fold_{s}'), s, truth[(LR, 'loo')][s])
coef = pd.DataFrame({'variable': variables, 'n_inputs': 1,
                     'folds_nonzero': [0 if v in zero_coef else 1 + i % 5 for i, v in enumerate(variables)]})
coef.to_csv(os.path.join(out, 'lr_coefficients_variables.csv'), index=False)


def ls(sub):
    return sorted(os.path.join(out, sub, d) for d in os.listdir(os.path.join(out, sub)))


res = os.path.join(out, 'ranking_agreement')
subprocess.run([sys.executable, SCRIPT, res, '--strats-ablation', *ls('strats_ablation'),
                '--lr-ablation', *ls('lr_importance'), '--strats-loo', *ls('strats_loo'),
                '--lr-loo', *ls('lr_importance'), '--lr-coefficients', os.path.join(out, 'lr_coefficients_variables.csv'),
                '--top', '5,20'], check=True)
pairs = pd.read_csv(os.path.join(res, 'ranking_agreement_pairs.csv'))
summary = pd.read_csv(os.path.join(res, 'ranking_agreement.csv'))


def expected(x, y, k):
    rx, ry = x.sort_values(ascending=False).index[:k], y.sort_values(ascending=False).index[:k]
    return spearmanr(x, y)[0], weightedtau(x.values, y.values)[0], len(set(rx) & set(ry))


def check(set_name, comparison, model, measure, pair, x, y):
    r = pairs[(pairs['set'] == set_name) & (pairs['comparison'] == comparison) & (pairs['model'] == model)
              & (pairs['measure'] == measure) & (pairs['pair'] == pair)]
    assert len(r) == 1, (set_name, comparison, model, measure, pair)
    r = r.iloc[0]
    rho, tau, top = expected(x, y, 20)
    assert r['n_variables'] == len(x), (r['n_variables'], len(x))
    assert abs(r['spearman'] - rho) < 1e-9 and abs(r['weighted_tau'] - tau) < 1e-9, (r.to_dict(), rho, tau)
    assert r['top20_shared'] == top, (r['top20_shared'], top)
    return r


# (1) and (4): every row against the made-up importances, over both sets
nonzero = [v for v in variables if v not in zero_coef]
for set_name, vs in (('all', variables), ('nonzero_lr', nonzero)):
    sub = {k: t.loc[vs] for k, t in truth.items()}
    for (model, measure), t in sub.items():
        for s1, s2 in itertools.combinations(SPLITS, 2):
            check(set_name, 'splits', model, measure, f'{s1}-{s2}', t[s1], t[s2])
    means = {k: t.mean(axis=1) for k, t in sub.items()}
    for measure in ('perturbation', 'loo'):
        check(set_name, 'models', f'{LR} vs {ST}', measure, 'means', means[(LR, measure)], means[(ST, measure)])
    for model in (LR, ST):
        check(set_name, 'methods', model, 'perturbation vs loo', 'means',
              means[(model, 'perturbation')], means[(model, 'loo')])
assert len(pairs) == 2 * (4 * 10 + 2 + 2), len(pairs)
assert set(summary.loc[summary['set'] == 'nonzero_lr', 'n_variables']) == {len(nonzero)}

# (2) the same ranking in every split
r = summary[(summary['set'] == 'all') & (summary['comparison'] == 'splits') & (summary['model'] == ST)
            & (summary['measure'] == 'perturbation')].iloc[0]
assert r['n_pairs'] == 10 and abs(r['spearman_min'] - 1) < 1e-12 and abs(r['weighted_tau_min'] - 1) < 1e-12
assert r['top20_shared_min'] == 20 and r['top5_shared'] == 5

# (3) the same top, the rest reversed: low Spearman, high weighted tau
r = pairs[(pairs['set'] == 'all') & (pairs['comparison'] == 'models') & (pairs['measure'] == 'perturbation')].iloc[0]
assert r['spearman'] < 0.5 and r['weighted_tau'] > r['spearman'] + 0.2, r.to_dict()
print(f"ok: Spearman {r['spearman']:.2f}, weighted tau {r['weighted_tau']:.2f} for the same top 10 and a reversed tail")
