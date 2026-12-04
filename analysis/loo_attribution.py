"""Leave-one-out (LOO) attribution of one trained run.

    python analysis/loo_attribution.py <run_dir> <data_dir> <new_output_dir>
        [--split test] [--n_samples -1] [--covariates-from <old_output_dir>]

For each child and variable: delta = logit with the child's full input -
logit without the variable (all its observations removed; a time-fixed
covariate is set to the training mean, i.e. 0 after standardisation, and a
categorical one (sex, delivery type; covariates.CATEGORICAL) to its most common
value among the training children, since the mean of the codes is no category;
its "not recorded" flag, if any, to 0).

--covariates-from <old_output_dir>: recompute only the covariates
and copy the time-dependent variables from an earlier output of the same run;
stops unless the same children are used and every non-categorical covariate gives
the same values as before (same model, same data).
A child without a variable gets delta 0 for it, so means over children
include those zeros (as in the paper's I_j).

Writes loo_values.npz:
  per_variable (children x time-dependent variables), per_demographic
  (children x covariates), children (numbers in the fold data, no
  identifiers), variable_names, demographic_names, and for colouring plots
  variable_values (the child's mean standardised value of each variable,
  NaN if absent) and demographic_values (standardised covariates);
and run_info.json (fold, run, model). Uses the data of the run's own fold.
"""
import argparse
import json
import os
import sys

import numpy as np

from ablation import Ablation
from common import TrainedRun
from covariates import CATEGORICAL, covariate_groups, most_common  # noqa: E402 (strats/, on the path through common)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir')
    p.add_argument('data_dir')
    p.add_argument('output_dir')
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--n_samples', type=int, default=None, help='children (default: all)')
    p.add_argument('--data_fold', type=int, default=None)
    p.add_argument('--covariates-from', dest='covariates_from', default=None,
                   help='earlier output of this run: recompute the covariates only, copy the rest')
    return p.parse_args()


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    run = TrainedRun(a.run_dir, a.data_dir, a.output_dir, log_name='log_loo.txt', data_fold=a.data_fold)
    d, log = run.data, run.args.logger
    split = list(d.splits[a.split])
    n = a.n_samples if a.n_samples is not None else -1
    children = split if n <= 0 or n >= len(split) else list(np.random.RandomState(0).choice(split, n, replace=False))
    log.write(f'LOO attribution for {len(children)} children of the {a.split} split')

    abl = Ablation.__new__(Ablation)  # reuse its input changes, without its baseline pass
    abl.run, abl.base_inputs = run, run.inputs()
    position = {c: k for k, c in enumerate(children)}

    def logits(subset, inputs=None):
        order, out = run.predict(subset, inputs, logits=True)
        result = np.empty(len(subset))
        where = {c: k for k, c in enumerate(subset)}
        result[[where[c] for c in order]] = out
        return result

    base = logits(children)
    groups = covariate_groups(d.static_varis)  # a covariate is removed with its "not recorded" flag
    V, D = len(run.ind_to_var), len(groups)
    per_var = np.zeros((len(children), V))
    var_values = np.full((len(children), V), np.nan)
    chosen = set(children)
    old = None
    if a.covariates_from:
        old = np.load(os.path.join(a.covariates_from, 'loo_values.npz'), allow_pickle=True)
        if list(old['children']) != list(children) or \
                list(old['variable_names']) != [run.ind_to_var[v] for v in range(V)]:
            sys.exit(f'{a.covariates_from}: other children or variables than this run; nothing written')
        per_var, var_values = old['per_variable'], old['variable_values']
        log.write(f'time-dependent variables copied from {a.covariates_from}')
    for v in range(V if old is None else 0):
        inputs, changed = abl.removed([v])
        hit = [c for c in children if c in changed]
        if hit:
            rows = [position[c] for c in hit]
            per_var[rows, v] = base[rows] - logits(hit, inputs)
            var_values[rows, v] = [d.values[c][d.varis[c] == v].mean() for c in hit]
    per_demo = np.zeros((len(children), D))
    train = list(d.splits['train'])
    for j, (name, columns) in enumerate(groups):
        demo = abl.base_inputs.demo.copy()
        demo[np.ix_(list(chosen), columns)] = 0.0
        if name in CATEGORICAL:
            value = most_common(abl.base_inputs.demo[train, columns[0]])
            demo[list(chosen), columns[0]] = value
            log.write(f'{name}: removed = most common training value {value:.4f} (standardised)')
        inputs = type(abl.base_inputs)(values=abl.base_inputs.values, times=abl.base_inputs.times,
                                       varis=abl.base_inputs.varis, demo=demo)
        per_demo[:, j] = base - logits(children, inputs)
    if old is not None:
        same = [j for j, (name, _) in enumerate(groups) if name not in CATEGORICAL]
        if list(old['demographic_names']) != [name for name, _ in groups] or \
                not np.allclose(per_demo[:, same], old['per_demographic'][:, same], atol=1e-4):
            sys.exit('the non-categorical covariates differ from the earlier output (other model or data?); '
                     'nothing written')
        log.write(f'check passed: {len(same)} non-categorical covariates as before')

    np.savez_compressed(
        os.path.join(a.output_dir, 'loo_values.npz'), per_variable=per_var, per_demographic=per_demo,
        children=np.array(children, dtype=np.int64),
        variable_names=np.array([run.ind_to_var[v] for v in range(V)], dtype=object),
        demographic_names=np.array([name for name, _ in groups], dtype=object),
        variable_values=var_values, demographic_values=d.demo[np.ix_(children, [c[0] for _, c in groups])])
    with open(os.path.join(a.output_dir, 'run_info.json'), 'w') as f:
        json.dump({'run_dir': os.path.abspath(a.run_dir), 'fold': run.trained_fold, 'data_fold': run.args.fold,
                   'run': run.args.run, 'model_type': run.args.model_type, 'split': a.split}, f, indent=1)
    log.write(f'Saved LOO values for {len(children)} children, {V} variables, {D} covariates')


if __name__ == '__main__':
    main()
