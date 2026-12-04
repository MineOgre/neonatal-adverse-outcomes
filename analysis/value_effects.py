"""Value-dependent effects of selected variables for one trained run.

    python analysis/value_effects.py <run_dir> <data_dir> <new_output_dir> --variables "a,b,..."
        [--split test] [--quantiles 0.1,0.3,0.5,0.7,0.9] [--presence_suffixes _mom,_ward,_diagnosis]
        [--n_samples -1]

For each child of the split who has the variable (every child for a
time-fixed covariate), the model output is computed with the variable changed:

  presence variables (name ends with a --presence_suffixes entry): all the
    child's observations of the variable are removed (run with absence records:
    replaced by its absence record, as in ablation.py; only children with real
    records are analysed). Writes
    presence_effect_<split>_<var>_<fold>.csv: baseline_logit, ablated_logit and
    delta_logit = ablated - baseline (the report flips this to
    present - absent). A time-dependent variable whose recorded values are all
    the same (e.g. a qualitative test with only negative results; its other
    value is the absence record, 0) is analysed in the same way.
  other variables: every observation (or the covariate) is set to each grid
    value in turn: quantiles of all observed values of the variable in the
    fold, or, for a categorical variable (<= 20 distinct raw values, integers
    for time-dependent ones), each category. Writes
    value_effects_<split>_<var>.csv: logit at each grid value and the
    least-squares slope over the grid (per standardised unit).

ts_id is the child's number in the fold data. For _childmed variables,
children whose doses are all zero (on the raw scale) are not analysed.
"""
import argparse
import os
import sys

import numpy as np

from common import TrainedRun
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'strats'))
from covariates import flag_name  # noqa: E402
from data import read_fold  # noqa: E402
from ablation import Ablation  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir')
    p.add_argument('data_dir')
    p.add_argument('output_dir')
    p.add_argument('--variables', required=True)
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--quantiles', default='0.1,0.3,0.5,0.7,0.9')
    p.add_argument('--presence_suffixes', default='_mom,_ward,_diagnosis')
    p.add_argument('--n_samples', type=int, default=None, help='children per variable (default: all)')
    return p.parse_args()


def to_logit(prob, eps=1e-6):
    p = np.clip(prob, eps, 1 - eps)
    return np.log(p / (1 - p))


def cat_label(v):
    return str(int(np.round(v))) if np.isfinite(v) and np.isclose(v, np.round(v), rtol=1e-5) else f'{v:.6g}'


class SkipVariable(Exception):
    """A variable that cannot be analysed (logged and skipped)."""


class OneValue(SkipVariable):
    """All recorded values of the variable are the same: no grid of values."""


class Effects:
    def __init__(self, run, a):
        self.run, self.a = run, a
        self.d = run.data
        self.raw = read_fold(a.data_dir, run.args.dataset, run.args.fold)[0]
        self.logger = run.args.logger

    def zero_value(self, var):
        """Standardised value of a raw 0 (what 'no dose' looks like in the inputs)."""
        mean, std = self.d.ts_means_stds.loc[var, ['mean', 'std']].astype(float)
        return (0.0 - mean) / std if std != 0 and np.isfinite(std) else 0.0

    def logits(self, children, inputs=None):
        """Model logits for children, in the order given."""
        order, probs = self.run.predict(children, inputs)
        position = {c: k for k, c in enumerate(order)}
        return to_logit(probs.astype(np.float64)[[position[c] for c in children]])

    def has(self, i, vidx):
        """Child i has real records of the variable (an absence record does not count)."""
        d = self.d
        return d.has_records(i, vidx) if hasattr(d, 'has_records') else bool((d.varis[i] == vidx).any())

    def children_with(self, var, vidx, demographic):
        d, a = self.d, self.a
        candidates = list(d.splits[a.split])
        if demographic:
            chosen = candidates
        elif var.endswith('_childmed'):
            z = self.zero_value(var)
            chosen = [i for i in candidates if self.has(i, vidx)
                      and (d.values[i][d.varis[i] == vidx] != z).any()]
        else:
            chosen = [i for i in candidates if self.has(i, vidx)]
        if not chosen:
            raise SkipVariable(f'No children in {a.split} have {var}')
        n = a.n_samples if a.n_samples is not None else -1
        if 0 < n < len(chosen):
            rng = np.random.RandomState(int(self.run.args.seed))
            chosen = list(rng.choice(chosen, size=n, replace=False))
        return chosen

    def presence(self, var, vidx):
        d = self.d
        children = self.children_with(var, vidx, False)
        children = [i for i in children if (d.varis[i] != vidx).sum() > 0]  # something must remain
        # removed as in ablation.py: with absence records, set to "never recorded" (its absence record)
        abl = Ablation.__new__(Ablation)
        abl.run, abl.base_inputs = self.run, self.run.inputs()
        removed, _ = abl.removed([vidx])
        b, r = self.logits(children), self.logits(children, removed)
        path = os.path.join(self.a.output_dir, f"presence_effect_{self.a.split}_{var.replace('/', '_')}_{self.run.args.fold}.csv")
        with open(path, 'w') as f:
            f.write('ts_id,baseline_logit,ablated_logit,delta_logit\n')
            for c, x, y, dl in zip(children, b, r, r - b):
                f.write(f'{c},{x:.6f},{y:.6f},{dl:.6f}\n')
        self.logger.write(f'{var}: presence, n={len(children)}, median delta_logit (ablated-baseline) '
                          f'{np.median(r - b):.4f}')

    def flag_index(self, var):
        """Column of the covariate's "not recorded" flag, or None."""
        return self.d.static_var_to_ind.get(flag_name(var)) if var.endswith('_demog') else None

    def recorded(self, flag):
        """Standardised value of the flag for a recorded covariate (flag 0)."""
        return (0.0 - self.d.static_means[flag]) / self.d.static_stds[flag]

    def grid(self, var, vidx, demographic):
        """(standardised grid, raw grid or None, column labels)."""
        d, a = self.d, self.a
        if demographic:
            observed = d.demo[:, vidx]
            flag = self.flag_index(var)
            if flag is not None:  # filled values are not observations
                observed = observed[d.demo[:, flag] == self.recorded(flag)]
            observed = observed[np.isfinite(observed)]
        else:
            z = self.zero_value(var)
            parts = []
            for i in range(len(d.values)):
                if not self.has(i, vidx):  # an absence record is not an observed value
                    continue
                vals = d.values[i][d.varis[i] == vidx]
                if var.endswith('_childmed'):
                    vals = vals[vals != z]
                if vals.size:
                    parts.append(vals)
            observed = np.concatenate(parts) if parts else np.array([0.0])
        raw = self.raw.loc[self.raw.variable == var, 'value'].values
        if var.endswith('_childmed'):
            raw = raw[raw != 0]
        raw_unique = np.unique(raw) if raw.size else None
        if raw_unique is None:
            if demographic:
                raw_unique = np.unique(observed) * d.static_stds[vidx] + d.static_means[vidx]
            else:
                mean, std = d.ts_means_stds.loc[var, ['mean', 'std']].astype(float)
                raw_unique = np.unique(observed) * std + mean if std != 0 else np.unique(observed)
        n_unique = len(raw_unique)
        if n_unique <= 1:
            raise OneValue(f'{var} has one value only; use it as a presence variable')
        integers = np.allclose(raw_unique, np.round(raw_unique), rtol=1e-5)
        categorical = n_unique <= 20 and (demographic or integers)
        if categorical:
            raw_grid = np.sort(raw_unique).astype(float)
            if demographic:
                mean, std = float(d.static_means[vidx]), float(d.static_stds[vidx])
            else:
                mean, std = d.ts_means_stds.loc[var, ['mean', 'std']].astype(float)
            grid = (raw_grid - mean) / std if std != 0 else raw_grid
            return grid, raw_grid, [f'logit@cat_{cat_label(v)}' for v in raw_grid]
        q = [float(x) for x in a.quantiles.split(',') if x.strip()]
        grid = np.quantile(observed, q).astype(float)
        if grid.max() - grid.min() < 1e-9:  # all quantiles equal: probe around the value
            grid = np.clip(grid[0] + np.array([-1.0, -0.5, 0.0, 0.5, 1.0]), -5.0, 5.0)
        return grid, None, [f'logit@q{int(x * 100)}' for x in q]

    def dose(self, var, vidx, demographic):
        d = self.d
        children = self.children_with(var, vidx, demographic)
        grid, raw_grid, labels = self.grid(var, vidx, demographic)
        z = None if demographic else self.zero_value(var)
        base = self.run.inputs()
        table = np.zeros((len(children), len(grid)), dtype=np.float64)
        for j, v in enumerate(grid):
            if demographic:
                demo = base.demo.copy()
                demo[children, vidx] = float(v)
                flag = self.flag_index(var)
                if flag is not None:  # a value set here counts as recorded
                    demo[children, flag] = self.recorded(flag)
                inputs = type(base)(values=base.values, times=base.times, varis=base.varis, demo=demo)
            else:
                values = list(base.values)
                for i in children:
                    vals = values[i].copy()
                    hit = d.varis[i] == vidx
                    if var.endswith('_childmed'):
                        hit &= vals != z
                    vals[hit] = float(v)
                    values[i] = vals
                inputs = type(base)(values=values, times=base.times, varis=base.varis, demo=base.demo)
            table[:, j] = self.logits(children, inputs).reshape(-1)
        slopes, intercepts = [], []
        for row in table:
            m, b = (0.0, float(row[0])) if np.allclose(row, row[0]) else np.polyfit(grid, row, 1)
            slopes.append(m)
            intercepts.append(b)
        path = os.path.join(self.a.output_dir, f"value_effects_{self.a.split}_{var.replace('/', '_')}.csv")
        with open(path, 'w') as f:
            f.write(','.join(['ts_id', 'slope_logit_per_unit', 'intercept_logit'] + labels) + '\n')
            for c, m, b, row in zip(children, slopes, intercepts, table):
                f.write(','.join(str(x) for x in [c, float(m), float(b)] + [float(x) for x in row]) + '\n')
        self.logger.write(f'{var}: {"categories " + str(raw_grid.tolist()) if raw_grid is not None else "quantiles"}'
                          f', n={len(children)}, median slope {np.median(slopes):.4f}')


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    run = TrainedRun(a.run_dir, a.data_dir, a.output_dir, log_name='log_value_effects.txt')
    effects = Effects(run, a)
    suffixes = tuple(s.strip() for s in a.presence_suffixes.split(',') if s.strip())
    for var in [v.strip() for v in a.variables.split(',') if v.strip()]:
        name = var.replace('demo:', '', 1)
        try:
            if name in run.data.var_to_ind:
                vidx = int(run.data.var_to_ind[name])
                if name.lower().endswith(suffixes):
                    effects.presence(name, vidx)
                else:
                    try:
                        effects.dose(name, vidx, False)
                    except OneValue as e:
                        run.args.logger.write(f'{name}: {e}; analysed as a presence variable')
                        effects.presence(name, vidx)
            elif name in run.data.static_var_to_ind:
                effects.dose(name, int(run.data.static_var_to_ind[name]), True)
            else:
                raise SkipVariable(f'{name} is not in the data')
        except SkipVariable as e:
            run.args.logger.write(f'[SKIP] {var}: {e}')


if __name__ == '__main__':
    main()
