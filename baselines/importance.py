"""Variable importance of the baseline models (logistic regression, random forest), with
the same measures and output files as the STraTS analyses, so that global_effects.py,
loo_report.py and value_effects_report.py run on them unchanged.

    python baselines/importance.py <retrain_dir> <imputed_dir> <new_output_dir> --model {lr,rf}
        [--folds 1 2 3 4 5] [--variables "a,b,..."] [--repeats 5] [--jobs 4]

<retrain_dir>: output of retrain.py (the JSON of each fold says the parameters, the
imputation and which seed was kept; the fitted model is read from ..._model.joblib
when it exists, otherwise the model is fitted again the same way). <imputed_dir>:
make_features.py output. Before anything else the test AUPRC of the model must equal
the one retrain.py recorded; otherwise the script stops.

"Without a variable" is what a child with no record of it gets in the features: 0 for
diagnoses, medications, ward stays and qualitative labs, the training mean or median
for other labs and growth (make_features.py), read from the training children who
have no record. The record masks of make_features.py say who has a record.

Per fold, into <new_output_dir>/fold_<k>/:
  variable_ablation.csv  as analysis/ablation.py: '__baseline__', then each
      time-dependent variable set to "without" for every child, the phenobarbital
      group, each covariate permuted across the split's children (--repeats times,
      with its "not recorded" flag), each source (all its variables) set to
      "without", and all covariates permuted together ('source:demog', one order of
      the children for all, --repeats times); validation and test.
      --covariates-source-only: only '__baseline__' and 'source:demog' (no LOO or
      value effects). children_changed counts validation and test
      children (STraTS: all children of the fold). --group "a,b,..." (repeatable)
      replaces the phenobarbital group, as analysis/ablation.py --group.
  loo_values.npz  as analysis/loo_attribution.py, test children: delta = logit with
      the child's features - logit without the variable (0 for a child without it);
      a covariate (with its flag) is set to the training mean (0 after
      standardisation), a categorical one (covariates.CATEGORICAL) to its most
      common training value, as for STraTS. variable_values = the child's standardised
      feature (NaN without a record). children = positions in the fold's test split
      (no identifiers).
  value_effects_test_<var>.csv / presence_effect_test_<var>_<fold>.csv  as
      analysis/value_effects.py, for --variables (e.g. the STraTS shortlist,
      "$(cat shortlist_test.txt)"): presence variables (_mom, _ward, _diagnosis, and a
      time-dependent variable whose recorded values are all the same, e.g. a qualitative
      lab with only negative results, whose value without a record is 0)
      with vs without; others set to each grid value for the children with a record
      (childmed: a non-zero dose; covariates: every child). Grid: quantiles of the
      recorded values of the fold's children, or each category (<= 20 distinct
      integer values; covariates: <= 20 values). Unlike STraTS, a time-dependent
      variable is one summary value per child (STraTS sets every record).
  run_info.json  fold, run 1, model, split.

For logistic regression the LOO delta equals the coefficient times the change in the
feature (checked by the test), and the per-child slope has the coefficient's sign for
every child, so the value-effect consistency is 100% by construction.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'strats'))
from covariates import CATEGORICAL, covariate_groups, covariate_of_flag, flag_name, most_common  # noqa: E402
from retrain import SEED, build, load  # noqa: E402

MODELS = {'lr': 'Logistic Regression', 'rf': 'Random Forest'}
SPLITS = ('val', 'test')
PHENOBARBITAL = ['N03AA02_childmed', 'S -Fenob_lab']  # as analysis/ablation.py
PRESENCE_SUFFIXES = ('_mom', '_ward', '_diagnosis')  # as value_effects.py
COVARIATE_SUFFIX = '_demog'
QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)
EPS = 1e-6
TOL = 1e-3  # raw 0/1 flags and zero doses, back from float32 standardised values


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('retrain_dir')
    p.add_argument('imputed_dir')
    p.add_argument('output_dir')
    p.add_argument('--model', required=True, choices=sorted(MODELS))
    p.add_argument('--folds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    p.add_argument('--variables', default='', help='comma-separated, for the value effects (default: none)')
    p.add_argument('--repeats', type=int, default=5, help='permutations per covariate')
    p.add_argument('--loo-covariates-from', dest='loo_covariates_from', default=None,
                   help='earlier output dir (fold_<k>/loo_values.npz): recompute only the LOO of the covariates, '
                        'copy the time-dependent variables; no ablation or value effects')
    p.add_argument('--covariates-source-only', dest='covariates_source_only', action='store_true',
                   help='only the baseline and all time-fixed covariates permuted together (source:demog); '
                   'no LOO or value effects (for Fig 3A)')
    p.add_argument('--group', action='append', default=None,
                   help='comma-separated variables removed together (default: the phenobarbital group); '
                   'repeat for several groups')
    p.add_argument('--jobs', type=int, default=4, help='random forest: threads (results do not change)')
    return p.parse_args()


def metrics(labels, probs):
    """As analysis/common.py."""
    precision, recall, _ = precision_recall_curve(labels, probs)
    return {'auroc': roc_auc_score(labels, probs), 'auprc': auc(recall, precision),
            'average_precision': average_precision_score(labels, probs),
            'minrp': np.minimum(precision, recall).max()}


class Fold:
    def __init__(self, a, fold):
        self.a, self.fold, self.model_name = a, fold, MODELS[a.model]
        tag = self.model_name.replace(' ', '')
        found = [p for p in glob.glob(os.path.join(a.retrain_dir, f'90_days_{fold}_{tag}_*.json'))]
        if len(found) != 1:
            sys.exit(f'fold {fold}: expected one {tag} result in {a.retrain_dir}, found {found}')
        with open(found[0]) as f:
            self.result = json.load(f)
        method = self.result['imputation_method']
        X, y, _ = load(a.imputed_dir, f'90_days_{fold}', method)
        self.X = {s: X[s].reset_index(drop=True) for s in X}
        self.y = {s: np.asarray(y[s]).astype(int) for s in y}
        self.columns = list(self.X['train'].columns)
        self.covariates = [c for c in self.columns if c.endswith(COVARIATE_SUFFIX)]
        self.variables = [c for c in self.columns if c not in self.covariates]
        self.masks = self.read_masks(method)
        handlers = joblib.load(os.path.join(a.imputed_dir, f'imputation_handlers_90_days_{fold}.joblib'))[method]
        self.scale = pd.Series(handlers['scaler'].scale_, index=self.columns)
        self.mean = pd.Series(handlers['scaler'].mean_, index=self.columns)
        self.fill = pd.Series(handlers['imputer'].statistics_, index=self.columns)
        self.absent = self.absent_values()
        self.model = self.fitted(found[0])
        self.check()

    def read_masks(self, method):
        path = os.path.join(self.a.imputed_dir, f'imputed_data_90_days_{self.fold}_{method}.h5')
        with pd.HDFStore(path, mode='r') as store:
            out = {}
            for s in ('train', 'val', 'test'):
                m, x = store[f'masks_{s}'], store[f'X_{s}']
                if m['henkilotunnus'].tolist() != x['henkilotunnus'].tolist():
                    sys.exit(f'fold {self.fold} {s}: masks and features are not in the same order')
                m = m.drop(columns='henkilotunnus').reset_index(drop=True)
                m.columns = [c[len('mask_'):] for c in m.columns]
                out[s] = m.reindex(columns=self.columns).fillna(0).astype(bool)
        return out

    def absent_values(self):
        """Standardised feature value of a child without a record of each time-dependent variable."""
        out = {}
        for c in self.variables:
            values = self.X['train'].loc[~self.masks['train'][c], c].values
            if len(values):
                if np.ptp(values) > 1e-4:
                    sys.exit(f'fold {self.fold}: children without {c} do not all get the same value')
                out[c] = float(np.median(values))
            else:  # every training child has it: the imputer's value
                out[c] = float((self.fill[c] - self.mean[c]) / self.scale[c])
        return pd.Series(out)

    def fitted(self, json_path):
        path = json_path.replace('.json', '_model.joblib')
        if os.path.exists(path):
            model = joblib.load(path)
            self.source = 'saved'
        else:
            r = self.result
            seed = SEED + int(r['selected_run_idx']) if r.get('n_runs', 1) > 1 else None
            model = build(self.model_name, r['best_params'], seed)
            if self.a.model == 'rf':
                model.set_params(n_jobs=self.a.jobs)
            model.fit(self.X['train'], self.y['train'])
            self.source = 'refitted'
        if self.a.model == 'rf':
            model.set_params(n_jobs=self.a.jobs)
        return model

    def check(self):
        got = metrics(self.y['test'], self.predict(self.X['test'])[0])['auprc']
        want = self.result['test_metrics']['auprc']
        if abs(got - want) > 1e-6:
            sys.exit(f'fold {self.fold}: {self.source} model gives test AUPRC {got:.6f}, retrain.py recorded '
                     f'{want:.6f}; stopping')
        print(f'fold {self.fold}: {self.model_name} ({self.source}), test AUPRC {got:.4f} as recorded')

    def predict(self, X):
        """(probabilities, logits)."""
        if self.a.model == 'lr':
            # probabilities as retrain.py has them (predict_proba): a solver that keeps float32 features
            # (saga) gives float32 probabilities, which 1 / (1 + exp(-logit)) in float64 does not
            # reproduce exactly (the check then fails in the 6th decimal)
            p = self.model.predict_proba(X)[:, 1].astype(np.float64)
            return p, self.model.decision_function(X).astype(np.float64)
        p = self.model.predict_proba(X)[:, 1].astype(np.float64)
        q = np.clip(p, EPS, 1 - EPS)
        return p, np.log(q / (1 - q))

    def without(self, split, columns):
        """Features of the split with columns set to "without", and the rows that changed."""
        X = self.X[split].copy()
        changed = np.zeros(len(X), dtype=bool)
        for c in columns:
            hit = ~np.isclose(X[c].values, self.absent[c])
            X.loc[hit, c] = np.float32(self.absent[c])
            changed |= hit
        return X, changed

    def changed_predictions(self, split, X, changed, base):
        probs, logits = base[0].copy(), base[1].copy()
        if changed.any():
            probs[changed], logits[changed] = self.predict(X.loc[changed])
        return probs, logits


def ablation(f, out):
    base = {s: f.predict(f.X[s]) for s in SPLITS}
    rows, loo = [], {}

    def record(label, trial, seed, result, changed):
        for s in SPLITS:
            m = metrics(f.y[s], result[s][0])
            rows.append([label, trial, seed, s, m['auroc'], m['auprc'], m['minrp'], m['average_precision'], changed])

    def removed(columns):
        result, n = {}, 0
        for s in SPLITS:
            X, changed = f.without(s, columns)
            result[s] = f.changed_predictions(s, X, changed, base[s])
            n += int(changed.sum())
        return result, n

    record('__baseline__', 0, 0, base, 0)

    def covariates_source():  # all covariates and their flags with one order of the children
        for r in range(1, f.a.repeats + 1):
            result = {}
            for k, s in enumerate(SPLITS):
                X = f.X[s].copy()
                order = np.random.RandomState(seed=[r, 0, k]).permutation(len(X))
                for c in f.covariates:
                    X[c] = X[c].values[order]
                result[s] = f.predict(X)
            record('source:demog', r, r, result, sum(len(f.X[s]) for s in SPLITS))

    def write():
        pd.DataFrame(rows, columns=['variable', 'trial', 'seed', 'split', 'auroc', 'auprc', 'minrp',
                                    'average_precision', 'children_changed']) \
            .to_csv(os.path.join(out, 'variable_ablation.csv'), index=False)

    if f.a.covariates_source_only:
        covariates_source()
        write()
        return base, None
    for c in f.variables:
        result, n = removed([c])
        loo[c] = base['test'][1] - result['test'][1]
        record(c, 1, 1, result, n)
    for group in f.a.group or [','.join(PHENOBARBITAL)]:
        names = [s.strip() for s in group.split(',') if s.strip()]
        missing = [c for c in names if c not in f.variables]
        if missing:
            print(f'fold {f.fold}: group {group} skipped, not in the features: {missing}')
            continue
        label = ' + '.join(names)
        result, n = removed(names)
        record(label, 1, 1, result, n)
    for name, idx in covariate_groups(f.covariates):
        columns = [f.covariates[j] for j in idx]
        for r in range(1, f.a.repeats + 1):
            result = {}
            for k, s in enumerate(SPLITS):
                X = f.X[s].copy()
                order = np.random.RandomState(seed=[r, idx[0], k]).permutation(len(X))
                for c in columns:  # one order for all, so a covariate keeps its flag
                    X[c] = X[c].values[order]
                result[s] = f.predict(X)
            record(f'demo:{name}', r, r, result, sum(len(f.X[s]) for s in SPLITS))
    by_source = {}
    for c in f.variables:
        by_source.setdefault(c.rsplit('_', 1)[-1], []).append(c)
    for source, columns in sorted(by_source.items()):
        result, n = removed(columns)
        record(f'source:{source}', 1, 1, result, n)
    covariates_source()
    write()
    return base, loo


def loo_values(f, out, base, loo):
    X, test_masks = f.X['test'], f.masks['test']
    groups = covariate_groups(f.covariates)
    per_demo = np.zeros((len(X), len(groups)))
    for j, (name, idx) in enumerate(groups):
        Xd = X.copy()
        for k in idx:
            Xd[f.covariates[k]] = np.float32(0.0)
        if name in CATEGORICAL:  # most common training value, not the mean
            Xd[f.covariates[idx[0]]] = np.float32(most_common(f.X['train'][f.covariates[idx[0]]].values))
        per_demo[:, j] = base['test'][1] - f.predict(Xd)[1]
    np.savez_compressed(
        os.path.join(out, 'loo_values.npz'),
        per_variable=np.column_stack([loo[c] for c in f.variables]), per_demographic=per_demo,
        children=np.arange(len(X), dtype=np.int64),
        variable_names=np.array(f.variables, dtype=object),
        demographic_names=np.array([name for name, _ in groups], dtype=object),
        variable_values=np.column_stack([np.where(test_masks[c], X[c].values, np.nan) for c in f.variables]),
        demographic_values=X[[f.covariates[idx[0]] for _, idx in groups]].values.astype(np.float64))


def loo_covariates_only(f, out, old_dir):
    """LOO with the covariates recomputed and the time-dependent variables copied from old_dir; stops
    unless the variables match and every non-categorical covariate gives the same values as before."""
    old = np.load(os.path.join(old_dir, 'loo_values.npz'), allow_pickle=True)
    if list(old['variable_names']) != f.variables or len(old['children']) != len(f.X['test']):
        sys.exit(f'{old_dir}: other variables or children than fold {f.fold}; stopped')
    base = {'test': f.predict(f.X['test'])}
    loo_values(f, out, base, dict(zip(f.variables, old['per_variable'].T)))
    new = np.load(os.path.join(out, 'loo_values.npz'), allow_pickle=True)
    groups = covariate_groups(f.covariates)
    same = [j for j, (name, _) in enumerate(groups) if name not in CATEGORICAL]
    if list(old['demographic_names']) != list(new['demographic_names']) or \
            not np.allclose(new['per_demographic'][:, same], old['per_demographic'][:, same], atol=1e-5):
        os.remove(os.path.join(out, 'loo_values.npz'))
        sys.exit(f'fold {f.fold}: the non-categorical covariates differ from {old_dir}; stopped')
    shutil.copy(os.path.join(old_dir, 'run_info.json'), os.path.join(out, 'run_info.json'))
    print(f'fold {f.fold}: covariate LOO recomputed ({len(same)} unchanged as before, '
          f'{len(groups) - len(same)} categorical) -> {out}')


def raw(f, c, values):
    return values * f.scale[c] + f.mean[c]


def recorded(f, c):
    """Rows (all splits, train first) whose value of c is a recorded one, and their values."""
    flag = flag_name(c) if c.endswith(COVARIATE_SUFFIX) else None
    parts = []
    for s in ('train', 'val', 'test'):
        x = f.X[s][c].values.astype(np.float64)
        has = f.masks[s][c].values
        if flag in f.columns:
            has = has & np.isclose(raw(f, flag, f.X[s][flag].values), 0.0, atol=TOL)
        if c.endswith('_childmed'):
            has = has & ~np.isclose(raw(f, c, x), 0.0, atol=TOL)
        parts.append(x[has])
    return np.concatenate(parts)


def presence_effect(f, out, var, children, logit_base):
    """With vs without the variable, for the test children who have it."""
    Xw, _ = f.without('test', [var])
    ablated = f.predict(Xw.iloc[children])[1]
    pd.DataFrame({'ts_id': children, 'baseline_logit': logit_base[children], 'ablated_logit': ablated,
                  'delta_logit': ablated - logit_base[children]}) \
        .to_csv(os.path.join(out, f"presence_effect_test_{var.replace('/', '_')}_{f.fold}.csv"), index=False,
                float_format='%.6f')


def value_effects(f, out, names):
    X, logit_base = f.X['test'], f.predict(f.X['test'])[1]
    for var in names:
        if var not in f.columns:
            print(f'fold {f.fold}: {var} is not a feature, skipped')
            continue
        safe = var.replace('/', '_')
        covariate = var in f.covariates
        has = np.ones(len(X), dtype=bool) if covariate else f.masks['test'][var].values.copy()
        if var.endswith('_childmed'):
            has &= ~np.isclose(raw(f, var, X[var].values.astype(np.float64)), 0.0, atol=TOL)
        children = np.flatnonzero(has)
        if not len(children):
            print(f'fold {f.fold}: no test child has {var}, skipped')
            continue
        if not covariate and var.endswith(PRESENCE_SUFFIXES):
            presence_effect(f, out, var, children, logit_base)
            continue
        observed = recorded(f, var)
        raw_values = np.round(raw(f, var, observed), 6)
        if var == 'gender_code_demog':
            raw_values = np.where(raw_values == 3, 2, raw_values)  # as value_effects.py
        unique = np.unique(raw_values)
        if len(unique) <= 1:
            if covariate:
                print(f'fold {f.fold}: {var} has one value only, skipped')
            else:  # e.g. a qualitative lab with only negative results: "without" (0) is its other value
                print(f'fold {f.fold}: {var} has one value only, analysed as a presence variable')
                presence_effect(f, out, var, children, logit_base)
            continue
        integers = np.allclose(unique, np.round(unique), rtol=1e-5)
        if len(unique) <= 20 and (covariate or integers):
            grid = (unique - f.mean[var]) / f.scale[var]
            labels = [f'logit@cat_{int(round(v)) if np.isclose(v, round(v)) else f"{v:.6g}"}' for v in unique]
        else:
            grid = np.quantile(observed, QUANTILES)
            labels = [f'logit@q{int(q * 100)}' for q in QUANTILES]
        flag = flag_name(var) if covariate else None
        table = np.zeros((len(children), len(grid)))
        for j, g in enumerate(grid):
            Xg = X.iloc[children].copy()
            Xg[var] = np.float32(g)
            if flag in f.columns:  # a value set here counts as recorded
                Xg[flag] = np.float32((0.0 - f.mean[flag]) / f.scale[flag])
            table[:, j] = f.predict(Xg)[1]
        slope, intercept = np.polyfit(grid, table.T, 1)
        flat = np.isclose(table, table[:, :1]).all(axis=1)
        slope[flat], intercept[flat] = 0.0, table[flat, 0]
        df = pd.DataFrame(table, columns=labels)
        df.insert(0, 'intercept_logit', intercept)
        df.insert(0, 'slope_logit_per_unit', slope)
        df.insert(0, 'ts_id', children)
        df.to_csv(os.path.join(out, f'value_effects_test_{safe}.csv'), index=False)


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    names = [v.strip().replace('demo:', '', 1) for v in a.variables.split(',') if v.strip()]
    names = [v for v in names if not covariate_of_flag(v)]
    for fold in a.folds:
        f = Fold(a, fold)
        out = os.path.join(a.output_dir, f'fold_{fold}')
        os.makedirs(out)
        if a.loo_covariates_from:
            loo_covariates_only(f, out, os.path.join(a.loo_covariates_from, f'fold_{fold}'))
            continue
        base, loo = ablation(f, out)
        if not a.covariates_source_only:
            loo_values(f, out, base, loo)
            value_effects(f, out, names)
        with open(os.path.join(out, 'run_info.json'), 'w') as fh:
            json.dump({'fold': fold, 'data_fold': fold, 'run': '1', 'model_type': f.model_name, 'split': 'test',
                       'model_source': f.source, 'retrain_json': os.path.abspath(
                           glob.glob(os.path.join(a.retrain_dir, f'90_days_{fold}_{f.model_name.replace(" ", "")}_*.json'))[0])},
                      fh, indent=1)
        print(f'fold {fold}: {len(f.variables)} variables, {len(f.covariates)} covariate columns, '
              f'{len(names)} value-effect variables -> {out}')


if __name__ == '__main__':
    main()
