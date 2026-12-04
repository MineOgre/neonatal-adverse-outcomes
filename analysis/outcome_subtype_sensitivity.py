"""Leave-one-outcome-out and subtype-specific re-scoring of the saved test predictions.

    python analysis/outcome_subtype_sensitivity.py <new_output_dir> --subtypes first_outcome_subtype.csv \
        --model "STraTS=preds/*/predictions.csv" --model "Random Forest=..." [...] \
        [--group "visual+hearing=visual,hearing"] [--subgroups subgroups.csv] [--n_bootstrap 1000] [--seed 42]
        [--recalibrate platt] [--membership any]

Nothing is retrained. Each child with the outcome belongs to one subtype: the
subtype of their first outcome event (later events are ignored). With
--membership any, a child belongs to every subtype given for them in --subtypes
(outcome_subtypes_by_age7.py: every subtype recorded by age 7), so a child with
two subtypes is in both 'only' rows and removed in both 'without' rows. For every
row below, the children in question are REMOVED from the evaluated set (not
counted as children without the outcome), so N and the prevalence change:

  all                   every test child (as trained)
  without <subtype>     children whose first outcome is <subtype> removed
                        (one row per subtype, and one per --group)
  only <subtype>        that subtype's children against all children without
                        the outcome (other subtypes removed)
  subgroup <name>       only the children of that subgroup, with and without
                        the outcome (one row per column of --subgroups)

--subtypes: CSV with columns henkilotunnus, subtype; one row per child with
the outcome (children without the outcome may be left out; for them the
file is ignored), or with --membership any one row per child and subtype.
The outcome itself is taken from the prediction files.
--model as in calibration_dca.py (per-child files, val/test rows; the models
must share test children and labels per fold).
--group NAME=a,b: also remove several subtypes together (e.g. visual and
hearing impairment jointly).
--subgroups: CSV with henkilotunnus and one 0/1 column per subgroup (e.g.
entry route, NICU stay; cohort_description.py writes it); the subgroups may
overlap.

Per row and model: N, children with the outcome, prevalence, AUROC, AUPRC
(trapezoid rule), AP (average
precision) and lift = AP / prevalence (AP is the AUPRC reported in the paper). Each is given as the mean over the
folds and as 'pooled_<metric>', computed on the test children of all folds
together (pooled out-of-fold estimate). 95% paired bootstrap intervals:
children resampled within each fold, the same draws for every row, model and
for the pooled values; lift is computed inside each replicate. The
difference of each row from 'all' (same model) and of each pair of models
(same row) gets its own interval and p-value (as calibration_dca.py). Compare
subgroups by lift (or AUROC), not raw AUPRC/AP: they depend on the prevalence.

Needs identifiers, so it runs where the data are; the outputs are aggregate
only: summary.csv, per_fold.csv, difference_vs_all.csv, model_differences.csv.
"""
import argparse
import glob
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from calibration_dca import (_percentile_p, _slug, check_same_children, load_model, recalibrate_test_rows,
                             sort_order, wide_table)
from calibration_dca import scores as all_scores
from calibration_dca import weighted_scores as all_weighted_scores

METRICS = ('auroc', 'auprc_trapezoid', 'ap', 'lift')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('out_dir')
    p.add_argument('--subtypes', required=True)
    p.add_argument('--model', action='append', required=True, help='"Name=file1,file2,..." (globs allowed)')
    p.add_argument('--group', action='append', default=[], help='"NAME=subtype1,subtype2"')
    p.add_argument('--subgroups', default=None, help='CSV: henkilotunnus + one 0/1 column per subgroup')
    p.add_argument('--n_bootstrap', type=int, default=1000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--membership', default='first', choices=['first', 'any'],
                   help='first: one subtype per child (default); any: every subtype of the child in --subtypes')
    p.add_argument('--recalibrate', default='raw', choices=['raw', 'platt'],
                   help='as calibration_dca.py (platt changes only the pooled values)')
    return p.parse_args()


SEP = '|'  # joins the subtypes of a child with --membership any


def read_subtypes(path, membership='first'):
    s = pd.read_csv(path)
    if {'henkilotunnus', 'subtype'} - set(s.columns):
        sys.exit(f'{path} needs columns henkilotunnus, subtype')
    s = s.dropna(subset=['subtype'])
    s['ts_id'] = s.henkilotunnus.astype(str)
    if membership == 'any':
        s['subtype'] = s.subtype.astype(str)
        if s.subtype.str.contains(SEP, regex=False).any():
            sys.exit(f'{path}: subtype names must not contain "{SEP}"')
        return s.drop_duplicates(['ts_id', 'subtype']).groupby('ts_id').subtype.agg(lambda x: SEP.join(sorted(x)))
    if s.ts_id.duplicated().any():
        sys.exit(f'{path}: {int(s.ts_id.duplicated().sum())} children have more than one row '
                 '(give the subtype of the first outcome event only)')
    return s.set_index('ts_id').subtype.astype(str)


def read_subgroups(path):
    g = pd.read_csv(path)
    if 'henkilotunnus' not in g.columns or len(g.columns) < 2:
        sys.exit(f'{path} needs henkilotunnus and at least one 0/1 subgroup column')
    g['ts_id'] = g.henkilotunnus.astype(str)
    return {c: set(g.loc[g[c].astype(int) == 1, 'ts_id']) for c in g.columns if c not in ('henkilotunnus', 'ts_id')}


def scenarios(subtypes, groups, subgroups):
    """[(name, kind, chosen)]; kind 'remove' drops cases of the subtypes in chosen, 'only' keeps only
    them, 'subgroup' keeps the children whose identifier is in chosen."""
    rows = [('all', 'remove', set())]
    rows += [(f'without {s}', 'remove', {s}) for s in subtypes]
    rows += [(f'without {g}', 'remove', set(members)) for g, members in groups.items()]
    rows += [(f'only {s}', 'only', {s}) for s in subtypes]
    rows += [(f'subgroup {g}', 'subgroup', ids) for g, ids in subgroups.items()]
    return rows


def has_subtype(values, chosen):
    """True where a child's subtype (or one of their subtypes, joined by SEP) is in chosen."""
    return np.array([not set(chosen).isdisjoint(v.split(SEP)) for v in values], dtype=bool)


def keep_mask(s, kind, chosen):
    if kind == 'subgroup':
        return s.ts_id.isin(chosen).values
    case = s.label.values == 1
    hit = case & has_subtype(s.subtype.values, chosen)
    return ~hit if kind == 'remove' else ~case | hit


def scores(y, p):
    if not 0 < y.sum() < len(y):
        return np.nan, np.nan, np.nan, np.nan
    s = all_scores(y, p)
    return s['auroc'], s['auprc_trapezoid'], s['auprc'], s['auprc'] / y.mean()


def weighted_scores(y, w, order, last):
    """scores() with each child counted w times (bootstrap counts); calibration_dca.weighted_scores."""
    pos = (w * y).sum()
    if pos == 0 or pos == w.sum():
        return np.nan, np.nan, np.nan, np.nan
    s = all_weighted_scores(y, w, order, last)
    return s['auroc'], s['auprc_trapezoid'], s['auprc'], s['auprc'] / (pos / w.sum())


def main():
    a = parse_args()
    if os.path.exists(a.out_dir):
        sys.exit(f'{a.out_dir} already exists; give a new folder name.')

    loaded = {}
    for spec in a.model:
        name, files = spec.split('=', 1)
        paths = sorted(f for pattern in files.split(',') for f in glob.glob(pattern.strip()))
        if not paths:
            sys.exit(f'{name}: no files match {files}')
        loaded[name.strip()] = load_model(name.strip(), paths)
    loaded = check_same_children(loaded, allow_different=False)
    names = list(loaded)
    wide = wide_table({n: recalibrate_test_rows(loaded[n], a.recalibrate) for n in names}, names)
    print(f'scored on {a.recalibrate} test probabilities')
    cols = {f'p_{_slug(n)}': n for n in names}

    sub = read_subtypes(a.subtypes, a.membership)
    wide['subtype'] = wide.ts_id.map(sub).fillna('').values
    case = wide.label.eq(1)
    missing = int((case & wide.subtype.eq('')).sum())
    print(f'test children: {len(wide)}, with the outcome: {int(case.sum())}, of whom without a subtype: {missing}')
    if missing:
        sys.exit('Every child with the outcome needs a subtype; check the subtype file.')
    subtypes = sorted({t for v in wide.loc[case, 'subtype'] for t in v.split(SEP)})
    print(f'subtype membership: {a.membership}')
    print('children with the outcome per subtype: '
          + ', '.join(f'{s} {int((case & has_subtype(wide.subtype.values, {s})).sum())}' for s in subtypes))
    groups = {}
    for spec in a.group:
        g, members = spec.split('=', 1)
        members = [m.strip() for m in members.split(',') if m.strip()]
        unknown = [m for m in members if m not in subtypes]
        if unknown:
            sys.exit(f'--group {g}: unknown subtypes {unknown}; known: {subtypes}')
        groups[g.strip()] = members
    subgroups = read_subgroups(a.subgroups) if a.subgroups else {}
    for g, ids in subgroups.items():
        n_in = int(wide.ts_id.isin(ids).sum())
        print(f'subgroup {g}: {n_in if n_in == 0 or n_in >= 3 else "<3"} test children')
    rows = scenarios(subtypes, groups, subgroups)

    folds = {f: s.reset_index(drop=True) for f, s in wide.groupby('fold')}
    masks = {f: [keep_mask(s, kind, chosen) for _, kind, chosen in rows] for f, s in folds.items()}
    # last slot = the test children of all folds together (pooled out-of-fold)
    pooled = pd.concat(folds.values(), ignore_index=True)
    pooled_masks = [np.concatenate([masks[f][r] for f in folds]) for r in range(len(rows))]
    K = len(folds)

    def fold_table():
        """values[row, model, metric, fold or pooled] and counts[row, (n, n_outcome), fold or pooled]."""
        out = np.full((len(rows), len(cols), len(METRICS), K + 1), np.nan)
        counts = np.zeros((len(rows), 2, K + 1), int)
        frames = list(folds.values()) + [pooled]
        all_masks = [masks[f] for f in folds] + [pooled_masks]
        for k, (s, mk) in enumerate(zip(frames, all_masks)):
            for r in range(len(rows)):
                keep = mk[r]
                y = s.label.values[keep]
                counts[r, :, k] = len(y), int(y.sum())
                for m, c in enumerate(cols):
                    out[r, m, :, k] = scores(y, s[c].values[keep])
        return out, counts

    # for the bootstrap: each model's order of the children by probability, per fold and pooled
    sorted_by = {(f, c): sort_order(s[c].values) for f, s in folds.items() for c in cols}
    sorted_by.update({('pooled', c): sort_order(pooled[c].values) for c in cols})
    y_pooled = pooled.label.values.astype(float)

    def bootstrap_table(rng):
        out = np.full((len(rows), len(cols), len(METRICS), K + 1), np.nan)
        drawn = []
        for k, (f, s) in enumerate(folds.items()):
            w_all = np.bincount(rng.integers(0, len(s), len(s)), minlength=len(s)).astype(float)
            drawn.append(w_all)
            y = s.label.values.astype(float)
            for r in range(len(rows)):
                w = w_all * masks[f][r]
                for m, c in enumerate(cols):
                    out[r, m, :, k] = weighted_scores(y, w, *sorted_by[f, c])
        w_all = np.concatenate(drawn)
        for r in range(len(rows)):
            w = w_all * pooled_masks[r]
            for m, c in enumerate(cols):
                out[r, m, :, K] = weighted_scores(y_pooled, w, *sorted_by['pooled', c])
        return out

    observed, counts = fold_table()
    per_fold, summary = [], []
    for r, (row_name, _, _) in enumerate(rows):
        for m, name in enumerate(cols.values()):
            for k, f in enumerate(folds):
                n, n_case = counts[r, :, k]
                per_fold.append({'row': row_name, 'model': name, 'fold': f, 'n': n, 'n_outcome': n_case,
                                 'prevalence': n_case / n if n else np.nan,
                                 **{x: observed[r, m, j, k] for j, x in enumerate(METRICS)}})
            n, n_case = counts[r, :, K]
            summary.append({'row': row_name, 'model': name, 'n': n, 'n_outcome': n_case,
                            'prevalence': n_case / n if n else np.nan,
                            **{x: np.nanmean(observed[r, m, j, :K]) for j, x in enumerate(METRICS)},
                            **{f'pooled_{x}': observed[r, m, j, K] for j, x in enumerate(METRICS)}})
    summary = pd.DataFrame(summary)

    diffs, model_diffs = [], []
    if a.n_bootstrap > 0:
        rng = np.random.default_rng(a.seed)
        # reps[..., 0] = mean over folds, reps[..., 1] = pooled
        reps = np.full((a.n_bootstrap, len(rows), len(cols), len(METRICS), 2), np.nan)
        for b in range(a.n_bootstrap):
            values = bootstrap_table(rng)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)  # a fold without children of a subtype
                reps[b, ..., 0] = np.nanmean(values[..., :K], axis=-1)
            reps[b, ..., 1] = values[..., K]
        lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
        point = np.stack([np.nanmean(observed[..., :K], axis=-1), observed[..., K]], axis=-1)
        versions = ((0, ''), (1, 'pooled_'))

        def interval(d):
            d = d[np.isfinite(d)]
            return (*np.percentile(d, [2.5, 97.5]), _percentile_p(d)) if len(d) else (np.nan, np.nan, np.nan)

        for i, (r, m) in enumerate((r, m) for r in range(len(rows)) for m in range(len(cols))):
            for j, x in enumerate(METRICS):
                for v, prefix in versions:
                    summary.loc[i, f'{prefix}{x}_lo'] = lo[r, m, j, v]
                    summary.loc[i, f'{prefix}{x}_hi'] = hi[r, m, j, v]
        for r, (row_name, _, _) in enumerate(rows[1:], start=1):
            for m, name in enumerate(cols.values()):
                row = {'row': row_name, 'model': name}
                for j, x in enumerate(METRICS):
                    for v, prefix in versions:
                        row[f'{prefix}{x}_diff'] = point[r, m, j, v] - point[0, m, j, v]
                        (row[f'{prefix}{x}_diff_lo'], row[f'{prefix}{x}_diff_hi'],
                         row[f'{prefix}{x}_diff_p']) = interval(reps[:, r, m, j, v] - reps[:, 0, m, j, v])
                diffs.append(row)
        names = list(cols.values())
        for r, (row_name, _, _) in enumerate(rows):
            for m1 in range(len(names)):
                for m2 in range(m1 + 1, len(names)):
                    row = {'row': row_name, 'comparison': f'{names[m1]} - {names[m2]}'}
                    for j, x in enumerate(METRICS):
                        for v, prefix in versions:
                            row[f'{prefix}{x}_diff'] = point[r, m1, j, v] - point[r, m2, j, v]
                            (row[f'{prefix}{x}_diff_lo'], row[f'{prefix}{x}_diff_hi'],
                             row[f'{prefix}{x}_diff_p']) = interval(reps[:, r, m1, j, v] - reps[:, r, m2, j, v])
                    model_diffs.append(row)

    out = Path(a.out_dir)
    out.mkdir(parents=True)
    pd.DataFrame(per_fold).round(4).to_csv(out / 'per_fold.csv', index=False)
    summary.round(4).to_csv(out / 'summary.csv', index=False)
    pd.set_option('display.width', 200)
    print('\n=== Fold means' + (f' (95% bootstrap intervals, {a.n_bootstrap} resamples)' if a.n_bootstrap else ''))
    print(summary.round(3).to_string(index=False))
    if diffs:
        pd.DataFrame(diffs).round(4).to_csv(out / 'difference_vs_all.csv', index=False)
    if model_diffs:
        pd.DataFrame(model_diffs).round(4).to_csv(out / 'model_differences.csv', index=False)
    print(f'\nWritten: {out}/ (aggregate tables only)')


if __name__ == '__main__':
    main()
