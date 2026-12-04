"""Missing time-fixed covariates, filled by clinical rules fitted on the
training children only. Used by strats/data.py and baselines/make_features.py.

- Apgar 1 min: training median.
- Apgar 5 min: training median of the children with the same Apgar 1 min score
  (the overall training median when 1 min is missing too, or no training child has
  that score). The 5-min score was mostly left out after a good 1-min score.
- Apgar 10 min: training median of the children in the same Apgar 5 min group
  (> 7 or <= 7, using the filled 5-min score). The 10-min score is mostly recorded
  only after a 5-min score of 7 or lower.
- Head circumference and birth length: a "not recorded" covariate
  (<name>_not_recorded_demog, 1 = missing) is added after the covariates.
- With fill_others, every other missing covariate gets the training mean (STraTS);
  the baselines leave them to their own imputer.
Apgar gets no flag: its missingness follows the scores and the birth year, and
barely differs between children with and without the outcome.
"""
import numpy as np
import pandas as pd

APGAR_1, APGAR_5, APGAR_10 = 'apgar_1min_demog', 'apgar_5min_demog', 'apgar_10min_demog'
FLAGGED = ['birth_head_circumference_demog', 'birth_height_demog']
FLAG_SUFFIX = '_not_recorded_demog'
GOOD_APGAR = 7
# categorical covariates (codes): LOO sets a removed one to its most common training value, not the mean,
# which lies between categories
CATEGORICAL = ('gender_code_demog', 'delivery_type_code_demog')


def most_common(values):
    """The most frequent value (NaN ignored; the smallest on a tie), as one of the values given."""
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    _, inverse, counts = np.unique(np.round(v, 6), return_inverse=True, return_counts=True)
    return float(v[inverse == np.argmax(counts)][0])


def flag_name(name):
    return name[:-len('_demog')] + FLAG_SUFFIX


def covariate_of_flag(name):
    """The covariate a flag belongs to, or None if name is not a flag."""
    return name[:-len(FLAG_SUFFIX)] + '_demog' if name.endswith(FLAG_SUFFIX) else None


def covariate_groups(names):
    """[(covariate, [column indices])]: each covariate with its "not recorded" flag; flags are
    not listed on their own. For the analyses, which treat a covariate and its flag as one."""
    return [(name, [j] + [i for i, flag in enumerate(names) if covariate_of_flag(flag) == name])
            for j, name in enumerate(names) if not covariate_of_flag(name)]


def fill_covariates(X, train, fill_others):
    """X: children x covariates (NaN = missing); train: boolean array of training rows."""
    T = X[train]
    out = X.copy()
    if APGAR_1 in X:
        out[APGAR_1] = X[APGAR_1].fillna(T[APGAR_1].median())
    if APGAR_5 in X:
        same_1min = X[APGAR_1].map(T.groupby(APGAR_1)[APGAR_5].median()) if APGAR_1 in X else np.nan
        out[APGAR_5] = X[APGAR_5].fillna(same_1min).fillna(T[APGAR_5].median())
    if APGAR_10 in X:
        if APGAR_5 in X:
            seen = T[T[APGAR_5].notna()]
            by_group = seen.groupby(seen[APGAR_5] > GOOD_APGAR)[APGAR_10].median()
            out[APGAR_10] = X[APGAR_10].fillna((out[APGAR_5] > GOOD_APGAR).map(by_group))
        out[APGAR_10] = out[APGAR_10].fillna(T[APGAR_10].median())
    if fill_others:
        for c in X.columns.drop([APGAR_1, APGAR_5, APGAR_10], errors='ignore'):
            seen = T[c].dropna().values
            out[c] = X[c].fillna(seen.mean() if len(seen) else 0.0)
    for c in FLAGGED:
        if c in X:
            out[flag_name(c)] = X[c].isna().astype(float)
    return out
