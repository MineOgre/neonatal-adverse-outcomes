"""Checks of strats/covariates.py on made-up values.

    python tests/test_covariates.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'strats'))
from covariates import covariate_of_flag, fill_covariates, flag_name  # noqa: E402

nan = np.nan
X = pd.DataFrame({
    'apgar_1min_demog':  [9, 9, 9, 5, 5, nan, 9, 4],
    'apgar_5min_demog':  [10, 9, 9, 6, 7, nan, nan, nan],
    'apgar_10min_demog': [10, nan, 9, 8, 7, nan, nan, nan],
    'birth_head_circumference_demog': [34, nan, 35, 33, nan, 34, 36, 32],
    'birth_weight_demog': [3000, 3200, nan, 2500, 2600, 3100, 3300, 2400],
})
train = np.array([True] * 5 + [False] * 3)  # rows 0-4

out = fill_covariates(X, train, fill_others=True)
# Apgar 1 min: training median 9
assert out.loc[5, 'apgar_1min_demog'] == 9
# Apgar 5 min: same 1-min score (9 -> median 9); 1 min missing or unseen score (4) -> overall median 9
assert list(out.loc[5:7, 'apgar_5min_demog']) == [9, 9, 9]
X2 = X.copy()
X2.loc[3, 'apgar_5min_demog'] = nan  # a training child with 1 min 5: the other one has 5 min 7
assert fill_covariates(X2, train, fill_others=True).loc[3, 'apgar_5min_demog'] == 7
# Apgar 10 min: 5 min > 7 -> median of 10 and 9; 5 min <= 7 -> median of 8 and 7
assert out.loc[1, 'apgar_10min_demog'] == 9.5
assert list(out.loc[5:7, 'apgar_10min_demog']) == [9.5, 9.5, 9.5]
X3 = X.copy()
X3.loc[7, 'apgar_5min_demog'] = 5
assert fill_covariates(X3, train, fill_others=True).loc[7, 'apgar_10min_demog'] == 7.5
# Others: training mean; head circumference gets a flag, appended last
assert out.loc[1, 'birth_head_circumference_demog'] == 34 and out.loc[4, 'birth_head_circumference_demog'] == 34
assert out.loc[2, 'birth_weight_demog'] == 2825
flag = flag_name('birth_head_circumference_demog')
assert list(out.columns) == list(X.columns) + [flag]
assert list(out[flag]) == [0, 1, 0, 0, 1, 0, 0, 0]
assert covariate_of_flag(flag) == 'birth_head_circumference_demog' and covariate_of_flag('birth_weight_demog') is None
assert not out.isna().any().any()
# Baselines: other covariates are left to their imputer
base = fill_covariates(X, train, fill_others=False)
assert np.isnan(base.loc[2, 'birth_weight_demog']) and np.isnan(base.loc[1, 'birth_head_circumference_demog'])
assert base.loc[1, 'apgar_10min_demog'] == 9.5 and list(base[flag]) == list(out[flag])
# Nothing to do without these covariates
plain = X[['birth_weight_demog']]
assert list(fill_covariates(plain, train, fill_others=False).columns) == ['birth_weight_demog']
print('covariates: all checks passed')
