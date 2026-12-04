"""LOO of categorical covariates: the most common training value, not the mean.

    python tests/test_loo_categorical.py
"""
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'baselines'))
sys.path.insert(0, os.path.join(HERE, '..', 'strats'))
from covariates import most_common  # noqa: E402
import importance  # noqa: E402

assert most_common([1, 2, 2, 3, np.nan]) == 2
assert most_common([3, 3, 1, 1]) == 1  # tie: the smallest
assert most_common(np.float32([-0.9, 1.1, 1.1])) == float(np.float32(1.1))  # one of the values given

rng = np.random.default_rng(0)
cols = ['gender_code_demog', 'birth_weight_demog']
train = pd.DataFrame({'gender_code_demog': np.float32([-1.0, 0.8, 0.8, 0.8, 2.6]),
                      'birth_weight_demog': np.float32(rng.normal(size=5)), 'x_lab': np.float32(rng.normal(size=5))})
test = pd.DataFrame({'gender_code_demog': np.float32([-1.0, 0.8, 2.6]),
                     'birth_weight_demog': np.float32([0.5, -0.2, 1.0]), 'x_lab': np.float32([0.1, 0.0, 0.3])})
W = {'gender_code_demog': 2.0, 'birth_weight_demog': 3.0, 'x_lab': 1.0}


def predict(X):
    logit = sum(W[c] * X[c].values.astype(np.float64) for c in W)
    return 1 / (1 + np.exp(-logit)), logit


f = SimpleNamespace(X={'train': train, 'test': test}, masks={'test': pd.DataFrame({'x_lab': [True, False, True]})},
                    covariates=cols, variables=['x_lab'], predict=predict, fold=1)
with tempfile.TemporaryDirectory() as d:
    old_dir, new_dir = os.path.join(d, 'old'), os.path.join(d, 'new')
    os.makedirs(old_dir)
    os.makedirs(new_dir)
    base = {'test': predict(test)}
    importance.loo_values(f, old_dir, base, {'x_lab': np.array([0.1, 0.0, 0.3])})
    z = np.load(os.path.join(old_dir, 'loo_values.npz'), allow_pickle=True)
    assert np.allclose(z['per_demographic'][:, 0], 2.0 * (test['gender_code_demog'].values - np.float32(0.8)), atol=1e-6), \
        'sex: set to the most common training value'
    assert np.allclose(z['per_demographic'][:, 1], 3.0 * test['birth_weight_demog'].values, atol=1e-6), \
        'birth weight: set to 0 (the mean)'
    # recompute-only: copies the variables, checks the continuous covariate against the old output
    with open(os.path.join(old_dir, 'run_info.json'), 'w') as fh:
        fh.write('{}')
    importance.loo_covariates_only(f, new_dir, old_dir)
    z2 = np.load(os.path.join(new_dir, 'loo_values.npz'), allow_pickle=True)
    assert np.allclose(z2['per_demographic'], z['per_demographic']) and np.allclose(z2['per_variable'], z['per_variable'])
    # an old output with another continuous covariate value must stop it
    bad = dict(z)
    bad['per_demographic'] = z['per_demographic'] + np.array([0.0, 0.5])
    np.savez_compressed(os.path.join(old_dir, 'loo_values.npz'), **bad)
    os.makedirs(os.path.join(d, 'new2'))
    try:
        importance.loo_covariates_only(f, os.path.join(d, 'new2'), old_dir)
        raise AssertionError('should have stopped')
    except SystemExit:
        pass
print('test_loo_categorical: all checks passed')
