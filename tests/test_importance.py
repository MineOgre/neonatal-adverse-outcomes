"""Checks of baselines/importance.py on made-up features with a covariate and its "not
recorded" flag (the fake folds have no such covariate).

    python tests/test_importance.py <new_dir>

Builds one fold as make_features.py writes it, a retrain.py result with a saved
logistic regression, runs importance.py, and checks: (1) LOO of a time-dependent
variable = coefficient x (value - value without), 0 for children without it;
(2) LOO of the covariate sets it and its flag to 0 together; (3) value effects of the
covariate use only recorded values and set the flag to "recorded"; (4) the ablation
table has every row type, and the flag is never permuted or removed on its own.
"""
import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, precision_recall_curve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'baselines'))
from make_features import impute_and_scale  # noqa: E402

out = sys.argv[1]
if os.path.exists(out):
    sys.exit(f'{out} exists')
feat, ret = os.path.join(out, 'features'), os.path.join(out, 'retrain')
os.makedirs(feat), os.makedirs(ret)
rng = np.random.RandomState(0)
n = 600
ids = np.arange(100000, 100000 + n)
lab = np.where(rng.rand(n) < 0.6, rng.normal(7.3, 0.1, n), np.nan)  # recorded for 60%
dia = np.where(rng.rand(n) < 0.2, 1.0, np.nan)  # stored only when recorded
head = np.where(rng.rand(n) < 0.7, rng.normal(33, 2, n), np.nan)
weight = rng.normal(3000, 500, n)
logit = -1 + 3 * np.nan_to_num(dia) + 0.5 * (np.nan_to_num(head, nan=33) - 33) - 0.002 * (weight - 3000)
y = (rng.rand(n) < 1 / (1 + np.exp(-logit))).astype(int)
raw = pd.DataFrame({'henkilotunnus': ids, 'x_lab': lab, 'Q90_diagnosis': dia,
                    'birth_head_circumference_demog': head, 'birth_weight_demog': weight})
masks = raw.notna().astype(int).drop(columns='henkilotunnus').add_prefix('mask_')
masks.insert(0, 'henkilotunnus', ids)
features = raw.copy()
features['Q90_diagnosis'] = features['Q90_diagnosis'].fillna(0)  # as fill_absent
features['birth_head_circumference_not_recorded_demog'] = features['birth_head_circumference_demog'].isna().astype(float)
features['birth_head_circumference_demog'] = features['birth_head_circumference_demog'].fillna(33.0)  # as fill_covariates
part = np.array(['train'] * 360 + ['val'] * 120 + ['test'] * 120)
X = {}
X['train'], X['val'], X['test'], handlers = impute_and_scale(
    'mean', features[part == 'train'], features[part == 'val'], features[part == 'test'])
with pd.HDFStore(os.path.join(feat, 'imputed_data_90_days_1_mean.h5'), mode='w') as store:
    for s in ('train', 'val', 'test'):
        store[f'X_{s}'], store[f'y_{s}'] = X[s], pd.Series(y[part == s], name='adverse_outcome')
        store[f'masks_{s}'] = masks[part == s]
joblib.dump({'mean': handlers}, os.path.join(feat, 'imputation_handlers_90_days_1.joblib'))
Xf = {s: X[s].drop(columns='henkilotunnus').astype('float32').reset_index(drop=True) for s in X}
model = LogisticRegression(C=1.0, class_weight='balanced', max_iter=500, random_state=42).fit(Xf['train'], y[part == 'train'])
p = model.predict_proba(Xf['test'])[:, 1]
precision, recall, _ = precision_recall_curve(y[part == 'test'], p)
base = os.path.join(ret, '90_days_1_LogisticRegression_mean')
with open(base + '.json', 'w') as f:
    json.dump({'imputation_method': 'mean', 'best_params': {}, 'n_runs': 1, 'selected_run_idx': None,
               'test_metrics': {'auprc': float(auc(recall, precision))}}, f)
joblib.dump(model, base + '_model.joblib')

res = os.path.join(out, 'importance')
subprocess.run([sys.executable, os.path.join(HERE, '..', 'baselines', 'importance.py'), ret, feat, res,
                '--model', 'lr', '--folds', '1', '--variables',
                'x_lab,Q90_diagnosis,birth_head_circumference_demog,birth_head_circumference_not_recorded_demog'],
               check=True)
coef = dict(zip(Xf['train'].columns, model.coef_.ravel()))
z = np.load(os.path.join(res, 'fold_1', 'loo_values.npz'), allow_pickle=True)
test, mt = Xf['test'], masks[part == 'test'].reset_index(drop=True)
absent_lab = float(Xf['train'].loc[(masks[part == 'train']['mask_x_lab'] == 0).values, 'x_lab'].iloc[0])

j = list(z['variable_names']).index('x_lab')
expect = coef['x_lab'] * (test['x_lab'].values - absent_lab)
assert np.allclose(z['per_variable'][:, j], expect, atol=1e-5), '(1) LOO of x_lab'
assert (z['per_variable'][mt['mask_x_lab'].values == 0, j] == 0).all(), '(1) children without x_lab'

names = list(z['demographic_names'])
assert names == ['birth_head_circumference_demog', 'birth_weight_demog'], f'(2) covariate groups {names}'
k = names.index('birth_head_circumference_demog')
expect = coef['birth_head_circumference_demog'] * test['birth_head_circumference_demog'].values \
    + coef['birth_head_circumference_not_recorded_demog'] * test['birth_head_circumference_not_recorded_demog'].values
assert np.allclose(z['per_demographic'][:, k], expect, atol=1e-5), '(2) covariate and flag set to 0 together'

ve = pd.read_csv(os.path.join(res, 'fold_1', 'value_effects_test_birth_head_circumference_demog.csv'))
recorded_std = np.concatenate([Xf[s].loc[(masks[part == s]['mask_birth_head_circumference_demog'] == 1).values,
                                         'birth_head_circumference_demog'].values for s in ('train', 'val', 'test')])
grid = np.quantile(recorded_std.astype(np.float64), [0.1, 0.9])
flag_rec = (0 - handlers['scaler'].mean_[-1]) / handlers['scaler'].scale_[-1]
assert list(Xf['train'].columns)[-1] == 'birth_head_circumference_not_recorded_demog'
row = test.iloc[[int(ve['ts_id'].iloc[0])]].copy()
row['birth_head_circumference_not_recorded_demog'] = np.float32(flag_rec)
for q, g in zip(('logit@q10', 'logit@q90'), grid):
    row['birth_head_circumference_demog'] = np.float32(g)
    assert np.isclose(model.decision_function(row)[0], ve[q].iloc[0], atol=1e-5), f'(3) {q}'
assert len(ve) == len(test), '(3) every test child'
assert not os.path.exists(os.path.join(res, 'fold_1', 'value_effects_test_birth_head_circumference_not_recorded_demog.csv'))
assert os.path.exists(os.path.join(res, 'fold_1', 'presence_effect_test_Q90_diagnosis_1.csv'))

abl = pd.read_csv(os.path.join(res, 'fold_1', 'variable_ablation.csv'))
assert set(abl['variable']) >= {'__baseline__', 'x_lab', 'Q90_diagnosis', 'demo:birth_head_circumference_demog',
                                'demo:birth_weight_demog', 'source:lab', 'source:diagnosis'}, '(4) ablation rows'
assert not abl['variable'].str.contains('not_recorded').any(), '(4) the flag is not permuted on its own'
print('test_importance: all checks passed')
