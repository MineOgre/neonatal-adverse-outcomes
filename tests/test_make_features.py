"""Checks of the baseline features (baselines/make_features.py) on made-up records.

    python tests/test_make_features.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines'))
from make_features import fill_absent, impute_and_scale, summarise, two_windows  # noqa: E402

# children a-d; diagnoses and medications are stored only when recorded (value 1 / dose)
df = pd.DataFrame([
    ('a', 'P91_diagnosis', 1, 2.0), ('a', 'N03AA02_childmed', 1, 5.0), ('a', 'N03AA02_childmed', 1, 40.0),
    ('a', 'cB-Bil_lab', 120, 2.0), ('a', 'N05B_mom', 1, -100.0), ('a', 'gender_code_demog', 2, 0.0),
    ('b', 'cB-Bil_lab', 200, 3.0), ('b', 'in_hospital_ward', 1, 1.0), ('b', 'in_hospital_ward', 1, 50.0),
    ('c', 'P91_diagnosis', 1, 60.0), ('c', 'cB-Bil_lab', 90, 5.0),
    ('d', 'gender_code_demog', 1, 0.0),
    # qualitative labs: -1 negative / 1 positive, and one with a single code
    ('a', 'S -CMVAbG_lab', -1, 3.0), ('b', 'S -CMVAbG_lab', 1, 4.0), ('d', 'S -CMVAbG_lab', -1, 3.0),
    ('a', 'Li-HSV1AbG_lab', 5, 3.0), ('d', 'Li-HSV1AbG_lab', 5, 3.0),
], columns=['henkilotunnus', 'variable', 'value', 'time_day'])

features, masks = summarise(df)
train = features['henkilotunnus'].isin(['a', 'b', 'c']).values
f = fill_absent(features, train).set_index('henkilotunnus')
# absent diagnosis, maternal and child medication, ward stay: 0; present ones keep their value
assert list(f['P91_diagnosis']) == [1, 0, 1, 0]
assert list(f['N05B_mom']) == [1, 0, 0, 0]
assert list(f['N03AA02_childmed']) == [2, 0, 0, 0]
assert list(f['in_hospital_ward']) == [0, 2, 0, 0]
# labs and covariates stay missing, for the imputer and the covariate rules
assert np.isnan(f.loc['d', 'cB-Bil_lab']) and np.isnan(f.loc['b', 'gender_code_demog'])
# qualitative labs: not tested = 0, results kept; a numeric lab is left to the imputer
assert list(f['S -CMVAbG_lab']) == [-1, 1, 0, -1]
assert list(f['Li-HSV1AbG_lab']) == [5, 0, 0, 5]
# masks still say what was recorded
assert list(masks.set_index('henkilotunnus')['mask_P91_diagnosis']) == [1, 0, 1, 0]

# after the imputer, the diagnosis column still separates the children (before the fix it was all 1)
X = fill_absent(features, train)
train, val, test, _ = impute_and_scale('mean', X.iloc[:3], X.iloc[3:], X.iloc[3:])
assert train['P91_diagnosis'].nunique() == 2
assert test['P91_diagnosis'].iloc[0] < train['P91_diagnosis'].max()  # d (no diagnosis) below a and c
# a missing lab still gets the training mean (standardised: 0)
assert abs(test['cB-Bil_lab'].iloc[0]) < 1e-9

# two windows: absent in a window = 0 in that window
w, _ = two_windows(df)
w = fill_absent(w, w['henkilotunnus'].isin(['a', 'b', 'c']).values).set_index('henkilotunnus')
assert list(w['P91_diagnosis_w1']) == [1, 0, 0, 0]
assert list(w['P91_diagnosis_w2']) == [0, 0, 1, 0]
assert list(w['N03AA02_childmed_w1']) == [1, 0, 0, 0] and list(w['N03AA02_childmed_w2']) == [1, 0, 0, 0]
assert list(w['in_hospital_ward_w1']) == [0, 1, 0, 0] and list(w['in_hospital_ward_w2']) == [0, 1, 0, 0]
assert list(w['N05B_mom']) == [1, 0, 0, 0]  # time-fixed: once, not per window
assert np.isnan(w.loc['d', 'cB-Bil_lab_w1'])  # labs stay missing
assert list(w['S -CMVAbG_lab_w1']) == [-1, 1, 0, -1]
assert list(w['any_record_w2']) == [1, 1, 1, 0]

print('test_make_features: all checks passed')
