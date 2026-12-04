"""split_child_medication: budesonide out of R03BA, fosphenytoin added, check against the dataset."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from variable_summary import split_child_medication  # noqa: E402


def med(rows):
    return pd.DataFrame(rows, columns=['henkilotunnus', 'start_time', 'birth_time', 'atc_code',
                                       'standardized_atc', 'dose_per_kg'])


B = '2020-01-01 00:00:00'
MED = med([
    (1, '2020-01-02 08:00:00+00:00', B, 'R03BA02', 'R03BA', 0.5),   # budesonide, day 1
    (1, '2020-01-02 20:00:00+00:00', B, 'R03BA01', 'R03BA', 0.25),  # other, day 1
    (2, '2020-01-05 08:00:00+00:00', B, 'R03BA02', 'R03BA', 1.0),   # budesonide, day 4
    (2, '2020-01-03 08:00:00+00:00', B, 'N03AB05', 'N03AB05', 10.0),
    (2, '2020-06-01 08:00:00+00:00', B, 'N03AB05', 'N03AB05', 10.0),  # after the window
    (9, '2020-01-02 08:00:00+00:00', B, 'R03BA02', 'R03BA', 1.0),   # not in the cohort
    (1, '2020-01-02 08:00:00+00:00', B, 'N03AA02', 'N03AA02', 5.0),  # untouched code
])
DF = pd.DataFrame({'id': ['1', '2', '1'], 'time_day': [1.0, 4.0, 1.0],
                   'variable': ['R03BA_childmed', 'R03BA_childmed', 'N03AA02_childmed'],
                   'value': [0.75, 1.0, 5.0]})


def test_split():
    out = split_child_medication(DF.copy(), MED)
    got = {(r.id, r.variable): r.value for r in out.itertuples()}
    assert got == {('1', 'R03BA_childmed'): 0.25, ('1', 'R03BA02_childmed'): 0.5,
                   ('2', 'R03BA02_childmed'): 1.0, ('2', 'N03AB05_childmed'): 10.0,
                   ('1', 'N03AA02_childmed'): 5.0}


def test_mismatch_stops():
    bad = DF.copy()
    bad.loc[0, 'value'] = 0.7
    with pytest.raises(SystemExit):
        split_child_medication(bad, MED)
