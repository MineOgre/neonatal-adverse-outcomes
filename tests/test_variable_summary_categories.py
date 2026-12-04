"""Manuscript table rows for categorical covariates, multiple birth and gestational age in weeks."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from variable_summary import category_names, category_rows  # noqa: E402

HERE = os.path.dirname(__file__)


def cohort(n0=20, n1=10):
    ids = [str(i) for i in range(n0 + n1)]
    return pd.Series([0] * n0 + [1] * n1, index=ids)


def test_category_rows_counts_and_percent():
    outcome = cohort()
    # without: 12 code 1, 8 code 2; with: 4 code 1, 6 code 2
    codes = [1.0] * 12 + [2.0] * 8 + [1.0] * 4 + [2.0] * 6
    recs = pd.DataFrame({'id': outcome.index, 'value': codes})
    rows = category_rows('other_code_demog', recs, outcome, {1.0: 'A', 2.0: 'B'})  # generic path
    assert [r['label'] for r in rows] == ['A', 'B']
    assert (rows[0]['n_0'], rows[0]['n_1']) == (12, 4)
    assert rows[0]['summary_0'] == '60.00\\%' and rows[1]['summary_1'] == '60.00\\%'


def test_unnamed_code_and_small_cell_blank():
    outcome = cohort()
    codes = [1.0] * 19 + [3.0] + [1.0] * 10
    recs = pd.DataFrame({'id': outcome.index, 'value': codes})
    rows = category_rows('other_code_demog', recs, outcome, {1.0: 'A'})  # generic path
    assert rows[1]['label'] == 'code 3'
    assert rows[1]['n_0'] == 1 and rows[1]['summary_0'] == ''


def test_multiple_birth_and_missing_values():
    outcome = cohort()
    vals = [1.0] * 15 + [2.0] * 4 + [np.nan] + [1.0] * 7 + [3.0] * 3
    recs = pd.DataFrame({'id': outcome.index, 'value': vals})
    (row,) = category_rows('number_of_fetuses_demog', recs, outcome, {})
    assert (row['n_0'], row['n_1']) == (4, 3)
    assert row['summary_0'] == f'{100 * 4 / 19:.2f}\\%'  # % of the children with a recorded value


def test_category_names_most_frequent(tmp_path):
    raw = pd.DataFrame({'gender_code': [1, 1, 1, 2], 'gender_description': ['X', 'X', 'Y', 'Z'],
                        'delivery_type_code': ['1', '2', '2', '2'],
                        'delivery_type_description': ['P', 'Q', 'Q', 'Q']})
    path = tmp_path / 'newborns.parquet'
    raw.to_parquet(path)
    names = category_names(str(path))
    assert names['gender_code_demog'] == {1.0: 'X', 2.0: 'Z'}
    assert names['delivery_type_code_demog'] == {1.0: 'P', 2.0: 'Q'}


def test_main_table_weeks_and_categories(tmp_path):
    rng = np.random.default_rng(0)
    n = 40
    ids = np.arange(n)
    y = np.array([0] * 30 + [1] * 10)
    rows = []
    for i in ids:
        rows.append((i, 0.0, 'gestational_days_demog', float(rng.integers(230, 290))))
        rows.append((i, 0.0, 'gender_code_demog', float(1 + i % 2)))
        rows.append((i, 0.0, 'number_of_fetuses_demog', 2.0 if i % 5 == 0 else 1.0))
    df = pd.DataFrame(rows, columns=['henkilotunnus', 'time_day', 'variable', 'value'])
    events = pd.DataFrame({'henkilotunnus': ids, 'adverse_outcome': y})
    h5 = tmp_path / 'data.h5'
    with pd.HDFStore(h5, mode='w') as s:
        s['df'] = df
        s['event_info'] = events
    out = tmp_path / 'out'
    subprocess.run([sys.executable, os.path.join(HERE, '..', 'analysis', 'variable_summary.py'), str(h5), str(out)],
                   check=True, capture_output=True)
    tex = (out / 'variable_summary_main.tex').read_text()
    ga = df[df.variable == 'gestational_days_demog'].set_index('henkilotunnus')['value']
    assert f'{ga[y == 0].mean() / 7:.2f} ({ga[y == 0].std() / 7:.2f})' in tex
    assert 'Gender: code 1 & Categorical & 15 & 5 & 50.00\\%' in tex
    assert 'Multiple birth (more than one fetus) & Binary & 6 & <3' not in tex
    assert 'Multiple birth (more than one fetus) & Binary & 6 & $<$3 & 20.00\\% &  &' in tex


def test_table_labels_merge_and_show_only():
    outcome = cohort()
    sex = [2.0] * 11 + [1.0] * 9 + [2.0] * 6 + [1.0] * 4
    rows = category_rows('gender_code_demog', pd.DataFrame({'id': outcome.index, 'value': sex}), outcome,
                         {1.0: 'nainen', 2.0: 'mies'})
    assert [(r['label'], r['n_0'], r['n_1']) for r in rows] == [('male', 11, 6)]
    deliv = [1.0] * 10 + [2.0] * 4 + [3.0] * 2 + [4.0] * 4 + [1.0] * 5 + [2.0] * 3 + [4.0] * 2
    rows = category_rows('delivery_type_code_demog', pd.DataFrame({'id': outcome.index, 'value': deliv}), outcome,
                         {1.0: 'normal', 2.0: 'vacuum extraction', 3.0: 'forceps', 4.0: 'caesarian'})
    assert [(r['label'], r['n_0'], r['n_1']) for r in rows] == [
        ('normal', 10, 5), ('instrumental (vacuum or forceps)', 6, 3), ('caesarean', 4, 2)]
