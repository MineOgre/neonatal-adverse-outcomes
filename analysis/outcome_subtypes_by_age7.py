"""Every outcome subtype recorded by age seven, for each child with the adverse outcome
(input of outcome_subtype_sensitivity.py --membership any).

    python analysis/outcome_subtypes_by_age7.py <offlabel_90_days.h5> <child_diagnoses_other_id.parquet> \
        <child_info.csv> <first_outcome_subtype.csv> <private_output.csv> <out_dir>

The outcome event is the first outcome record between day 91 and age seven, and Table 5 gives
each child the subtype of that record (first_outcome_subtype.csv of cohort_description.py).
Here a child counts in every subtype with a record by age seven: the outcome records are read
from the raw diagnoses with the cleaning and outcome classes of outcome_records.py, and a record
counts if the age at it (days / 365.25, rounded to 2 decimals, as diagnosis_age) is at most 7,
the label rule of cohort_selection.py.

Checks (nothing is written if one fails): every child with the outcome has a record by age 7;
the subtype in first_outcome_subtype.csv is among the subtypes of the child's earliest record;
no child without the outcome has a record by age 7; no child with the outcome has a record in
the observation window (day 91 or earlier).

Writes <private_output.csv> (PATIENT-LEVEL, keep it on the secure platform): henkilotunnus,
subtype; one row per child and subtype. And to <out_dir> (aggregate, counts below 3 shown as "<3"):
  subtype_counts_by_age7.csv  per subtype (and visual or hearing): children with a record by
                              age 7 and % of the children with the outcome; children with two
                              or more subtypes
  summary.txt                 the checks and the table; also the subtypes whose count here and
                              count by first record differ by 1 or 2 children (names only: the
                              two counts must then not be published together)
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from cohort_description import SUBTYPES, masked, norm, pct

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data_processing'))
from outcome_records import assign_class  # noqa: E402

LAST_AGE = 7      # cohort_selection.LAST_AGE_CUT: first record by age 7 = outcome
WINDOW_DAYS = 91  # int(cohort_selection.LAST_OBS_CUT * 365.25): first record by then = removed
GROUP = ('visual or hearing', {'visual', 'hearing'})

lines = []


def out(s=''):
    print(s)
    lines.append(s)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    for name in ('dataset', 'diagnoses_parquet', 'child_info', 'first_subtypes', 'private_output', 'out_dir'):
        p.add_argument(name)
    a = p.parse_args(argv)
    out_dir, private = os.path.abspath(a.out_dir), os.path.abspath(a.private_output)
    if private.startswith(out_dir + os.sep):
        sys.exit('private_output must not be inside out_dir (out_dir holds the exportable tables).')
    for f in (a.out_dir, a.private_output):
        if os.path.exists(f):
            sys.exit(f'{f} already exists; give a new name.')
    return a


def outcome_records(path, ids):
    """Outcome-defining records of the children in ids, cleaned as in outcome_records.py main()."""
    df = pd.read_parquet(path, columns=['henkilotunnus', 'diagnosis_code', 'reported_start_time',
                                        'contact_start_time'])
    df['id'] = norm(df['henkilotunnus'])
    df = df[df['id'].isin(ids)]
    df = df.loc[~df['diagnosis_code'].isna()].copy()
    no_time = df['reported_start_time'].isna()
    df.loc[no_time, 'reported_start_time'] = df.loc[no_time, 'contact_start_time']
    df = df.assign(diagnosis_code=df['diagnosis_code'].str.split(r'[+*]')).explode('diagnosis_code')
    df['diagnosis_code'] = df['diagnosis_code'].str.replace(r'[#&]', '', regex=True).str.strip()
    df = df[df['diagnosis_code'] != '']
    df['diagnosis_class'] = df['diagnosis_code'].apply(assign_class)
    df = df[df['diagnosis_class'] != '0'].reset_index(drop=True)
    df['subtype'] = df['diagnosis_class'].astype(int).map(SUBTYPES)
    return df


def main(argv=None):
    a = parse_args(argv)
    with pd.HDFStore(a.dataset, mode='r') as store:
        ids = pd.concat([store['train_ids'], store['valid_ids'], store['test_ids']])
        event_info = store['event_info']
    cohort = pd.Index(pd.unique(norm(ids)))
    event_info['id'] = norm(event_info['henkilotunnus'])
    outcome = event_info.drop_duplicates('id').set_index('id')['adverse_outcome'] \
        .reindex(cohort).fillna(0).astype(int)
    cases, controls = outcome.index[outcome == 1], outcome.index[outcome == 0]
    out(f'cohort: {len(cohort)} children, {len(cases)} with the outcome')

    rec = outcome_records(a.diagnoses_parquet, set(cohort))
    birth = pd.read_csv(a.child_info, sep=';', usecols=['henkilotunnus', 'birth_time'])
    birth['id'] = norm(birth['henkilotunnus'])
    rec['birth_time'] = rec['id'].map(birth.drop_duplicates('id').set_index('id')['birth_time'])
    rec['time'] = pd.to_datetime(rec['reported_start_time'])
    days = (rec['time'] - pd.to_datetime(rec['birth_time'])).dt.days
    rec['age'] = (days / 365.25).round(2)
    rec = rec.dropna(subset=['age'])
    by7 = rec[rec['age'] <= LAST_AGE]
    case_rec = by7[by7['id'].isin(cases)]

    first = pd.read_csv(a.first_subtypes)
    first['id'] = norm(first['henkilotunnus'])
    first = first.drop_duplicates('id').set_index('id')['subtype'].reindex(cases)
    earliest = case_rec[case_rec['time'] == case_rec.groupby('id')['time'].transform('min')]
    at_earliest = earliest.groupby('id')['subtype'].agg(set).reindex(cases)
    checks = [
        ('children with the outcome without a record by age 7', len(cases.difference(case_rec['id']))),
        ('children with the outcome whose first-record subtype is not among those of their earliest record',
         int(sum(not isinstance(s, set) or f not in s for f, s in zip(first, at_earliest)))),
        ('children without the outcome with a record by age 7', by7.loc[by7['id'].isin(controls), 'id'].nunique()),
        (f'children with the outcome with a record by day {WINDOW_DAYS}',
         case_rec.loc[case_rec['age'] * 365.25 <= WINDOW_DAYS, 'id'].nunique()),
    ]
    out('\n=== Checks (each must be 0)')
    for label, n in checks:
        out(f'{label}: {masked(n) if n else 0}')
    if any(n for _, n in checks):
        out('\nCHECKS FAILED: nothing written.')
        return 1

    pairs = case_rec[['id', 'subtype']].drop_duplicates().sort_values(['id', 'subtype'])
    per_child = pairs.groupby('id')['subtype'].agg(set)
    n_case = len(cases)
    rows = []
    for name in list(SUBTYPES.values()) + [GROUP[0]]:
        members = GROUP[1] if name == GROUP[0] else {name}
        n_any = int(per_child.map(lambda s: not members.isdisjoint(s)).sum())
        n_first = int(first.isin(members).sum())
        rows.append({'subtype': name, 'children_by_age7': masked(n_any), 'pct_of_outcome_children': pct(n_any, n_case),
                     'differs_from_first_by_1_or_2': 0 < n_any - n_first < 3})
    several = int((per_child.map(len) > 1).sum())
    rows.append({'subtype': 'two or more subtypes', 'children_by_age7': masked(several),
                 'pct_of_outcome_children': pct(several, n_case), 'differs_from_first_by_1_or_2': False})
    tab = pd.DataFrame(rows)
    flagged = tab.loc[tab['differs_from_first_by_1_or_2'], 'subtype'].tolist()
    tab = tab.drop(columns='differs_from_first_by_1_or_2')
    out(f'\n=== Children with the outcome ({n_case}) by every subtype recorded by age {LAST_AGE}')
    out(tab.to_string(index=False))
    out('\nsubtypes whose count here and count by first record differ by 1 or 2 children: '
        + (', '.join(flagged) if flagged else 'none'))

    os.makedirs(a.out_dir)
    tab.to_csv(os.path.join(a.out_dir, 'subtype_counts_by_age7.csv'), index=False)
    pairs.rename(columns={'id': 'henkilotunnus'}).to_csv(a.private_output, index=False)
    out(f'\nper-child file written to {a.private_output} (patient-level, keep it on the platform)')
    with open(os.path.join(a.out_dir, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
