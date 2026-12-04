"""Descriptive tables of the cohort in a dataset file (entry routes, gestational
age, timing of the first adverse outcome, model inputs, missing time-fixed covariates).

    python analysis/cohort_description.py <dataset.h5> <processed_dir> <ward_parquet> <out_dir> \
        --private-dir <dir> [--nicu-codes 123,456] [--intensive-care-codes 1116031]

<dataset.h5>: offlabel_90_days.h5 or any fold file (all hold the same children).
<processed_dir>: saved_processed_data of the data processing (child_info.csv,
major_diagnoses.csv, diagnosis_subtypes_per_child.csv, mother_medication_by_child.csv).
<ward_parquet>: child_ward_treatment.parquet (raw ward stays).

Writes to <out_dir>, aggregate only, counts below 3 shown as "<3":
  route_table.csv           entry route: neonatal ward and/or maternal medication, and a stay
                            on the neonatal intensive care unit; n, %, gestational age,
                            outcome prevalence
  ga_overall.csv            gestational age of the whole cohort, and where it came from
  age_at_first_outcome.csv  age at the first outcome record, overall and by its subtype
  subtype_counts.csv        children per outcome subtype (ever, and as first outcome), with %
                            of the children with the outcome; also visual or hearing together
  predictor_variables.csv   every model input variable, its source and how many children have it
  static_missing.csv        children without a value for each time-fixed covariate
  summary.txt               all of the above, with window checks
and to --private-dir (PATIENT-LEVEL, keep it on the secure platform):
  first_outcome_subtype.csv  henkilotunnus, subtype of the first outcome record, for
                             outcome_subtype_sensitivity.py --subtypes
  subgroups.csv              henkilotunnus and 0/1 columns ward_only, medication_only, both,
                             nicu, for outcome_subtype_sensitivity.py --subgroups
--private-dir must not be inside <out_dir>.

Neonatal ward: any stay on a ward whose name contains "vastasynty" (newborn), or,
with --nicu-codes, on the listed ward codes; a child with neither route but a stay on
another ward also counts here (summary.txt gives how many, for a footnote). Neonatal intensive care (nicu): any
stay on the ward codes of --intensive-care-codes (default 1116031, Saari, the
only neonatal intensive care unit among the wards, per the clinical team); a
subset of the neonatal-ward children, so it overlaps the routes.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

MIN_CELL = 3
WINDOW_DAYS = 90
NAME_KEY = 'vastasynty'
INTENSIVE_CARE_CODES = '1116031'  # Vastasyntyneiden teho-osasto Saari
# diagnosis_class of outcome_records.py
SUBTYPES = {1: 'cerebral_palsy', 2: 'epilepsy', 3: 'intellectual_disability', 4: 'autism',
            5: 'visual', 6: 'hearing'}
SUBTYPE_COLUMNS = {1: 'cerebral_palsy', 2: 'epilepsy', 3: 'intellectual_disability',
                   4: 'autism_spectrum_disorder', 5: 'visual_impairment', 6: 'hearing_impairment'}
OUTCOME_ICD3 = ['G80', 'G40', 'F70', 'F71', 'F72', 'F73', 'F78', 'F79', 'F84', 'H53', 'H54', 'H90']
CHECK_CODES = ['P36', 'P59', 'P74', 'E86']  # diagnosis codes whose share of the cohort is listed
STATIC = ['gender_code', 'delivery_type_code', 'gestational_days', 'birth_weight', 'birth_height',
          'birth_head_circumference', 'apgar_1min', 'apgar_5min', 'apgar_10min', 'number_of_fetuses']

lines = []


def out(s=''):
    print(s)
    lines.append(str(s))


def norm(ids):
    """One identifier format in every file (some files store them as floats)."""
    return pd.Series(ids).astype(str).str.replace(r'\.0$', '', regex=True).str.strip().values


def masked(n):
    return f'<{MIN_CELL}' if 0 < n < MIN_CELL else int(n)


def pct(n, d):
    """Percentage; blank when the count is 1-2 (a small cell must not show through its percentage)."""
    if 0 < n < MIN_CELL:
        return ''
    return round(100 * n / d, 1) if d else np.nan


def med_iqr(x, digits=1):
    x = pd.Series(x).dropna()
    if len(x) < MIN_CELL:
        return ''
    q = x.quantile([0.25, 0.5, 0.75]).round(digits)
    return f'{q.iloc[1]} [{q.iloc[0]}, {q.iloc[2]}]'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('processed_dir')
    p.add_argument('ward_parquet')
    p.add_argument('out_dir')
    p.add_argument('--private-dir', dest='private_dir', required=True)
    p.add_argument('--nicu-codes', dest='nicu_codes', default=None)
    p.add_argument('--intensive-care-codes', dest='intensive_care_codes', default=INTENSIVE_CARE_CODES)
    a = p.parse_args()
    out_dir, private = os.path.abspath(a.out_dir), os.path.abspath(a.private_dir)
    if private == out_dir or private.startswith(out_dir + os.sep):
        sys.exit('--private-dir must not be inside out_dir (out_dir holds the exportable tables).')
    for d in (a.out_dir, a.private_dir):
        if os.path.exists(d):
            sys.exit(f'{d} already exists; give a new folder name.')
    return a


def ga_row(label, d, n_cohort):
    ga = d['ga_days'].dropna()
    n, n_out = len(d), int(d['outcome'].sum())
    return {'group': label, 'n': masked(n), 'pct_of_cohort': pct(n, n_cohort),
            'ga_weeks_median_iqr': med_iqr(ga / 7),
            'pct_lt37wk': pct((ga < 259).sum(), len(ga)) if len(ga) >= MIN_CELL else '',
            'pct_lt32wk': pct((ga < 224).sum(), len(ga)) if len(ga) >= MIN_CELL else '',
            'outcome_n': masked(n_out),
            'outcome_prevalence_pct': pct(n_out, n) if n_out >= MIN_CELL else ''}


def age_row(label, x):
    x = x.dropna()
    ok = len(x) >= MIN_CELL
    return {'group': label, 'n': masked(len(x)), 'age_years_median_iqr': med_iqr(x),
            'p5': round(x.quantile(0.05), 1) if ok else '', 'p95': round(x.quantile(0.95), 1) if ok else '',
            'pct_by_2y': pct((x <= 2).sum(), len(x)) if ok else '',
            'pct_by_7y': pct((x <= 7).sum(), len(x)) if ok else ''}


def main():
    a = parse_args()
    os.makedirs(a.out_dir)
    with pd.HDFStore(a.dataset, mode='r') as store:
        ids = pd.concat([store['train_ids'], store['valid_ids'], store['test_ids']])
        event_info = store['event_info']
        records = store['df']
    cohort = pd.Index(pd.unique(norm(ids)))
    n = len(cohort)
    event_info['id'] = norm(event_info['henkilotunnus'])
    d = pd.DataFrame(index=cohort)
    d['outcome'] = event_info.drop_duplicates('id').set_index('id')['adverse_outcome'] \
        .reindex(cohort).fillna(0).astype(int)
    n_outcome = int(d['outcome'].sum())
    out(f'=== Cohort: {n} children, {n_outcome} with the outcome ({pct(n_outcome, n)}%)')

    child = pd.read_csv(os.path.join(a.processed_dir, 'child_info.csv'), sep=';')
    child['id'] = norm(child['henkilotunnus'])
    child = child.drop_duplicates('id').set_index('id').reindex(cohort)
    out(f'child_info: {int(child["birth_time"].notna().sum())} of the cohort found')
    d['birth'] = pd.to_datetime(child['birth_time'], errors='coerce')
    d['ga_days'] = pd.to_numeric(child['gestational_days'], errors='coerce')

    # 1. Entry routes
    med = pd.read_csv(os.path.join(a.processed_dir, 'mother_medication_by_child.csv'))
    d['med'] = d.index.isin(norm(med['lapsi_henkilotunnus']))
    ward = pd.read_parquet(a.ward_parquet)
    ward['id'] = norm(ward['henkilotunnus'])
    ward = ward[ward['id'].isin(cohort)]
    if a.nicu_codes:
        codes = [c.strip() for c in a.nicu_codes.split(',')]
        neonatal = pd.Series(norm(ward['office_code']), index=ward.index).isin(codes)
        rule = f'ward code in {codes}'
    else:
        neonatal = ward['office_description'].str.contains(NAME_KEY, case=False, na=False)
        rule = f'ward name contains "{NAME_KEY}"'
    d['neo'] = d.index.isin(ward.loc[neonatal, 'id'])
    # A child with neither route but a stay on another ward (e.g. maternity ward, then a paediatric
    # ward) counts in the ward route, so that the routes cover the cohort and no "neither" cell remains
    other_ward = ~d['neo'] & ~d['med'] & d.index.isin(ward['id'])
    d['neo'] |= other_ward
    icu_codes = [c.strip() for c in a.intensive_care_codes.split(',')]
    icu = pd.Series(norm(ward['office_code']), index=ward.index).isin(icu_codes)
    d['nicu'] = d.index.isin(ward.loc[icu, 'id'])
    out(f'\n=== Entry routes (neonatal ward: {rule}; intensive care: ward code in {icu_codes})')
    out('wards counted: ' + '; '.join(sorted(ward.loc[neonatal, 'office_description'].astype(str).unique())))
    out(f'counted in the ward route through a stay on another ward (no newborn ward, no maternal medication): '
        f'{masked(int(other_ward.sum()))}  <- footnote to "Neonatal ward only"')
    everyone = pd.Series(True, index=d.index)
    groups = [('Neonatal ward only', d['neo'] & ~d['med']), ('Maternal medication only', ~d['neo'] & d['med']),
              ('Both', d['neo'] & d['med']), ('Neither', ~d['neo'] & ~d['med']),
              ('Any neonatal ward', d['neo']), ('Any maternal medication', d['med']),
              ('Neonatal intensive care unit (any stay)', d['nicu']), ('All', everyone)]
    route = pd.DataFrame([ga_row(label, d[mask], n) for label, mask in groups])
    route.to_csv(os.path.join(a.out_dir, 'route_table.csv'), index=False)
    out(route.to_string(index=False))

    # 2. Gestational age; child_info.py fills a missing value from a supplementary file, else 40 weeks
    ga = d['ga_days'].dropna()
    recorded = child['gestational_age'].notna()
    supplementary = ~recorded & child['gestaatio_ika_pva'].notna()
    ga_tab = pd.DataFrame([{
        'n': len(ga), 'missing': masked(d['ga_days'].isna().sum()),
        'weeks_median_iqr': med_iqr(ga / 7), 'days_mean_sd': f'{ga.mean():.2f} ({ga.std():.2f})',
        'pct_lt37wk': pct((ga < 259).sum(), len(ga)), 'pct_32_to_36wk': pct(((ga >= 224) & (ga < 259)).sum(), len(ga)),
        'pct_28_to_31wk': pct(((ga >= 196) & (ga < 224)).sum(), len(ga)), 'pct_lt28wk': pct((ga < 196).sum(), len(ga)),
        'from_birth_register': masked(recorded.sum()), 'from_supplementary_file': masked(supplementary.sum()),
        'set_to_40_weeks': masked((~recorded & ~supplementary).sum())}])
    ga_tab.to_csv(os.path.join(a.out_dir, 'ga_overall.csv'), index=False)
    out('\n=== Gestational age, whole cohort (later corrections may replace a filled-in value)')
    out(ga_tab.T.to_string(header=False))
    for label, value in ((0, 'no outcome'), (1, 'outcome')):
        x = d.loc[d['outcome'] == label, 'ga_days']
        out(f'  {value}: GA days mean (SD) {x.mean():.2f} ({x.std():.2f})')

    # 3. Age at the first outcome record (the record that defines the label)
    major = pd.read_csv(os.path.join(a.processed_dir, 'major_diagnoses.csv'))
    major['id'] = norm(major['henkilotunnus'])
    major = major.drop_duplicates('id').set_index('id')
    cases = d.index[d['outcome'] == 1]
    first = major.reindex(cases)
    age = pd.to_numeric(first['diagnosis_age'], errors='coerce')
    first_subtype = pd.to_numeric(first['diagnosis_class'], errors='coerce').map(SUBTYPES)
    out('\n=== Age at the first outcome record')
    out(f'children with the outcome but no outcome record: {masked(age.isna().sum())}; '
        f'children without the outcome but with a record: {masked(d.index[d["outcome"] == 0].isin(major.index).sum())}')
    out(f'WINDOW CHECK: first record by day {WINDOW_DAYS}: {masked((age * 365.25 <= WINDOW_DAYS).sum())}; '
        f'after age 7: {masked((age > 7).sum())}')
    rows = [age_row('All children with the outcome', age)]
    rows += [age_row(f'first outcome: {s}', age[first_subtype == s]) for s in SUBTYPES.values()]
    age_tab = pd.DataFrame(rows)
    age_tab.to_csv(os.path.join(a.out_dir, 'age_at_first_outcome.csv'), index=False)
    out(age_tab.to_string(index=False))

    subtypes = pd.read_csv(os.path.join(a.processed_dir, 'diagnosis_subtypes_per_child.csv'))
    subtypes['id'] = norm(subtypes['henkilotunnus'])
    subtypes = subtypes.drop_duplicates('id').set_index('id').reindex(cases)
    def sub_row(label, ever, first=None):
        row = {'subtype': label, 'children_with_it': masked(ever.sum()),
               'pct_of_outcome_children': pct(ever.sum(), len(cases)) if ever.sum() >= MIN_CELL else '',
               'as_first_outcome': '', 'pct_first_of_outcome_children': ''}
        if first is not None:
            row['as_first_outcome'] = masked(first.sum())
            row['pct_first_of_outcome_children'] = pct(first.sum(), len(cases)) if first.sum() >= MIN_CELL else ''
        return row
    sub_rows = [sub_row(SUBTYPES[k], subtypes[c] > 0, first_subtype == SUBTYPES[k]) for k, c in SUBTYPE_COLUMNS.items()]
    sub_rows.append(sub_row('visual or hearing', (subtypes['visual_impairment'] > 0) | (subtypes['hearing_impairment'] > 0),
                            first_subtype.isin(['visual', 'hearing'])))
    sub_rows.append(sub_row('only visual or hearing (no other subtype)',
                            ((subtypes['visual_impairment'] > 0) | (subtypes['hearing_impairment'] > 0))
                            & (subtypes[[SUBTYPE_COLUMNS[k] for k in (1, 2, 3, 4)]] > 0).sum(axis=1).eq(0)))
    sub_tab = pd.DataFrame(sub_rows)
    sub_tab.to_csv(os.path.join(a.out_dir, 'subtype_counts.csv'), index=False)
    out(sub_tab.to_string(index=False))
    n_types = subtypes['n_diagnosis_types'].value_counts().sort_index()
    out('subtypes per child: ' + ', '.join(f'{int(k)}: {masked(v)}' for k, v in n_types.items()))

    # 4. Model inputs
    records['id'] = norm(records['henkilotunnus'])
    records = records[records['id'].isin(cohort)]
    variables = records.groupby('variable')['id'].nunique().rename('children').sort_values(ascending=False)
    variables = variables.reset_index()
    variables['source'] = variables['variable'].str.rsplit('_', n=1).str[-1]
    variables['pct_of_cohort'] = (100 * variables['children'] / n).round(2)
    variables['children'] = variables['children'].map(masked)
    variables.to_csv(os.path.join(a.out_dir, 'predictor_variables.csv'), index=False)
    out(f'\n=== Model inputs: {len(variables)} variables')
    out('per source: ' + ', '.join(f'{k}={v}' for k, v in variables['source'].value_counts().items()))
    diagnoses = variables[variables['source'] == 'diagnosis']
    leak = diagnoses[diagnoses['variable'].str[:3].isin(OUTCOME_ICD3)]
    out('outcome-defining codes among the inputs (must be none): ' + (', '.join(leak['variable']) or 'none'))
    for code in CHECK_CODES:
        hit = diagnoses[diagnoses['variable'].str.startswith(code)]
        out(f'  {code}: ' + (', '.join(f'{r.variable} ({r.pct_of_cohort}%)' for r in hit.itertuples())
                             or 'not a model input'))
    timed = records[~records['variable'].str.endswith('_demog')]
    out(f'WINDOW CHECK: time_day of the time-dependent records {timed["time_day"].min():.2f} to '
        f'{timed["time_day"].max():.2f}; after day {WINDOW_DAYS}: {masked((timed["time_day"] > WINDOW_DAYS).sum())}')
    before = timed.loc[timed['time_day'] < 0, 'variable'].str.rsplit('_', n=1).str[-1].value_counts()
    out('records before day 0, per source: ' + (', '.join(f'{k}={masked(v)}' for k, v in before.items()) or 'none'))

    # 5. Time-fixed covariates without a value (child_info_to_triplets.py leaves them out)
    static = records[records['variable'].str.endswith('_demog')]
    rows = []
    for v in STATIC:
        has = d.index.isin(static.loc[static['variable'] == v + '_demog', 'id'])
        miss = ~has
        rows.append({'covariate': v, 'missing_n': masked(miss.sum()), 'missing_pct': pct(miss.sum(), n),
                     'missing_pct_outcome': pct((miss & (d['outcome'] == 1)).sum(), n_outcome),
                     'missing_pct_no_outcome': pct((miss & (d['outcome'] == 0)).sum(), n - n_outcome)})
    static_tab = pd.DataFrame(rows)
    static_tab.to_csv(os.path.join(a.out_dir, 'static_missing.csv'), index=False)
    out('\n=== Time-fixed covariates without a value')
    out(static_tab.to_string(index=False))

    # Patient-level file for outcome_subtype_sensitivity.py
    os.makedirs(a.private_dir)
    pd.DataFrame({'henkilotunnus': first.index, 'subtype': first_subtype.values}).dropna().to_csv(
        os.path.join(a.private_dir, 'first_outcome_subtype.csv'), index=False)
    pd.DataFrame({'henkilotunnus': d.index, 'ward_only': (d['neo'] & ~d['med']).astype(int).values,
                  'medication_only': (~d['neo'] & d['med']).astype(int).values,
                  'both': (d['neo'] & d['med']).astype(int).values, 'nicu': d['nicu'].astype(int).values}).to_csv(
        os.path.join(a.private_dir, 'subgroups.csv'), index=False)
    out(f'\nper-child subtype and subgroup files written to {a.private_dir}/ (patient-level, keep them on the platform)')

    with open(os.path.join(a.out_dir, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
