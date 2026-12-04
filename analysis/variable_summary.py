"""Dataset variable summary by outcome group (manuscript Table "Dataset variable summary", and
the extended version for S2 Table), for the cohort in a dataset file. Aggregates only.

    python analysis/variable_summary.py <offlabel_90_days_1.h5> <out_dir>
        [--child-med-records <child_medications_removed_after_med.csv>] [--newborns <child_newborns.parquet>]
        [--lab-units <clean_labs.parquet>]

<dataset>: any fold file (all hold the same children; raw values, before filling and scaling).
Per input variable and outcome group (without / with the adverse outcome):
  N (Obs.)  children with at least one record (records)
  summary   time-fixed continuous: mean (SD) over children
            time-fixed categorical/ordinal (Apgar, sex, delivery type, number of fetuses): median
            longitudinal continuous (lab, growth, child medication): each child's mean of its
              records, then mean (SD) over children
            treatment time in hospital: each child's total, median over children with a record
            diagnosis: % of all children in the group with the code
  p         Mann-Whitney U on the child-level values (continuous), Fisher's exact test on
            presence (diagnosis); no test for categorical/ordinal and treatment time.
            Benjamini-Hochberg FDR over all tested variables (main table and S2 Table together).
Tests compare children, one value per child (not records), so a child with many records
counts once.
Counts below 3 are shown as "<3", and a summary is left blank when its group has <3 children.
Qualitative tests (every value -1, negative, or 1, positive) are summarised as continuous variables;
a group's summary and the p-value are left blank when fewer than 3 children of the group had a
positive (or a negative) result, because the mean would show that count. The same applies to coded
tests with at least half of the values -1 or 1 (e.g. cultures), counting children with another
value as a third result.

Manuscript table only: sex and delivery type get one row per category
(children with it, % of the group's children with a recorded value), number of fetuses one row
"Multiple birth" (more than one fetus), and gestational age is shown in weeks (days / 7; the test is
unchanged). No test for these rows. With --newborns, rows follow TABLE_LABELS (sex: male only;
forceps merged with vacuum extraction), so that no count below 3 can be found by subtraction. The category names come from --newborns
<child_newborns.parquet> (the most frequent description of each code, all printed); without it the
rows say "code <k>". The extended table (variable_summary_all.csv) is unchanged.

--child-med-records <child_medications_removed_after_med.csv>: child medication codes that the
data processing merged are summarised separately. child_medication.py gives each
record the first listed code it starts with, so budesonide (R03BA02) was counted in R03BA, and
fosphenytoin (N03AB05) is not a model input (no variable in the dataset). The records of these
codes are summed per child and day as in child_medication_to_triplets.py, kept in the observation
window, checked against the dataset's R03BA_childmed records (the two parts must add up to them),
and summarised as R03BA_childmed (without budesonide), R03BA02_childmed and N03AB05_childmed.
Only the summary changes; the dataset and the models are not touched.

Units (column 'unit' of variable_summary_all.csv): laboratory tests, with --lab-units, the most frequent
unit of the test's records in clean_labs.parquet (after the unit harmonisation of lab_results.py; empty
when that is missing, e.g. for qualitative tests); child medications, with --child-med-records, the most
frequent dose unit of the medication's records (after combine_child_medication.py) per kg and day
(child_medication_to_triplets.py sums the dose per kg per day); growth and the time-fixed covariates
from the data processing (growth.py: weight in kg, height in cm). Tests or medications recorded with
more than one unit are printed with their counts. Column 'qualitative': every value -1 or 1.

Writes to <out_dir>:
  variable_summary_all.csv   every input variable (for S2 Table)
  variable_summary_main.csv  the rows of the manuscript table, in its order
  variable_summary_main.tex  the same rows as LaTeX table rows (paste between \\midrule and \\bottomrule);
                             '-' where a value is not shown because of a group below 3
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

MIN_CELL = 3
OUTCOME_COL = 'adverse_outcome'
STATIC_CONT = ['birth_head_circumference_demog', 'birth_height_demog', 'birth_weight_demog', 'gestational_days_demog']
STATIC_ORD = ['apgar_10min_demog', 'apgar_1min_demog', 'apgar_5min_demog', 'delivery_type_code_demog',
              'gender_code_demog', 'number_of_fetuses_demog']
WARD_TOTAL = ['in_hospital_ward']
# units fixed by the data processing (growth.py: weight in kg, height in cm; BMI = kg/m2)
FIXED_UNITS = {'weight_growth': 'kg', 'height_growth': 'cm', 'BMI_growth': 'kg/m2',
               'birth_head_circumference_demog': 'cm', 'birth_height_demog': 'cm', 'birth_weight_demog': 'g',
               'gestational_days_demog': 'days', 'in_hospital_ward': 'days'}
WINDOW_DAYS = 0.25 * 365.25  # observation window of cohort_selection.py (time_day <= this)
SPLIT_FROM, SPLIT_CODE, OWN_CODE = 'R03BA', 'R03BA02', 'N03AB05'
# manuscript table: one row per category, names from child_newborns.parquet (code, description columns)
CATEGORIES = {'gender_code_demog': ('gender_code', 'gender_description'),
              'delivery_type_code_demog': ('delivery_type_code', 'delivery_type_description')}
# manuscript table rows by the description in the data -> table label; categories whose description is not
# listed get no row (no small count can be recovered by subtraction); forceps merged with vacuum extraction
TABLE_LABELS = {'gender_code_demog': {'mies': 'male'},
                'delivery_type_code_demog': {'normal': 'normal', 'vacuum extraction': 'instrumental (vacuum or forceps)',
                                             'forceps': 'instrumental (vacuum or forceps)', 'caesarian': 'caesarean'}}
MULTIPLE = 'number_of_fetuses_demog'  # manuscript table: one row, more than one fetus
WEEKS = 'gestational_days_demog'  # manuscript table: shown in weeks
# manuscript table: (group, label, variable, type label). Rows: the ten time-fixed covariates and the
# time-dependent variables among the 20 most important variables of logistic regression or STraTS by
# perturbation importance (the variables of the importance figure), in the table's order.
MAIN = [
    ('Demographics', 'Head circumference at birth (cm)', 'birth_head_circumference_demog', 'Continuous'),
    ('Demographics', 'Birth length (cm)', 'birth_height_demog', 'Continuous'),
    ('Demographics', 'Birth weight (g)', 'birth_weight_demog', 'Continuous'),
    ('Demographics', 'Gestational age (weeks)', 'gestational_days_demog', 'Continuous'),
    ('Demographics', 'Apgar score (1 min)', 'apgar_1min_demog', 'Ordinal (0--10)'),
    ('Demographics', 'Apgar score (5 min)', 'apgar_5min_demog', 'Ordinal (0--10)'),
    ('Demographics', 'Apgar score (10 min)', 'apgar_10min_demog', 'Ordinal (0--10)'),
    ('Demographics', 'Gender', 'gender_code_demog', 'Categorical'),
    ('Demographics', 'Delivery type', 'delivery_type_code_demog', 'Categorical'),
    ('Demographics', 'Multiple birth', 'number_of_fetuses_demog', 'Binary'),
    ('Hospital', 'Treatment time in hospital (days)', 'in_hospital_ward', 'Days'),
    ('Lab', 'E-MCHC (g/l)', 'E -MCHC_lab', 'Continuous'),
    ('Lab', 'P-CRP (mg/l)', 'P -CRP_lab', 'Continuous'),
    ('Lab', 'P-LupusAk (-)', 'P -LupusAk_lab', 'Qualitative'),
    ('Lab', 'Pt-Hiki-R (mmol/l)', 'Pt-Hiki-R_lab', 'Continuous'),
    ('Lab', 'S-EPO (IU/l)', 'S -EPO_lab', 'Continuous'),
    ('Lab', 'S-FSH (IU/l)', 'S -FSH_lab', 'Continuous'),
    ('Lab', 'S-Fenob (umol/l)', 'S -Fenob_lab', 'Continuous'),
    ('Lab', 'cB-HCO3-St (mmol/l)', 'cB-HCO3-St_lab', 'Continuous'),
    ('Lab', 'fP-PTH (ng/l)', 'fP-PTH_lab', 'Continuous'),
    ('Child medications', 'Insulin (human) (IU/kg/day)', 'A10AB01_childmed', 'Continuous'),
    ('Child medications', 'Phenobarbital (mg/kg/day)', 'N03AA02_childmed', 'Continuous'),
    ('Child medications', 'Levetiracetam (mg/kg/day)', 'N03AX14_childmed', 'Continuous'),
    ('Diagnoses', 'Intracranial haemorrhage of newborn (P52)', 'P52_diagnosis', 'Presence'),
    ('Diagnoses', 'Transitory disorders of carbohydrate metabolism (P70)', 'P70_diagnosis', 'Presence'),
    ('Diagnoses', 'Other disturbances of cerebral status of newborn (P91)', 'P91_diagnosis', 'Presence'),
    ('Diagnoses', 'Disorders of muscle tone of newborn (P94)', 'P94_diagnosis', 'Presence'),
    ('Diagnoses', 'Other congenital malformations of brain (Q04)', 'Q04_diagnosis', 'Presence'),
    ('Diagnoses', 'Other congenital malformations of ear (Q17)', 'Q17_diagnosis', 'Presence'),
    ('Diagnoses', 'Congenital malformation syndromes (Q87)', 'Q87_diagnosis', 'Presence'),
    ('Diagnoses', 'Chromosomal abnormalities (Q90)', 'Q90_diagnosis', 'Presence'),
    ('Diagnoses', 'Encounters for examinations or investigations (Z01)', 'Z01_diagnosis', 'Presence'),
    ('Diagnoses', 'Care involving use of rehabilitation procedures (Z50)', 'Z50_diagnosis', 'Presence'),
    ('Maternal medication', 'Antiepileptics', 'N03A_mom', 'Presence'),
]


def norm(ids):
    return pd.Series(ids).astype(str).str.replace(r'\.0$', '', regex=True).str.strip().values


def masked(n):
    return int(n) if n >= MIN_CELL else f'<{MIN_CELL}'


def kind(variable):
    if variable in STATIC_CONT:
        return 'static_continuous'
    if variable in STATIC_ORD:
        return 'ordinal'
    if variable in WARD_TOTAL:
        return 'ward_total'
    if variable.endswith('_diagnosis') or variable.endswith('_mom'):
        return 'presence'
    return 'continuous'


def bh(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    if len(q):
        order = np.argsort(q)
        ranked = q[order] * len(q) / np.arange(1, len(q) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        adj = np.empty(len(q))
        adj[order] = np.minimum(ranked, 1)
        out[ok] = adj
    return out


def summarise(variable, recs, outcome):
    """recs: the variable's records (id, value). Returns one row (numbers, not yet masked)."""
    k = kind(variable)
    groups = {0: outcome.index[outcome == 0], 1: outcome.index[outcome == 1]}
    row = {'variable': variable, 'kind': k, 'hide_0': False, 'hide_1': False, 'qualitative': False}
    if k == 'ward_total':
        per_child = recs.groupby('id')['value'].sum()
    elif k == 'presence':
        per_child = recs.groupby('id').size().clip(upper=1)
    else:
        per_child = recs.groupby('id')['value'].mean()
    obs = recs.groupby('id').size()
    values = {}
    for g, ids in groups.items():
        have = per_child.index.intersection(ids)
        v = per_child.loc[have]
        row[f'n_{g}'], row[f'obs_{g}'] = len(have), int(obs.reindex(have).sum())
        if k == 'presence':
            row[f'summary_{g}'] = 100 * len(have) / len(ids)
        elif k in ('ordinal', 'ward_total'):
            row[f'summary_{g}'] = float(v.median()) if len(v) else np.nan
        else:
            row[f'summary_{g}'] = float(v.mean()) if len(v) else np.nan
            row[f'sd_{g}'] = float(v.std()) if len(v) > 1 else np.nan
        values[g] = v
    vals = recs['value'].dropna()
    if k == 'continuous' and len(vals) and vals.isin([-1, 1]).mean() >= 0.5:
        # coded test (mostly -1 negative, 1 positive, e.g. cultures): the group mean would show how many
        # children had a positive, a negative or another result
        row['qualitative'] = bool(vals.isin([-1, 1]).all())
        for g, ids in groups.items():
            r = recs[recs['id'].isin(ids)].dropna(subset=['value'])
            counts = [r.loc[r['value'] == 1, 'id'].nunique(), r.loc[r['value'] == -1, 'id'].nunique(),
                      r.loc[~r['value'].isin([-1, 1]), 'id'].nunique()]
            row[f'hide_{g}'] = any(0 < c < MIN_CELL for c in counts)
    row['p'] = np.nan
    if k == 'presence':
        a, b = row['n_0'], row['n_1']
        row['p'] = fisher_exact([[a, len(groups[0]) - a], [b, len(groups[1]) - b]])[1]
    elif k in ('static_continuous', 'continuous') and min(len(values[0]), len(values[1])) >= MIN_CELL:
        row['p'] = mannwhitneyu(values[0], values[1], alternative='two-sided')[1]
    return row


def fmt_p(p):
    if pd.isna(p):
        return ''
    s = f'{p:.2e}' if p < 0.001 else f'{p:.3f}'
    return s + ('*' if p < 0.05 else '')


def fmt_summary(r, g):
    if r[f'n_{g}'] < MIN_CELL or r['hide_0' if g == 0 else 'hide_1']:
        return ''
    s = r[f'summary_{g}']
    if r['kind'] == 'presence':
        return f'{s:.2f}\\%'
    if r['kind'] in ('ordinal', 'ward_total'):
        return f'{s:g}'
    return f'{s:.2f} ({r[f"sd_{g}"]:.2f})'


def category_names(path):
    """{dataset variable: {code: description}}: the most frequent description of each code in
    child_newborns.parquet. Prints every code-description pair with its count (aggregate)."""
    cols = [c for pair in CATEGORIES.values() for c in pair]
    raw = pd.read_parquet(path, columns=cols)
    names = {}
    for variable, (code_col, desc_col) in CATEGORIES.items():
        pairs = raw.groupby([code_col, desc_col]).size().sort_values(ascending=False)
        print(f'{code_col} -> {desc_col} (rows in {os.path.basename(path)}):')
        for (code, desc), n in pairs.items():
            print(f'  {code}: {desc} ({masked(n)})')
        names[variable] = {}
        for (code, desc), _ in pairs.items():
            names[variable].setdefault(float(pd.to_numeric(code)), str(desc))
    return names


def category_rows(variable, recs, outcome, names):
    """Manuscript rows for a categorical covariate (one per code) or for multiple birth: children with
    the category per outcome group and % of the group's children with a recorded value."""
    per_child = recs.drop_duplicates('id').set_index('id')['value'].dropna()
    if variable == MULTIPLE:
        cats = [('Multiple birth (more than one fetus)', per_child > 1)]
    elif names and variable in TABLE_LABELS:
        labels = {}  # table label -> codes, in code order
        for code in sorted(per_child.unique()):
            desc = names.get(code)
            if desc in TABLE_LABELS[variable]:
                labels.setdefault(TABLE_LABELS[variable][desc], []).append(code)
            else:
                print(f'{variable}: code {code:g} ({desc}) has no table row')
        cats = [(lab, per_child.isin(codes)) for lab, codes in labels.items()]
    else:
        cats = [(f'{names.get(code, f"code {code:g}")}', per_child == code) for code in sorted(per_child.unique())]
    rows = []
    for label, hit in cats:
        row = {'label': label}
        for g in (0, 1):
            ids = per_child.index.intersection(outcome.index[outcome == g])
            n = int(hit.loc[ids].sum())
            row[f'n_{g}'] = n
            row[f'summary_{g}'] = f'{100 * n / len(ids):.2f}\\%' if n >= MIN_CELL and len(ids) else ''
        if min(row['n_0'], row['n_1']) < MIN_CELL:
            print(f'WARNING {variable} {label}: a count below {MIN_CELL}; check the other categories '
                  f'do not reveal it by subtraction')
        rows.append(row)
    return rows


def split_child_medication(df, med):
    """df: dataset records (id, time_day, variable, value); med: child medication records
    (henkilotunnus, start_time, birth_time, atc_code, standardized_atc, dose_per_kg).
    Returns df with R03BA_childmed split into R03BA (rest) and R03BA02, and N03AB05 added."""
    med = med[med['standardized_atc'].isin([SPLIT_FROM, OWN_CODE])].copy()
    med['id'] = norm(med['henkilotunnus'])
    med = med[med['id'].isin(set(df['id']))]
    start = pd.to_datetime(med['start_time'], utc=True).dt.tz_localize(None)
    med['time_day'] = (start - pd.to_datetime(med['birth_time'], errors='coerce')).dt.days
    med = med[med['time_day'] <= WINDOW_DAYS]
    med['code'] = np.where(med['atc_code'].astype(str).str.startswith(SPLIT_CODE), SPLIT_CODE, med['standardized_atc'])
    daily = med.groupby(['id', 'time_day', 'code'], as_index=False)['dose_per_kg'].sum()
    daily = daily[daily['dose_per_kg'].notna() & (daily['dose_per_kg'] != 0)]

    # check: the R03BA parts add up to the dataset's records (same child-days, same values)
    whole = df[df['variable'] == f'{SPLIT_FROM}_childmed'].copy()
    whole['time_day'] = whole['time_day'].round().astype(int)
    whole = whole.set_index(['id', 'time_day'])['value']
    parts = daily[daily['code'].isin([SPLIT_FROM, SPLIT_CODE])].groupby(['id', 'time_day'])['dose_per_kg'].sum()
    parts = parts[parts != 0]
    both = pd.concat([whole.rename('dataset'), parts.rename('parts')], axis=1)
    bad = both.isna().any(axis=1) | ~np.isclose(both['dataset'], both['parts'], rtol=1e-6, atol=1e-9)
    print(f'{SPLIT_FROM} check: {len(whole)} child-days in the dataset, {len(parts)} rebuilt, {int(bad.sum())} differ')
    if bad.any():
        raise SystemExit(f'{SPLIT_FROM} records do not match the dataset; split not made')

    new = daily.rename(columns={'dose_per_kg': 'value'})
    new['variable'] = new['code'] + '_childmed'
    if f'{OWN_CODE}_childmed' in set(df['variable']):
        new = new[new['code'] != OWN_CODE]
    for c in [SPLIT_FROM, SPLIT_CODE, OWN_CODE]:
        sub = new[new['code'] == c]
        print(f'{c}_childmed: {sub["id"].nunique()} children, {len(sub)} child-days')
    keep = df[df['variable'] != f'{SPLIT_FROM}_childmed']
    return pd.concat([keep, new[['id', 'time_day', 'variable', 'value']]], ignore_index=True)


def most_frequent_units(counts, name, suffix=''):
    """counts: Series indexed by (key, unit) -> records. {name(key): most frequent unit + suffix} ('' when
    that unit is missing); keys with more than one unit are printed with their counts (aggregate)."""
    units = {}
    for key, sub in counts.groupby(level=0):
        sub = sub.droplevel(0).sort_values(ascending=False)
        top = sub.index[0]
        units[name(key)] = '' if pd.isna(top) or str(top).strip() == '' else f'{top}{suffix}'
        if len(sub) > 1:
            print(f'{name(key)}: more than one unit: ' +
                  ', '.join(f'{"(none)" if pd.isna(u) else u} ({masked(n)})' for u, n in sub.items()))
    return units


def lab_units(path, variables):
    """{lab variable: unit} from clean_labs.parquet, for the tests in the dataset."""
    raw = pd.read_parquet(path, columns=['study_abbreviation', 'unit'])
    raw = raw[(raw['study_abbreviation'].astype(str) + '_lab').isin(variables)]
    counts = raw.groupby(['study_abbreviation', 'unit'], dropna=False).size()
    return most_frequent_units(counts, lambda t: f'{t}_lab')


def medication_units(med):
    """{child medication variable: dose unit per kg and day} from the child medication records; codes as
    in the dataset (standardized_atc) and as split by split_child_medication (budesonide)."""
    code = np.where(med['atc_code'].astype(str).str.startswith(SPLIT_CODE), SPLIT_CODE, med['standardized_atc'])
    counts = med.assign(code=code).groupby(['code', 'dose_unit'], dropna=False).size()
    return most_frequent_units(counts, lambda c: f'{c}_childmed', '/kg/day')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('out_dir')
    p.add_argument('--child-med-records', dest='child_med_records', default=None)
    p.add_argument('--newborns', default=None, help='child_newborns.parquet, for the category names')
    p.add_argument('--lab-units', dest='lab_units', default=None, help='clean_labs.parquet, for the lab units')
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with pd.HDFStore(a.dataset, mode='r') as store:
        df = store['df'][['henkilotunnus', 'time_day', 'variable', 'value']].copy()
        events = store['event_info']
    events['id'] = norm(events['henkilotunnus'])
    outcome = events.drop_duplicates('id').set_index('id')[OUTCOME_COL].astype(int)
    df['id'] = norm(df['henkilotunnus'])
    df = df[df['id'].isin(outcome.index)]
    df['value'] = pd.to_numeric(df['value'], errors='coerce')
    units = dict(FIXED_UNITS)
    if a.child_med_records:
        cols = ['henkilotunnus', 'start_time', 'birth_time', 'atc_code', 'standardized_atc', 'dose_per_kg']
        has_unit = 'dose_unit' in pd.read_csv(a.child_med_records, sep=';', nrows=0).columns
        med = pd.read_csv(a.child_med_records, sep=';', usecols=cols + (['dose_unit'] if has_unit else []))
        df = split_child_medication(df, med)
        if has_unit:
            units.update(medication_units(med))
    if a.lab_units:
        units.update(lab_units(a.lab_units, set(df['variable'])))
    print(f'children {len(outcome)}, with the outcome {int(outcome.sum())}; variables {df["variable"].nunique()}')

    rows = [summarise(v, d, outcome) for v, d in df.groupby('variable')]
    full = pd.DataFrame(rows)
    full['p_fdr'] = bh(full['p'])
    out = pd.DataFrame({
        'variable': full['variable'], 'kind': full['kind'],
        'n_without': [masked(n) for n in full['n_0']], 'obs_without': [masked(n) for n in full['obs_0']],
        'n_with': [masked(n) for n in full['n_1']], 'obs_with': [masked(n) for n in full['obs_1']],
        'summary_without': [fmt_summary(r, 0) for _, r in full.iterrows()],
        'summary_with': [fmt_summary(r, 1) for _, r in full.iterrows()],
        'p_fdr': ['' if h0 or h1 else fmt_p(x) for x, h0, h1 in zip(full['p_fdr'], full['hide_0'], full['hide_1'])],
        'unit': [units.get(v, '') for v in full['variable']], 'qualitative': full['qualitative']})
    out.to_csv(os.path.join(a.out_dir, 'variable_summary_all.csv'), index=False)

    by_var = out.set_index('variable')
    nums = full.set_index('variable')
    names = category_names(a.newborns) if a.newborns else {}
    main_rows, tex, last = [], [], None
    for group, label, variable, type_label in MAIN:
        if variable not in by_var.index:
            print(f'not in the data: {variable} ({label}); row left out')
            continue
        if group != last:
            tex.append(f'\\multicolumn{{7}}{{l}}{{\\textbf{{{group}}}}} \\\\')
            last = group
        if variable in CATEGORIES or variable == MULTIPLE:
            for c in category_rows(variable, df[df['variable'] == variable], outcome, names.get(variable, {})):
                n0, n1 = masked(c['n_0']), masked(c['n_1'])
                row_label = c['label'] if variable == MULTIPLE else f"{label}: {c['label']}"
                main_rows.append({'group': group, 'label': row_label, 'variable': variable, 'kind': 'category',
                                  'n_without': n0, 'n_with': n1, 'summary_without': c['summary_0'],
                                  'summary_with': c['summary_1'], 'p_fdr': ''})
                tex.append(f'{row_label} & {type_label} & {n0} & {n1} & {c["summary_0"]} & {c["summary_1"]} &  \\\\')
            continue
        r = by_var.loc[variable].copy()
        if variable == WEEKS:
            w = nums.loc[variable].copy()
            for g in (0, 1):
                w[f'summary_{g}'] = w[f'summary_{g}'] / 7
                w[f'sd_{g}'] = w[f'sd_{g}'] / 7
            r['summary_without'], r['summary_with'] = fmt_summary(w, 0), fmt_summary(w, 1)
        main_rows.append({'group': group, 'label': label, 'variable': variable, **r.to_dict()})
        tested = r.kind not in ('ordinal', 'ward_total')
        tex.append(f'{label} & {type_label} & {r.n_without} ({r.obs_without}) & {r.n_with} ({r.obs_with}) & '
                   f'{r.summary_without or "-"} & {r.summary_with or "-"} & '
                   f'{r.p_fdr or ("-" if tested else "")} \\\\')
    pd.DataFrame(main_rows).to_csv(os.path.join(a.out_dir, 'variable_summary_main.csv'), index=False)
    with open(os.path.join(a.out_dir, 'variable_summary_main.tex'), 'w') as f:
        f.write('\n'.join(tex).replace(f'<{MIN_CELL}', f'$<${MIN_CELL}') + '\n')
    print(pd.DataFrame(main_rows)[['label', 'n_without', 'n_with', 'summary_without', 'summary_with',
                                   'p_fdr']].to_string(index=False))
    print(f'-> {a.out_dir}')


if __name__ == '__main__':
    main()
