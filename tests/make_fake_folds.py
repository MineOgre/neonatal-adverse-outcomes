"""Made-up fold files in the format of offlabel_90_days_<fold>.h5 (no real data).

    python tests/make_fake_folds.py <new_dir> [--children 160] [--seed 7]

Writes <new_dir>/processed/offlabel_90_days_<fold>.h5 for folds 1-5: df
(henkilotunnus, time_day, variable, value), event_info (henkilotunnus,
adverse_outcome; in the order of the children) and train_ids,
valid_ids, test_ids (60/20/20, a different split per fold). Every variable
type of the real data occurs (_lab, _childmed incl. negative times and zero
doses, _mom, _diagnosis, _ward, _demog with some missing values), as do the
named variables the analyses look for (phenobarbital, the max/min labs).
"""
import argparse
import os

import numpy as np
import pandas as pd

N_FOLDS = 5
LABS = ['S -Fenob_lab', 'cB-pH_lab', 'P -Krea_lab', 'cB-HCO3-St_lab', 'Na_lab', 'K_lab']
CHILDMED = ['N03AA02_childmed', 'J01CA01_childmed']
PRESENCE = ['N02BE01_mom', 'Q90_diagnosis', 'P07_diagnosis', 'NICU_ward']


def records(rng, child, risk):
    rows = []
    for var in LABS:
        for _ in range(rng.integers(0, 6)):
            # up to day 100
            rows.append((child, rng.uniform(0, 100), var, rng.normal(risk, 1.0)))
    for var in CHILDMED:
        for _ in range(rng.integers(0, 4)):
            rows.append((child, rng.uniform(-3, 60), var, float(rng.choice([0.0, 2.5, 5.0, 10.0]))))
    for var in PRESENCE:
        if rng.random() < 0.3 + 0.2 * (risk > 0):
            rows.append((child, float(rng.integers(0, 90)), var, 1.0))
    demog = {'birth_weight_demog': rng.normal(3000 - 600 * risk, 400),
             'gestational_age_demog': rng.normal(270 - 15 * risk, 10),
             'gender_code_demog': float(rng.choice([1, 2, 2]))}
    for var, value in demog.items():
        if rng.random() > 0.1:  # some covariates missing
            rows.append((child, 0.0, var, value))
    rows.append((child, rng.uniform(0, 90), 'cB-pH_lab', rng.normal(risk, 1.0)))  # at least one record
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('output_dir')
    p.add_argument('--children', type=int, default=160)
    p.add_argument('--seed', type=int, default=7)
    a = p.parse_args()
    out = os.path.join(a.output_dir, 'processed')
    os.makedirs(out)
    rng = np.random.default_rng(a.seed)
    children = list(range(100001, 100001 + a.children))  # numeric, like the pseudonymised identifiers
    label = (rng.random(a.children) < 0.2).astype(int)
    rows = [r for c, y in zip(children, label) for r in records(rng, c, 1.0 * y + rng.normal(0, 0.5))]
    df = pd.DataFrame(rows, columns=['henkilotunnus', 'time_day', 'variable', 'value'])
    event_info = pd.DataFrame({'henkilotunnus': children, 'adverse_outcome': label})
    for fold in range(1, N_FOLDS + 1):
        # Stratified 60/20/20 so that every split has children with and without the outcome
        parts = {'train_ids': [], 'valid_ids': [], 'test_ids': []}
        for y in (0, 1):
            members = rng.permutation([c for c, lab in zip(children, label) if lab == y])
            n_train, n_val = int(0.6 * len(members)), int(0.2 * len(members))
            parts['train_ids'] += list(members[:n_train])
            parts['valid_ids'] += list(members[n_train:n_train + n_val])
            parts['test_ids'] += list(members[n_train + n_val:])
        with pd.HDFStore(os.path.join(out, f'offlabel_90_days_{fold}.h5'), mode='w') as store:
            store['df'] = df
            store['event_info'] = event_info
            for key, ids in parts.items():
                store[key] = pd.Series(sorted(int(i) for i in ids))
    print(f'{a.children} children ({label.sum()} with outcome), {len(df)} records, {N_FOLDS} folds in {out}')


if __name__ == '__main__':
    main()
