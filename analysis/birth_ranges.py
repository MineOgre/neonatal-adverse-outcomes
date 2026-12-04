"""Implausible birth measurements, for the descriptive statistics of the dataset.

    python analysis/birth_ranges.py check <processed_dir>
    python analysis/birth_ranges.py write <processed_dir> <new_dataset_dir>

check: per variable, the number of children outside the plausible range, split into bands that
show whether the values look like another unit (e.g. birth weight in kg, head circumference in mm),
and per fold test set. Counts only; counts of 1-2 are shown as "<3".

write: copies offlabel_90_days_<fold>.h5 (all keys) to <new_dataset_dir>/processed/. Birth
weights below KG_BELOW are taken as kilograms and multiplied by 1000; the remaining out-of-range
values of these variables are removed, so they are missing. The copy is the input of
variable_summary.py (Table "Dataset variable summary" and S2 Table); the models were trained on
the fold files as built by data_processing/.

The ranges (plausible limits at birth):
"""
import os
import sys

import pandas as pd

RANGES = {
    "birth_weight_demog": (300, 6500),             # g
    "birth_height_demog": (25, 65),                # cm
    "birth_head_circumference_demog": (18, 45),    # cm
    "gestational_days_demog": (154, 315),          # days (22-45 weeks)
}
BANDS = {  # below-range and above-range bands for the check
    "birth_weight_demog": [0, 10, 100, 300, 6500, 10000, float("inf")],
    "birth_height_demog": [0, 1, 25, 65, 100, float("inf")],
    "birth_head_circumference_demog": [0, 1, 18, 45, 100, float("inf")],
    "gestational_days_demog": [0, 45, 154, 315, float("inf")],
}
N_FOLDS = 5
KG_BELOW = 10  # birth weight below this is in kg
__doc__ += "".join(f"\n    {v}: {lo}-{hi}" for v, (lo, hi) in RANGES.items())


def small(n):
    return "<3" if 0 < n < 3 else str(int(n))


def path(d, fold):
    return os.path.join(d, f"offlabel_90_days_{fold}.h5")


def per_child(df, v):
    x = df[df["variable"] == v].groupby("henkilotunnus")["value"].first()
    x.index = x.index.astype(str)
    return x


def check(processed):
    df = pd.read_hdf(path(processed, 1), "df")
    tests = {k: set(pd.read_hdf(path(processed, k), "test_ids").squeeze().astype(str))
             for k in range(1, N_FOLDS + 1)}
    for v, (lo, hi) in RANGES.items():
        x = per_child(df, v)
        print(f"\n{v}: {len(x)} children, plausible {lo}-{hi}")
        bands = pd.cut(x, BANDS[v], right=False).value_counts().sort_index()
        for interval, n in bands.items():
            inside = interval.left >= lo and interval.right <= hi
            print(f"  [{interval.left:g}, {interval.right:g}){'  (plausible)' if inside else ''}: {small(n)}")
        out = (x < lo) | (x > hi)
        print("  outside, per fold test set:",
              "; ".join(f"fold {k} {small(out[x.index.isin(t)].sum())}" for k, t in tests.items()))


def write(processed, new_dataset):
    target = os.path.join(new_dataset, "processed")
    if os.path.exists(target):
        sys.exit(f"{target} exists; give a new folder.")
    os.makedirs(target)
    for fold in range(1, N_FOLDS + 1):
        with pd.HDFStore(path(processed, fold), mode="r") as src:
            parts = {k.lstrip("/"): src[k] for k in src.keys()}
        df = parts["df"].copy()
        kg = (df["variable"] == "birth_weight_demog") & (df["value"] < KG_BELOW)
        df.loc[kg, "value"] = df.loc[kg, "value"] * 1000
        drop = pd.Series(False, index=df.index)
        for v, (lo, hi) in RANGES.items():
            rows = df["variable"] == v
            drop |= rows & ((df["value"] < lo) | (df["value"] > hi))
        parts["df"] = df[~drop]
        with pd.HDFStore(path(target, fold), mode="w") as dst:
            for k, val in parts.items():
                dst[k] = val
        print(f"fold {fold}: {int(kg.sum())} birth weights converted from kg, "
              f"{int(drop.sum())} records removed of {len(df)}")
    print(f"written to {target}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "check":
        check(a[1])
    elif len(a) == 3 and a[0] == "write":
        write(a[1], a[2])
    else:
        sys.exit(__doc__)
