"""Step 11 - Five-fold splits and the dataset files used for training.

Fold 1 is the split of make_split.py. The children outside its test set are
divided over the test sets of folds 2-5 by a hash of the child identifier, so
each child is in the test set of exactly one fold. The validation set of folds
2-5 is drawn from the children outside the test set, with the same number of
children with and without the outcome as the test set. All fold files hold the
same records and the same variables.
"""
import hashlib
import logging

import numpy as np
import pandas as pd

from paths import DATASET

logging.basicConfig(level=logging.INFO, format="%(message)s")

OBS_NAME = "90_days"
N_FOLDS = 5
SEED = 2025


def hash_group(child_id, n_groups):
    return int(hashlib.sha1(str(child_id).encode()).hexdigest()[:8], 16) % n_groups


def make_fold(fold, event_info, first_test_ids):
    """Train, validation and test children of one of the folds 2..N_FOLDS."""
    rng = np.random.RandomState(SEED)
    label = dict(zip(event_info["henkilotunnus"], event_info["adverse_outcome"]))
    all_ids = np.array(sorted(event_info["henkilotunnus"].unique()))
    candidates = np.setdiff1d(all_ids, np.array(sorted(first_test_ids)))

    group = fold - 2
    test_pos = np.array([i for i in candidates if label[i] == 1 and hash_group(i, N_FOLDS - 1) == group])
    test_neg = np.array([i for i in candidates if label[i] == 0 and hash_group(i, N_FOLDS - 1) == group])
    test_ids = np.sort(np.concatenate((test_pos, test_neg)))

    pool = np.setdiff1d(all_ids, test_ids)
    pool_pos = np.array([i for i in pool if label[i] == 1])
    pool_neg = np.array([i for i in pool if label[i] == 0])
    if len(pool_pos) < len(test_pos) or len(pool_neg) < len(test_neg):
        raise ValueError(f"Fold {fold}: not enough children to draw a validation set matching the test set.")
    valid_pos = pool_pos if len(test_pos) == len(pool_pos) else rng.choice(pool_pos, size=len(test_pos), replace=False)
    valid_neg = pool_neg if len(test_neg) == len(pool_neg) else rng.choice(pool_neg, size=len(test_neg), replace=False)
    valid_ids = np.concatenate((valid_pos, valid_neg))

    train_ids = np.setdiff1d(pool, valid_ids)
    return train_ids, valid_ids, test_ids


def main():
    with pd.HDFStore(f"{DATASET}/processed/offlabel_{OBS_NAME}.h5", mode="r") as store:
        df = store["df"]
        event_info = store["event_info"]
        first_split = [np.array(store[key].tolist()) for key in ("train_ids", "valid_ids", "test_ids")]

    for fold in range(1, N_FOLDS + 1):
        if fold == 1:
            train_ids, valid_ids, test_ids = first_split
        else:
            train_ids, valid_ids, test_ids = make_fold(fold, event_info, first_split[2])

        logging.info(f"\n=== Fold {fold} ===")
        for name, ids in (("train", train_ids), ("validation", valid_ids), ("test", test_ids)):
            sub = event_info[event_info["henkilotunnus"].isin(ids)]
            logging.info(f"{name}: N={len(sub)}, outcome={sub['adverse_outcome'].sum()}, "
                         f"no outcome={(sub['adverse_outcome'] == 0).sum()}")

        with pd.HDFStore(f"{DATASET}/processed/offlabel_{OBS_NAME}_{fold}.h5", mode="w") as store:
            store["df"] = df
            store["event_info"] = event_info
            store["train_ids"] = pd.Series(train_ids, name="id")
            store["valid_ids"] = pd.Series(valid_ids, name="id")
            store["test_ids"] = pd.Series(test_ids, name="id")


if __name__ == "__main__":
    main()
