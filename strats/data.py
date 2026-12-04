"""Fold data for STraTS: fine-tuning / training without pretraining, and pretraining.

Each child's records become a sequence of (time, variable, value) triplets plus a
vector of time-fixed (_demog) covariates. Values are standardised per variable
with training statistics; times are scaled to [-1, 1] with the training range.

Notes:
  - max_obs -1 keeps all records of each child.
  - Missing time-fixed covariates: Apgar scores are filled by the clinical rules,
    the others with the training mean, and head circumference and birth length
    get a "not recorded" covariate (covariates.py).
  - Pretraining uses the children with at least two different time points.
  - In pretraining, a variable with a single training value is left
    unstandardised (its standard deviation is 0).
  - In pretraining, one random variable of a child with one observation per
    variable stays visible (hiding all would mask every attention key).
"""
import json
import os
import pickle
import re

import numpy as np
import pandas as pd
import torch

from batching import BatchCycler
from covariates import fill_covariates

STATIC_SUFFIX = '_demog'


def read_fold(data_dir, dataset, fold):
    with pd.HDFStore(os.path.join(data_dir, f'{dataset}_{fold}.h5'), mode='r') as store:
        return (store['df'], store['event_info'], store['train_ids'].tolist(),
                store['valid_ids'].tolist(), store['test_ids'].tolist())


def shuffle_and_trim(data, max_obs):
    """Shuffle, sort by child and time (ties stay in random order), keep max_obs records per child."""
    data = data.sample(frac=1)
    data = data.sort_values(['henkilotunnus', 'time_day'])
    if max_obs != -1:
        data = data.groupby('henkilotunnus').head(max_obs)
    return data


def exclude_endings(data, endings, logger):
    if not endings:
        return data
    keep = ~data['variable'].astype(str).str.endswith(tuple(endings))
    logger.write('Excluding variables by endings ' + str(list(endings)) + ': '
                 + str(np.setdiff1d(data['variable'].unique(), data.loc[keep, 'variable'].unique())))
    return data.loc[keep]


def drop_negative_time_child_medication(data, logger):
    negative = data['variable'].str.endswith('_childmed') & (data['time_day'] < 0)
    if negative.any():
        logger.write(f'Removed {int(negative.sum())} rows where variable ends with _childmed and time < 0')
        data = data[~negative]
    return data


def summary_triplets(path, ts_id_to_ind, train_ind, mode, logger):
    """The baseline models' summary values (make_features.py output, mean imputation) as
    triplets at time 0, one per child and variable, for the ablation ladder (--inputs).

    mode 'observed': only the summaries the child has (masks); 'filled': every column
    with the baselines' fill, exactly the random forest input; 'zeros': the observed
    summaries plus the 0 the baselines give for what a child has no record of
    (diagnoses, medications, ward stays, qualitative labs), without the mean fills.
    In the stored (standardised) features a mean-filled value is exactly 0 and a
    filled 0 is not, which tells the two apart. The time-fixed
    covariates and their "not recorded" columns are left out: STraTS takes the
    _demog variables as its static input as usual.
    """
    with pd.HDFStore(path, mode='r') as store:
        X = pd.concat([store[f'X_{p}'] for p in ('train', 'val', 'test')])
        M = pd.concat([store[f'masks_{p}'] for p in ('train', 'val', 'test')])
        train_ids = store['train_ids'].tolist()
    if sorted(ts_id_to_ind[i] for i in train_ids if i in ts_id_to_ind) != sorted(train_ind):
        raise ValueError(f'{path}: training children differ from the fold file.')
    columns = [c for c in X.columns if 'mask_' + c in M.columns and not c.endswith(STATIC_SUFFIX)]
    keep = X.henkilotunnus.isin(ts_id_to_ind.keys())
    X, M = X.loc[keep], M.loc[keep]
    data = X.melt(id_vars='henkilotunnus', value_vars=columns, var_name='variable', value_name='value')
    if mode in ('observed', 'zeros'):
        seen = M.melt(id_vars='henkilotunnus', value_vars=['mask_' + c for c in columns])['value'].values == 1
        if mode == 'zeros':
            def filled_with_zero(c):
                unfilled = X.loc[M['mask_' + c].values == 0, c]
                return c.endswith(ABSENT_IS_ZERO) or (c.endswith('_lab') and len(unfilled) > 0
                                                      and bool((unfilled.abs() > 1e-9).all()))
            zero_filled = [c for c in columns if filled_with_zero(c)]
            seen = seen | data['variable'].isin(zero_filled).values
            logger.write(f'Zero-filled summary variables kept: {len(zero_filled)}')
        data = data.loc[seen]
    data['henkilotunnus'] = data['henkilotunnus'].map(ts_id_to_ind)
    data['time_day'] = 0.0
    if data.henkilotunnus.nunique() != len(ts_id_to_ind):
        raise ValueError('Some children have no summary value.')
    logger.write(f'Summary inputs ({mode}): '
                 f'{len(columns)} variables, {len(data)} triplets')
    return data


ABSENT_IS_ZERO = ('_mom', '_diagnosis', '_childmed', '_ward')  # as in baselines/make_features.py
MONTH = 30  # maternal medication times are in 30-day steps (maternal_medication.py)


def gestational_days(data):
    """Gestational age in days per child (the _demog record), before set_static."""
    rows = data[data['variable'].str.startswith('gestational') & data['variable'].str.endswith(STATIC_SUFFIX)]
    return rows.groupby('henkilotunnus')['value'].first()


def absent_plan(data, n_children, train_ind, gestation, absent_time):
    """What absent_triplets builds, for every child: (variables, times, has). times[i, j] =
    the time child i's absence record of variables[j] gets (whether or not the child has
    real records of it); has[i, j] = the child has real records. Statistics use training
    children only."""
    train = data[data['henkilotunnus'].isin(train_ind)]
    variables = sorted(v for v in train['variable'].unique() if v.endswith(ABSENT_IS_ZERO))
    for v, values in train.loc[train['variable'].str.endswith('_lab')].groupby('variable')['value']:
        seen = set(values.dropna().unique())
        if len(seen) <= 1 or seen <= {-1, 1}:
            variables.append(v)
    present = data.loc[data['variable'].isin(variables), ['henkilotunnus', 'variable']].drop_duplicates()
    var_ind = {v: i for i, v in enumerate(variables)}
    has = np.zeros((n_children, len(variables)), dtype=bool)
    has[present['henkilotunnus'].values, present['variable'].map(var_ind).values] = True

    if absent_time == 'median':
        median = train.loc[train['variable'].isin(variables)].groupby('variable')['time_day'].median()
        times = np.tile(median.reindex(variables).values.astype(float), (n_children, 1))
    else:
        times = np.full((n_children, len(variables)), float(absent_time))
    is_mom = np.char.endswith(np.array(variables, dtype=str), '_mom')
    ga = gestation.reindex(range(n_children))
    ga = ga.fillna(ga.iloc[train_ind].median()).values
    times[:, is_mom] = (np.round(-ga / 2 / MONTH) * MONTH)[:, None]
    return variables, times, has


def absent_triplets(data, n_children, train_ind, gestation, absent_time, logger):
    """Records with value 0 for what a child has no record of, as the baselines' 0 fill
    (--inputs records_absent): diagnoses, medications, ward stays, and labs whose training
    values are only -1/1 or a single value (qualitative tests).

    Times: maternal medications at the child's mid-pregnancy, -gestational days / 2 in
    30-day steps (missing gestational age: the training median). Others by absent_time:
    'median' = median day of the variable's records in the training children, or a
    fixed day (0, 90). Statistics use training children only.
    """
    variables, all_times, has = absent_plan(data, n_children, train_ind, gestation, absent_time)
    child, col = np.nonzero(~has)
    names = np.array(variables)[col]
    times = all_times[child, col]
    out = pd.DataFrame({'henkilotunnus': child, 'time_day': times.astype(float),
                        'variable': names, 'value': 0.0})
    logger.write(f'Absence records ({absent_time} time): {len(variables)} variables, {len(out)} records, '
                 f'{len(out) / n_children:.0f} per child; records before: {len(data)}')
    return out


PRETRAIN_INPUTS = 'pt_inputs.json'  # the input of a pretraining (absent: records)


def pretrain_inputs(args):
    return {'inputs': args.inputs, 'absent_time': args.absent_time if args.inputs.startswith('records_absent') else None}


def check_pretrain_inputs(pretrain_dir, args):
    """Fine-tuning must use the input its pretraining used (statistics and variables come from it)."""
    path = os.path.join(pretrain_dir, PRETRAIN_INPUTS)
    saved = {'inputs': 'records', 'absent_time': None}
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
    if saved != pretrain_inputs(args):
        raise ValueError(f'Fine-tuning input {pretrain_inputs(args)} differs from the pretraining\'s {saved}.')


def standardise(data, means_stds, guard):
    """Standardise values with per-variable mean and SD (columns 'mean', 'std')."""
    data = data.merge(means_stds.reset_index(), on='variable', how='left')
    ok = data['std'] != 0
    if guard:
        ok = ok & data['mean'].notna() & data['std'].notna()
    data.loc[ok, 'value'] = (data.loc[ok, 'value'] - data.loc[ok, 'mean']) / data.loc[ok, 'std']
    return data


class FoldData:
    """Shared part: time-fixed covariates."""

    def set_static(self, data):
        """Move the _demog variables into self.demo (N x D, standardised on training children)."""
        is_static = data.variable.isin(self.static_varis)
        static_data = data.loc[is_static]
        data = data.loc[~is_static]
        self.static_var_to_ind = {v: i for i, v in enumerate(self.static_varis)}
        D = len(self.static_varis)
        demo = np.zeros((self.N, D))
        observed = np.zeros((self.N, D), dtype=bool)
        for row in static_data.itertuples():
            demo[row.henkilotunnus, self.static_var_to_ind[row.variable]] = row.value
            observed[row.henkilotunnus, self.static_var_to_ind[row.variable]] = True
        train_ind = self.splits['train']
        # Missing covariates: Apgar by the clinical rules, the others the training mean;
        # "not recorded" covariates for head circumference and birth length (covariates.py)
        train = np.zeros(self.N, dtype=bool)
        train[train_ind] = True
        X = fill_covariates(pd.DataFrame(np.where(observed, demo, np.nan), columns=self.static_varis),
                            train, fill_others=True)
        self.static_varis = list(X.columns)
        self.static_var_to_ind = {v: i for i, v in enumerate(self.static_varis)}
        D = len(self.static_varis)
        demo = X.values
        means = demo[train_ind].mean(axis=0, keepdims=True)
        stds = demo[train_ind].std(axis=0, keepdims=True)
        stds = (stds == 0) + (stds > 0) * stds
        self.static_means, self.static_stds = means.reshape(-1), stds.reshape(-1)
        self.demo = (demo - means) / stds
        self.args.logger.write('# static features: ' + str(D))
        self.args.D = D
        return data

    def make_cycler(self):
        self.seq_lens = [len(t) for t in self.times]
        self.max_obs = max(self.seq_lens) if self.args.max_obs == -1 else self.args.max_obs
        # A budget on attention memory (batching.py)
        train_lens = [self.seq_lens[i] for i in self.splits['train']]
        budget = int(self.args.train_batch_size * np.percentile(train_lens, 99) ** 2)
        self.max_total_seq_len = max(self.max_obs ** 2, budget)  # one child always fits
        self.train_cycler = BatchCycler(self.splits['train'], self.args.train_batch_size,
                                        self.seq_lens, self.max_total_seq_len)

    def pad(self, ind, values, times, varis):
        """Pad the sequences of the children in ind to the longest one."""
        n = np.array([len(values[i]) for i in ind])
        pad = n.max() - n
        values = np.stack([np.pad(values[i], (0, p)) for i, p in zip(ind, pad)])
        times = np.stack([np.pad(times[i], (0, p)) for i, p in zip(ind, pad)])
        varis = np.stack([np.pad(varis[i], (0, p)) for i, p in zip(ind, pad)])
        obs_mask = [[1] * k + [0] * p for k, p in zip(n, pad)]
        return (torch.FloatTensor(values), torch.FloatTensor(times), torch.IntTensor(varis),
                torch.IntTensor(obs_mask))


class Dataset(FoldData):
    """Labelled data for fine-tuning after pretraining, or for training without it.

    pretrain_dir: folder with pt_saved_variables.pkl from pretraining (its
    variable list, statistics and time range are reused), or None.
    """

    def __init__(self, args, pretrain_dir=None):
        self.args = args
        logger = args.logger
        data, oc, train_ids, val_ids, test_ids = read_fold(args.data_dir, args.dataset, args.fold)
        logger.write('\nPreparing dataset ' + args.dataset)
        self.static_varis = [v for v in data.variable.unique() if v.endswith(STATIC_SUFFIX)]
        data = data.sort_values(['henkilotunnus', 'time_day'])
        data = shuffle_and_trim(data, args.max_obs)
        data = exclude_endings(data, args.exclude_var_endings, logger)

        # Keep variables seen in the training children only
        train_variables = data.loc[data.henkilotunnus.isin(train_ids)].variable.unique()
        logger.write('Removing variables not in training set: '
                     + str(np.setdiff1d(data.variable.unique(), train_variables)))
        data = data.loc[data.variable.isin(train_variables)]

        # Number the children 0..N-1: training, validation, test
        present = data.henkilotunnus.unique()
        train_ids, val_ids, test_ids = (np.intersect1d(ids, present) for ids in (train_ids, val_ids, test_ids))
        logger.write('# train, val, test, all TS: ' + str([len(train_ids), len(val_ids), len(test_ids), len(present)]))
        order = np.concatenate((train_ids, val_ids, list(set(test_ids) - set(train_ids) - set(val_ids))))
        self.ts_id_to_ind = {child: i for i, child in enumerate(order)}
        data = data.loc[data.henkilotunnus.isin(order)]
        data['henkilotunnus'] = data['henkilotunnus'].map(self.ts_id_to_ind)
        oc = oc.loc[oc.henkilotunnus.isin(order)]
        oc['henkilotunnus'] = oc['henkilotunnus'].map(self.ts_id_to_ind)
        self.y = np.array(oc.sort_values(by='henkilotunnus')['adverse_outcome'])
        self.N = len(order)
        self.splits = {'train': [self.ts_id_to_ind[i] for i in train_ids],
                       'val': [self.ts_id_to_ind[i] for i in val_ids],
                       'test': [self.ts_id_to_ind[i] for i in test_ids]}
        self.splits['eval_train'] = self.splits['train']
        # This shuffles a copy and changes nothing but the random state; it is kept
        # so that the runs repeat the reported ones exactly.
        np.random.shuffle(np.array(self.splits['train']))
        n_train, n_train_pos = len(train_ids), self.y[self.splits['train']].sum()
        args.pos_class_weight = (n_train - n_train_pos) / n_train_pos
        logger.write('pos class weight: ' + str(args.pos_class_weight))
        for split in ('val', 'test'):
            pos = int(self.y[self.splits[split]].sum())
            logger.write(f'{split} children: with outcome {pos}, without {len(self.splits[split]) - pos}')

        gestation = gestational_days(data)
        data = self.set_static(data)
        data = drop_negative_time_child_medication(data, logger)
        data = shuffle_and_trim(data, args.max_obs)
        absent = None
        if args.inputs in ('records_absent', 'records_absent_time0'):  # time0: every time set to 0 below
            absent = absent_plan(data, self.N, self.splits['train'], gestation, args.absent_time)
            if args.inputs == 'records_absent_time0':  # the analyses' absence records at time 0 too
                absent = (absent[0], np.zeros_like(absent[1]), absent[2])
            records = absent_triplets(data, self.N, self.splits['train'], gestation, args.absent_time, logger)
            data = pd.concat([data, records], ignore_index=True)
            data = data.sort_values(['henkilotunnus', 'time_day'], kind='stable')
        # Ablation ladder: the baselines' summaries instead of the records, or the
        # records without their times (every time 0; the model has no other sense of order)
        if args.inputs.startswith('summaries'):
            data = summary_triplets(os.path.join(args.summary_dir, f'imputed_data_90_days_{args.fold}_mean.h5'),
                                    self.ts_id_to_ind, self.splits['train'],
                                    args.inputs.split('_')[1], logger)
        if args.inputs not in ('records', 'records_absent'):
            data['time_day'] = 0.0

        if pretrain_dir is not None:
            check_pretrain_inputs(pretrain_dir, args)
            with open(os.path.join(pretrain_dir, 'pt_saved_variables.pkl'), 'rb') as f:
                variables, means_stds, self.min_time, self.max_time = pickle.load(f)
            variables = [re.sub(r'_mom_mom$', '_mom', v) for v in variables]
        else:
            train_data = data.loc[data.henkilotunnus.isin(self.splits['train'])]
            means_stds = train_data.groupby('variable').agg({'value': ['mean', 'std']})
            means_stds.columns = [c[1] for c in means_stds.columns]
            means_stds = means_stds.replace([np.inf, -np.inf], np.nan).fillna(0)
            self.min_time = float(train_data['time_day'].min())
            self.max_time = float(train_data['time_day'].max())
        self.ts_means_stds = means_stds.copy()
        missing = ~data['variable'].isin(means_stds.index)
        if missing.any():
            logger.write('No training statistics (left unstandardised): '
                         + str(sorted(data.loc[missing, 'variable'].unique())))
        data = standardise(data, means_stds, guard=True)
        if pretrain_dir is None:
            variables = data.variable.unique()

        self.var_to_ind = {v: i for i, v in enumerate(variables)}
        var_file = os.path.join(args.output_dir, 'var_to_ind.csv')
        # An existing file wins: the analyses (analysis/common.py) copy in the numbering
        # the model was trained with; train.py refuses a folder that already has one.
        if os.path.exists(var_file):
            self.var_to_ind = pd.read_csv(var_file, index_col=0).iloc[:, 0].to_dict()
        else:
            pd.DataFrame.from_dict(self.var_to_ind, orient='index').to_csv(var_file)
        args.V = len(variables)
        logger.write('# TS variables: ' + str(args.V))

        denom = self.max_time - self.min_time if (self.max_time - self.min_time) != 0 else 1.0
        data['time_day'] = (2 * (data['time_day'] - self.min_time) / denom) - 1
        grouped = data.groupby('henkilotunnus')
        self.varis = grouped['variable'].apply(lambda x: np.array([self.var_to_ind[v] for v in x])).tolist()
        self.values = grouped['value'].apply(lambda x: x.to_numpy()).tolist()
        self.times = grouped['time_day'].apply(lambda x: x.to_numpy()).tolist()
        self.set_absent(absent, means_stds, denom)
        self.make_cycler()

    def set_absent(self, absent, means_stds, denom):
        """For the analyses: each child's absence record of every variable that has
        them, on the model's scales: absent_record[v] = (value, times of all children);
        absent_varis[i] = the variables whose only record in child i is the absence record."""
        self.absent_record, self.absent_varis = {}, [set() for _ in range(self.N)]
        if absent is None:
            return
        variables, times, has = absent
        for j, v in enumerate(variables):
            if v not in self.var_to_ind:
                continue
            value = 0.0  # standardised as standardise(guard=True) does
            if v in means_stds.index:
                mean, std = means_stds.loc[v, 'mean'], means_stds.loc[v, 'std']
                if std != 0 and pd.notna(mean) and pd.notna(std):
                    value = (0.0 - mean) / std
            vi = self.var_to_ind[v]
            self.absent_record[vi] = (float(value), 2 * (times[:, j] - self.min_time) / denom - 1)
            for i in np.nonzero(~has[:, j])[0]:
                self.absent_varis[i].add(vi)

    def has_records(self, i, v):
        """Child i has real records of variable v (not only its absence record)."""
        return v not in self.absent_varis[i] and bool((self.varis[i] == v).any())

    def get_batch(self, ind=None):
        if ind is None:
            ind = self.train_cycler.get_batch_ind()
        values, times, varis, obs_mask = self.pad(ind, self.values, self.times, self.varis)
        return {'values': values, 'times': times, 'varis': varis, 'obs_mask': obs_mask,
                'demo': torch.FloatTensor(self.demo[ind]), 'labels': torch.FloatTensor(self.y[ind])}


class PretrainDataset(FoldData):
    """Unlabelled data of the training and validation children for pretraining.

    Task (args.pretrain_task):
      mask (used in this study): in each sequence one random observation of every
        variable is hidden, and the model predicts the hidden values;
      forecast (as the original STraTS, github.com/sindhura97/STraTS): each
        batch cuts the sequence at a random time point t1 of the child (day 0 or
        later, not the last), the model sees the records up to t1 and predicts
        each variable's first value in (t1, max(next time point, t1 +
        args.forecast_window)]. The original window was 2 h after t1; our times
        are whole days with irregular gaps, so the window always reaches the
        next time point (default: only that one). Records before birth (maternal
        medication, negative days) are input only.
    Writes pt_saved_variables.pkl to output_dir.
    """

    def __init__(self, args):
        self.args = args
        logger = args.logger
        data, _, _, val_ids, test_ids = read_fold(args.data_dir, args.dataset, args.fold)
        data = data.loc[~data.henkilotunnus.isin(test_ids)]
        train_ids = np.setdiff1d(data.henkilotunnus.unique(), val_ids)
        logger.write('\nPreparing pretrain dataset ' + args.dataset + '_' + str(args.fold))
        self.static_varis = [v for v in data.variable.unique() if v.endswith(STATIC_SUFFIX)]
        data = data.sort_values(['henkilotunnus', 'time_day'])
        data = shuffle_and_trim(data, args.max_obs)
        data = exclude_endings(data, args.exclude_var_endings, logger)

        train_variables = data.loc[data.henkilotunnus.isin(train_ids)].variable.unique()
        logger.write('Removing variables not in training set: '
                     + str(np.setdiff1d(data.variable.unique(), train_variables)))
        data = data.loc[data.variable.isin(train_variables)]
        val_ids = data.loc[data.henkilotunnus.isin(val_ids)].henkilotunnus.unique()
        logger.write('# train, val, test TS: ' + str([len(train_ids), len(val_ids), len(test_ids)]))
        order = np.concatenate((train_ids, val_ids))
        ts_id_to_ind = {child: i for i, child in enumerate(order)}
        data['henkilotunnus'] = data['henkilotunnus'].map(ts_id_to_ind)
        self.N = len(order)
        self.splits = {'train': [ts_id_to_ind[i] for i in train_ids], 'val': [ts_id_to_ind[i] for i in val_ids]}

        gestation = gestational_days(data)
        data = self.set_static(data)
        data = drop_negative_time_child_medication(data, logger)
        train_ind = np.array([ts_id_to_ind[x] for x in train_ids])
        inputs = getattr(args, 'inputs', 'records')
        # Absence records (the same as in fine-tuning, same training children) are input only:
        # never hidden or predicted, so pretraining does not learn to predict the 0 fills
        data['absent'] = False
        if inputs == 'records_absent':
            absent = absent_triplets(data, self.N, train_ind, gestation, args.absent_time, logger)
            data = pd.concat([data, absent.assign(absent=True)], ignore_index=True)
        elif inputs != 'records':
            raise ValueError(f'pretraining with --inputs {inputs}')
        if inputs != 'records':
            with open(os.path.join(args.output_dir, PRETRAIN_INPUTS), 'w') as f:
                json.dump(pretrain_inputs(args), f)
        means_stds = data.loc[data.henkilotunnus.isin(train_ind)].groupby('variable').agg({'value': ['mean', 'std']})
        means_stds.columns = [c[1] for c in means_stds.columns]
        data = standardise(data, means_stds, guard=True)
        in_train = data.henkilotunnus.isin(train_ind)
        self.min_time = float(data.loc[in_train, 'time_day'].min())
        self.max_time = float(data.loc[in_train, 'time_day'].max())
        logger.write(f'Min-Max time: {self.min_time}-{self.max_time}')

        variables = sorted(data.variable.unique())
        with open(os.path.join(args.output_dir, 'pt_saved_variables.pkl'), 'wb') as f:
            pickle.dump([variables, means_stds, self.min_time, self.max_time], f)
        var_to_ind = {v: i for i, v in enumerate(variables)}
        self.V = args.V = len(variables)
        logger.write('# TS variables: ' + str(args.V))
        self.values = [[] for _ in range(self.N)]
        self.times = [[] for _ in range(self.N)]
        self.varis = [[] for _ in range(self.N)]
        self.absent_varis = [set() for _ in range(self.N)]  # variables of a child's absence records
        for row in data.sample(frac=1).sort_values(by='time_day').itertuples():
            self.values[row.henkilotunnus].append(row.value)
            self.times[row.henkilotunnus].append(row.time_day)
            self.varis[row.henkilotunnus].append(var_to_ind[row.variable])
            if row.absent:
                self.absent_varis[row.henkilotunnus].add(var_to_ind[row.variable])

        # Children without a usable second time point are left out
        earlier = [np.array(sorted(set(t))[:-1]) for t in self.times]
        self.forecasting = getattr(args, 'pretrain_task', 'mask') == 'forecast'
        if self.forecasting:  # cut from day 0 on (the original: from 12 h on)
            earlier = [t[t >= 0] for t in earlier]
            self.cut_times = earlier
        drop = [i for i in range(self.N) if len(earlier[i]) == 0]
        self.splits = {k: np.setdiff1d(v, drop) for k, v in self.splits.items()}
        logger.write(f'Children used for pretraining: train {len(self.splits["train"])}, '
                     f'validation {len(self.splits["val"])}')
        self.make_cycler()

    def forecast(self, b, i, values, times, varis, mask, forecast_values, forecast_mask):
        """Forecasting: cut child i at a random time point; the records after it leave the
        input (row b of the batch arrays) and the first value of each variable in the
        window becomes the target."""
        t = np.asarray(self.times[i])  # sorted by time
        t1 = np.random.choice(self.cut_times[i])
        start = int(np.searchsorted(t, t1, side='right'))  # first record after t1
        end = int(np.searchsorted(t, max(t[start], t1 + self.args.forecast_window), side='right'))
        for k in range(end - 1, start - 1, -1):  # backwards, so the first value of each variable is kept
            v = self.varis[i][k]
            forecast_mask[b, v] = 1
            forecast_values[b, v] = self.values[i][k]
        mask[b, start:] = values[b, start:] = times[b, start:] = varis[b, start:] = 0

    def positions(self, i):
        """Positions of each variable in child i's sequence, as list(set(...)) of the positions in
        ascending order (cached)."""
        if not hasattr(self, '_positions'):
            self._positions = {}
        if i not in self._positions:
            by_var = {}
            for idx, var in enumerate(self.varis[i]):
                by_var.setdefault(var, []).append(idx)
            self._positions[i] = {v: list(set(idxs)) for v, idxs in by_var.items()}
        return self._positions[i]

    def get_batch(self, ind=None):
        if ind is None:
            ind = self.train_cycler.get_batch_ind()
        bsz = len(ind)
        forecast_values = torch.zeros((bsz, self.V), dtype=torch.float32)
        forecast_mask = torch.zeros((bsz, self.V), dtype=torch.int32)
        longest = max(len(self.times[i]) for i in ind)
        values = np.zeros((bsz, longest), dtype=np.float32)
        times = np.zeros((bsz, longest), dtype=np.float32)
        varis = np.zeros((bsz, longest), dtype=np.int32)
        mask = np.ones((bsz, longest), dtype=np.int32)
        for b, i in enumerate(ind):
            L = len(self.times[i])
            values[b, :L], times[b, :L], varis[b, :L] = self.values[i], self.times[i], self.varis[i]
            mask[b, L:] = 0
            if self.forecasting:
                self.forecast(b, i, values, times, varis, mask, forecast_values, forecast_mask)
                continue
            variables = sorted(set(self.varis[i]) - self.absent_varis[i])  # absence records stay visible
            # A child with one observation per variable would have all hidden (NaN on the
            # GPU); one random variable stays visible and is not predicted.
            keep = np.random.choice(variables) if len(variables) == L else None
            for v in variables:
                if v == keep:
                    continue
                # Hide one random observation of each variable; the model predicts its value
                positions = self.positions(i)[v]
                t = np.random.choice(positions)
                forecast_mask[b, v] = 1
                forecast_values[b, v] = self.values[i][t]
                mask[b, t] = values[b, t] = times[b, t] = varis[b, t] = 0
        times = torch.from_numpy(times)
        denom = self.max_time - self.min_time if (self.max_time - self.min_time) != 0 else 1.0
        times = 2 * (times - self.min_time) / denom - 1
        return {'values': torch.from_numpy(values), 'times': times, 'varis': torch.from_numpy(varis),
                'obs_mask': torch.from_numpy(mask), 'forecast_values': forecast_values,
                'forecast_mask': forecast_mask, 'demo': torch.FloatTensor(self.demo[ind])}
