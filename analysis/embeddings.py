"""Event sequence representations of one trained run, and the values shown with them.

    python analysis/embeddings.py <run_dir> <data_dir> <new_output_dir> [--split test]

The representation is the model's attention-pooled time-series embedding
(hid_dim numbers per child; STraTS pools the contextual embeddings, iSTraTS
the triplet embeddings), computed without the time-fixed covariates.

Writes embeddings.npz with, per child of the split (fold-data numbers, no
identifiers): ts_embedding, demo_embedding, label, probability,
n_observations (time-stamped observations in the model input),
hospital_days (sum of the raw in_hospital_ward values) and the raw
time-fixed covariates (NaN when missing); plus run_info.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from common import TrainedRun, training_args
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'strats'))
from batching import evaluation_batches  # noqa: E402
from data import read_fold  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir')
    p.add_argument('data_dir')
    p.add_argument('output_dir')
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    return p.parse_args()


def pooled(model, values, times, varis, obs_mask, demo):
    """(time-series embedding, covariate embedding, probability) as in the model's forward pass."""
    triplet = model.cve_time(times) + model.cve_value(values) + model.variable_emb(varis)
    contextual = model.transformer(triplet, obs_mask)
    attention = model.fusion_att(contextual, obs_mask)[:, :, None]
    ts = ((triplet if model.args.model_type == 'istrats' else contextual) * attention).sum(dim=1)
    demo_emb = model.demo_emb(demo) if model.args.model_type == 'strats' else demo
    prob = model(values, times, varis, obs_mask, demo)
    return ts, demo_emb, prob


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    saved = training_args(a.run_dir)
    seed = int(saved['seed']) + int(str(saved['run']).split('o')[0])  # as in training
    run = TrainedRun(a.run_dir, a.data_dir, a.output_dir, log_name='log_embeddings.txt', seed=seed)
    d, model = run.data, run.model
    children = list(d.splits[a.split])
    seq_lens = [len(t) for t in d.times]
    ts, demo, prob, order = [], [], [], []
    with torch.no_grad():
        for ind in evaluation_batches(children, seq_lens, run.args.eval_batch_size, d.max_total_seq_len):
            batch = d.get_batch(ind)
            batch.pop('labels')
            batch = {k: v.to(run.args.device) for k, v in batch.items()}
            t, de, p = pooled(model, **batch)
            ts.append(t.cpu().numpy())
            demo.append(de.cpu().numpy())
            prob.append(p.cpu().numpy())
            order.extend(ind)
    order = np.array(order)

    raw = read_fold(a.data_dir, run.args.dataset, run.args.fold)[0]
    raw = raw[raw.henkilotunnus.isin(d.ts_id_to_ind.keys())]
    index = raw.henkilotunnus.map(d.ts_id_to_ind)
    ward = raw[raw.variable == 'in_hospital_ward'].groupby(index[raw.variable == 'in_hospital_ward'])['value'].sum()
    hospital_days = np.array([float(ward.get(c, 0.0)) for c in order])
    static = {}
    for name in d.static_varis:
        rows = raw.variable == name
        vals = raw[rows].groupby(index[rows])['value'].last()
        static[name] = np.array([float(vals.get(c, np.nan)) for c in order])

    np.savez_compressed(
        os.path.join(a.output_dir, 'embeddings.npz'), children=order, ts_embedding=np.concatenate(ts),
        demo_embedding=np.concatenate(demo), probability=np.concatenate(prob), label=d.y[order],
        n_observations=np.array([seq_lens[c] for c in order]), hospital_days=hospital_days,
        static_names=np.array(d.static_varis, dtype=object),
        static_values=np.column_stack([static[n] for n in d.static_varis]) if d.static_varis else np.zeros((len(order), 0)))
    with open(os.path.join(a.output_dir, 'run_info.json'), 'w') as f:
        json.dump({'run_dir': os.path.abspath(a.run_dir), 'fold': run.args.fold, 'run': run.args.run,
                   'model_type': run.args.model_type, 'split': a.split}, f, indent=1)
    run.args.logger.write(f'Saved representations of {len(order)} children ({a.split})')


if __name__ == '__main__':
    main()
