"""Covariate-only and time-series-only scores of one trained STraTS run (head decomposition).

    python analysis/head_decomposition.py <run_dir> <data_dir> <new_output_dir>

The model's last step is linear: the logit is computed from the concatenation
[time-series embedding | covariate embedding] by one linear layer (training
without pretraining) or two with nothing in between (binary_head after
forecast_head when fine-tuned after pretraining). So

    logit = w_ts . ts_embedding + w_demo . demo_embedding + b

exactly, and the two parts can be scored on their own with the trained weights:

    time_only = w_ts . ts_embedding + b      (the time-dependent records)
    demo_only = w_demo . demo_embedding + b  (the time-fixed covariates: birth
                                              weight, gestational age, Apgar, sex, ...)

Both keep the full bias b. A constant shift does not change AUROC or AUPRC,
but the probabilities of the partial scores are not calibrated.

Writes, for every child of the fold (train/val/test), in the format of
the predictions.csv of strats/train.py (henkilotunnus, fold, split, label, probability):
predictions_full.csv, predictions_time_only.csv, predictions_demo_only.csv.
They hold identifiers, so they stay where the data are; calibration_dca.py
takes them as three models (bootstrap CIs, paired differences). Also writes
decomposition_summary.csv (aggregate only: per split and score, AUROC,
AUPRC, average precision, SD of the logit and its correlation with the
full logit) and run_info.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from common import TrainedRun, metrics, training_args

SCORES = ('full', 'time_only', 'demo_only')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir')
    p.add_argument('data_dir')
    p.add_argument('output_dir')
    return p.parse_args()


def linear_head(model):
    """(w, b) with logit = w . [ts_embedding | demo_embedding] + b, and the first head layer."""
    with torch.no_grad():
        if model.finetune:
            f, g = model.forecast_head, model.binary_head
            w = (g.weight @ f.weight)[0]
            b = (g.weight @ f.bias + g.bias)[0]
            return w.cpu().double().numpy(), float(b), f
        g = model.binary_head
        return g.weight[0].cpu().double().numpy(), float(g.bias[0]), g


def scores(run, children):
    """Children (evaluation order) and their full, time-only and demo-only logits."""
    w, b, first = linear_head(run.model)
    captured = []
    hook = first.register_forward_hook(lambda module, inp, out: captured.append(inp[0].detach().cpu().double().numpy()))
    try:
        order, full = run.predict(children, logits=True)
    finally:
        hook.remove()
    z = np.concatenate(captured)
    h = run.args.hid_dim  # the time-series embedding comes first
    time_only = z[:, :h] @ w[:h] + b
    demo_only = z[:, h:] @ w[h:] + b
    error = np.abs(time_only + demo_only - b - full).max() if len(full) else 0.0
    return order, {'full': full.astype(float), 'time_only': time_only, 'demo_only': demo_only}, float(error)


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    saved = training_args(a.run_dir)
    seed = int(saved['seed']) + int(str(saved['run']).split('o')[0])
    run = TrainedRun(a.run_dir, a.data_dir, a.output_dir, log_name='log_head_decomposition.txt', seed=seed)
    d, log = run.data, run.args.logger
    ind_to_id = {i: c for c, i in d.ts_id_to_ind.items()}
    tables, rows, worst = {s: [] for s in SCORES}, [], 0.0
    for split in ('train', 'val', 'test'):
        order, logit, error = scores(run, d.splits[split])
        worst = max(worst, error)
        keep = ~pd.Series(order).duplicated().values
        order = order[keep]
        labels = d.y[order].astype(int)
        for s in SCORES:
            x = logit[s][keep]
            tables[s].append(pd.DataFrame({'henkilotunnus': [ind_to_id[i] for i in order], 'fold': run.args.fold,
                                           'split': split, 'label': labels, 'probability': 1 / (1 + np.exp(-x))}))
            row = {'split': split, 'score': s, 'n': len(x), 'n_outcome': int(labels.sum()),
                   'sd_logit': float(np.std(x)),
                   'corr_with_full': float(np.corrcoef(x, logit['full'][keep])[0, 1]) if np.std(x) > 0 else np.nan}
            if 0 < labels.sum() < len(labels):
                row.update(metrics(labels, x))
            rows.append(row)
    for s in SCORES:
        pd.concat(tables[s], ignore_index=True).to_csv(os.path.join(a.output_dir, f'predictions_{s}.csv'), index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(a.output_dir, 'decomposition_summary.csv'), index=False)
    with open(os.path.join(a.output_dir, 'run_info.json'), 'w') as f:
        json.dump({'run_dir': os.path.abspath(a.run_dir), 'fold': run.args.fold, 'run': run.args.run,
                   'model_type': run.args.model_type, 'fine_tuned_after_pretraining': bool(run.model.finetune),
                   'max_reconstruction_error': worst}, f, indent=1)
    log.write(f'Largest |time_only + demo_only - b - full| over all children: {worst:.2e}')
    test = summary[summary.split == 'test'].set_index('score')
    for s in SCORES:
        if 'auprc' in test:
            log.write(f'test {s}: AUROC {test.auroc[s]:.4f}, AUPRC {test.auprc[s]:.4f}, SD of logit {test.sd_logit[s]:.3f}')


if __name__ == '__main__':
    main()
