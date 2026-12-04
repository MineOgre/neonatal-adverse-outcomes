"""Shared by the analyses: load a trained STraTS run and predict for children."""
import ast
import os
import re
import shutil
import sys
import types

import numpy as np
import torch
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'strats'))
from batching import evaluation_batches  # noqa: E402
from data import Dataset  # noqa: E402
from model import Strats  # noqa: E402
from train import Logger, set_all_seeds  # noqa: E402


def training_args(run_dir):
    """Settings of the last training written to run_dir/log.txt (a 'Namespace(...)' or '{...}' line)."""
    last = None
    with open(os.path.join(run_dir, 'log.txt'), errors='replace') as f:
        for line in f:
            text = line.split(' >> ', 1)[-1].strip()
            if text.startswith('Namespace(') or text.startswith('{'):
                last = text
    if last is None:
        raise ValueError(f'No settings line in {run_dir}/log.txt')
    last = re.sub(r'<[^<>]*>', 'None', last)  # objects such as the logger
    if last.startswith('{'):
        return ast.literal_eval(last)
    call = ast.parse(last, mode='eval').body
    return {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}


class TrainedRun:
    """A trained run (folder with checkpoint_best.bin and log.txt) and its fold data.

    The data are prepared as in training: the run's variable numbering
    (var_to_ind.csv) and, after pretraining, the pretraining statistics
    (pt_saved_variables.pkl) are reused.
    """

    def __init__(self, run_dir, data_dir, output_dir, log_name='log.txt',
                 data_fold=None, seed=None, exclude_var_endings=None):
        """data_fold, seed, exclude_var_endings: replace the run's own."""
        saved = training_args(run_dir)
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        args = types.SimpleNamespace(
            data_dir=data_dir, dataset=saved['dataset'], fold=int(saved['fold']), run=str(saved['run']),
            exclude_var_endings=list(saved.get('exclude_var_endings') or []), model_type=saved['model_type'],
            max_obs=int(saved['max_obs']), hid_dim=int(saved['hid_dim']), num_layers=int(saved['num_layers']),
            num_heads=int(saved['num_heads']), dropout=float(saved['dropout']),
            attention_dropout=float(saved['attention_dropout']), seed=int(saved['seed']),
            train_batch_size=int(saved['train_batch_size']), eval_batch_size=int(saved['eval_batch_size']),
            inputs=saved.get('inputs') or 'records', summary_dir=saved.get('summary_dir'),
            absent_time=str(saved.get('absent_time') or 'median'),
            output_dir=output_dir, pretrain=0, logger=Logger(os.path.join(output_dir, log_name)))
        self.trained_fold = args.fold
        if data_fold is not None:
            args.fold = int(data_fold)
        if exclude_var_endings is not None:
            args.exclude_var_endings = list(exclude_var_endings)
        args.logger.write(f'\nRun {run_dir}: trained on fold {self.trained_fold}, data of fold {args.fold}, '
                          f'run {args.run}, {args.model_type}')
        self.args = args
        if seed is None:
            seed = args.seed + int(args.run.split('o')[0])
        set_all_seeds(seed)

        var_file = os.path.join(run_dir, 'var_to_ind.csv')
        if os.path.exists(var_file) and not os.path.exists(os.path.join(output_dir, 'var_to_ind.csv')):
            shutil.copy(var_file, os.path.join(output_dir, 'var_to_ind.csv'))
        state = torch.load(os.path.join(run_dir, 'checkpoint_best.bin'), map_location='cpu')
        # Fine-tuned = trained from a pretrained checkpoint. Its pretraining statistics are in
        # the run folder (pretraining and fine-tuning in one folder) or the pretraining folder.
        finetune = bool(saved.get('load_ckpt_path'))
        stats_dir = None
        if finetune:
            candidates = [run_dir, os.path.dirname(saved['load_ckpt_path'])]
            stats_dir = next((d for d in candidates if os.path.exists(os.path.join(d, 'pt_saved_variables.pkl'))),
                             None)
            if stats_dir is None:
                raise FileNotFoundError(f'pt_saved_variables.pkl not found in {candidates}')
        self.data = Dataset(args, stats_dir)

        args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = Strats(args, pretrain=False, finetune=finetune).to(args.device)
        missing = [k for k in self.model.state_dict() if k not in state]
        if missing:
            raise ValueError(f'Checkpoint lacks {missing}')
        self.model.load_state_dict({k: state[k] for k in self.model.state_dict()})
        self.model.eval()
        self.ind_to_var = {i: v for v, i in self.data.var_to_ind.items()}

    def inputs(self):
        """The children's inputs (lists per child, and the N x D covariates) to modify for an analysis."""
        d = self.data
        return types.SimpleNamespace(values=d.values, times=d.times, varis=d.varis, demo=d.demo)

    def predict(self, children, inputs=None, logits=False):
        """Predicted probabilities (or logits) for the children, in evaluation order.

        Returns (children, predictions).
        """
        inputs = inputs or self.inputs()
        d, args = self.data, self.args
        seq_lens = [len(t) for t in inputs.times]
        order, out = [], []
        for ind in evaluation_batches(list(children), seq_lens, args.eval_batch_size, d.max_total_seq_len):
            values, times, varis, obs_mask = d.pad(ind, inputs.values, inputs.times, inputs.varis)
            batch = {'values': values, 'times': times, 'varis': varis, 'obs_mask': obs_mask,
                     'demo': torch.FloatTensor(inputs.demo[ind])}
            batch = {k: v.to(args.device) for k, v in batch.items()}
            with torch.no_grad():
                out.append(self.model(**batch, return_logits=logits).cpu().numpy())
            order.extend(ind)
        return np.array(order), np.concatenate(out)


def metrics(labels, probs):
    precision, recall, _ = precision_recall_curve(labels, probs)
    return {'auroc': roc_auc_score(labels, probs),
            'auprc': auc(recall, precision),  # trapezoid rule
            'average_precision': average_precision_score(labels, probs),
            'minrp': np.minimum(precision, recall).max()}
