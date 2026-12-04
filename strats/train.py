"""Train STraTS / iSTraTS on one fold: pretraining, fine-tuning, or training without pretraining.

    # 1. pretraining (training + validation children, no labels)
    python strats/train.py --pretrain 1 --output_dir OUT ...
    # 2. fine-tuning from the pretrained checkpoint
    python strats/train.py --load_ckpt_path OUT/checkpoint_best.bin --output_dir OUT ...
    # or: training without pretraining
    python strats/train.py --output_dir OUT2 ...

The model with the best validation result (AUPRC, or pretraining loss) is saved
as OUT/checkpoint_best.bin; validation and test results at that point go to
OUT/log.txt and OUT/results.json, and each child's predicted probability at
that point to OUT/predictions.csv (training without pretraining and
fine-tuning; columns henkilotunnus, fold, split, label, probability; it holds
identifiers, so it stays where the data are). The seed is --seed + the run number in --run.
"""
import argparse
import json
import os
import random
import re
import sys
from datetime import datetime

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from data import Dataset, PretrainDataset
from evaluate import Evaluator, PretrainEvaluator
from model import Strats


class Logger:
    def __init__(self, path):
        self.path = path

    def write(self, message):
        message = str(message)
        stamp = datetime.now().strftime('%d/%m/%Y %H:%M:%S') + ' >> '
        message = '\n' + stamp + message[1:] if message.startswith('\n') else stamp + message
        print(message)
        with open(self.path, 'a') as f:
            f.write(message + '\n')


def write_predictions(path, dataset, evaluator, fold):
    """Each child's probability from the latest evaluation of every split."""
    import pandas as pd
    ind_to_id = {i: c for c, i in dataset.ts_id_to_ind.items()}
    parts = []
    for split, name in (('eval_train', 'train'), ('val', 'val'), ('test', 'test')):
        pred, _, order = evaluator.last[split]
        parts.append(pd.DataFrame({'henkilotunnus': [ind_to_id[i] for i in order], 'fold': fold, 'split': name,
                                   'label': dataset.y[order].astype(int), 'probability': pred}))
    out = pd.concat(parts, ignore_index=True).drop_duplicates(subset=['split', 'henkilotunnus'])
    out.to_csv(path, index=False)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='../../Data_Preperation/prep_dataset/processed')
    p.add_argument('--dataset', default='offlabel_90_days')
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--run', default='1', help="run number; '2o10' is also accepted")
    p.add_argument('--exclude_var_endings', default='', help='comma/space separated variable suffixes to leave out')
    p.add_argument('--model_type', default='strats', choices=['strats', 'istrats'])
    p.add_argument('--pretrain', type=int, default=0)
    p.add_argument('--load_ckpt_path', default=None, help='pretrained checkpoint to fine-tune from')
    p.add_argument('--max_obs', type=int, default=-1, help='records per child; -1 = all')
    p.add_argument('--hid_dim', type=int, default=32)
    p.add_argument('--num_layers', type=int, default=2)
    p.add_argument('--num_heads', type=int, default=4)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--attention_dropout', type=float, default=0.2)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--seed', type=int, default=2023)
    p.add_argument('--max_epochs', type=int, default=50)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--train_batch_size', type=int, default=16)
    p.add_argument('--gradient_accumulation_steps', type=int, default=1)
    p.add_argument('--eval_batch_size', type=int, default=16)
    p.add_argument('--print_train_loss_every', type=int, default=100)
    p.add_argument('--validate_after', type=int, default=-1)
    p.add_argument('--validate_every', type=int, default=None)
    p.add_argument('--lr_scheduler', default='none', choices=['none', 'plateau'])
    p.add_argument('--lr_factor', type=float, default=0.5)
    p.add_argument('--lr_patience', type=int, default=5)
    p.add_argument('--lr_min', type=float, default=1e-6)
    p.add_argument('--weight_decay', type=float, default=0.01, help='AdamW weight decay')
    p.add_argument('--select_metric', default='auprc', choices=['auprc', 'ap'],
                   help='validation metric for early stopping and the learning-rate schedule: auprc = '
                        'trapezoid area; ap = average precision (used in this study: the trapezoid area '
                        'can rate a model with many tied scores highly)')
    p.add_argument('--inputs', default='records',
                   choices=['records', 'records_time0', 'summaries_filled', 'summaries_observed',
                            'summaries_zeros', 'records_absent', 'records_absent_time0'],
                   help='ablation ladder: records without times, or the baselines\' summary values '
                        '(filled, observed only, or observed + 0 fills) at time 0; records_absent: '
                        'records plus a 0 record for each absent diagnosis, medication, ward stay and '
                        'qualitative lab (--absent_time); records_absent_time0: the same with every time 0 '
                        '(ablation ladder); training without pretraining only')
    p.add_argument('--absent_time', default='median', choices=['median', '0', '90'],
                   help='records_absent: time of the absence records (maternal medications: mid-pregnancy)')
    p.add_argument('--summary_dir', default=None, help='make_features.py output for --inputs summaries_*')
    p.add_argument('--pretrain_task', default='mask', choices=['mask', 'forecast'],
                   help='mask: predict one hidden observation of each variable (used in this study); forecast: '
                        'from the records up to a random time point, predict each variable\'s next value')
    p.add_argument('--forecast_window', type=float, default=0,
                   help='days after the cut whose values are targets for --pretrain_task forecast; '
                        'never shorter than up to the next time point (0: the next time point only)')
    args = p.parse_args()
    if args.pretrain_task == 'forecast' and not args.pretrain:
        p.error('--pretrain_task forecast is for pretraining (--pretrain 1)')
    if args.forecast_window < 0:
        p.error('--forecast_window must be >= 0')
    if args.inputs not in ('records', 'records_absent') and (args.pretrain or args.load_ckpt_path):
        p.error('--inputs summaries_* and records_time0 are for training without pretraining only')
    if args.inputs == 'records_absent' and args.pretrain and args.pretrain_task != 'mask':
        p.error('--inputs records_absent: not with the forecasting pretraining')
    if args.inputs.startswith('summaries') and not args.summary_dir:
        p.error('--inputs summaries_* needs --summary_dir')
    args.exclude_var_endings = [s for s in re.split(r'[,\s]+', args.exclude_var_endings.strip()) if s]
    return args


def mixed_precision(args):
    """bfloat16 on the GPU (float16 without a gradient scaler could round small gradients
    to zero and the attention mask to -inf)."""
    return torch.amp.autocast('cuda', dtype=torch.bfloat16)


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.device_count() > 0:
        torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = True


def main():
    args = parse_args()
    # A finished fine-tuning or training without pretraining leaves var_to_ind.csv, which
    # data.py would reuse; pretraining leaves none, so fine-tuning may share its folder.
    if not args.pretrain and os.path.exists(os.path.join(args.output_dir, 'var_to_ind.csv')):
        raise SystemExit(f'{args.output_dir} already holds a trained model (var_to_ind.csv); '
                         'give a new folder name.')
    os.makedirs(args.output_dir, exist_ok=True)
    args.logger = Logger(os.path.join(args.output_dir, 'log.txt'))
    args.logger.write('\n' + str({k: v for k, v in vars(args).items() if k != 'logger'}))
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_all_seeds(args.seed + int(args.run.split('o')[0]))
    best_path = os.path.join(args.output_dir, 'checkpoint_best.bin')

    finetune = args.load_ckpt_path is not None
    if args.pretrain:
        dataset = PretrainDataset(args)
        evaluator = PretrainEvaluator(args)
    else:
        dataset = Dataset(args, os.path.dirname(args.load_ckpt_path) if finetune else None)
        evaluator = Evaluator(args)

    model = Strats(args, pretrain=bool(args.pretrain), finetune=finetune and not args.pretrain).to(args.device)
    args.logger.write(f'# parameters: {sum(p.numel() for p in model.parameters())}')
    if finetune:
        # Copy every pretrained tensor the model also has (not binary_head)
        state = model.state_dict()
        state.update({k: v for k, v in torch.load(args.load_ckpt_path, map_location=args.device).items()
                      if k in state})
        model.load_state_dict(state)
        args.logger.write('\nModel loaded from checkpoint')

    batches_per_epoch = len(dataset.splits['train']) / args.train_batch_size
    max_steps = int(round(batches_per_epoch) * args.max_epochs)
    validate_every = args.validate_every or int(np.ceil(batches_per_epoch))
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (ReduceLROnPlateau(optimizer, mode='max', factor=args.lr_factor, patience=args.lr_patience,
                                   min_lr=args.lr_min) if args.lr_scheduler == 'plateau' else None)
    splits = ['val'] if args.pretrain else ['val', 'eval_train', 'test']

    if args.validate_after < 0:
        for split in splits:
            evaluator.evaluate(model, dataset, split, train_step=-1)

    model.train()
    wait, best_metric, best = args.patience, -np.inf, {}
    cum_loss, n_loss = 0, 0
    bad_steps = 0  # steps skipped for non-finite loss or gradients
    for step in range(max_steps):
        batch = {k: v.to(args.device) for k, v in dataset.get_batch().items()}
        with mixed_precision(args):
            loss = model(**batch)
        if torch.isfinite(loss).all():
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
            if not torch.isfinite(norm):  # a non-finite gradient would make the weights NaN
                optimizer.zero_grad()
                bad_steps += 1
            elif (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
        else:
            bad_steps += 1
        cum_loss += loss.item()
        n_loss += 1
        if (step + 1) % args.print_train_loss_every == 0:
            args.logger.write(f'\nTrain-loss at step {step + 1}: {cum_loss / n_loss}')
            cum_loss, n_loss = 0, 0

        # An epoch is round(n/batch) steps but validation comes every ceil(n/batch); the last
        # step is always validated, so the last epoch is too
        last = step + 1 == max_steps
        if step + 1 >= args.validate_after and ((step + 1) % validate_every == 0 or last):
            if bad_steps > (step + 1) // 2:
                diverged(args, step, bad_steps, 'most steps had a non-finite loss or gradient')
            if not all(torch.isfinite(w).all() for w in model.parameters()):
                diverged(args, step, bad_steps, 'non-finite weights')
            try:
                results = {split: evaluator.evaluate(model, dataset, split, train_step=step) for split in splits}
            except ValueError as e:  # sklearn: 'Input contains NaN' (predictions broke down)
                if 'NaN' not in str(e):
                    raise
                diverged(args, step, bad_steps, 'NaN predictions')
            model.train(True)
            metric = results['val']['loss_neg'] if args.pretrain else \
                results['val']['average_precision' if args.select_metric == 'ap' else 'auprc']
            if metric > best_metric:
                best_metric, best = metric, {'step': step, **results}
                args.logger.write('\nSaving ckpt at ' + best_path)
                torch.save(model.state_dict(), best_path)
                if not args.pretrain:
                    write_predictions(os.path.join(args.output_dir, 'predictions.csv'), dataset, evaluator, args.fold)
                wait = args.patience
            else:
                wait -= 1
                args.logger.write('Updating wait to ' + str(wait))
                if wait == 0:
                    args.logger.write('Patience reached')
                    break
            if scheduler is not None:
                scheduler.step(metric)

    args.logger.write('Final val res: ' + str(best.get('val')))
    args.logger.write('Final test res: ' + str(best.get('test')))
    if torch.cuda.is_available():
        args.logger.write(f'Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(best, f, indent=2, default=float)


def diverged(args, step, bad_steps, why):
    """Training broke down: write diverged.json and exit with code 3, which the
    launchers do not retry; the Optuna search scores such a trial as the worst (AP 0)."""
    args.logger.write(f'\nDIVERGED at step {step + 1}: {why} ({bad_steps} steps skipped)')
    with open(os.path.join(args.output_dir, 'diverged.json'), 'w') as f:
        json.dump({'step': step + 1, 'bad_steps': bad_steps, 'why': why}, f)
    sys.exit(DIVERGED_EXIT)


DIVERGED_EXIT = 3

if __name__ == '__main__':
    main()
