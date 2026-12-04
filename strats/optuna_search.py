"""Bayesian hyperparameter search of STraTS with Optuna, on the records plus absence
records (train.py --inputs records_absent).

    python strats/optuna_search.py search  <data_dir> <out_dir> --arm {plain,pretrained}
        [--trials 40] [--folds 1 2 3] [--parallel-trials 2] [--extra "..."]
    python strats/optuna_search.py summary <out_dir> --arm {plain,pretrained}
    python strats/optuna_search.py confirm <data_dir> <out_dir> --arm {plain,pretrained} [--top 3] [--parallel 6]
    python strats/optuna_search.py final   <data_dir> <out_dir> --arm {plain,pretrained}
        [--folds 1 2 3 4 5] [--runs 1 2 3] [--parallel 6] [--dry-run]
    python strats/optuna_search.py search|summary|confirm|final ... --arm plain
        --rung {summaries_filled,records_absent_time0} [--summary-dir <features_dir>]

search   TPE sampler (seed SEED, constant liar for parallel trials), no pruning. One
         trial = one setting trained once (run 1) on each of --folds, in parallel;
         its value = mean validation average precision (results.json
         val.average_precision). Training selects its checkpoint on the same metric
         (train.py --select_metric ap). Space: SPACE below. Every trial is appended to
         <out_dir>/optuna_<arm>/trials.jsonl when it starts and when it ends; the same
         command resumes: finished trials are given back to the sampler, unfinished
         ones are tried again first (their finished folds are reused), then new ones
         until --trials are finished.
         pretrained: each architecture is pretrained once per fold (masked-value
         prediction, lr 5e-4, dropout 0.1; the same input) and the
         checkpoint is reused by every trial with that architecture; the trial tunes
         the fine-tuning (lr, dropout, weight decay).
summary  the trials, best first (optuna_<arm>/search_best.json: the search's best)
confirm  the --top 3 settings of the search, run 1 on all
         5 folds (the search's folds are reused, so only folds 4-5 are trained); the
         one with the highest 5-fold mean validation AP -> optuna_<arm>/selected.json
final    the selected setting on --folds x --runs (default all 5 folds x runs 1-3;
         run 1 is reused). Pretrained: one pretraining per fold and run.
         Then analysis/select_runs.py --metric ap picks one run per fold.
--rung   a ladder step's own search: search, summary, confirm and final as above,
         on the step's input (summaries_filled = step 2, needs --summary-dir;
         records_absent_time0 = step 3), into <out_dir>/optuna_plain_<input>/.

Folders: <out_dir>/optuna_<arm>/strats/<setting>/fold_<k>_run_<r>, pretraining
<out_dir>/optuna_<arm>/strats/<architecture>/fold_<k>_run_<r>_pretrain. Training,
retries and Ctrl+C as strats/launch.py (its Launcher). A trial whose fold gives up
is marked failed and not repeated. A trial whose training (or pretraining) diverged
(train.py: diverged.json) is scored as the worst value, AP 0, so the
sampler learns to avoid that region instead of ignoring it.
"""
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from launch import FIXED, Launcher, options  # noqa: E402

SEED = 2026
MODEL = 'strats'
INPUTS = ['--inputs', 'records_absent', '--absent_time', 'median', '--select_metric', 'ap']
RUN_FIXED = {**FIXED, 'train_batch_size': 32, 'eval_batch_size': 32}
SPACE = {
    'hid_dim': ('cat', (16, 32, 64, 128)),
    'num_layers': ('cat', (1, 2, 3)),
    'num_heads': ('cat', (2, 4, 8)),
    'dropout': ('float', 0.0, 0.3, False),
    'lr': ('float', 1e-4, 1e-3, True),  # upper end: --lr-max
    'weight_decay': ('float', 1e-4, 1e-1, True),
}
ARCH_KEYS = ('hid_dim', 'num_layers', 'num_heads')
PRETRAIN = {'dropout': 0.1, 'attention_dropout': 0.1, 'lr': 5e-4}
TIE_WARN = 0.2  # warn when this share of validation children have one identical score


def distributions():
    import optuna.distributions as d
    out = {}
    for k, spec in SPACE.items():
        out[k] = d.CategoricalDistribution(list(spec[1])) if spec[0] == 'cat' else \
            d.FloatDistribution(spec[1], spec[2], log=spec[3])
    return out


def in_space(s):
    """The setting lies in SPACE (trials from an earlier, wider space are left out)."""
    for k, spec in SPACE.items():
        if spec[0] == 'cat' and s[k] not in spec[1]:
            return False
        if spec[0] == 'float' and not spec[1] <= s[k] <= spec[2]:
            return False
    return True


def rounded(params):
    """Values as trained and named: lr and weight decay to 2 significant digits, dropout to 2 decimals."""
    s = dict(params)
    s['lr'] = float(f"{s['lr']:.2g}")
    s['weight_decay'] = float(f"{s['weight_decay']:.2g}")
    s['dropout'] = round(s['dropout'], 2)
    return s


def arch_name(s):
    return f"h{s['hid_dim']}_l{s['num_layers']}_a{s['num_heads']}"


def setting_name(s):
    return f"{arch_name(s)}_lr{s['lr']:g}_d{s['dropout']:g}_wd{s['weight_decay']:g}"


def train_options(fold, run, s, inputs=None):
    s = {**s, 'attention_dropout': s['dropout']}
    return (['--model_type', MODEL, '--fold', str(fold), '--run', str(run)] + options(s) + options(RUN_FIXED)
            + (INPUTS if inputs is None else inputs))


LADDER_INPUTS = ('summaries_filled', 'records_absent_time0')  # steps 2 and 3 of the ablation ladder


def ladder_inputs(name, summary_dir):
    """train.py options of a ladder rung: its input, the same selection metric as the search."""
    out = ['--inputs', name, '--select_metric', 'ap']
    if name.startswith('records_absent'):
        out += ['--absent_time', 'median']
    if name.startswith('summaries'):
        out += ['--summary_dir', summary_dir]
    return out


def arm_dir(a):
    """<out_dir>/optuna_<arm>; a ladder step's own search (--rung): <out_dir>/optuna_plain_<input>."""
    rung = getattr(a, 'rung', None)
    return os.path.join(a.out_dir, f'optuna_{a.arm}_{rung}' if rung else f'optuna_{a.arm}')


def rung_note(a):
    rung = getattr(a, 'rung', None)
    return f' {rung}' if rung else ''


class Search:
    def __init__(self, a):
        self.a = a
        self.dir = arm_dir(a)
        self.base = os.path.join(self.dir, MODEL)
        self.log_path = os.path.join(self.dir, 'trials.jsonl')
        # a ladder step's own search trains on that step's input
        rung = getattr(a, 'rung', None)
        self.inputs = ladder_inputs(rung, a.summary_dir) if rung else None
        self.launcher = Launcher(a)
        self.lock = threading.Lock()
        self.pretrain_locks = {}
        # at most this many trainings at once over all running trials (GPU memory)
        n = getattr(a, 'max_trainings', None)
        self.slots = threading.BoundedSemaphore(n) if n else None

    def record(self, **entry):
        with self.lock, open(self.log_path, 'a') as f:
            f.write(json.dumps({'time': f'{datetime.now():%Y-%m-%d %H:%M:%S}', **entry}) + '\n')

    def history(self):
        """Finished trials (setting -> entry) and settings started but not finished, in order."""
        done, started = {}, []
        if os.path.exists(self.log_path):
            for line in open(self.log_path):
                e = json.loads(line)
                name = setting_name(e['setting'])
                if e['event'] == 'start':
                    started.append(e['setting'])
                elif e['event'] in ('complete', 'fail'):
                    done[name] = e
        unfinished, seen = [], set()
        for s in started:
            name = setting_name(s)
            if name not in done and name not in seen:
                unfinished.append(s)
                seen.add(name)
        return done, unfinished

    def pretrained(self, s, fold, run):
        """The pretraining checkpoint of this architecture, fold and run (trained once)."""
        key = (arch_name(s), fold, run)
        with self.lock:
            lock = self.pretrain_locks.setdefault(key, threading.Lock())
        with lock:
            arch = {k: s[k] for k in ARCH_KEYS}
            return self.launcher.train(
                os.path.join(self.base, arch_name(s), f'fold_{fold}_run_{run}_pretrain'),
                ['--model_type', MODEL, '--fold', str(fold), '--run', str(run)]
                + options({**arch, **PRETRAIN}) + options(RUN_FIXED) + INPUTS + ['--pretrain', '1'])

    def diverged(self, s, fold):
        """Run 1 of this setting and fold (or its pretraining) stopped because training diverged."""
        folders = [os.path.join(self.base, setting_name(s), f'fold_{fold}_run_1')]
        if self.a.arm == 'pretrained':
            folders.append(os.path.join(self.base, arch_name(s), f'fold_{fold}_run_1_pretrain'))
        return any(os.path.exists(os.path.join(f + r, 'diverged.json')) for f in folders for r in ('', '_retry1'))

    def fit(self, s, fold, run):
        """Train one setting on one fold and run; the finished folder or None."""
        extra = []
        if self.a.arm == 'pretrained':
            pre = self.pretrained(s, fold, run)
            if pre is None:
                return None
            extra = ['--load_ckpt_path', os.path.join(pre, 'checkpoint_best.bin')]
        if self.slots is None:
            return self.launcher.train(os.path.join(self.base, setting_name(s), f'fold_{fold}_run_{run}'),
                                       train_options(fold, run, s, self.inputs) + extra)
        with self.slots:
            return self.launcher.train(os.path.join(self.base, setting_name(s), f'fold_{fold}_run_{run}'),
                                       train_options(fold, run, s, self.inputs) + extra)

    def evaluate(self, s):
        """Mean validation AP over the folds (run 1), or None if a fold failed."""
        with ThreadPoolExecutor(max_workers=len(self.a.folds)) as pool:
            folders = list(pool.map(lambda k: self.fit(s, k, 1), self.a.folds))
        if any(f is None for f in folders):
            if any(self.diverged(s, k) for k, f in zip(self.a.folds, folders) if f is None):
                self.launcher.log(f'trial setting {setting_name(s)} diverged: scored as AP 0')
                return 0.0, {'val_ap': [0.0] * len(folders), 'max_tie_share': [0.0] * len(folders), 'diverged': True}
            return None, None
        vals, ties = [], []
        for f in folders:
            with open(os.path.join(f, 'results.json')) as fh:
                val = json.load(fh)['val']
            vals.append(val['average_precision'])
            ties.append(val.get('max_tie_share', 0.0))
        if max(ties) > TIE_WARN:
            self.launcher.log(f'WARNING {setting_name(s)}: up to {max(ties):.0%} of validation children '
                              'share one score (collapsed model?)')
        return sum(vals) / len(vals), {'val_ap': vals, 'max_tie_share': ties}


def search(a):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    S = Search(a)
    os.makedirs(os.path.dirname(S.log_path), exist_ok=True)
    S.launcher.log_path = os.path.join(S.dir, 'launch_log.txt')
    dist = distributions()
    done, unfinished = S.history()
    outside = [n for n, e in done.items() if not in_space(e['setting'])] + \
        [setting_name(s) for s in unfinished if not in_space(s)]
    if outside:
        S.launcher.log(f'left out (outside the search space): {outside}')
    done = {n: e for n, e in done.items() if in_space(e['setting'])}
    unfinished = [s for s in unfinished if in_space(s)]
    # after a restart the seed moves on, so the sampler does not repeat its first draws
    sampler = optuna.samplers.TPESampler(seed=SEED + len(done), constant_liar=True)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    for e in done.values():  # earlier trials back to the sampler
        study.add_trial(optuna.trial.create_trial(
            params=e['setting'], distributions=dist,
            value=e.get('value') if e['event'] == 'complete' else None,
            state=optuna.trial.TrialState.COMPLETE if e['event'] == 'complete' else optuna.trial.TrialState.FAIL))
    for s in unfinished:
        study.enqueue_trial(s)
    n_done = sum(e['event'] == 'complete' for e in done.values())
    S.launcher.log(f'== optuna {a.arm}{rung_note(a)}: {n_done} trials finished, {len(unfinished)} to resume, '
                   f'target {a.trials}; folds {a.folds}')
    budget = {'left': a.trials - n_done}
    running = set()

    def worker():
        while not S.launcher.stopping.is_set():
            with S.lock:
                if budget['left'] <= 0:
                    return
                trial = study.ask(dist)
                s = rounded(trial.params)
                known = done.get(setting_name(s))
                if known is not None or setting_name(s) in running:
                    # a setting already tried (or running): give the sampler its result, draw again
                    if known is not None and known['event'] == 'complete':
                        study.tell(trial, known['value'])
                    else:
                        study.tell(trial, state=optuna.trial.TrialState.FAIL)
                    continue
                budget['left'] -= 1
                running.add(setting_name(s))
            S.record(event='start', number=trial.number, setting=s)
            value, detail = S.evaluate(s)
            if S.launcher.stopping.is_set():
                return
            with S.lock:
                if value is None:
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                else:
                    study.tell(trial, value)
            with S.lock:
                running.discard(setting_name(s))
                done[setting_name(s)] = {'event': 'fail' if value is None else 'complete', 'value': value}
            if value is None:
                S.record(event='fail', number=trial.number, setting=s)
                S.launcher.log(f'trial {trial.number} {setting_name(s)} FAILED')
            else:
                S.record(event='complete', number=trial.number, setting=s, value=value, **detail)
                best = study.best_trial
                S.launcher.log(f'trial {trial.number} {setting_name(s)} mean val AP {value:.4f} '
                               f'(best so far {best.value:.4f}, {setting_name(rounded(best.params))})')

    pool = ThreadPoolExecutor(max_workers=a.parallel_trials)
    futures = [pool.submit(worker) for _ in range(a.parallel_trials)]
    try:
        for f in futures:
            f.result()
    except KeyboardInterrupt:
        S.launcher.stop()
        pool.shutdown(wait=True, cancel_futures=True)
        S.launcher.log('== stopped by Ctrl+C; the same command resumes')
        sys.exit(130)
    pool.shutdown()
    S.launcher.log(f'== optuna {a.arm}{rung_note(a)} finished')
    summary(a)


def summary(a):
    S = Search(a)
    done, unfinished = S.history()
    done = {n: e for n, e in done.items() if in_space(e['setting'])}
    unfinished = [s for s in unfinished if in_space(s)]
    rows = sorted((e for e in done.values() if e['event'] == 'complete'), key=lambda e: -e['value'])
    if not rows:
        sys.exit('no finished trials yet')
    print(f"{'#':>3} {'setting':40s} {'mean val AP':>11}  folds")
    for e in rows:
        print(f"{e['number']:>3} {setting_name(e['setting']):40s} {e['value']:11.4f}  "
              + ' '.join(f'{v:.4f}' for v in e['val_ap'])
              + ('  (ties!)' if max(e['max_tie_share']) > TIE_WARN else ''))
    failed = [e for e in done.values() if e['event'] == 'fail']
    print(f'{len(rows)} finished, {len(failed)} failed, {len(unfinished)} unfinished')
    best = rows[0]
    path = os.path.join(S.dir, 'search_best.json')
    rung = {'rung': a.rung} if getattr(a, 'rung', None) else {}
    with open(path, 'w') as f:
        json.dump({'setting': best['setting'], 'name': setting_name(best['setting']), 'mean_val_ap': best['value'],
                   'val_ap': best['val_ap'], 'n_trials': len(rows), 'arm': a.arm, **rung}, f, indent=2)
    print(f"search's best {setting_name(best['setting'])} -> {path}")
    return rows


def confirm(a):
    """The top settings of the search on all 5 folds (run 1); the best 5-fold mean -> selected.json."""
    S = Search(a)
    done, _ = S.history()
    done = {n: e for n, e in done.items() if in_space(e['setting'])}
    rows = sorted((e for e in done.values() if e['event'] == 'complete'), key=lambda e: -e['value'])[:a.top]
    if not rows:
        sys.exit('no finished trials yet')
    if not a.dry_run:
        S.launcher.log_path = os.path.join(S.dir, 'launch_log.txt')
        S.launcher.log(f'== confirm {a.arm}{rung_note(a)}: top {len(rows)} on folds {a.folds}')
    S.launcher.run_all([lambda s=e['setting'], k=k: S.fit(s, k, 1) for e in rows for k in a.folds])
    if a.dry_run:
        return
    ranking = []
    for e in rows:
        s, vals = e['setting'], []
        for k in a.folds:
            folder = os.path.join(S.base, setting_name(s), f'fold_{k}_run_1')
            done_dir = [f for f in (folder, folder + '_retry1') if os.path.exists(os.path.join(f, 'results.json'))]
            if not done_dir:
                sys.exit(f'not finished: {folder}')
            with open(os.path.join(done_dir[0], 'results.json')) as fh:
                vals.append(json.load(fh)['val']['average_precision'])
        ranking.append({'setting': s, 'name': setting_name(s), 'search_value': e['value'],
                        'mean_val_ap': sum(vals) / len(vals), 'val_ap': vals})
    ranking.sort(key=lambda r: -r['mean_val_ap'])
    for r in ranking:
        print(f"{r['name']:40s} search {r['search_value']:.4f}  all folds {r['mean_val_ap']:.4f}  "
              + ' '.join(f'{v:.4f}' for v in r['val_ap']))
    best = ranking[0]
    path = os.path.join(S.dir, 'selected.json')
    rung = {'rung': a.rung} if getattr(a, 'rung', None) else {}
    with open(path, 'w') as f:
        json.dump({**best, 'folds': a.folds, 'arm': a.arm, **rung, 'ranking': ranking,
                   'rule': f'top {len(ranking)} of the search, best mean validation AP over folds {a.folds}'},
                  f, indent=2)
    print(f"selected {best['name']} -> {path}")


def final(a):
    path = os.path.join(arm_dir(a), 'selected.json')
    if not os.path.exists(path):
        sys.exit(f'{path} missing: run confirm first')
    with open(path) as f:
        s = json.load(f)['setting']
    S = Search(a)
    if not a.dry_run:
        S.launcher.log_path = os.path.join(S.dir, 'launch_log.txt')
        S.launcher.log(f'== final {a.arm}{rung_note(a)} {setting_name(s)}: folds {a.folds}, runs {a.runs}')
    jobs = [lambda k=k, r=r: S.fit(s, k, r) for r in a.runs for k in a.folds]
    S.launcher.run_all(jobs)
    if not a.dry_run:
        S.launcher.log(f'== final {a.arm}{rung_note(a)} finished')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=['search', 'summary', 'confirm', 'final'])
    p.add_argument('--summary-dir', dest='summary_dir', default=None,
                   help='--rung summaries_filled: make_features.py output')
    p.add_argument('--rung', default=None, choices=LADDER_INPUTS,
                   help='search, summary, confirm, final: a ladder step\'s own search on this input '
                        '(summaries_filled = step 2, records_absent_time0 = step 3), into <out_dir>/optuna_plain_<rung>')
    p.add_argument('--top', type=int, default=3, help='confirm: settings of the search to train on all folds')
    p.add_argument('paths', nargs='+', help='<data_dir> <out_dir>, or <out_dir> for summary')
    p.add_argument('--arm', required=True, choices=['plain', 'pretrained'])
    p.add_argument('--trials', type=int, default=40)
    p.add_argument('--folds', type=int, nargs='+', default=None,
                   help='search: default 1 2 3; final: default 1-5')
    p.add_argument('--runs', type=int, nargs='+', default=[1, 2, 3], help='final: runs')
    p.add_argument('--parallel-trials', dest='parallel_trials', type=int, default=2,
                   help='search: trials at a time (each runs its folds in parallel)')
    p.add_argument('--parallel', type=int, default=6, help='final: trainings at a time')
    p.add_argument('--max-trainings', dest='max_trainings', type=int, default=None,
                   help='search: at most this many trainings at once over all running trials (default: no limit)')
    p.add_argument('--dry-run', dest='dry_run', action='store_true', help='final: print the commands only')
    p.add_argument('--extra', default='', help='more train.py options for every run (e.g. "--max_epochs 1")')
    p.add_argument('--lr-max', dest='lr_max', type=float, default=None,
                   help='upper end of the learning-rate range (default 1e-3; this study: 3e-3)')
    a = p.parse_args()
    if a.rung and a.arm != 'plain':
        p.error('--rung: the search, summary, confirm and final steps of --arm plain only')
    if a.rung and a.rung.startswith('summaries') and not a.summary_dir and a.step != 'summary':
        p.error(f'--rung {a.rung} needs --summary-dir (make_features.py output)')
    if a.lr_max is not None:
        SPACE['lr'] = ('float', SPACE['lr'][1], a.lr_max, True)
    if a.step == 'summary':
        a.data_dir, (a.out_dir,) = None, a.paths
    else:
        a.data_dir, a.out_dir = a.paths
    if a.folds is None:
        a.folds = [1, 2, 3] if a.step == 'search' else [1, 2, 3, 4, 5]
    if a.step == 'search':
        a.dry_run = False
    return a


def main():
    a = parse_args()
    {'search': search, 'summary': summary, 'confirm': confirm, 'final': final}[a.step](a)


if __name__ == '__main__':
    main()
