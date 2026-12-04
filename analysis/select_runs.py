"""The run to analyse in each fold: the one with median validation AP.

    python analysis/select_runs.py --metric ap <run_dir> [<run_dir> ...]

Give all runs of one model (three per fold). Prints one run folder per fold,
in fold order (upper median for an even number of runs), so every per-fold
analysis uses the same model as the performance table. Example:

    for d in $(python analysis/select_runs.py --metric ap RUN_DIRS); do
        python analysis/loo_attribution.py $d DATA_DIR loo/$(basename $d)
    done

Details per fold (runs, validation metric) go to stderr. Without --metric ap
the median is taken by the trapezoid AUPRC.
"""
import ast
import json
import os
import re
import sys

STEP = re.compile(r'Result on (val|test) split at train step\s+(-?\d+): (\{.*\})')


def run_result(run_dir):
    """(fold, run, val metrics, test metrics) at the saved checkpoint."""
    path = os.path.join(run_dir, 'results.json')
    if os.path.exists(path):
        with open(path) as f:
            r = json.load(f)
        with open(os.path.join(run_dir, 'log.txt'), errors='replace') as f:
            settings = [ast.literal_eval(l.split(' >> ', 1)[1]) for l in f if ' >> {' in l]
        return int(settings[-1]['fold']), str(settings[-1]['run']), r['val'], r['test']
    with open(os.path.join(run_dir, 'log.txt'), errors='replace') as f:
        lines = f.readlines()
    args = [l for l in lines if 'Namespace(' in l][-1]
    last, best = {}, None
    for line in lines:
        m = STEP.search(line)
        if m:
            last[m.group(1)] = ast.literal_eval(re.sub(r'np\.float64\(([^)]*)\)', r'\1', m.group(3)))
        if 'Saving ckpt at' in line and 'val' in last:
            best = (dict(last['val']), dict(last.get('test', {})))
    if best is None or 'auprc' not in best[0]:
        raise ValueError(f'No fine-tuned checkpoint result in {run_dir}/log.txt')
    return (int(re.search(r'\bfold=(\d+)', args).group(1)), re.search(r"\brun='?(\w+)", args).group(1),
            best[0], best[1])


def median_runs(run_dirs, metric='auprc'):
    """Per fold, (run_dir, result, number of runs) of the run with median validation AUPRC (upper median);
    metric 'average_precision': median validation AP instead."""
    runs = [(d, run_result(d)) for d in run_dirs]
    chosen = []
    for fold in sorted({r[0] for _, r in runs}):
        candidates = sorted([x for x in runs if x[1][0] == fold], key=lambda x: (x[1][2][metric], x[1][1]))
        chosen.append(candidates[len(candidates) // 2] + (len(candidates),))
    return chosen


def main():
    args = sys.argv[1:]
    metric = 'auprc'
    if args[:2] == ['--metric', 'ap']:
        metric, args = 'average_precision', args[2:]
    if not args:
        sys.exit(__doc__)
    for run_dir, (fold, run, val, _), n in median_runs(args, metric):
        label = 'AP' if metric == 'average_precision' else 'AUPRC'
        print(f'fold {fold}: run {run} of {n}, validation {label} {val[metric]:.4f}', file=sys.stderr)
        print(run_dir)


if __name__ == '__main__':
    main()
