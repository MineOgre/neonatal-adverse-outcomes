"""Variable importance of one trained run: performance after removing variables.

    python analysis/ablation.py <run_dir> <data_dir> <new_output_dir>
        [--what variables,groups,demographics,sources,covariates] [--group "a,b" ...]
        [--repeats 5]

  variables     each time-varying variable is removed from every child
                (its observations are deleted, so the sequence gets shorter)
  groups        the variables of each --group are removed together
                (default: phenobarbital medication + serum concentration)
  demographics  each time-fixed covariate is permuted across the children of
                the split (permutation importance)
  sources       all variables of a source (name suffix: _lab, _childmed, ...)
                are removed together
  covariates    all time-fixed covariates permuted together (one order of the
                children for all of them, --repeats times), recorded as one more
                source, 'source:demog' (Fig 3A)

Writes variable_ablation.csv (AUROC, AUPRC, ... on validation and test, with
the unchanged model first as '__baseline__').

Runs trained with absence records (--inputs records_absent): removing a
variable that has them (diagnoses, medications, ward stays, qualitative labs)
replaces the child's records of it with its absence record ("never
recorded", as the model saw for children without it); quantitative labs are
deleted. --delete-absent deletes all.

A child who never had the removed variables keeps its baseline prediction
(removing nothing changes nothing), so only the children who had them are
predicted again; demographics are permuted --repeats times with fixed seeds.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

from common import TrainedRun, metrics
from covariates import covariate_groups  # noqa: E402 (strats/, on the path through common)

SPLITS = ('val', 'test')
PHENOBARBITAL = 'N03AA02_childmed,S -Fenob_lab'  # medication and serum concentration


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir')
    p.add_argument('data_dir')
    p.add_argument('output_dir')
    p.add_argument('--what', default='variables,groups,demographics,sources,covariates')
    p.add_argument('--group', action='append', default=None,
                   help='comma-separated variables removed together (default: the phenobarbital group)')
    p.add_argument('--repeats', type=int, default=5, help='permutations per covariate')
    p.add_argument('--variables', default=None,
                   help='comma-separated: ablate only these time-dependent variables (default: all)')
    p.add_argument('--delete-absent', dest='delete_absent', action='store_true',
                   help='runs with absence records: delete removed variables instead of setting them to '
                        'their absence record')
    return p.parse_args()


def source_of(variable):
    return variable.rsplit('_', 1)[1] if '_' in variable else 'unknown'


class Ablation:
    def __init__(self, run):
        self.run = run
        self.y = run.data.y
        self.base_inputs = run.inputs()
        self.baseline = {}
        for split in SPLITS:
            order, probs = run.predict(run.data.splits[split])
            self.baseline[split] = (order, probs)

    def removed(self, var_indices):
        """Inputs without the observations of var_indices, and the children who had any.

        A run trained with absence records (--inputs records_absent): a variable
        that has them is not deleted but set to "never recorded": the child's records of it
        are replaced by its absence record, as the model saw for children without it. A child
        who had only the absence record is unchanged. Other variables (quantitative labs) are
        deleted. self.delete_absent = True: delete those too."""
        base = self.base_inputs
        d = self.run.data
        fill = {} if getattr(self, 'delete_absent', False) else getattr(d, 'absent_record', {})
        absent_varis = getattr(d, 'absent_varis', None)
        keep = [~np.isin(v, var_indices) for v in base.varis]
        changed = {i for i, k in enumerate(keep) if not k.all()}
        filled = [v for v in var_indices if v in fill]
        if filled:  # a child changes if a removed variable had real records, not only its absence record
            changed = {i for i in changed
                       if any(v not in fill or v not in absent_varis[i] for v in set(base.varis[i][~keep[i]].tolist()))}
        values, times, varis = [], [], []
        for i, k in enumerate(keep):
            if i not in changed:
                values.append(base.values[i]), times.append(base.times[i]), varis.append(base.varis[i])
                continue
            add = [v for v in filled if (base.varis[i] == v).any()]  # one absence record per variable
            values.append(np.concatenate([base.values[i][k], [fill[v][0] for v in add]]).astype(base.values[i].dtype))
            times.append(np.concatenate([base.times[i][k], [fill[v][1][i] for v in add]]).astype(base.times[i].dtype))
            varis.append(np.concatenate([base.varis[i][k], add]).astype(base.varis[i].dtype))
        inputs = type(base)(values=values, times=times, varis=varis, demo=base.demo)
        return inputs, changed

    def permuted(self, demo_indices, repeat):
        """Inputs with covariates permuted within each split (all children change)."""
        demo = self.base_inputs.demo.copy()
        for s, members in enumerate(self.run.data.splits.values()):
            members = list(members)
            if not members:
                continue
            # one permutation for all the columns, so a covariate keeps its "not recorded" flag
            order = np.random.RandomState(seed=[repeat, demo_indices[0], s]).permutation(len(members))
            for j in demo_indices:
                demo[members, j] = demo[members, j][order]
        inputs = type(self.base_inputs)(values=self.base_inputs.values, times=self.base_inputs.times,
                                        varis=self.base_inputs.varis, demo=demo)
        return inputs, set(range(len(demo)))

    def evaluate(self, inputs, changed):
        """{split: (children, probabilities)} after a change; unchanged children keep their baseline."""
        out = {}
        for split in SPLITS:
            order, probs = self.baseline[split]
            redo = [i for i in self.run.data.splits[split] if i in changed]
            if len(redo) == len(order):
                out[split] = self.run.predict(self.run.data.splits[split], inputs)
                continue
            probs = probs.copy()
            if redo:
                new_order, new_probs = self.run.predict(redo, inputs)
                position = {c: k for k, c in enumerate(order)}
                probs[[position[c] for c in new_order]] = new_probs
            out[split] = (order, probs)
        return out


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    run = TrainedRun(a.run_dir, a.data_dir, a.output_dir, log_name='log_ablation.txt')
    log, data, seed = run.args.logger, run.data, run.args.seed
    what = set(a.what.split(','))
    abl = Ablation(run)
    abl.delete_absent = a.delete_absent
    if getattr(data, 'absent_record', None) and not a.delete_absent:
        log.write(f'Removing a variable with absence records = setting it to its absence record '
                  f'({len(data.absent_record)} variables); others are deleted')

    rows = []

    def record(label, trial, row_seed, result, changed_count=None):
        for split in SPLITS:
            order, probs = result[split]
            m = metrics(data.y[order], probs)
            rows.append([label, trial, row_seed, split, m['auroc'], m['auprc'], m['minrp'],
                         m['average_precision'], changed_count])

    record('__baseline__', 0, seed, abl.baseline, 0)
    V = len(run.ind_to_var)
    t = 1  # one removal per variable; removal is not random
    if 'variables' in what:
        only = None if a.variables is None else {x.strip() for x in a.variables.split(',') if x.strip()}
        for v in range(V):
            if only is not None and run.ind_to_var[v] not in only:
                continue
            log.write(f'Ablating variable: {run.ind_to_var[v]} (index {v})')
            inputs, changed = abl.removed([v])
            record(run.ind_to_var[v], t, seed + t, abl.evaluate(inputs, changed), len(changed))
    if 'groups' in what:
        for group in a.group or [PHENOBARBITAL]:
            names = [s.strip() for s in group.split(',') if s.strip()]
            missing = [n for n in names if n not in data.var_to_ind]
            if missing:
                log.write(f'[WARN] Skipping group {group}: not in the data {missing}')
                continue
            log.write('Ablating group: ' + ' + '.join(names))
            inputs, changed = abl.removed([data.var_to_ind[n] for n in names])
            record(' + '.join(names), t, seed + t, abl.evaluate(inputs, changed), len(changed))
    if 'demographics' in what:
        for name, columns in covariate_groups(data.static_varis):  # a flag goes with its covariate
            log.write(f'Permuting covariate: {name}' + (' (with its "not recorded" flag)' if len(columns) > 1 else ''))
            for r in range(1, a.repeats + 1):
                inputs, changed = abl.permuted(columns, r)
                record(f'demo:{name}', r, r, abl.evaluate(inputs, changed), len(changed))
    if 'sources' in what:
        by_source = {}
        for v, name in sorted(run.ind_to_var.items()):
            if source_of(name) != 'demog':
                by_source.setdefault(source_of(name), []).append(name)
        for source, names in sorted(by_source.items()):
            log.write(f'Ablating source: {source} ({len(names)} variables)')
            inputs, changed = abl.removed([data.var_to_ind[n] for n in sorted(names)])
            record(f'source:{source}', t, seed + t, abl.evaluate(inputs, changed), len(changed))

    if 'covariates' in what:
        columns = sorted(j for _, idx in covariate_groups(data.static_varis) for j in idx)
        log.write(f'Permuting all time-fixed covariates together ({len(columns)} columns)')
        for r in range(1, a.repeats + 1):
            inputs, changed = abl.permuted(columns, r)
            record('source:demog', r, r, abl.evaluate(inputs, changed), len(changed))

    header = ['variable', 'trial', 'seed', 'split', 'auroc', 'auprc', 'minrp', 'average_precision',
              'children_changed']
    with open(os.path.join(a.output_dir, 'variable_ablation.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    with open(os.path.join(a.output_dir, 'run_info.json'), 'w') as f:
        json.dump({'run_dir': os.path.abspath(a.run_dir), 'fold': run.args.fold, 'run': run.args.run,
                   'model_type': run.args.model_type}, f, indent=1)
    log.write(f'Saved {len(rows)} result rows to {a.output_dir}')


if __name__ == '__main__':
    main()
