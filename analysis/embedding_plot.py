"""PCA figure of the event sequence representations of one run.

    python analysis/embedding_plot.py <new_output_dir> <embeddings_dir> [<embeddings_dir> ...]
        [--covariates birth_weight_demog,gestational_days_demog] [--seed 42]

The representations (embeddings.py output) are standardised and projected on
their first two principal components. With several folders (e.g. the test
children of all folds, each from its own fold's model) they are projected together and a last panel shows the fold: the
models were trained separately, so their dimensions are not aligned, and
if the folds form separate regions the joint plot shows model differences
rather than structure among children; then plot one fold at a time. Panels: (A) share with
the adverse outcome, (B) predicted risk, (C) number of time-stamped
observations, (D) hospital days, then the --covariates.

No child is drawn on their own: the plane is divided into hexagonal cells
and each cell shows the mean over its children (for the values: the mean
percentile rank among the plotted children; colour-bar labels are the values
at the 5th, 25th, 50th, 75th and 95th percentiles). The axes show the drawn
cells only. Cells with fewer than --min_per_cell
children are left empty, and in panel A also cells with 1-4 children with,
or without, the outcome. Missing values are not counted.

Writes embedding_pca.tif/.pdf (analysis/figures.py: PLOS format).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import figures  # noqa: E402

TITLES = {'birth_weight_demog': 'Birth weight', 'gestational_days_demog': 'Gestational age (days)'}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('output_dir')
    p.add_argument('embeddings_dirs', nargs='+')
    p.add_argument('--covariates', default='birth_weight_demog,gestational_days_demog')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--min_per_cell', type=int, default=10, help='cells with fewer children are not drawn')
    p.add_argument('--gridsize', type=int, default=50)
    return p.parse_args()


def cell_mean(min_n, kind):
    """hexbin reduce function: the cell's mean, or NaN (cell not drawn) for a small cell."""
    def reduce(v):
        v = np.asarray(v, dtype=float)
        if len(v) < min_n:
            return np.nan
        if kind == 'label':
            pos = int(v.sum())
            if 0 < pos < 3 or 0 < len(v) - pos < 3:
                return np.nan
        if kind == 'fold':  # the most common fold of the cell
            vals, counts = np.unique(v, return_counts=True)
            return float(vals[np.argmax(counts)])
        return float(v.mean())
    return reduce


def main():
    a = parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f'{a.output_dir} already exists; give a new folder name.')
    os.makedirs(a.output_dir)
    parts = [dict(np.load(os.path.join(d, 'embeddings.npz'), allow_pickle=True)) for d in a.embeddings_dirs]
    folds = []
    for d, part in zip(a.embeddings_dirs, parts):
        with open(os.path.join(d, 'run_info.json')) as f:
            folds.append(np.full(len(part['label']), float(json.load(f)['fold'])))
    z = {k: (parts[0][k] if k == 'static_names' else np.concatenate([p[k] for p in parts])) for k in parts[0]}
    coords = PCA(n_components=2, random_state=a.seed).fit_transform(
        StandardScaler().fit_transform(z['ts_embedding']))
    static = {str(n): z['static_values'][:, j] for j, n in enumerate(z['static_names'])}
    panels = [('Outcome', z['label'].astype(float), 'label'), ('Predicted risk', z['probability'], 'value'),
              ('Time-stamped observations', z['n_observations'].astype(float), 'value'),
              ('Hospital days', z['hospital_days'], 'value')]
    for name in [c.strip() for c in a.covariates.split(',') if c.strip()]:
        if name in static:
            panels.append((TITLES.get(name, name), static[name], 'value'))
        else:
            print(f'{name} not in the data; panel left out')
    if len(parts) > 1:
        panels.append(('Fold (model)', np.concatenate(folds), 'fold'))

    rows = (len(panels) + 1) // 2
    figures.style()
    fig, axes = plt.subplots(rows, 2, figsize=(figures.MAX_WIDTH_IN, min(2.7 * rows, figures.MAX_HEIGHT_IN)))
    axes = np.atleast_2d(axes)
    extent = (coords[:, 0].min(), coords[:, 0].max(), coords[:, 1].min(), coords[:, 1].max())
    shown = []
    for k, (title, values, kind) in enumerate(panels):
        ax = axes[k // 2, k % 2]
        idx = np.flatnonzero(np.isfinite(values))
        c = values[idx] if kind != 'value' else pd.Series(values[idx]).rank(pct=True).values
        hb = ax.hexbin(coords[idx, 0], coords[idx, 1], C=c, reduce_C_function=cell_mean(a.min_per_cell, kind),
                       gridsize=a.gridsize, extent=extent, linewidths=0,
                       cmap='tab10' if kind == 'fold' else 'viridis')
        hb.set_array(np.ma.masked_invalid(hb.get_array()))  # small cells: not drawn
        if kind == 'label':
            fig.colorbar(hb, ax=ax).set_label('share with the adverse outcome')
        elif kind == 'fold':
            hb.set_clim(0.5, 10.5)
            fig.colorbar(hb, ax=ax, ticks=sorted(set(values[idx]))).set_label('most common fold')
        else:
            hb.set_clim(0, 1)
            ranks = [0.05, 0.25, 0.5, 0.75, 0.95]  # not min/max: those are single children's values
            bar = fig.colorbar(hb, ax=ax, ticks=ranks)
            bar.set_ticklabels([f'{v:.3g}' for v in np.quantile(values[idx], ranks)])
        shown.append(hb.get_offsets()[~np.ma.getmaskarray(hb.get_array())])
        ax.set_title(f'({chr(65 + k)}) {title}')
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
    # zoom to the drawn cells (the hidden ones would otherwise set the axis ranges)
    drawn = np.concatenate(shown)
    pad = (extent[1] - extent[0]) / a.gridsize
    for ax in axes.flat[:len(panels)]:
        ax.set_xlim(drawn[:, 0].min() - pad, drawn[:, 0].max() + pad)
        ax.set_ylim(drawn[:, 1].min() - pad, drawn[:, 1].max() + pad)
    for k in range(len(panels), rows * 2):
        axes[k // 2, k % 2].axis('off')
    fig.tight_layout()
    figures.save(fig, os.path.join(a.output_dir, 'embedding_pca'))
    print(f'{len(coords)} children; cells with fewer than {a.min_per_cell} children not drawn')


if __name__ == '__main__':
    main()
