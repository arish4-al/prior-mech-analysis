#!/usr/bin/env python
"""Choice L−R distance by |contrast| in the fit's I and M region sets.

Reads the five ``choice_unsplit_duringchoice_{c}`` splits from
``res_standard`` (choice L vs R at one |contrast|, no stratum, 150 ms before
firstMovement, plain choice-label shuffle; preset
``choice_unsplit_bycontrast``) and pools them over the I and M lists of a
fit-target ``regions.json`` (default opt3_latemean, the set Figure 5's s89
was fit on).

Set curve, for the real row and each null row:
    D(t) = sqrt( Σ_reg nclus_reg · regde_reg(t)² / Σ_reg nclus_reg )
i.e. the RMS over every cell of the set of the choice L − R mean difference
(``regde`` is already sqrt(Σ_cells d² / nclus) per region). Regions below
``min_reg`` cells are not in the split files and drop out.

Noise-corrected curve: signed sqrt(D_real² − mean_null D²). The shuffle
keeps the class counts, so the null mean is the noise floor for that
contrast's trial counts; this makes contrasts with different counts
comparable. p is on the window mean: (1 + #null ≥ real) / (1 + n_null).

At |c| > 0 the unstratified split also contains the stimulus side, since
choice follows the stimulus on most trials.

Outputs (plots live with the data): ``<res-dir>/choice_unsplit_bycontrast/``
``choice_lr_by_contrast_im.{png,svg}`` and ``choice_lr_by_contrast_im.csv``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RES = Path.home() / 'Downloads/ONE/alyx.internationalbrainlab.org/manifold/res_standard'
DEFAULT_REGIONS = ROOT / 'fit_targets_integ/opt3_latemean/regions.json'
CONTRASTS = (1.0, 0.25, 0.125, 0.0625, 0.0)
BASE = 'choice_unsplit_duringchoice'
PRE, POST = 0.15, 0.0
ONSET_BINS = 5  # last ~10 ms before movement onset


def signed_sqrt(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.sqrt(np.abs(x))


def pool_set(res_dir, split, regs):
    rd = np.load(res_dir / f'{split}_regde.npy', allow_pickle=True).item()
    r = np.load(res_dir / f'{split}.npy', allow_pickle=True).item()
    present = [g for g in regs if g in rd and g in r]
    if not present:
        return None
    n_rows = min(rd[g].shape[0] for g in present)
    raw = sum(r[g]['nclus'] * np.asarray(rd[g][:n_rows], float) ** 2
              for g in present)
    ncell = sum(r[g]['nclus'] for g in present)
    d2 = raw / ncell                      # (1 + n_null, T)
    return {'d2': d2, 'n_regions': len(present), 'n_cells': int(ncell),
            'missing': [g for g in regs if g not in present]}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--res-dir', type=Path, default=DEFAULT_RES)
    p.add_argument('--regions', type=Path, default=DEFAULT_REGIONS)
    p.add_argument('--out-dir', type=Path, default=None)
    args = p.parse_args()
    out_dir = args.out_dir or args.res_dir / 'choice_unsplit_bycontrast'
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = json.loads(args.regions.read_text())

    rows, curves = [], {}
    for vn in ('I', 'M'):
        for c in CONTRASTS:
            split = f'{BASE}_{c}'
            pooled = pool_set(args.res_dir, split, sets[vn])
            if pooled is None:
                continue
            d2 = pooled['d2']
            real, null = d2[0], d2[1:]
            corr = signed_sqrt(real - null.mean(axis=0))
            corr_null = signed_sqrt(null - null.mean(axis=0))
            m_real = np.sqrt(real).mean()
            m_null = np.sqrt(null).mean(axis=1)
            curves[(vn, c)] = {
                'real': np.sqrt(real), 'null_mean': np.sqrt(null).mean(axis=0),
                'corr': corr, 'corr_null': corr_null,
            }
            rows.append({
                'set': vn, 'contrast': c,
                'n_regions': pooled['n_regions'],
                'n_regions_missing': len(pooled['missing']),
                'n_cells': pooled['n_cells'],
                'n_null': null.shape[0],
                'D_real_mean': m_real,
                'D_null_mean': float(m_null.mean()),
                'D_corr_mean': float(corr.mean()),
                'D_corr_onset': float(corr[-ONSET_BINS:].mean()),
                'D_corr_start': float(corr[:ONSET_BINS].mean()),
                'p_mean': float((1 + np.sum(m_null >= m_real)) / (1 + len(m_null))),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'choice_lr_by_contrast_im.csv', index=False)
    print(df.to_string(index=False, float_format=lambda v: f'{v:.4g}'))

    t = np.linspace(-PRE * 1e3, POST * 1e3, 72)
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(CONTRASTS)))
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.5), constrained_layout=True)
    for i, vn in enumerate(('I', 'M')):
        ax = axs[i, 0]
        for c, col in zip(CONTRASTS, cols):
            if (vn, c) not in curves:
                continue
            cv = curves[(vn, c)]
            tt = t[:len(cv['corr'])]
            ax.plot(tt, cv['corr'], color=col, label=f'|c|={c:g}')
        ax.axhline(0, color='0.6', lw=0.6)
        ax.set_xlabel('time from movement onset (ms)')
        ax.set_ylabel(f'{vn}: choice L−R distance\n(real − null mean)')
        ax.legend(fontsize=7, frameon=False)
        ax = axs[i, 1]
        sub = df[df['set'] == vn]
        x = np.arange(len(sub))
        for key, mk, lab in (('D_corr_start', 's', 'first 10 ms (−150 ms)'),
                             ('D_corr_onset', 'o', 'last 10 ms (onset)')):
            ax.plot(x, sub[key], marker=mk, label=lab)
        lo = [np.percentile(curves[(vn, c)]['corr_null'][:, -ONSET_BINS:].mean(axis=1), 95)
              for c in sub['contrast']]
        ax.plot(x, lo, color='0.6', ls='--', label='null 95th pct (onset)')
        ax.set_xticks(x, [f'{c:g}' for c in sub['contrast']])
        ax.set_xlabel('|contrast|')
        ax.set_ylabel('distance (real − null mean)')
        ax.legend(fontsize=7, frameon=False)
    for ext in ('png', 'svg'):
        fig.savefig(out_dir / f'choice_lr_by_contrast_im.{ext}', dpi=150)
    print('wrote', out_dir)


if __name__ == '__main__':
    main()
