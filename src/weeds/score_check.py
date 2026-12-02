"""The cell score, separated into development and evaluation (asked in the professor's review of 28/11/2026 and in
his reply of 02/12/2026: split the data so that nothing leaks).

The decision layer scores a cell by its predicted weed cover, the share of its pixels whose most probable class is
weed ('argmax', decision.cell_table, from 15/11/2026). Before, the score was the mean P(weed) of the cell
('mean P(weed)', git a18280d decision.cell_table). The change was made after the probability floor had been seen on
test cells. This module therefore reports
  - on the validation cells only (development data), the analysis behind the choice: the floor on the cells without
    labelled weed, and the decisions with both scores, cross-calibrated by validation location (the validation cells
    selected the segmentation model's epoch but were not used to fit it);
  - on the test cells (evaluation), the decisions with both scores, so that no conclusion rests on a choice made there.
Main setting only: 0.5 m cells, the three pre-herbicide flights pooled, 2-fold cross-calibration by location within
the same split (analyze.test_location_folds, analyze.val_location_folds), alpha = beta = 0.1, every tau of TAUS.

  python -m src.weeds.score_check --zip data/weedsgalore/weedsgalore-dataset.zip --out results/weeds_score_check

Writes decisions_by_score.csv (one row per model, split, score, tau and policy) and weed_free_cells.csv (every cell
without labelled weed, with both scores and the floor in cm2 of a 2,500 cm2 cell). Needs only numpy, pandas and the
stored probability maps (probs_val.npz, probs_test.npz of each model): runs on a CPU in seconds.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.weeds.analyze import ALPHA, BETA, PRIMARY, SCOPES, TAUS, test_location_folds, val_location_folds
from src.weeds.data import load_split, to_3class
from src.weeds.decision import (DEFER, NO_SPRAY, SPRAY, cell_table, cell_view, crossfit_decisions, decision_metrics,
                                needs_spray, predicted_weed)

R = Path('results')
# every model of the paper whose probability maps of both splits are stored on this machine
MODELS = {'dlv3p_msi_3': R / 'weeds_authors/dlv3p_msi_3', 'dlv3p_rgb_3': R / 'weeds_authors/dlv3p_rgb_3',
          'dlv3p_do_msi_3': R / 'weeds_mcdropout/dlv3p_do_msi_3',
          'dlv3p_do_rgb_3': R / 'weeds_mcdropout/dlv3p_do_rgb_3', 'pilot_b2': R / 'weeds_pilot'}
SCORES = {'argmax': 's', 'mean P(weed)': 's_mean'}  # score name (as in decision_metrics.csv) -> column of the cells
SPLITS = ('val', 'test')
CELL_CM2 = 2500.0  # a 0.5 m cell; the scores and the floor are shares of its area


def mean_weed(p_weed, cell):
    """The former score: the mean P(weed) of each cell, in cell_table's row order (git a18280d decision.cell_table)."""
    return cell_view(np.asarray(p_weed).astype(np.float64), cell).mean(axis=(2, 4)).ravel()


def weed_floor(p_crop, p_weed, cell):
    """The probability floor of each cell: the P(weed) of its pixels not assigned to weed (decision.predicted_weed),
    as a share of the cell. The mean P(weed) is this floor plus the P(weed) of the predicted weed pixels."""
    pw = np.asarray(p_weed).astype(np.float64)
    return cell_view(np.where(predicted_weed(p_crop, p_weed), 0.0, pw), cell).mean(axis=(2, 4)).ravel()


def split_cells(zip_path, split, probs_path, cell=None):
    """The main-setting cells of one split (pre-herbicide flights) with both scores, the floor, the index of the cell
    in its tile (row-major) and the location fold of its tile."""
    cell = cell or PRIMARY['cell_size']
    lab = load_split(zip_path, split)
    with np.load(probs_path) as pz:
        if list(pz['ids'].astype(str)) != list(lab['ids']):
            raise ValueError(f'{probs_path}: probabilities and labels are not in the same tile order')
        p_crop, p_weed = pz['p_crop'], pz['p_weed']
    c = cell_table(np.asarray(lab['ids']), to_3class(lab['y']), p_crop, p_weed, cell)
    c['s_mean'] = mean_weed(p_weed, cell)
    c['floor'] = weed_floor(p_crop, p_weed, cell)
    c['cell'] = c.groupby('tile', sort=False).cumcount()
    c = c[c['date'].isin(SCOPES[PRIMARY['scope']])].reset_index(drop=True)
    ids = list(dict.fromkeys(lab['ids']))
    folds = test_location_folds(ids) if split == 'test' else val_location_folds(ids)
    c['fold'] = c['tile'].map(folds)
    if c['fold'].isna().any():
        raise ValueError(f'{split}: tiles without a location fold')
    return c


def decision_rows(c, score, taus=TAUS, alpha=ALPHA, beta=BETA):
    """Every policy of decision.policy_decisions, cross-calibrated by location fold, for one score: one row per tau and
    policy, with the metrics of decision_metrics.csv and the cell counts."""
    cells = c.assign(s=c[SCORES[score]])
    fold = cells['fold'].to_numpy()
    rows = []
    for tau in taus:
        policies, _, per_fold = crossfit_decisions(cells, fold, tau, alpha, beta)
        need = needs_spray(cells['w'], tau)
        info = {'lam_lo': tuple(i['lam_lo'] for i in per_fold), 'lam_hi': tuple(i['lam_hi'] for i in per_fold),
                'n_cal_need': min(i['n_cal_need'] for i in per_fold),
                'n_cal_no_need': min(i['n_cal_no_need'] for i in per_fold)}
        for name, d in policies.items():
            rows.append({'score': score, 'tau': tau, 'policy': name, 'alpha': alpha, 'beta': beta, **info,
                         **decision_metrics(d, need, cells['w'].to_numpy(), cells['crop'].to_numpy()),
                         'n_need': int(need.sum()), 'n_no_need': int((~need).sum()),
                         'n_missed': int((need & (d == NO_SPRAY)).sum()),
                         'n_false_spray': int((~need & (d == SPRAY)).sum()), 'n_deferred': int((d == DEFER).sum())})
    return rows


def weed_free(c):
    """The cells without labelled weed, with both scores and the floor in cm2."""
    z = c[c['w'] == 0]
    return pd.DataFrame({'tile': z['tile'], 'cell': z['cell'], 'argmax_cm2': z['s'] * CELL_CM2,
                         'mean_p_weed_cm2': z['s_mean'] * CELL_CM2, 'floor_cm2': z['floor'] * CELL_CM2})


def run(zip_path, out_dir, models=None):
    models = models or MODELS
    decisions, free = [], []
    for name, folder in models.items():
        for split in SPLITS:
            c = split_cells(zip_path, split, Path(folder) / f'probs_{split}.npz')
            for score in SCORES:
                decisions += [{'model': name, 'split': split, **r} for r in decision_rows(c, score)]
            z = weed_free(c)
            z.insert(0, 'split', split)
            z.insert(0, 'model', name)
            free.append(z)
    df, wf = pd.DataFrame(decisions), pd.concat(free, ignore_index=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'decisions_by_score.csv', index=False, lineterminator='\n')
    wf.to_csv(out / 'weed_free_cells.csv', index=False, lineterminator='\n')
    return df, wf


def summary(df, wf, tau=None):
    """Text summary: the weed-free cells of each split, and the fixed threshold and the three-level rule at tau."""
    tau = PRIMARY['tau'] if tau is None else tau
    lines = []
    for (model, split), z in wf.groupby(['model', 'split'], sort=False):
        parts = [f'{c} median {z[c].median():.4f}, max {z[c].max():.4f}, '
                 f'>= tau in {int((z[c] >= tau * CELL_CM2 - 1e-9).sum())}'
                 for c in ('mean_p_weed_cm2', 'argmax_cm2', 'floor_cm2')]
        lines.append(f'{model} {split}: {len(z)} weed-free cells; ' + '; '.join(parts))
    d = df[np.isclose(df['tau'], tau) & df['policy'].isin(['plug_in', 'conformal_3way'])]
    for (model, split, score), g in d.groupby(['model', 'split', 'score'], sort=False):
        r = {p: g[g['policy'] == p].iloc[0] for p in ('plug_in', 'conformal_3way')}
        lines.append(f'{model} {split} {score}: need {r["plug_in"].n_need}, no {r["plug_in"].n_no_need}; '
                     f'fixed missed {r["plug_in"].n_missed}, false {r["plug_in"].n_false_spray}; three-level missed '
                     f'{r["conformal_3way"].n_missed}, false {r["conformal_3way"].n_false_spray}, '
                     f'deferred {r["conformal_3way"].n_deferred}')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--zip', required=True, help='weedsgalore-dataset.zip (labels of the val and test splits)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    df, wf = run(a.zip, a.out)
    print(summary(df, wf))


if __name__ == '__main__':
    main()
