"""Uncertainty baselines for the decision layer: does the model's own uncertainty, without calibration on labels, defer
the right cells? Asked in the review of the paper draft (28/11/2026): compare the three-level conformal rule with
deferral by predictive entropy (the softmax of the deterministic model, or the MC dropout mean of the authors'
probabilistic model, Celikkan et al. 2025).

Each baseline decides each cell with the fixed threshold (the plug_in policy of src.weeds.decision) and passes to the
inspector as many cells as the three-level rule defers in the same setting (the same inspection budget):
  entropy_defer  the cells whose mean pixel entropy is highest (the model's own uncertainty);
  margin_defer   the cells whose score s is closest to tau (a decision-aware heuristic: the fixed threshold is least
                 sure near tau).
Neither uses labels to choose the cells, and neither gives a guarantee; both borrow the number of deferred cells
from the three-level rule, which sets it from labelled calibration cells.
Entropy is computed from the probabilities rounded to float16, as they are stored and as decision.predicted_weed
reads them.

  python -m src.weeds.uncertainty --probs results/weeds_authors/dlv3p_msi_3/probs_test.npz \
      --zip data/weedsgalore/weedsgalore-dataset.zip --out results/weeds_uncertainty/dlv3p_msi_3

Needs only numpy and pandas: runs on a CPU in seconds.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.weeds.analyze import ALPHA, BETA, PRIMARY, SCOPES, TAUS, test_location_folds
from src.weeds.data import load_split, to_3class
from src.weeds.decision import (DEFER, NO_SPRAY, SPRAY, cell_table, cell_view, crossfit_decisions, decision_metrics,
                                needs_spray)

POLICIES = ('plug_in', 'conformal_3way', 'entropy_defer', 'margin_defer')


def pixel_entropy(p_crop, p_weed):
    """Entropy (nats) of (background, crop, weed) per pixel; background = 1 - crop - weed, as in predicted_weed."""
    pc = np.asarray(p_crop, dtype=np.float16).astype(np.float64)
    pw = np.asarray(p_weed, dtype=np.float16).astype(np.float64)
    p = np.stack([np.clip(1 - pc - pw, 0, 1), pc, pw])
    with np.errstate(divide='ignore', invalid='ignore'):
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=0)
    return np.maximum(h, 0.0)


def cell_mean(a, cell):
    """Mean of a per-pixel map over each cell, one value per cell in cell_table's row order (tile, row, column)."""
    return cell_view(np.asarray(a, dtype=np.float64), cell).mean(axis=(2, 4)).ravel()


def margin_uncertainty(s, tau):
    """Closeness of each score to tau (higher = closer): the fixed threshold's own doubt about a cell."""
    return -np.abs(np.asarray(s, dtype=float) - tau)


def defer_most_uncertain(d, u, n):
    """Decisions d with the n cells of highest u set to DEFER (ties: the earlier cell first)."""
    d = np.array(d, copy=True)
    if n > 0:
        d[np.argsort(-np.asarray(u, dtype=float), kind='stable')[:n]] = DEFER
    return d


def selective_rows(cells, u, fold, tau, alpha=ALPHA, beta=BETA):
    """Fixed threshold, three-level rule (cross-fitted by `fold`), and fixed threshold with cells deferred, as many as
    the three-level rule defers: those of highest uncertainty u, or those whose score is closest to tau. One metrics
    row per policy."""
    policies, _, _ = crossfit_decisions(cells, fold, tau, alpha, beta)
    n_defer = int((policies['conformal_3way'] == DEFER).sum())
    decided = {'plug_in': policies['plug_in'], 'conformal_3way': policies['conformal_3way'],
               'entropy_defer': defer_most_uncertain(policies['plug_in'], u, n_defer),
               'margin_defer': defer_most_uncertain(policies['plug_in'], margin_uncertainty(cells['s'], tau), n_defer)}
    need = needs_spray(cells['w'], tau)
    w, crop = cells['w'].to_numpy(), cells['crop'].to_numpy()
    rows = []
    for name in POLICIES:
        d = decided[name]
        rows.append({'policy': name, 'tau': tau, 'n_defer_budget': n_defer, **decision_metrics(d, need, w, crop),
                     'n_missed': int((need & (d == NO_SPRAY)).sum()), 'n_false_spray': int((~need & (d == SPRAY)).sum()),
                     'n_deferred': int((d == DEFER).sum()), 'n_need': int(need.sum()), 'n_no_need': int((~need).sum())})
    return rows


def main_setting_cells(ids, y, p_crop, p_weed, u_map=None):
    """Test cells of the main setting (cell size, pooled pre-herbicide flights) with their location fold and mean pixel
    uncertainty: the entropy of (p_crop, p_weed), or the per-pixel map u_map when given (e.g. MC dropout's mutual
    information)."""
    cell = PRIMARY['cell_size']
    c = cell_table(np.asarray(ids), to_3class(y), p_crop, p_weed, cell)
    c['uncertainty'] = cell_mean(pixel_entropy(p_crop, p_weed) if u_map is None else u_map, cell)
    c = c[c['date'].isin(SCOPES[PRIMARY['scope']])].reset_index(drop=True)
    c['fold'] = c['tile'].map(test_location_folds(list(dict.fromkeys(c['tile']))))
    return c


def run(probs_path, zip_path, out_dir, u_maps=None, u_key=None):
    """u_maps / u_key: an npz with ids and a per-pixel uncertainty map under u_key (mc_uncertainty_test.npz of
    src.weeds.authors --mc) used instead of the entropy of the probabilities."""
    test = load_split(zip_path, 'test')
    with np.load(probs_path) as pz:
        if list(pz['ids'].astype(str)) != list(test['ids']):
            raise ValueError('probabilities and labels are not in the same tile order')
        p_crop, p_weed = pz['p_crop'], pz['p_weed']
    u_map = None
    if u_maps is not None:
        with np.load(u_maps) as uz:
            if list(uz['ids'].astype(str)) != list(test['ids']):
                raise ValueError('uncertainty maps and labels are not in the same tile order')
            u_map = uz[u_key].astype(np.float64)
    c = main_setting_cells(test['ids'], test['y'], p_crop, p_weed, u_map)
    rows = [r for tau in TAUS for r in selective_rows(c, c['uncertainty'].to_numpy(), c['fold'].to_numpy(), tau)]
    df = pd.DataFrame(rows)
    df.insert(0, 'uncertainty', 'entropy of the probabilities' if u_maps is None else f'{u_key} ({Path(u_maps).name})')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'uncertainty_baseline.csv', index=False, lineterminator='\n')
    c[['tile', 'date', 'fold', 'w', 's', 'uncertainty']].to_csv(out / 'cell_uncertainty.csv', index=False,
                                                               lineterminator='\n')
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--probs', required=True, help='probs_test.npz of one model')
    ap.add_argument('--zip', required=True, help='weedsgalore-dataset.zip (test labels)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--u-maps', help='npz of per-pixel uncertainty (mc_uncertainty_test.npz) instead of the entropy')
    ap.add_argument('--u-key', default='entropy', help='map in --u-maps: entropy or mutual_info')
    a = ap.parse_args()
    df = run(a.probs, a.zip, a.out, a.u_maps, a.u_key)
    show = df[['tau', 'policy', 'n_deferred', 'n_missed', 'n_need', 'missed_need_rate', 'n_false_spray', 'n_no_need',
               'false_spray_rate']]
    print(show.to_string(index=False, float_format=lambda x: f'{x:.3f}'))


if __name__ == '__main__':
    main()
