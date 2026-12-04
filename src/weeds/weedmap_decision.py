"""Decision layer on WeedMap, the second dataset (step (c) of plan B1), with the protocol frozen on 02/12/2026 before
any WeedMap result (docs/BAN_GIAO_SESSION.md, section 0, item 9); no setting is changed after seeing the results:
  - cells of 50 x 50 pixels (about 0.5 m; 0.495 m at the 0.99 cm GSD of the test orthomosaic 003), cut inside each
    360 x 480 tile from its top-left corner: 7 rows x 9 columns of cells, leaving out the last 10 pixel rows and the
    last 30 pixel columns of the tile; only cells whose 2500 pixels are all valid;
  - the cell score s (share of pixels predicted as weed, decision.predicted_weed), the need for spraying
    (decision.needs_spray), the 7 taus of analyze.TAUS and alpha = beta = 0.1, as on WeedsGalore;
  - 2-fold cross-calibration on 003 by a checkerboard of its tile grid, fold = (tile row + tile column) mod 2: each
    fold is decided with thresholds learnt on the other (the grid numbering was confirmed by the continuity of the
    tile edges, data_checks.json of the training run);
  - every rule compared on WeedsGalore, through the same functions: the policies of src.weeds.decision (fixed
    threshold = plug_in, Weed in set = conformal_miss_only, three-level = conformal_3way, with broadcast and oracle),
    Melki's Weed top-1 and Weed singleton, SGR and CRC (the tile as the unit) of src.weeds.baselines, and deferral by
    the mean pixel entropy and by QFR (src.weeds.uncertainty), as many cells as the three-level rule defers.

  python -m src.weeds.weedmap_decision [--run results/weedmap/dlv3p_msi_e100_seed0]
                                       [--labels data/weedmap/weedmap_003_labels.npz]

Writes into --run: cells.csv (one row per cell), decision_metrics.csv, baselines.csv, uncertainty_baseline.csv and
uncertainty_aggregators.csv (the mean entropy 'avg' and 'qfr' only: the two rankings named in the protocol). Needs
only numpy, pandas and the stored probabilities: runs on a CPU.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.weeds.analyze import ALPHA, BETA, SCORE, TAUS
from src.weeds.baselines import rows_of as baseline_rows
from src.weeds.decision import evaluate_crossfit, predicted_weed
from src.weeds.uncertainty import LOG3, aggregate, aggregator_rows, pixel_entropy, predicted_class, selective_rows
from src.weeds.weedmap import IGNORE, TEST_MAPS, TILE_H, TILE_W

CELL = 50  # pixels: 0.495 m at the 0.99 cm GSD of 003
SCOPE = f'orthomosaic {TEST_MAPS[0]}'
CALIBRATION = 'test 2-fold, checkerboard of the tile grid'
AGGREGATORS = ('avg', 'qfr')  # the mean entropy and QFR (Guarino et al. 2026), the rankings named in the protocol
UNCERTAINTY = 'entropy of the probabilities'
RUN = Path('results/weedmap/dlv3p_msi_e100_seed0')
LABELS = Path('data/weedmap') / f'weedmap_{TEST_MAPS[0]}_labels.npz'  # written by src.weeds.weedmap_train (test)


def cells_of(a):
    """(n, H, W) -> (n, H // 50, W // 50, 50, 50): the cells of each tile, cut from its top-left corner; the last
    H % 50 pixel rows and W % 50 pixel columns are left out."""
    a = np.asarray(a)
    n, h, w = a.shape
    r, c = h // CELL, w // CELL
    return a[:, :r * CELL, :c * CELL].reshape(n, r, CELL, c, CELL).transpose(0, 1, 3, 2, 4)


def pixel_softmax_response(p_crop, p_weed):
    """Each pixel's largest class probability of (background = 1 - crop - weed, crop, weed), after the float16 rounding
    of decision.predicted_weed: the pixel map that baselines.softmax_response averages over full-tile cells."""
    pc = np.asarray(p_crop, dtype=np.float16).astype(np.float64)
    pw = np.asarray(p_weed, dtype=np.float16).astype(np.float64)
    return np.maximum(np.maximum(np.clip(1 - pc - pw, 0, 1), pc), pw)


def load(run_dir=RUN, labels_path=LABELS):
    """Probabilities (probs_test.npz of the run) and labels of the test orthomosaic, checked to be the same tiles in
    the same order."""
    with np.load(Path(run_dir) / 'probs_test.npz') as p:
        ids, p_crop, p_weed = p['ids'].astype(str), p['p_crop'], p['p_weed']
    with np.load(labels_path) as lab:
        d = {'ids': lab['ids'].astype(str), 'row': lab['row'], 'col': lab['col'], 'y': lab['y']}
    if list(ids) != list(d['ids']):
        raise ValueError('probabilities and labels are not the same tiles in the same order')
    if d['y'].shape[1:] != (TILE_H, TILE_W) or p_crop.shape != d['y'].shape or p_weed.shape != d['y'].shape:
        raise ValueError(f'labels {d["y"].shape}, probabilities {p_crop.shape} and {p_weed.shape}: expected '
                         f'(n, {TILE_H}, {TILE_W}) for all')
    return {**d, 'p_crop': p_crop, 'p_weed': p_weed}


def cell_table(d):
    """One row per cell whose pixels are all valid, in tile order then row-major within the tile: tile id, tile row
    and column in the grid, cell row and column in the tile, fold ((tile row + tile column) mod 2), true weed and crop
    fractions w and crop, score s, softmax response sr (cell mean, for SGR), mean pixel entropy (uncertainty), and the
    aggregators of AGGREGATORS on the entropy divided by log 3 (agg_<name>, as uncertainty.cell_scores)."""
    y = cells_of(d['y'])
    valid = (y != IGNORE).all(axis=(3, 4))
    w, crop = (y == 2).mean(axis=(3, 4)), (y == 1).mean(axis=(3, 4))  # float64
    s = cells_of(predicted_weed(d['p_crop'], d['p_weed'])).mean(axis=(3, 4))
    sr, ent = np.empty(valid.shape), np.empty(valid.shape)
    agg = {a: np.full(valid.shape, np.nan) for a in AGGREGATORS}
    for i in range(len(y)):  # one tile at a time: the float64 maps of all tiles would take gigabytes
        pc, pw = d['p_crop'][i:i + 1], d['p_weed'][i:i + 1]
        sr[i] = cells_of(pixel_softmax_response(pc, pw))[0].mean(axis=(2, 3))
        h = cells_of(pixel_entropy(pc, pw))[0]
        ent[i] = h.mean(axis=(2, 3))
        k = cells_of(predicted_class(pc, pw))[0]
        for r, c in zip(*np.nonzero(valid[i])):
            for a in AGGREGATORS:
                agg[a][i, r, c] = aggregate(h[r, c] / LOG3, k[r, c], a)
    t, cr, cc = np.nonzero(valid)
    row, col = np.asarray(d['row'])[t], np.asarray(d['col'])[t]
    return pd.DataFrame({'tile': np.asarray(d['ids'])[t], 'tile_row': row, 'tile_col': col, 'cell_row': cr,
                         'cell_col': cc, 'fold': (row + col) % 2, 'w': w[valid], 'crop': crop[valid], 's': s[valid],
                         'sr': sr[valid], 'uncertainty': ent[valid],
                         **{f'agg_{a}': agg[a][valid] for a in AGGREGATORS}})


def decision_rows(c, taus=TAUS):
    """The policies of src.weeds.decision cross-fitted by fold, in the columns of decision_metrics.csv."""
    fold = c['fold'].to_numpy()
    base = {'score': SCORE, 'cell_size': CELL, 'scope': SCOPE, 'calibration': CALIBRATION}
    return pd.DataFrame([{**base, **r} for tau in taus for r in evaluate_crossfit(c, fold, tau, ALPHA, BETA)])


def uncertainty_rows(c, taus=TAUS):
    """Fixed threshold with as many cells deferred as the three-level rule defers: by mean entropy and by the
    distance to tau (uncertainty_baseline.csv), and by each aggregator (uncertainty_aggregators.csv)."""
    fold = c['fold'].to_numpy()
    sel = pd.DataFrame([r for tau in taus for r in selective_rows(c, c['uncertainty'].to_numpy(), fold, tau)])
    scores = c[[f'agg_{a}' for a in AGGREGATORS]].set_axis(list(AGGREGATORS), axis=1)
    agg = pd.DataFrame([r for tau in taus for r in aggregator_rows(c, scores, fold, tau)])
    sel.insert(0, 'uncertainty', UNCERTAINTY)
    agg.insert(0, 'uncertainty', UNCERTAINTY)
    return sel, agg


def run(run_dir=RUN, labels_path=LABELS, taus=TAUS):
    """Every result of the decision layer on the test orthomosaic, written into run_dir."""
    out = Path(run_dir)
    c = cell_table(load(out, labels_path))
    dm = decision_rows(c, taus)
    bl = pd.DataFrame([{'model': out.name, **r} for r in baseline_rows(c, taus)])
    sel, agg = uncertainty_rows(c, taus)
    for df, name in ((c, 'cells.csv'), (dm, 'decision_metrics.csv'), (bl, 'baselines.csv'),
                     (sel, 'uncertainty_baseline.csv'), (agg, 'uncertainty_aggregators.csv')):
        df.to_csv(out / name, index=False, lineterminator='\n')
    return {'cells': c, 'decision_metrics': dm, 'baselines': bl, 'uncertainty': sel, 'aggregators': agg}


def summary(res, tau=0.001):
    """Counts of the cells, then every rule at one tau: missed / needing, false sprays / not needing, deferred."""
    c = res['cells']
    lines = [f"{SCOPE}: {c['tile'].nunique()} tiles, {len(c)} cells with every pixel valid "
             f"(fold 0: {(c['fold'] == 0).sum()}, fold 1: {(c['fold'] == 1).sum()})"]
    b = res['baselines'][np.isclose(res['baselines']['tau'], tau)]
    lines.append(f'tau = {tau:g}: {b.n_need.iloc[0]} cells need spraying, {b.n_no_need.iloc[0]} do not')
    for _, r in b.iterrows():
        lines.append(f'  {r.policy:22s} missed {r.n_missed:4d} ({r.missed_need_rate:6.1%})  false {r.n_false_spray:4d} '
                     f'({r.false_spray_rate:6.1%})  deferred {r.n_deferred:4d} ({r.deferred:6.1%})  '
                     f'reduction {r.spray_reduction:6.1%}')
    u = res['uncertainty'][np.isclose(res['uncertainty']['tau'], tau)]
    for _, r in u[u['policy'].isin(['entropy_defer', 'margin_defer'])].iterrows():
        lines.append(f'  {r.policy:22s} missed {r.n_missed:4d}  false {r.n_false_spray:4d}  deferred {r.n_deferred:4d}')
    a = res['aggregators'][np.isclose(res['aggregators']['tau'], tau)]
    for _, r in a.iterrows():
        lines.append(f'  defer by {r.aggregator:13s} missed {r.n_missed:4d}  false {r.n_false_spray:4d}  deferred '
                     f'{r.n_defer_budget:4d}')
    d = res['decision_metrics']
    three = d[(d['policy'] == 'conformal_3way') & np.isclose(d['tau'], tau)].iloc[0]
    lines.append(f"  thresholds per fold: lam_lo {three.lam_lo}, lam_hi {three.lam_hi} (calibration cells: at least "
                 f"{three.n_cal_need} needing, {three.n_cal_no_need} not)")
    lines.append('three-level rule, every tau (missed rate, false-spray rate, deferred): ' + '; '.join(
        f'{r.tau:g}: {r.missed_need_rate:.1%}, {r.false_spray_rate:.1%}, {r.deferred:.1%}'
        for _, r in d[d['policy'] == 'conformal_3way'].iterrows()))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--run', default=str(RUN), help='folder with probs_test.npz; the results are written there')
    ap.add_argument('--labels', default=str(LABELS), help='labels of the test orthomosaic (weedmap_003_labels.npz)')
    a = ap.parse_args()
    print(summary(run(a.run, a.labels)))


if __name__ == '__main__':
    main()
