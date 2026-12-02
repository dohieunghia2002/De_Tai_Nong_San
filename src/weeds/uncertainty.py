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
from the three-level rule, which sets it from labelled calibration cells. With --aggregators the cells are also ranked
by other aggregations of the same pixel map than its mean (Guarino et al., CVPR 2026; see AGGREGATORS), written to
uncertainty_aggregators.csv and cell_aggregators.csv.
Entropy is computed from the probabilities rounded to float16, as they are stored and as decision.predicted_weed
reads them.

  python -m src.weeds.uncertainty --probs results/weeds_authors/dlv3p_msi_3/probs_test.npz \
      --zip data/weedsgalore/weedsgalore-dataset.zip --out results/weeds_uncertainty/dlv3p_msi_3

Needs only numpy and pandas: runs on a CPU in seconds.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.weeds.analyze import ALPHA, BETA, PRIMARY, SCOPES, TAUS, test_location_folds
from src.weeds.data import load_split, to_3class
from src.weeds.decision import (DEFER, NO_SPRAY, SPRAY, cell_table, cell_view, crossfit_decisions, decision_metrics,
                                needs_spray, predicted_weed)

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


# ------------------------------------------------------------------------- other aggregations of pixel uncertainty
# entropy_defer ranks cells by the mean of the pixel uncertainty. Guarino et al. (CVPR 2026, arXiv 2603.29941, Sec.
# 3.1 and App. A) find this Global Average among the weakest ways to turn a pixel map into one score, WeedsGalore
# included (image-level OoD and failure detection). Their intensity-based aggregators, applied here to one cell instead
# of one image, with the parameters of their tables; the map is first divided by log 3, as they normalize entropy:
#   avg         Global Average (the ranking of entropy_defer)
#   plm<w>      Patch-Level Maximum average: the largest mean over the w x w windows inside the cell
#   aqa<q>      Above-Quantile Average: the mean of the top 1 - q of the values
#   ata<T>      Above-Threshold Average: the mean of the values above T (0 if none)
#   ica, bca    class averages over the predicted crop and weed pixels (background left out, as theirs): all such
#               pixels (Imbalanced), or the mean of the two class means present in the cell (Balanced; 0 if neither)
#   qfr         the mean of the top values, as many as the cell has predicted crop and weed pixels (their QFR)
AGGREGATORS = ('avg', 'plm10', 'plm20', 'plm50', 'aqa0.6', 'aqa0.75', 'aqa0.9', 'ata0.3', 'ata0.5', 'ata0.7',
               'ica', 'bca', 'qfr')
LOG3 = math.log(3)


def predicted_class(p_crop, p_weed):
    """0 background, 1 crop, 2 weed: the most probable of (1 - crop - weed, crop, weed), a tie going to the earlier
    class, after the float16 rounding of decision.predicted_weed, whose weed pixels it keeps."""
    pc = np.asarray(p_crop, dtype=np.float16).astype(np.float32)
    pw = np.asarray(p_weed, dtype=np.float16).astype(np.float32)
    out = np.zeros(pc.shape, dtype=np.uint8)
    out[(pc > 1 - pc - pw) & (pc >= pw)] = 1
    out[predicted_weed(p_crop, p_weed)] = 2
    return out


def window_max_mean(u, w):
    """The largest mean of the 2-D array u over its w x w windows (stride 1, windows inside u)."""
    w = min(w, *u.shape)
    c = np.zeros((u.shape[0] + 1, u.shape[1] + 1))
    c[1:, 1:] = np.asarray(u, dtype=np.float64).cumsum(0).cumsum(1)
    sums = c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]
    return float(sums.max()) / (w * w)


def top_mean(v, n):
    """The mean of the n largest values of the 1-D array v (0 when n = 0)."""
    n = min(int(n), v.size)
    return float(np.partition(v, v.size - n)[v.size - n:].mean()) if n > 0 else 0.0


def aggregate(u, cls, name):
    """One score of a cell from its normalized pixel uncertainty u (2-D) and predicted classes cls (same shape)."""
    v, k = np.asarray(u, dtype=np.float64).ravel(), np.asarray(cls).ravel()
    if name == 'avg':
        return float(v.mean())
    if name.startswith('plm'):
        return window_max_mean(np.asarray(u, dtype=np.float64), int(name[3:]))
    if name.startswith('aqa'):
        return top_mean(v, math.ceil((1 - float(name[3:])) * v.size - 1e-9))
    if name.startswith('ata'):
        top = v[v > float(name[3:])]
        return float(top.mean()) if top.size else 0.0
    if name == 'ica':
        return float(v[k > 0].mean()) if (k > 0).any() else 0.0
    if name == 'bca':
        means = [v[k == c].mean() for c in (1, 2) if (k == c).any()]
        return float(np.mean(means)) if means else 0.0
    if name == 'qfr':
        return top_mean(v, int((k > 0).sum()))
    raise ValueError(f'unknown aggregator {name!r}')


def cell_scores(p_crop, p_weed, u_map, cell, names=AGGREGATORS):
    """The score of every aggregator for every cell, in cell_table's row order (tile, row, column); u_map is divided
    by log 3 first (entropy and mutual information of three classes lie in [0, log 3])."""
    def cells_of(a):
        v = cell_view(a, cell)
        return v.transpose(0, 1, 3, 2, 4).reshape(-1, cell, cell)
    u = cells_of(np.asarray(u_map, dtype=np.float64) / LOG3)
    k = cells_of(predicted_class(p_crop, p_weed))
    return pd.DataFrame({name: [aggregate(a, b, name) for a, b in zip(u, k)] for name in names})


def aggregator_rows(cells, scores, fold, tau, alpha=ALPHA, beta=BETA):
    """For each aggregator (column of scores): the fixed threshold with as many cells deferred as the three-level rule
    defers, those of the highest score. One row per aggregator, with the fixed threshold and the three-level rule."""
    policies, _, _ = crossfit_decisions(cells, fold, tau, alpha, beta)
    budget = int((policies['conformal_3way'] == DEFER).sum())
    need = needs_spray(cells['w'], tau)

    def errors(d):
        return int((need & (d == NO_SPRAY)).sum()), int((~need & (d == SPRAY)).sum())
    fixed, three = errors(policies['plug_in']), errors(policies['conformal_3way'])
    rows = []
    for name in scores.columns:
        missed, false_spray = errors(defer_most_uncertain(policies['plug_in'], scores[name].to_numpy(), budget))
        rows.append({'tau': tau, 'aggregator': name, 'n_defer_budget': budget, 'n_missed': missed,
                     'n_false_spray': false_spray, 'fixed_missed': fixed[0], 'fixed_false_spray': fixed[1],
                     'three_level_missed': three[0], 'three_level_false_spray': three[1], 'n_need': int(need.sum()),
                     'n_no_need': int((~need).sum())})
    return rows


def main_setting_cells(ids, y, p_crop, p_weed, u_map=None, aggregators=()):
    """Test cells of the main setting (cell size, pooled pre-herbicide flights) with their location fold and mean pixel
    uncertainty: the entropy of (p_crop, p_weed), or the per-pixel map u_map when given (e.g. MC dropout's mutual
    information); with aggregators, also a column agg_<name> per aggregator of the same map."""
    cell = PRIMARY['cell_size']
    c = cell_table(np.asarray(ids), to_3class(y), p_crop, p_weed, cell)
    u = pixel_entropy(p_crop, p_weed) if u_map is None else u_map
    c['uncertainty'] = cell_mean(u, cell)
    if aggregators:
        scores = cell_scores(p_crop, p_weed, u, cell, aggregators)
        for name in aggregators:
            c[f'agg_{name}'] = scores[name].to_numpy()
    c = c[c['date'].isin(SCOPES[PRIMARY['scope']])].reset_index(drop=True)
    c['fold'] = c['tile'].map(test_location_folds(list(dict.fromkeys(c['tile']))))
    return c


def run(probs_path, zip_path, out_dir, u_maps=None, u_key=None, aggregators=False):
    """u_maps / u_key: an npz with ids and a per-pixel uncertainty map under u_key (mc_uncertainty_test.npz of
    src.weeds.authors --mc) used instead of the entropy of the probabilities. aggregators: also rank the cells by every
    aggregator of AGGREGATORS (uncertainty_aggregators.csv, cell_aggregators.csv); the other two files are the same
    either way."""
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
    names = AGGREGATORS if aggregators else ()
    c = main_setting_cells(test['ids'], test['y'], p_crop, p_weed, u_map, names)
    rows = [r for tau in TAUS for r in selective_rows(c, c['uncertainty'].to_numpy(), c['fold'].to_numpy(), tau)]
    df = pd.DataFrame(rows)
    label = 'entropy of the probabilities' if u_maps is None else f'{u_key} ({Path(u_maps).name})'
    df.insert(0, 'uncertainty', label)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'uncertainty_baseline.csv', index=False, lineterminator='\n')
    c[['tile', 'date', 'fold', 'w', 's', 'uncertainty']].to_csv(out / 'cell_uncertainty.csv', index=False,
                                                               lineterminator='\n')
    if names:
        cols = [f'agg_{n}' for n in names]
        scores = c[cols].set_axis(list(names), axis=1)
        agg = pd.DataFrame([r for tau in TAUS for r in aggregator_rows(c, scores, c['fold'].to_numpy(), tau)])
        agg.insert(0, 'uncertainty', label)
        agg.to_csv(out / 'uncertainty_aggregators.csv', index=False, lineterminator='\n')
        c[['tile', 'date', 'fold', 'w', 's', *cols]].to_csv(out / 'cell_aggregators.csv', index=False,
                                                            lineterminator='\n')
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--probs', required=True, help='probs_test.npz of one model')
    ap.add_argument('--zip', required=True, help='weedsgalore-dataset.zip (test labels)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--u-maps', help='npz of per-pixel uncertainty (mc_uncertainty_test.npz) instead of the entropy')
    ap.add_argument('--u-key', default='entropy', help='map in --u-maps: entropy or mutual_info')
    ap.add_argument('--aggregators', action='store_true',
                    help='also rank cells by the aggregators of Guarino et al. 2026 (uncertainty_aggregators.csv)')
    a = ap.parse_args()
    df = run(a.probs, a.zip, a.out, a.u_maps, a.u_key, a.aggregators)
    show = df[['tau', 'policy', 'n_deferred', 'n_missed', 'n_need', 'missed_need_rate', 'n_false_spray', 'n_no_need',
               'false_spray_rate']]
    print(show.to_string(index=False, float_format=lambda x: f'{x:.3f}'))


if __name__ == '__main__':
    main()
