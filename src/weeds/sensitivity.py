"""Sensitivity analyses promised in the thesis proposal, with the protocol locked on 26/12/2026 before any of them was
run (docs/BAN_GIAO_SESSION.md, section 0, item 13); no setting is changed after seeing the results. 0.5 m cells, the
seven taus of analyze.TAUS, the rules of src.weeds.decision. Writes to --out:
  error_levels.csv      alpha = beta = 5, 10 and 15 %, for the fixed threshold (which has no level) and the three-level
                        rule. WeedsGalore (the five models of score_check.MODELS): cross-calibrated by test location,
                        and calibrated once on the validation cells. WeedMap (both trained models): the checkerboard,
                        and each contiguous half calibrated on the other. A class with too few calibration cells for
                        the level gives an infinite threshold, reported as such.
  location_splits.csv   the three-level rule at 10 % for each of the 35 ways to cut the 8 test locations into two parts
                        of 4, each part decided with the other's thresholds.
  score_weight_val.csv  s + wH, with H the mean pixel entropy of the cell over ln 3: every w of WEIGHTS on the
                        validation cells, cross-calibrated by validation location, main model and main setting. The
                        chosen w has the fewest DEFER cells among those with both error rates within 10 % (ties: the
                        smaller w; none within: w = 0, which is s itself).
  score_combined.csv    s and s + wH with that one w, for every model of both data sets, cross-calibrated by location
                        or by checkerboard, never calibrated on the validation cells that chose w.
Every row counts the cells behind its rates, and gives the DEFER share as cells to inspect per hectare
(CELLS_PER_HA x share: a conversion, since the tiles are no sample of a hectare).

  python -m src.weeds.sensitivity --zip data/weedsgalore/weedsgalore-dataset.zip --out results/weeds_sensitivity

Needs only numpy, pandas and the stored probability maps: runs on a CPU in well under a minute.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from src.weeds.analyze import (ALPHA, PRIMARY, SCOPES, TAUS, test_location_folds, val_location_blocks,
                               val_location_folds)
from src.weeds.data import load_split, location_blocks, to_3class
from src.weeds.decision import (DEFER, NO_SPRAY, SPRAY, TIE, cell_table, crossfit_decisions, needs_spray,
                                policy_decisions)
from src.weeds.score_check import MODELS
from src.weeds.uncertainty import LOG3, cell_mean, pixel_entropy

LEVELS = (0.05, 0.10, 0.15)
WEIGHTS = (0.0, *(m * 10.0 ** e for e in range(-4, 0) for m in (1, 2, 5)), 1.0)
MAIN = 'dlv3p_msi_3'
WEEDMAP = {name: Path('results/weedmap') / name for name in ('dlv3p_msi_e100_seed0', 'dlv3p_msi_val004_seed0')}
SPLIT_COL = 6  # the halves of scripts/weedmap_halves.py: tile columns 0-5 and 6-11
RULES = {'plug_in': 'fixed', 'conformal_3way': 'three-level'}  # policy of src.weeds.decision -> name in the files
CELLS_PER_HA = 40_000  # 0.5 m x 0.5 m


def load_cells(zip_path, models=None):
    """{(model, 'val' or 'test'): cells} of WeedsGalore, as score_check.split_cells gives them, with H and the location
    of every cell. The labels are read once per split."""
    size, out = PRIMARY['cell_size'], {}
    for split, blocks_of, folds_of in (('val', val_location_blocks, val_location_folds),
                                       ('test', location_blocks, test_location_folds)):
        lab = load_split(zip_path, split)
        ids, y = [str(t) for t in lab['ids']], to_3class(lab['y'])
        location, folds = {t: i for i, b in enumerate(blocks_of(ids)) for t in b}, folds_of(ids)
        for model, folder in (models or MODELS).items():
            path = Path(folder) / f'probs_{split}.npz'
            with np.load(path) as pz:
                if list(pz['ids'].astype(str)) != ids:
                    raise ValueError(f'{path}: probabilities and labels are not in the same tile order')
                p_crop, p_weed = pz['p_crop'], pz['p_weed']
            c = cell_table(np.asarray(ids), y, p_crop, p_weed, size)
            c['H'] = cell_mean(pixel_entropy(p_crop, p_weed), size) / LOG3
            c['fold'], c['location'] = c['tile'].map(folds), c['tile'].map(location)
            out[model, split] = c[c['date'].isin(SCOPES[PRIMARY['scope']])].reset_index(drop=True)
    return out


def load_weedmap():
    out = {}
    for model, folder in WEEDMAP.items():
        c = pd.read_csv(folder / 'cells.csv')
        out[model] = c.assign(H=c['uncertainty'] / LOG3, half=np.where(c['tile_col'] < SPLIT_COL, 'left', 'right'))
    return out


def result(d, cells, tau, level, thresholds):
    """The counts and rates of one rule's decisions d. thresholds: policy_decisions' info of each calibration."""
    need = needs_spray(cells['w'], tau)
    n1, n0, n = int(need.sum()), int((~need).sum()), len(cells)
    missed, false, deferred = (int(m.sum()) for m in (need & (d == NO_SPRAY), ~need & (d == SPRAY), d == DEFER))
    rates = [missed / n1 if n1 else np.nan, false / n0 if n0 else np.nan]
    return {'tau': tau, 'level': level, 'lam_lo': tuple(t['lam_lo'] for t in thresholds),
            'lam_hi': tuple(t['lam_hi'] for t in thresholds),
            'n_cal_need': tuple(t['n_cal_need'] for t in thresholds),
            'n_cal_no_need': tuple(t['n_cal_no_need'] for t in thresholds),
            'n_need': n1, 'n_no_need': n0, 'missed': missed, 'false_spray': false, 'deferred': deferred,
            'missed_rate': rates[0], 'false_spray_rate': rates[1], 'deferred_rate': deferred / n,
            'spray_reduction': float(1 - ((d == SPRAY) | ((d == DEFER) & need)).mean()),
            'above_limit': bool(np.nanmax(rates) > level + TIE), 'inspect_per_ha': round(CELLS_PER_HA * deferred / n)}


def crossfit(cells, fold, tau, level, rules=RULES):
    policies, _, info = crossfit_decisions(cells, fold, tau, level, level)
    return [{'rule': name, **result(policies[p], cells, tau, level, info)} for p, name in rules.items()]


def one_way(cal, cells, tau, level):
    policies, info = policy_decisions(cal, cells, tau, level, level)
    return [{'rule': name, **result(policies[p], cells, tau, level, [info])} for p, name in RULES.items()]


# ---------------------------------------------------------------- the analyses

def error_levels(cells, weedmap, taus=TAUS):
    rows = []
    for level, tau in itertools.product(LEVELS, taus):
        for model in dict.fromkeys(m for m, _ in cells):
            c, val = cells[model, 'test'], cells[model, 'val']
            for calibration, res in (('test locations', crossfit(c, c['fold'], tau, level)),
                                     ('validation set', one_way(val, c, tau, level))):
                rows += [{'data': 'WeedsGalore', 'model': model, 'calibration': calibration, **r} for r in res]
        for model, c in weedmap.items():
            left, right = c[c['half'] == 'left'], c[c['half'] == 'right']
            for calibration, res in (('checkerboard', crossfit(c, c['fold'], tau, level)),
                                     ('left half', one_way(left, right, tau, level)),
                                     ('right half', one_way(right, left, tau, level))):
                rows += [{'data': 'WeedMap', 'model': model, 'calibration': calibration, **r} for r in res]
    return pd.DataFrame(rows)


def location_splits(cells, taus=TAUS):
    """One row per model, tau and way to cut the 8 locations in halves; reported: the cut used everywhere else."""
    rows = []
    for (model, split), c in cells.items():
        if split != 'test':
            continue
        for rest in itertools.combinations(range(1, 8), 3):
            part = (0, *rest)
            fold = np.where(c['location'].isin(part), 0, 1)
            same = bool((fold == c['fold']).all() or (fold != c['fold']).all())
            for tau in taus:
                r, = crossfit(c, fold, tau, ALPHA, {'conformal_3way': 'three-level'})
                rows.append({'model': model, 'part': ' '.join(map(str, part)), 'reported': same, **r})
    return pd.DataFrame(rows)


def combined(cells, weight):
    """The cells with the score s + weight x H."""
    return cells.assign(s=cells['s'] + weight * cells['H'])


def choose_weight(val):
    """(rows of every weight on the validation cells, chosen weight), as described at the top of the module."""
    t = pd.DataFrame([{'weight': w, **crossfit(combined(val, w), val['fold'], PRIMARY['tau'], ALPHA)[1]}
                      for w in WEIGHTS])
    good = t[~t['above_limit']]
    chosen = 0.0 if good.empty else float(good.sort_values(['deferred', 'weight'])['weight'].iloc[0])
    return t.assign(chosen=t['weight'] == chosen), chosen


def combined_score(cells, weedmap, weight, taus=TAUS):
    sets = [('WeedsGalore', m, 'test locations', c) for (m, split), c in cells.items() if split == 'test']
    sets += [('WeedMap', m, 'checkerboard', c) for m, c in weedmap.items()]
    return pd.DataFrame([{'data': data, 'model': m, 'calibration': cal, 'score': score, 'weight': w,
                          **crossfit(combined(c, w), c['fold'], tau, ALPHA)[1]}
                         for data, m, cal, c in sets for tau in taus
                         for score, w in (('s', 0.0), ('s + wH', weight))])


def run(zip_path, out_dir):
    cells, weedmap = load_cells(zip_path), load_weedmap()
    weights, weight = choose_weight(cells[MAIN, 'val'])
    tables = {'error_levels': error_levels(cells, weedmap), 'location_splits': location_splits(cells),
              'score_weight_val': weights, 'score_combined': combined_score(cells, weedmap, weight)}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f'{name}.csv', index=False, lineterminator='\n')
    return tables


def summary(tables):
    lines = []

    def line(r):
        return (f'missed {r.missed}/{r.n_need} ({r.missed_rate:.1%}), false {r.false_spray}/{r.n_no_need} '
                f'({r.false_spray_rate:.1%}), DEFER {r.deferred} ({r.deferred_rate:.1%}, {r.inspect_per_ha} per ha), '
                f'reduction {r.spray_reduction:.1%}{", ABOVE" if r.above_limit else ""}')

    e = tables['error_levels']
    three = e[e['rule'] == 'three-level']
    for keys, g in three.groupby(['data', 'model', 'calibration'], sort=False):
        lines.append(' / '.join(keys))
        for _, r in g[np.isclose(g['tau'], PRIMARY['tau'])].iterrows():
            lines.append(f'  {r.level:.0%}: {line(r)}; lam {r.lam_lo} {r.lam_hi}')
        lines.append('  taus above the limit: ' + ', '.join(f'{lv:.0%}: {int(h.above_limit.sum())}/{len(h)}'
                                                            for lv, h in g.groupby('level')))
    s = tables['location_splits']
    for model, g in s[np.isclose(s['tau'], PRIMARY['tau'])].groupby('model', sort=False):
        lines.append(f'35 cuts, {model}: ' + '; '.join(f'{c} {g[c].min()}-{g[c].max()} (median {g[c].median():g}, reported '
                                                       f'{g.loc[g.reported, c].iloc[0]})' for c in
                                                       ('missed', 'false_spray', 'deferred'))
                     + f'; above a limit in {int(g.above_limit.sum())}')
    lines.append('weight on the validation cells')
    lines += [f'  w = {r.weight:g}{" CHOSEN" if r.chosen else ""}: {line(r)}'
              for _, r in tables['score_weight_val'].iterrows()]
    for keys, g in tables['score_combined'].groupby(['data', 'model', 'score'], sort=False):
        r = g[np.isclose(g['tau'], PRIMARY['tau'])].iloc[0]
        lines.append(f'{" / ".join(keys)}: {line(r)}; all taus: errors {int((g.missed + g.false_spray).sum())}, DEFER '
                     f'{int(g.deferred.sum())}, above {int(g.above_limit.sum())}')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--zip', required=True, help='weedsgalore-dataset.zip (labels of the val and test splits)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    print(summary(run(a.zip, a.out)))


if __name__ == '__main__':
    main()
