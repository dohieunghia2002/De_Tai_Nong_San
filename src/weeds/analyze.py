"""Pilot decision analysis and go / no-go check (numpy and pandas only; runs on Colab or locally).

  python -m src.weeds.analyze --data <dir with weedsgalore_<split>.npz> --out <dir with probs_*.npz, segmentation_metrics.json>

The validation split already chose the model (best epoch, early stopping), so it is not independent of the model.
Primary calibration is therefore 2-fold on the test split by field location: thresholds from 4 locations decide the
other 4, and vice versa. Calibration on the validation split is reported as a secondary variant.
The primary weed-cover threshold (tau = 0.1 %) lies in the range of economic weed-cover thresholds found by Longchamps
et al. (2014); their cover is measured on the soil between maize rows, tau on the whole cell. Every tau of TAUS is
reported, as a sensitivity analysis.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.weeds.data import (DATES, EXPECTED_TEST_LOCATIONS, PAPER_TEST_3CLASS_MSI, PRE_HERBICIDE_DATES,
                            load_npz, location_blocks, tile_date, to_3class)
from src.weeds.decision import ANY_WEED, cell_table, crossfit_decisions, evaluate_crossfit, evaluate_policies

CELL_SIZES = (100, 200)                # 0.25 m and 0.5 m cells at 2.5 mm GSD
# Weed-cover fractions that make a cell need spraying (sensitivity analysis). ANY_WEED: spray any weed, the zero
# threshold of maize spot-spraying trials (Allmendinger et al. 2024, Plants 13:2164); 0.0006 and 0.0031: the range of
# economic thresholds derived from crop advisers' ratings, as weed cover of the soil between maize rows (Longchamps
# et al. 2014, Weed Sci 62:177-185; tau here is the weed cover of the whole cell);
# 0.005-0.02: less strict thresholds, for comparison (0.01 was the illustrative primary value until 14/11/2026).
TAUS = (ANY_WEED, 0.0006, 0.001, 0.0031, 0.005, 0.01, 0.02)
ALPHA = BETA = 0.1
SCOPES = {'pre-herbicide pooled': PRE_HERBICIDE_DATES, **{d: (d,) for d in DATES}}  # name -> acquisition dates
CAL_TEST_2FOLD = 'test 2-fold by location'
CAL_VAL = 'val (also used for model selection)'
# primary tau 0.1 %: inside the range of Longchamps et al. (2014), chosen by the user on 14/11/2026. score: the cell
# score of decision.cell_table, the share of pixels predicted as weed ('argmax', from 15/11/2026; before: the mean
# P(weed)). It is written into decision_metrics.csv, so that results of the two scores are never mixed.
SCORE = 'argmax'
PRIMARY = {'cell_size': 200, 'tau': 0.001, 'policy': 'conformal_3way', 'scope': 'pre-herbicide pooled',
           'calibration': CAL_TEST_2FOLD, 'score': SCORE}
# Proposed pilot criteria (agreed before running; adjustable). C1: test mIoU at most 5 points below the paper's value
# for the same input; segmentation_metrics.json of the authors' checkpoints carries it as 'paper_test', our own runs
# (5-band input) are compared with Table 3's MSI value. C2: the spray reduction reaches 60 % of the largest one
# possible at this tau (the oracle's). Until 14/11/2026 C2 was a fixed 30 %, set for tau = 1 % where the oracle reaches
# 50 %: the same criterion there, but at the primary tau of 0.1 % even the oracle (10 %) could not meet it.
CRITERIA = {'miou_below_paper_max': 5.0, 'spray_reduction_vs_oracle_min': 0.6, 'deferred_max': 0.30}


def load_cells(data_dir, out_dir, split, cell):
    d = load_npz(Path(data_dir) / f'weedsgalore_{split}.npz')
    with np.load(Path(out_dir) / f'probs_{split}.npz') as p:
        ids, p_crop, p_weed = p['ids'].astype(str), p['p_crop'], p['p_weed']
    n = len(ids)
    if not np.array_equal(ids, d['ids'][:n]):
        raise ValueError(f'{split}: probabilities and labels are not in the same tile order')
    return cell_table(ids, to_3class(d['y'][:n]), p_crop, p_weed, cell)


def test_location_folds(test_ids):
    """Fold 0 / 1 per test tile, alternating over the 8 field locations (4 locations per fold)."""
    blocks = location_blocks(test_ids)
    if len(blocks) != EXPECTED_TEST_LOCATIONS:
        raise ValueError(f'expected {EXPECTED_TEST_LOCATIONS} test locations, found {len(blocks)}')
    return {t: i % 2 for i, b in enumerate(blocks) for t in b}


def exchangeable_pooled_miss_rates(n_a, n_b, alpha=ALPHA, reps=200_000, seed=0, chunk=20_000):
    """Pooled miss rates of the one-sided conformal rule when the scores of all cells that need spraying are
    exchangeable (i.i.d. uniform, so no ties): two location parts with n_a and n_b such cells, each decided with the
    threshold lam_th = a_(floor(alpha (n + 1))) of the other part, a cell being missed when its score is below it. The
    three-level rule misses no more cells than this rule with the same lam_th. One rate per repetition."""
    k_a, k_b = (math.floor(alpha * (n + 1) + 1e-9) for n in (n_a, n_b))
    if min(k_a, k_b) < 1:
        raise ValueError(f'{n_a} and {n_b} cells: lam_th is -inf, nothing is ever missed')
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, reps, chunk):
        m = min(chunk, reps - start)
        a = np.sort(rng.random((m, n_a)), axis=1)
        b = np.sort(rng.random((m, n_b)), axis=1)
        out.append(((a < b[:, [k_b - 1]]).sum(1) + (b < a[:, [k_a - 1]]).sum(1)) / (n_a + n_b))
    return np.concatenate(out)


def val_location_blocks(val_ids):
    """The 8 field locations of the validation tiles, in file order. The val split file lists one tile
    (2023-06-06_0956) after its last block, so location_blocks returns it alone; a one-tile block joins the only other
    block that has no tile of its date (here 2023-05-30_0912 and 2023-05-25_0969, the one location without a 6 June
    tile)."""
    blocks = [list(b) for b in location_blocks(val_ids)]
    for single in [b for b in blocks if len(b) == 1]:
        date = tile_date(single[0])
        hosts = [b for b in blocks if len(b) > 1 and all(tile_date(t) != date for t in b)]
        if len(hosts) != 1:
            raise ValueError(f'{single[0]}: {len(hosts)} locations lack a tile of {date}, expected exactly one')
        hosts[0].append(single[0])
        blocks = [b for b in blocks if b is not single]
    if len(blocks) != EXPECTED_TEST_LOCATIONS:
        raise ValueError(f'expected {EXPECTED_TEST_LOCATIONS} validation locations, found {len(blocks)}')
    return blocks


def val_location_folds(val_ids):
    """Fold 0 / 1 per validation tile, alternating over the 8 locations of val_location_blocks, as
    test_location_folds does for the test tiles."""
    return {t: i % 2 for i, b in enumerate(val_location_blocks(val_ids)) for t in b}


def primary_decisions(test_cells, fold_of):
    """Per-cell decisions of the primary setting: the test cells (cell_table rows at PRIMARY['cell_size']) of
    PRIMARY['scope'], each with its fold, the decision of PRIMARY['policy'], the thresholds applied to it from the
    2-fold cross-fit by location, and its index within the tile ('cell', row-major). fold_of: test_location_folds."""
    if PRIMARY['calibration'] != CAL_TEST_2FOLD or set(test_cells['cell_size']) != {PRIMARY['cell_size']}:
        raise ValueError('primary_decisions expects test cells of the primary cell size, cross-fit calibration')
    t = test_cells[test_cells['date'].isin(SCOPES[PRIMARY['scope']])].copy()
    t['fold'] = t['tile'].map(fold_of).to_numpy()
    policies, per_row, _ = crossfit_decisions(t, t['fold'].to_numpy(), PRIMARY['tau'], ALPHA, BETA)
    t['decision'] = policies[PRIMARY['policy']]
    t['lam_lo'], t['lam_hi'] = per_row['lam_lo'], per_row['lam_hi']
    t['cell'] = t.groupby('tile').cumcount()
    return t.reset_index(drop=True)


def run(data_dir, out_dir):
    rows = []
    for cell in CELL_SIZES:
        val_all, test_all = load_cells(data_dir, out_dir, 'val', cell), load_cells(data_dir, out_dir, 'test', cell)
        fold_of = test_location_folds(list(dict.fromkeys(test_all['tile'])))
        for tau in TAUS:
            for scope, dates in SCOPES.items():
                t = test_all[test_all['date'].isin(dates)]
                if t.empty:
                    continue
                base = {'score': SCORE, 'cell_size': cell, 'scope': scope}
                rows += [{**base, 'calibration': CAL_TEST_2FOLD, **r}
                         for r in evaluate_crossfit(t, t['tile'].map(fold_of).to_numpy(), tau, ALPHA, BETA)]
                v = val_all[val_all['date'].isin(dates)]
                if not v.empty:
                    rows += [{**base, 'calibration': CAL_VAL, **r} for r in evaluate_policies(v, t, tau, ALPHA, BETA)]
    return pd.DataFrame(rows)


def pick(df, **keys):
    m = np.ones(len(df), dtype=bool)
    for k, v in keys.items():
        m &= (df[k] == v).to_numpy()
    if m.sum() != 1:
        raise ValueError(f'expected exactly one row for {keys}, found {m.sum()}')
    return df[m].iloc[0]


def per_fold(v):
    """lam_lo / lam_hi of a decision_metrics row as a list (one value per fold): a tuple in the frame run() returns,
    its text, e.g. '(0.0023, inf)', in a frame read back from decision_metrics.csv."""
    if isinstance(v, str):
        return [float(x) for x in v.strip('()[] ').split(',') if x.strip()]
    return list(v) if isinstance(v, (tuple, list)) else [v]


def go_no_go(df, seg):
    if df.get('score', pd.Series(['mean P(weed)'])).iloc[0] != SCORE:  # a file of the former score has no column
        raise ValueError(f'decision metrics computed with another cell score than {SCORE!r}: rerun run() first')
    key = {k: PRIMARY[k] for k in ('cell_size', 'tau', 'scope', 'calibration')}
    r = pick(df, policy=PRIMARY['policy'], **key)
    oracle = pick(df, policy='oracle', **key)
    miou = seg['test']['miou']
    miou_min = seg.get('paper_test', PAPER_TEST_3CLASS_MSI)['miou'] - CRITERIA['miou_below_paper_max']
    c2_min = CRITERIA['spray_reduction_vs_oracle_min'] * oracle['spray_reduction']  # 0.3 at tau = 1 %, as before
    checks = {
        'C1_test_miou': {'value': miou, 'required': f'>= {miou_min:.2f}', 'pass': bool(miou >= miou_min)},
        'C2_spray_reduction': {'value': r['spray_reduction'], 'required': f'>= {c2_min:.4g}',
                               'pass': bool(r['spray_reduction'] >= c2_min)},
        'C3_deferred': {'value': r['deferred'], 'required': f"<= {CRITERIA['deferred_max']}",
                        'pass': bool(r['deferred'] <= CRITERIA['deferred_max'])},
    }
    info = {
        'primary_setting': PRIMARY, 'alpha': ALPHA, 'beta': BETA,
        'missed_need_rate': r['missed_need_rate'], 'false_spray_rate': r['false_spray_rate'],
        'infestation': r['infestation'], 'oracle_spray_reduction': oracle['spray_reduction'],
        'c2_share_of_oracle_min': CRITERIA['spray_reduction_vs_oracle_min'],
        'n_cal_need': int(r['n_cal_need']), 'n_cal_no_need': int(r['n_cal_no_need']),
        'lam_lo': per_fold(r['lam_lo']), 'lam_hi': per_fold(r['lam_hi']),  # numbers: the XAI notebook checks them
    }
    return {'verdict': 'GO' if all(c['pass'] for c in checks.values()) else 'NO-GO', 'checks': checks, 'info': info}


def clean(o):
    """JSON-safe: NaN / inf -> None, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_results(data_dir, out_dir):
    """decision_metrics.csv and go_no_go.json of the model whose probs_*.npz and segmentation_metrics.json are in
    out_dir (LF line ends on every OS, as in the repo). Returns the metrics and the verdict."""
    out = Path(out_dir)
    df = run(data_dir, out)
    df.to_csv(out / 'decision_metrics.csv', index=False, lineterminator='\n')
    seg = json.loads((out / 'segmentation_metrics.json').read_text())
    verdict = go_no_go(df, seg)
    (out / 'go_no_go.json').write_bytes(json.dumps(clean(verdict), indent=1).encode())
    return df, verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    df, verdict = write_results(args.data, args.out)

    cols = ['policy', 'infestation', 'sprayed', 'deferred', 'spray_reduction', 'missed_need_rate', 'false_spray_rate',
            'missed_weed_area', 'crop_area_sprayed']
    same = (df['cell_size'] == PRIMARY['cell_size']) & (df['tau'] == PRIMARY['tau'])
    pd.set_option('display.width', 200)
    for cal in (CAL_TEST_2FOLD, CAL_VAL):
        print(f"\nCell {PRIMARY['cell_size']} px, tau {PRIMARY['tau']}, {PRIMARY['scope']}, calibration: {cal}, "
              f'alpha = beta = {ALPHA}')
        print(df[same & (df['scope'] == PRIMARY['scope']) & (df['calibration'] == cal)][cols].round(3)
              .to_string(index=False))
    per_date = df[same & (df['policy'] == PRIMARY['policy']) & (df['scope'] != PRIMARY['scope'])]
    print('\nPer acquisition date (conformal_3way):')
    print(per_date[['scope', 'calibration', 'n_cal_need', 'infestation', 'deferred', 'spray_reduction',
                    'missed_need_rate', 'false_spray_rate']].round(3).to_string(index=False))
    print('\nGO / NO-GO:', verdict['verdict'])
    for name, c in verdict['checks'].items():
        print(f"  {name}: {c['value']:.3f} (required {c['required']}) -> {'PASS' if c['pass'] else 'FAIL'}")
    i = verdict['info']
    print(f"  validity: missed-need rate {i['missed_need_rate']:.3f} vs alpha {ALPHA}, "
          f"false-spray rate {i['false_spray_rate']:.3f} vs beta {BETA}")
    print(f"  C2 requires {i['c2_share_of_oracle_min']:.0%} of the oracle's spray reduction "
          f"({i['oracle_spray_reduction']:.3f} at this tau)")


if __name__ == '__main__':
    main()
