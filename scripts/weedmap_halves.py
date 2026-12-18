"""One-way calibration on WeedMap by contiguous halves of the test orthomosaic 003 (post-hoc analysis, 16/12/2026,
after the professor's review of data leakage: the frozen checkerboard puts calibration tiles next to evaluated ones).

Split fixed before running: the 12 columns of the tile grid of 003 are cut in the middle, left = tile columns 0-5,
right = 6-11. The three-level rule (and the other policies of src.weeds.decision) is calibrated once on one half and
evaluated once on the other, in both directions, at the 7 taus of analyze.TAUS with alpha = beta = 0.1; everything else
is the frozen WeedMap setting (cells.csv of src.weeds.weedmap_decision). As a check, the checkerboard folds of
cells.csv must reproduce the stored decision_metrics.csv.

  python scripts/weedmap_halves.py   (from the repository root; reads and writes results/weedmap/dlv3p_msi_e100_seed0/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.weeds.analyze import ALPHA, BETA, TAUS  # noqa: E402
from src.weeds.decision import TIE, evaluate_crossfit, evaluate_policies, needs_spray  # noqa: E402

RUN = Path('results/weedmap/dlv3p_msi_e100_seed0')
SPLIT_COL = 6  # left half: tile columns 0-5, right half: 6-11
POLICIES = ('plug_in', 'conformal_miss_only', 'conformal_3way')
RATES = ('missed_need_rate', 'false_spray_rate', 'deferred')


def check_checkerboard(c):
    """The stored decision_metrics.csv (checkerboard cross-calibration) must come out again from cells.csv."""
    stored = pd.read_csv(RUN / 'decision_metrics.csv')
    for tau in TAUS:
        new = {r['policy']: r for r in evaluate_crossfit(c, c['fold'].to_numpy(), tau, ALPHA, BETA)}
        old = stored[np.isclose(stored['tau'], tau)].set_index('policy')
        for p in POLICIES:
            for k in RATES:
                a, b = new[p][k], old.loc[p, k]
                if not (np.isclose(a, b) or (np.isnan(a) and np.isnan(b))):
                    raise SystemExit(f'checkerboard check failed: tau {tau}, {p}, {k}: {a} vs stored {b}')


def counts(row, ev, tau):
    """Cell counts behind the rates of one evaluated half."""
    need = needs_spray(ev['w'], tau)
    n1, n0 = int(need.sum()), int((~need).sum())
    return {'n_need': n1, 'n_no_need': n0, 'n_missed': int(round(row['missed_need_rate'] * n1)) if n1 else 0,
            'n_false_spray': int(round(row['false_spray_rate'] * n0)) if n0 else 0,
            'n_deferred': int(round(row['deferred'] * len(ev)))}


def run():
    c = pd.read_csv(RUN / 'cells.csv')
    check_checkerboard(c)
    half = np.where(c['tile_col'] < SPLIT_COL, 'left', 'right')
    rows = []
    for tau in TAUS:
        for cal_name, ev_name in (('left', 'right'), ('right', 'left')):
            cal, ev = c[half == cal_name], c[half == ev_name]
            for r in evaluate_policies(cal, ev, tau, ALPHA, BETA):
                if r['policy'] in POLICIES:
                    err = float(np.nanmax([r['missed_need_rate'], r['false_spray_rate']]))
                    rows.append({'calibrated_on': cal_name, 'evaluated_on': ev_name,
                                 'n_cal_tiles': cal['tile'].nunique(), 'n_eval_tiles': ev['tile'].nunique(),
                                 **r, **counts(r, ev, tau), 'above_limit': err > ALPHA + TIE})
    out = pd.DataFrame(rows)
    out.to_csv(RUN / 'halves_one_way.csv', index=False, lineterminator='\n')
    return out


def summary(t):
    lines = []
    for (cal, ev), g in t.groupby(['calibrated_on', 'evaluated_on'], sort=False):
        lines.append(f'calibrated on the {cal} half ({g.n_cal_tiles.iloc[0]} tiles), evaluated on the {ev} half '
                     f'({g.n_eval_tiles.iloc[0]} tiles):')
        for _, r in g[np.isclose(g['tau'], 0.001)].iterrows():
            lines.append(f'  tau 0.1% {r.policy:20s} lam {r.lam_lo:.6g} / {r.lam_hi:.6g}  missed {r.n_missed}/{r.n_need} '
                         f'({r.missed_need_rate:.1%})  false {r.n_false_spray}/{r.n_no_need} ({r.false_spray_rate:.1%})  '
                         f'deferred {r.n_deferred} ({r.deferred:.1%})')
        for p in ('plug_in', 'conformal_3way'):
            s = g[g['policy'] == p]
            lines.append(f'  {p:20s} above 10% at {int(s.above_limit.sum())} of {len(s)} taus; per tau (missed, false, '
                         f'deferred): ' + '; '.join(f'{r.tau:g}: {r.missed_need_rate:.1%}, {r.false_spray_rate:.1%}, '
                                                    f'{r.deferred:.1%}' for _, r in s.iterrows()))
    return '\n'.join(lines)


if __name__ == '__main__':
    res = run()
    print(f'checkerboard check passed; {len(res)} rows written to {RUN / "halves_one_way.csv"}')
    print(summary(res))
