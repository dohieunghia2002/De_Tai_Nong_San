"""Per-flight results of the main setting, the make-up of the calibration groups and the cost break-even, asked by
the FTNCT-09 reviewers on 22/12/2026 (reviewer 4, points 6 and 3; reviewer 3, point 2). An analysis added after the
test results were known: it splits the paper's own decisions and sets nothing new.

Main setting (analyze.PRIMARY): 0.5 m cells of the three pre-herbicide flights, tau = 0.1 %, the test cells
cross-calibrated in two parts by location (analyze.test_location_folds: 4 of the 8 locations in each part, each part
decided with the thresholds learnt on the other), the five models with stored test probability maps
(score_check.MODELS). Writes to --out:
  per_flight_test.csv         the fixed threshold and the three-level rule, decided as in the paper, counted by flight
                              ('pooled' = the three flights) and by part ('both', 0, 1): tiles, cells that need
                              spraying and not, missed, false sprays, deferred cells, deferred cells that need spraying;
  per_flight_calibration.csv  the three-level rule on its own calibration cells (each part with the thresholds learnt
                              on it, in-sample), by flight: a flight whose rates exceed 10 % already here does so
                              because the guarantee holds for the mixture of flights, not because of the transfer;
  groups.csv                  what each calibration / test part is made of: flights, locations, tiles, cells
                              (WeedsGalore), and the tiles and cells of each checkerboard part of WeedMap orthomosaic
                              003 (src.weeds.weedmap_decision, cells.csv of the 100-epoch run), with the number of
                              tiles available (pre-herbicide test tiles; effective tiles of 003);
  breakeven.csv               no costs are set, since any value would be chosen after the results. With c_m, c_f, c_d
                              the costs of a missed cell, a false spray and a deferred cell (the inspector then decides
                              it correctly), the three-level rule costs less than the fixed threshold iff
                              c_d < a c_m + b c_f, a = (missed_fixed - missed_three) / deferred_three and
                              b = (false_fixed - false_three) / deferred_three (the fixed threshold defers nothing);
                              from baselines.csv of WeedsGalore and of the WeedMap 100-epoch run.
The pooled test counts are checked against results/weeds_baselines/baselines.csv, the source of Table 3, before any
file is written. Needs only numpy, pandas and the stored test probability maps: runs on a CPU in seconds.

  python -m src.weeds.per_flight --zip data/weedsgalore/weedsgalore-dataset.zip --out results/weeds_per_flight
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.weeds.analyze import ALPHA, BETA, PRIMARY
from src.weeds.baselines import test_cells
from src.weeds.data import location_blocks
from src.weeds.decision import DEFER, NO_SPRAY, SPRAY, crossfit_decisions, needs_spray, policy_decisions
from src.weeds.score_check import MODELS
from src.weeds.weedmap_decision import RUN as WEEDMAP_RUN

TAU = PRIMARY['tau']
RULES = {'plug_in': 'fixed', 'conformal_3way': 'three-level'}  # policy of src.weeds.decision -> name in the files
BASELINES = Path('results/weeds_baselines/baselines.csv')
WEEDMAP_PREP = Path('results/weedmap/prep_summary.json')
WEEDMAP_MAP = '003'
WEEDMAP_FLIGHTS = 1  # orthomosaic 003 is one flight (Sa et al. 2018)
LIMIT = 0.1  # alpha = beta = 0.1, the level the summary flags


def counts(d, need):
    """Cells that need spraying and not, missed, false sprays, deferred and deferred cells that need spraying."""
    d, need = np.asarray(d), np.asarray(need, bool)
    return {'n_need': int(need.sum()), 'n_no_need': int((~need).sum()),
            'missed': int((need & (d == NO_SPRAY)).sum()), 'false_spray': int((~need & (d == SPRAY)).sum()),
            'deferred': int((d == DEFER).sum()), 'deferred_need': int((need & (d == DEFER)).sum())}


def flight_groups(c):
    """('pooled', every row) then one (date, rows) per flight, in date order."""
    return [('pooled', np.ones(len(c), bool))] + [(f, (c['date'] == f).to_numpy()) for f in sorted(c['date'].unique())]


def test_rows(c, model, tau=TAU):
    """The paper's decisions (each part with the other part's thresholds), counted by flight and part."""
    need = needs_spray(c['w'], tau)
    fold = c['fold'].to_numpy()
    policies = crossfit_decisions(c, fold, tau, ALPHA, BETA)[0]
    rows = []
    for policy, rule in RULES.items():
        for flight, m in flight_groups(c):
            for part in ('both', 0, 1):
                mm = m if part == 'both' else m & (fold == part)
                rows.append({'model': model, 'rule': rule, 'flight': flight, 'part': part,
                             'tiles': int(c.loc[mm, 'tile'].nunique()), **counts(policies[policy][mm], need[mm])})
    return rows


def calibration_rows(c, model, tau=TAU):
    """The three-level rule on each part's own cells with the thresholds learnt on them (in-sample), by flight."""
    fold = c['fold'].to_numpy()
    rows = []
    for k in (0, 1):
        cal = c[fold == k]
        pol, info = policy_decisions(cal, cal, tau, ALPHA, BETA)
        need = needs_spray(cal['w'], tau)
        for flight, m in flight_groups(cal):
            rows.append({'model': model, 'part': k, 'flight': flight, 'lam_lo': info['lam_lo'],
                         'lam_hi': info['lam_hi'], 'tiles': int(cal.loc[m, 'tile'].nunique()),
                         **counts(pol['conformal_3way'][m], need[m])})
    return rows


def weedsgalore_groups(c, tau=TAU):
    """Flights, locations, tiles and cells of each location part of the test cells (and of both)."""
    blocks = location_blocks(list(dict.fromkeys(c['tile'])))
    location = {t: i for i, b in enumerate(blocks) for t in b}
    loc = c['tile'].map(location)
    need = needs_spray(c['w'], tau)
    fold = c['fold'].to_numpy()
    rows = []
    for part in ('both', 0, 1):
        m = np.ones(len(c), bool) if part == 'both' else fold == part
        rows.append({'dataset': 'WeedsGalore', 'part': part, 'flights': int(c.loc[m, 'date'].nunique()),
                     'locations': int(loc[m].nunique()), 'tiles': int(c.loc[m, 'tile'].nunique()),
                     'tiles_available': int(c['tile'].nunique()) if part == 'both' else np.nan,
                     'cells': int(m.sum()), 'n_need': int(need[m].sum()), 'n_no_need': int((~need[m]).sum())})
    return rows


def weedmap_groups(cells, effective_tiles, tau=TAU):
    """Tiles and cells of each checkerboard part of WeedMap orthomosaic 003 (and of both)."""
    need = needs_spray(cells['w'], tau)
    fold = cells['fold'].to_numpy()
    rows = []
    for part in ('both', 0, 1):
        m = np.ones(len(cells), bool) if part == 'both' else fold == part
        rows.append({'dataset': 'WeedMap', 'part': part, 'flights': WEEDMAP_FLIGHTS, 'locations': np.nan,
                     'tiles': int(cells.loc[m, 'tile'].nunique()),
                     'tiles_available': effective_tiles if part == 'both' else np.nan,
                     'cells': int(m.sum()), 'n_need': int(need[m].sum()), 'n_no_need': int((~need[m]).sum())})
    return rows


def breakeven(fixed, three):
    """a, b of c_d < a c_m + b c_f from (missed, false sprays, deferred) of the fixed threshold and the three-level
    rule. The numerators are kept as integers, so the paper can give the fractions."""
    (mf, ff, df), (m3, f3, d3) = fixed, three
    if df:
        raise ValueError(f'the fixed threshold deferred {df} cells')
    if not d3:
        raise ValueError('the three-level rule deferred no cell: the two rules are compared directly')
    return {'fixed_missed': int(mf), 'fixed_false': int(ff), 'three_missed': int(m3), 'three_false': int(f3),
            'three_deferred': int(d3), 'a_numerator': int(mf - m3), 'b_numerator': int(ff - f3),
            'a': (mf - m3) / d3, 'b': (ff - f3) / d3}


def breakeven_rows(baselines, models, weedmap_baselines, tau=TAU):
    sources = [('WeedsGalore', m, baselines[baselines['model'] == m]) for m in models]
    sources.append(('WeedMap', WEEDMAP_RUN.name, weedmap_baselines))
    rows = []
    for dataset, model, b in sources:
        b = b[np.isclose(b['tau'], tau)]
        f = b[b['policy'] == 'plug_in'].iloc[0]
        t = b[b['policy'] == 'conformal_3way'].iloc[0]
        rows.append({'dataset': dataset, 'model': model,
                     **breakeven((f.n_missed, f.n_false_spray, f.n_deferred),
                                 (t.n_missed, t.n_false_spray, t.n_deferred))})
    return rows


def check_pooled(df, baselines, tau=TAU):
    """The pooled counts of per_flight_test.csv must be those of baselines.csv; returns the mismatches."""
    b = baselines[np.isclose(baselines['tau'], tau)]
    bad = []
    for r in df[(df['flight'] == 'pooled') & (df['part'] == 'both')].itertuples():
        policy = {v: k for k, v in RULES.items()}[r.rule]
        s = b[(b['model'] == r.model) & (b['policy'] == policy)].iloc[0]
        got = (r.missed, r.false_spray, r.deferred, r.n_need, r.n_no_need)
        exp = (s.n_missed, s.n_false_spray, s.n_deferred, s.n_need, s.n_no_need)
        if got != exp:
            bad.append(f'{r.model} {r.rule}: {got} here, {exp} in baselines.csv')
    return bad


def run(zip_path, out_dir, models=None, baselines_path=BASELINES, weedmap_run=WEEDMAP_RUN, prep_path=WEEDMAP_PREP):
    models = models or MODELS
    tests, cals, groups = [], [], None
    for name, folder in models.items():
        c = test_cells(zip_path, Path(folder) / 'probs_test.npz')
        tests += test_rows(c, name)
        cals += calibration_rows(c, name)
        g = weedsgalore_groups(c)
        if groups is not None and not pd.DataFrame(g).equals(pd.DataFrame(groups)):  # equals: NaN matches NaN
            raise ValueError(f'{name}: other test cells or parts than the first model')
        groups = g
    df, cal = pd.DataFrame(tests), pd.DataFrame(cals)
    baselines = pd.read_csv(baselines_path)
    bad = check_pooled(df, baselines)
    if bad:
        raise ValueError('pooled counts differ from baselines.csv:\n' + '\n'.join(bad))
    weedmap_run = Path(weedmap_run)
    effective = json.loads(Path(prep_path).read_text())['maps'][WEEDMAP_MAP]['effective_tiles']
    groups = pd.DataFrame(groups + weedmap_groups(pd.read_csv(weedmap_run / 'cells.csv'), effective))
    groups[['locations', 'tiles_available']] = groups[['locations', 'tiles_available']].astype('Int64')  # 8, not 8.0
    be =pd.DataFrame(breakeven_rows(baselines, list(models), pd.read_csv(weedmap_run / 'baselines.csv')))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {'per_flight_test': df, 'per_flight_calibration': cal, 'groups': groups, 'breakeven': be}
    for key, d in res.items():
        d.to_csv(out / f'{key}.csv', index=False, lineterminator='\n')
    return res


def _pct(a, n):
    return f'{100 * a / n:5.1f}%' if n else '   --'


def summary(res):
    lines = ['TEST (main setting, each part decided with the other part\'s thresholds), by flight: missed / need, '
             'false / no need, deferred / cells; * marks a rate above 10 %']
    df = res['per_flight_test']
    for model, g in df[df['part'] == 'both'].groupby('model', sort=False):
        lines.append(model)
        for flight, h in g.groupby('flight', sort=False):
            line = f'  {flight:10s}'
            for rule in RULES.values():
                r = h[h['rule'] == rule].iloc[0]
                n = r.n_need + r.n_no_need
                over = '*' if (r.n_need and r.missed / r.n_need > LIMIT) or \
                              (r.n_no_need and r.false_spray / r.n_no_need > LIMIT) else ' '
                line += (f' | {rule:11s} M {r.missed:2d}/{r.n_need:3d} {_pct(r.missed, r.n_need)}'
                         f' F {r.false_spray:2d}/{r.n_no_need:2d} {_pct(r.false_spray, r.n_no_need)}'
                         f' D {r.deferred:2d}/{n:3d} {_pct(r.deferred, n)}{over}')
            lines.append(line)
    lines.append('\nCALIBRATION (three-level rule, each part with its own thresholds, in-sample), by flight')
    cal = res['per_flight_calibration']
    for model, g in cal.groupby('model', sort=False):
        lines.append(model)
        for k, h in g.groupby('part'):
            lines.append(f'  part {k}: lam_lo {h.lam_lo.iloc[0]:.6g}, lam_hi {h.lam_hi.iloc[0]:.6g}')
            for r in h.itertuples():
                lines.append(f'    {r.flight:10s} tiles {r.tiles:2d} M {r.missed:2d}/{r.n_need:3d} '
                             f'{_pct(r.missed, r.n_need)} F {r.false_spray:2d}/{r.n_no_need:2d} '
                             f'{_pct(r.false_spray, r.n_no_need)} D {r.deferred:2d}')
    lines.append('\nGROUPS (calibration and test parts)')
    lines.append(res['groups'].to_string(index=False))
    lines.append('\nBREAK-EVEN: the three-level rule costs less than the fixed threshold iff c_d < a c_m + b c_f')
    for r in res['breakeven'].itertuples():
        lines.append(f'  {r.dataset:11s} {r.model:22s} fixed {r.fixed_missed}/{r.fixed_false}/0  three-level '
                     f'{r.three_missed}/{r.three_false}/{r.three_deferred}  a = {r.a_numerator}/{r.three_deferred} '
                     f'= {r.a:.3f}  b = {r.b_numerator}/{r.three_deferred} = {r.b:.3f}')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--zip', required=True, help='weedsgalore-dataset.zip (test labels)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    print(summary(run(a.zip, a.out)))


if __name__ == '__main__':
    main()
