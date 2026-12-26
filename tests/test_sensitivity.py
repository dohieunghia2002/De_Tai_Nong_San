"""Sensitivity analyses of the thesis (src.weeds.sensitivity): the choice of the weight and the infinite thresholds by
hand; on the real cells, the 10 % rows are the reported results, and the stored files are what a new run gives (all of
the choice of w, and the main and the RGB model of the rest)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.weeds import sensitivity as SE
from src.weeds.analyze import CAL_VAL, PRIMARY
from src.weeds.score_check import MODELS

ZIP = Path(os.environ.get('WEEDSGALORE_ZIP', 'data/weedsgalore/weedsgalore-dataset.zip'))
STORED = Path('results/weeds_sensitivity')
SOME = {m: MODELS[m] for m in ('dlv3p_msi_3', 'dlv3p_rgb_3')}
needs_data = pytest.mark.skipif(
    not (ZIP.exists() and all((d / f'probs_{s}.npz').exists() for d in SOME.values() for s in ('val', 'test'))),
    reason='needs the dataset zip and the stored probability maps')


@pytest.fixture(scope='module')
def cells():
    return SE.load_cells(ZIP, SOME)


def toy(n_need, n_no, seed=0):
    rng = np.random.default_rng(seed)
    n = n_need + n_no
    w = np.r_[np.full(n_need, 0.01), np.zeros(n_no)]
    return pd.DataFrame({'w': w, 'crop': 0.0, 's': np.clip(w + rng.normal(0, 0.004, n), 0, 1), 'H': rng.random(n),
                         'fold': np.arange(n) % 2})


def test_too_few_cells_for_a_level_defer_and_are_reported_as_infinite():
    """19 calibration cells of a class are needed at 5 %, 9 at 10 % and 6 at 15 %."""
    for level, enough in ((0.05, 19), (0.10, 9), (0.15, 6)):
        for n, finite in ((enough, True), (enough - 1, False)):
            r = SE.one_way(toy(n, 60), toy(40, 40, 1), 0.001, level)[1]
            assert r['rule'] == 'three-level' and np.isfinite(r['lam_lo'][0]) == finite and r['n_cal_need'] == (n,)
            assert finite or r['missed'] == 0  # nothing is ever NO_SPRAY
            r = SE.one_way(toy(60, n), toy(40, 40, 1), 0.001, level)[1]
            assert np.isfinite(r['lam_hi'][0]) == finite and (finite or r['false_spray'] == 0)


def test_result_by_hand():
    c = pd.DataFrame({'w': [0.01, 0.01, 0, 0, 0], 's': 0.0, 'crop': 0.0})
    d = np.array([SE.SPRAY, SE.NO_SPRAY, SE.DEFER, SE.SPRAY, SE.NO_SPRAY])
    r = SE.result(d, c, 0.001, 0.5, [])
    assert (r['n_need'], r['n_no_need'], r['missed'], r['false_spray'], r['deferred']) == (2, 3, 1, 1, 1)
    assert r['missed_rate'] == 0.5 and r['false_spray_rate'] == pytest.approx(1 / 3) and not r['above_limit']
    assert r['spray_reduction'] == pytest.approx(0.6) and r['inspect_per_ha'] == 8000
    assert SE.result(d, c, 0.001, 0.4, [])['above_limit']


def test_the_weight_is_chosen_as_locked(monkeypatch):
    """Fewest DEFER cells among the weights within both limits, the smaller weight of equals, 0 when none is within."""
    val = toy(40, 40)
    by = {0.0: (9, False), 0.1: (5, False), 0.2: (5, False), 0.5: (1, True), 1.0: (7, False)}
    monkeypatch.setattr(SE, 'WEIGHTS', tuple(by))
    monkeypatch.setattr(SE, 'combined', lambda cells, w: w)
    monkeypatch.setattr(SE, 'crossfit', lambda w, *a: [None, {'deferred': by[w][0], 'above_limit': by[w][1]}])
    t, chosen = SE.choose_weight(val)
    assert chosen == 0.1 and t.set_index('weight')['chosen'].to_dict() == {w: w == 0.1 for w in by}
    monkeypatch.setattr(SE, 'crossfit', lambda w, *a: [None, {'deferred': by[w][0], 'above_limit': True}])
    assert SE.choose_weight(val)[1] == 0.0


@needs_data
def test_ten_percent_is_the_reported_setting(cells):
    """The rows at 10 % of all four calibrations against the files behind the reported tables."""
    e = pd.read_csv(STORED / 'error_levels.csv')
    e = e[np.isclose(e['level'], 0.1)]
    names = {'fixed': 'plug_in', 'three-level': 'conformal_3way'}
    key = {'cell_size': PRIMARY['cell_size'], 'scope': PRIMARY['scope'], 'score': PRIMARY['score']}

    def same(g, t):
        for _, r in g.iterrows():
            o = t[np.isclose(t['tau'], r['tau']) & (t['policy'] == names[r['rule']])]
            assert len(o) == 1
            assert np.allclose(r[['missed_rate', 'false_spray_rate', 'deferred_rate', 'spray_reduction']].astype(float),
                               o[['missed_need_rate', 'false_spray_rate', 'deferred', 'spray_reduction']].iloc[0].astype(float))

    n = 0
    for (data, model, cal), g in e.groupby(['data', 'model', 'calibration']):
        if data == 'WeedsGalore':
            t = pd.read_csv(MODELS[model] / 'decision_metrics.csv')
            for k, v in key.items():
                t = t[t[k] == v]
            t = t[t['calibration'] == (CAL_VAL if cal == 'validation set' else PRIMARY['calibration'])]
        elif cal == 'checkerboard':
            t = pd.read_csv(SE.WEEDMAP[model] / 'decision_metrics.csv')
        elif (SE.WEEDMAP[model] / 'halves_one_way.csv').exists():
            t = pd.read_csv(SE.WEEDMAP[model] / 'halves_one_way.csv')
            t = t[t['calibrated_on'] == cal.split()[0]]
        else:
            continue
        same(g, t)
        n += 1
    assert n == 5 * 2 + 2 + 2


@needs_data
def test_stored_files_are_up_to_date(cells):
    weights, w = SE.choose_weight(cells[SE.MAIN, 'val'])
    weedmap = SE.load_weedmap()
    for name, new in (('score_weight_val', weights), ('error_levels', SE.error_levels(cells, weedmap)),
                      ('location_splits', SE.location_splits(cells, (PRIMARY['tau'],))),
                      ('score_combined', SE.combined_score(cells, {}, w))):
        old = pd.read_csv(STORED / f'{name}.csv')
        if 'model' in old:
            old = old[old['model'].isin(new['model'].unique())]
        if name == 'location_splits':
            old = old[np.isclose(old['tau'], PRIMARY['tau'])]
        for c in ('lam_lo', 'lam_hi', 'n_cal_need', 'n_cal_no_need'):
            assert list(old[c]) == [str(v) for v in new[c]], (name, c)
        old = old.drop(columns=['lam_lo', 'lam_hi', 'n_cal_need', 'n_cal_no_need']).reset_index(drop=True)
        pd.testing.assert_frame_equal(old, new[old.columns].reset_index(drop=True), check_dtype=False)


@needs_data
def test_every_cut_of_the_locations_once(cells):
    t = pd.read_csv(STORED / 'location_splits.csv')
    g = t[(t['model'] == SE.MAIN) & np.isclose(t['tau'], PRIMARY['tau'])]
    assert len(g) == 35 == g['part'].nunique() and g['reported'].sum() == 1
    c = cells[SE.MAIN, 'test']
    assert sorted(c['location'].unique()) == list(range(8)) and c.groupby('location')['tile'].nunique().eq(3).all()
