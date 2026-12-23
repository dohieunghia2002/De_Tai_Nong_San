"""Per-flight results, calibration groups and cost break-even (src.weeds.per_flight): the counts and the break-even by
hand, and on the real test cells: the pooled counts are Table 3's (baselines.csv), flights and parts add up, the
in-sample thresholds are those the cross-fit applies to the other part, and results/weeds_per_flight is up to date."""
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.weeds.analyze import ALPHA, BETA
from src.weeds.baselines import test_cells as main_setting_test_cells  # renamed: pytest would collect test_cells
from src.weeds.decision import DEFER, NO_SPRAY, SPRAY, crossfit_decisions
from src.weeds.per_flight import (BASELINES, TAU, WEEDMAP_PREP, WEEDMAP_RUN, breakeven, check_pooled, counts, run,
                                  weedmap_groups)
from src.weeds.score_check import MODELS

ZIP = Path(os.environ.get('WEEDSGALORE_ZIP', 'data/weedsgalore/weedsgalore-dataset.zip'))
STORED = Path('results/weeds_per_flight')
HAVE_DATA = (ZIP.exists() and all((d / 'probs_test.npz').exists() for d in MODELS.values()) and BASELINES.exists()
             and (WEEDMAP_RUN / 'cells.csv').exists() and WEEDMAP_PREP.exists())
COUNTS = ['n_need', 'n_no_need', 'missed', 'false_spray', 'deferred', 'deferred_need']


def test_counts_by_hand():
    d = np.array([SPRAY, NO_SPRAY, DEFER, NO_SPRAY, SPRAY, DEFER])
    need = np.array([True, True, True, False, False, False])
    assert counts(d, need) == {'n_need': 3, 'n_no_need': 3, 'missed': 1, 'false_spray': 1, 'deferred': 2,
                               'deferred_need': 1}


def test_breakeven_by_hand():
    r = breakeven((10, 2, 0), (4, 1, 6))
    assert (r['a_numerator'], r['b_numerator'], r['three_deferred']) == (6, 1, 6)
    assert r['a'] == pytest.approx(1.0) and r['b'] == pytest.approx(1 / 6)

    def excess(rule, c_m, c_f, c_d):  # cost above perfect decisions
        m, f, d = rule
        return c_m * m + c_f * f + c_d * d
    for c_m, c_f in ((1.0, 0.0), (1.0, 1.0), (2.0, 0.5)):
        edge = r['a'] * c_m + r['b'] * c_f  # below this deferral cost the three-level rule is cheaper
        assert excess((4, 1, 6), c_m, c_f, edge * 0.99) < excess((10, 2, 0), c_m, c_f, 0)
        assert excess((4, 1, 6), c_m, c_f, edge * 1.01) > excess((10, 2, 0), c_m, c_f, 0)
    with pytest.raises(ValueError, match='fixed threshold deferred'):
        breakeven((10, 2, 1), (4, 1, 6))
    with pytest.raises(ValueError, match='deferred no cell'):
        breakeven((10, 2, 0), (4, 1, 0))


def test_weedmap_groups_by_hand():
    cells = pd.DataFrame({'tile': ['a', 'a', 'b', 'c', 'c', 'c'], 'fold': [0, 0, 1, 0, 0, 0],
                          'w': [0.0, 0.002, 0.0005, 0.001, 0.0, 0.3]})
    g = pd.DataFrame(weedmap_groups(cells, effective_tiles=5, tau=0.001)).set_index('part')
    assert g.loc['both', ['tiles', 'tiles_available', 'cells', 'n_need', 'n_no_need']].tolist() == [3, 5, 6, 3, 3]
    assert g.loc[0, ['tiles', 'cells', 'n_need', 'n_no_need']].tolist() == [2, 5, 3, 2]
    assert g.loc[1, ['tiles', 'cells', 'n_need', 'n_no_need']].tolist() == [1, 1, 0, 1]
    assert np.isnan(g.loc[0, 'tiles_available'])


@pytest.fixture(scope='module')
def res(tmp_path_factory):
    if not HAVE_DATA:
        pytest.skip('needs the WeedsGalore zip, the stored test probability maps and the WeedMap results')
    return run(ZIP, tmp_path_factory.mktemp('per_flight'))


def test_pooled_counts_are_table_3(res):
    assert check_pooled(res['per_flight_test'], pd.read_csv(BASELINES)) == []
    b = pd.read_csv(BASELINES)
    b.loc[(b['model'] == 'dlv3p_msi_3') & (b['policy'] == 'conformal_3way') & np.isclose(b['tau'], TAU),
          'n_missed'] += 1  # one count off: the check must see it
    assert len(check_pooled(res['per_flight_test'], b)) == 1


def test_flights_and_parts_add_up(res):
    df = res['per_flight_test']
    for (model, rule), g in df.groupby(['model', 'rule']):
        for part in ('both', 0, 1):
            h = g[g['part'] == part].set_index('flight')
            assert (h.drop('pooled')[COUNTS + ['tiles']].sum() == h.loc['pooled', COUNTS + ['tiles']]).all()
        h = g[g['flight'] == 'pooled'].set_index('part')
        assert (h.loc[0, COUNTS] + h.loc[1, COUNTS] == h.loc['both', COUNTS]).all()
    cal = res['per_flight_calibration']
    for (model, part), g in cal.groupby(['model', 'part']):
        h = g.set_index('flight')
        assert (h.drop('pooled')[COUNTS + ['tiles']].sum() == h.loc['pooled', COUNTS + ['tiles']]).all()


def test_in_sample_thresholds_are_those_applied_to_the_other_part(res):
    cal = res['per_flight_calibration']
    for name in ('dlv3p_msi_3', 'dlv3p_rgb_3'):
        c = main_setting_test_cells(ZIP, MODELS[name] / 'probs_test.npz')
        per_fold = crossfit_decisions(c, c['fold'].to_numpy(), TAU, ALPHA, BETA)[2]  # info of the fold evaluated
        for k in (0, 1):
            r = cal[(cal['model'] == name) & (cal['part'] == k) & (cal['flight'] == 'pooled')].iloc[0]
            assert (r.lam_lo, r.lam_hi) == (per_fold[1 - k]['lam_lo'], per_fold[1 - k]['lam_hi'])


def test_groups(res):
    g = res['groups'].set_index(['dataset', 'part'])
    for part in (0, 1):  # 4 locations x 3 flights in each location part
        assert g.loc[('WeedsGalore', part), ['flights', 'locations', 'tiles', 'cells']].tolist() == [3, 4, 12, 108]
    assert g.loc[('WeedsGalore', 'both'), 'tiles'] == g.loc[('WeedsGalore', 'both'), 'tiles_available'] == 24
    wm = pd.read_csv(WEEDMAP_RUN / 'cells.csv')
    assert g.loc[('WeedMap', 'both'), 'cells'] == len(wm)
    assert g.loc[('WeedMap', 0), 'tiles'] + g.loc[('WeedMap', 1), 'tiles'] == g.loc[('WeedMap', 'both'), 'tiles']
    assert g.loc[('WeedMap', 'both'), 'tiles'] <= g.loc[('WeedMap', 'both'), 'tiles_available']


def test_stored_results_are_up_to_date(res):
    if not STORED.exists():
        pytest.skip('results/weeds_per_flight not written yet')
    for key, d in res.items():
        stored = pd.read_csv(STORED / f'{key}.csv')
        fresh = pd.read_csv(io.StringIO(d.to_csv(index=False, lineterminator='\n')))
        pd.testing.assert_frame_equal(stored, fresh, obj=key)
