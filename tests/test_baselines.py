"""Decision rules of other papers (src.weeds.baselines): the bounds and thresholds by hand, and on the real test cells
the rules shared with src.weeds.decision must give the stored decision_metrics.csv of every model."""
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.weeds.analyze import CAL_TEST_2FOLD, PRIMARY, TAUS
from src.weeds.baselines import (BASE, CRC_ALPHA, CRC_B, POLICIES, binomial_upper, crc_threshold, melki_rules, run,
                                 sgr_threshold, softmax_response, tile_fnr)
from src.weeds.decision import DEFER, NO_SPRAY, SPRAY, decide_conformal, decide_threshold
from src.weeds.score_check import MODELS

ZIP = Path(os.environ.get('WEEDSGALORE_ZIP', 'data/weedsgalore/weedsgalore-dataset.zip'))
HAVE_DATA = ZIP.exists() and all((d / 'probs_test.npz').exists() for d in MODELS.values())


def test_binomial_upper_by_hand():
    # no error among n: (1 - b)^n = delta
    assert binomial_upper(0, 10, 0.05) == pytest.approx(1 - 0.05 ** 0.1, abs=1e-9)
    # one error among n: (1 - b)^n + n b (1 - b)^(n - 1) = delta at the returned b
    b = binomial_upper(1, 20, 0.01)
    assert (1 - b) ** 20 + 20 * b * (1 - b) ** 19 == pytest.approx(0.01, abs=1e-9)
    assert binomial_upper(5, 5, 0.1) == 1.0 and binomial_upper(0, 0, 0.1) == 1.0
    assert binomial_upper(2, 50, 0.001) > binomial_upper(2, 50, 0.1)  # a smaller delta gives a looser bound


def test_sgr_keeps_nearly_full_coverage_without_errors_and_rejects_low_confidence_errors():
    kappa = np.arange(100, dtype=float)
    theta, b = sgr_threshold(kappa, np.zeros(100, bool), 0.1, 0.1)
    # their midpoint is rounded up (z = 51, 26, 14, 8, 5, 3, 2), so the last step decides all but the least
    # confident cell (with the floor midpoint it would reach z = 1, theta = 0)
    assert theta == 1.0 and b < 0.1
    error = kappa < 20  # the 20 least confident cells are wrong
    theta, b = sgr_threshold(kappa, error, 0.1, 0.1)
    accepted = kappa >= theta
    assert b < 0.1 and binomial_upper(int(error[accepted].sum()), int(accepted.sum()), 0.1 / 7) == pytest.approx(b)
    assert 0 < theta <= 24 and accepted.sum() >= 76  # at most a few of the errors remain among the decided cells
    # errors everywhere: nothing can be certified, every cell is deferred
    assert sgr_threshold(kappa, np.ones(100, bool), 0.1, 0.1) == (math.inf, 1.0)


def test_sgr_treats_equal_distances_to_tau_as_ties():
    # 26 and 24 weed pixels of 2,500 are equally far from tau = 1 %, but in floating point the first is the smaller;
    # placed first, it is never the threshold (z >= 2), so only the tie rule lets the step accept all 100 cells
    low, high = abs(26 / 2500 - 0.01), abs(24 / 2500 - 0.01)
    assert low < high
    theta, b = sgr_threshold(np.array([low] + [high] * 99), np.zeros(100, bool), 0.1, 0.1)
    assert theta == high and b == pytest.approx(binomial_upper(0, 100, 0.1 / 7))


def test_melki_rules_nest_inside_weed_in_set():
    s = np.array([0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.002, 0.004])
    lam_lo = np.array([0.002] * 6 + [0.003, 0.003])   # 'need' in the set when s >= lam_lo
    lam_hi = np.array([0.004] * 6 + [0.001, 0.001])   # 'no need' in the set when s <= lam_hi
    base = s >= 0.003                                 # the fixed threshold's call
    top1, single = melki_rules(s, lam_lo, lam_hi, base)
    in_set = s >= lam_lo
    assert ((top1 == SPRAY) <= in_set).all() and ((single == SPRAY) <= (top1 == SPRAY)).all()
    assert ((single == SPRAY) == (decide_conformal(s, lam_lo, lam_hi) == SPRAY)).all()
    # both labels in the set: top-1 follows the base model; an empty set (lam_hi < s < lam_lo) is never sprayed
    assert list(top1[[2, 3, 4]]) == [NO_SPRAY, SPRAY, SPRAY] and top1[6] == NO_SPRAY


def test_crc_threshold_is_the_largest_meeting_its_calibration_bound():
    rng = np.random.default_rng(0)
    tiles = np.repeat([f't{i}' for i in range(15)], 9)
    w = rng.uniform(0, 0.01, len(tiles))
    s = np.clip(w + rng.normal(0, 0.002, len(tiles)), 0, None)
    need = w >= 0.001
    t = crc_threshold(tiles, s, w, need)
    target = CRC_ALPHA - (CRC_B - CRC_ALPHA) / 15
    assert tile_fnr(tiles, w, need, decide_threshold(s, t) == SPRAY).mean() <= target + 1e-12
    above = np.unique(s)[np.unique(s) > t]
    if above.size:  # the next larger threshold sprays fewer cells and breaks the bound
        assert tile_fnr(tiles, w, need, decide_threshold(s, above[0]) == SPRAY).mean() > target
    # a tile without weed to spray has loss 0
    assert tile_fnr(np.array(['a', 'a']), np.array([0.0, 0.0]), np.array([False, False]),
                    np.array([False, False])).iloc[0] == 0.0


def test_softmax_response_is_the_cell_mean_of_the_largest_probability():
    p_crop = np.full((1, 4, 4), 0.2, dtype=np.float16)
    p_weed = np.full((1, 4, 4), 0.1, dtype=np.float16)
    p_weed[0, :2, :2] = 0.5  # cell 0: weed 0.5 is the largest (background 0.3); elsewhere background 0.7
    sr = softmax_response(p_crop, p_weed, 2)
    assert sr[0] == pytest.approx(0.5, abs=1e-3) and np.allclose(sr[1:], 0.7, atol=1e-3) and len(sr) == 4


@pytest.mark.skipif(not HAVE_DATA, reason='dataset zip or stored probability maps not found')
def test_on_the_real_cells(tmp_path):
    df = run(ZIP, tmp_path)
    assert (tmp_path / 'baselines.csv').exists()
    assert len(df) == len(MODELS) * len(TAUS) * len(POLICIES)
    cols = ['n_cells', 'infestation', 'deferred', 'spray_reduction', 'missed_need_rate', 'false_spray_rate']
    for model, folder in MODELS.items():
        saved = pd.read_csv(folder / 'decision_metrics.csv')
        saved = saved[(saved.score == 'argmax') & (saved.cell_size == PRIMARY['cell_size'])
                      & (saved.scope == PRIMARY['scope']) & (saved.calibration == CAL_TEST_2FOLD)]
        mine = df[df.model == model]
        for tau in TAUS:
            for p in BASE:
                r = mine[np.isclose(mine.tau, tau) & (mine.policy == p)].iloc[0]
                ref = saved[np.isclose(saved.tau, tau) & (saved.policy == p)].iloc[0]
                for c in cols:
                    assert r[c] == pytest.approx(ref[c], abs=1e-12, nan_ok=True), (model, tau, p, c)
            g = mine[np.isclose(mine.tau, tau)].set_index('policy')
            # Weed singleton sprays exactly the SPRAY cells of the three-level rule and defers nothing
            assert g.loc['weed_singleton', 'n_false_spray'] == g.loc['conformal_3way', 'n_false_spray']
            assert g.loc['weed_singleton', 'n_deferred'] == g.loc['weed_top1', 'n_deferred'] == 0
            assert g.loc['crc_fnr', 'n_deferred'] == 0
            # the Melki rules spray no more than Weed in set
            for p in ('weed_top1', 'weed_singleton'):
                assert g.loc[p, 'n_false_spray'] <= g.loc['conformal_miss_only', 'n_false_spray']
                assert g.loc[p, 'n_missed'] >= g.loc['conformal_miss_only', 'n_missed']
