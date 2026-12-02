"""Uncertainty baseline (src.weeds.uncertainty): hand-computed cases, and on the real test cells the fixed-threshold
and three-level rows must equal the stored decision_metrics.csv of the authors' models."""
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.weeds.analyze import CAL_TEST_2FOLD, PRIMARY, TAUS
from src.weeds.decision import DEFER, NO_SPRAY, SPRAY, cell_table, predicted_weed
from src.weeds.uncertainty import (AGGREGATORS, LOG3, aggregate, aggregator_rows, cell_mean, cell_scores,
                                   defer_most_uncertain, margin_uncertainty, pixel_entropy, predicted_class, run,
                                   selective_rows, window_max_mean)

ZIP = Path(os.environ.get('WEEDSGALORE_ZIP', 'data/weedsgalore/weedsgalore-dataset.zip'))
AUTHORS = Path('results/weeds_authors')


def test_pixel_entropy():
    pc = np.array([0.0, 0.0, 1 / 3, 0.5])
    pw = np.array([1.0, 0.0, 1 / 3, 0.5])
    h = pixel_entropy(pc, pw)
    assert h[0] == 0.0 and h[1] == 0.0                     # certain weed; certain background (crop = weed = 0)
    assert h[2] == pytest.approx(math.log(3), abs=1e-3)    # uniform over three classes (float16 rounding of 1/3)
    assert h[3] == pytest.approx(math.log(2), abs=1e-9)    # half crop, half weed, no background


def test_cell_mean_follows_cell_table_order():
    a = np.arange(16, dtype=float).reshape(1, 4, 4)
    y = np.zeros((1, 4, 4), np.uint8)
    t = cell_table(np.array(['2023-05-30_0001']), y, np.zeros(a.shape, np.float32), np.zeros(a.shape, np.float32), 2)
    assert len(t) == 4
    assert cell_mean(a, 2).tolist() == [2.5, 4.5, 10.5, 12.5]  # row-major cells, as cell_table


def test_defer_most_uncertain():
    d = np.array([SPRAY, NO_SPRAY, SPRAY, NO_SPRAY])
    u = np.array([0.1, 0.5, 0.5, 0.0])
    assert defer_most_uncertain(d, u, 0).tolist() == d.tolist()
    assert defer_most_uncertain(d, u, 1).tolist() == [SPRAY, DEFER, SPRAY, NO_SPRAY]  # tie: the earlier cell
    assert defer_most_uncertain(d, u, 2).tolist() == [SPRAY, DEFER, DEFER, NO_SPRAY]
    assert d.tolist() == [SPRAY, NO_SPRAY, SPRAY, NO_SPRAY]                            # input left unchanged


def test_selective_rows_match_the_deferral_budget():
    rng = np.random.default_rng(0)
    n = 200
    w = rng.uniform(0, 0.004, n)
    cells = pd.DataFrame({'w': w, 's': np.clip(w + rng.normal(0, 0.0008, n), 0, None), 'crop': np.zeros(n)})
    fold = np.arange(n) % 2
    u = rng.uniform(size=n)
    rows = {r['policy']: r for r in selective_rows(cells, u, fold, 0.001)}
    budget = rows['plug_in']['n_defer_budget']
    assert budget > 0
    assert rows['entropy_defer']['n_deferred'] == rows['margin_defer']['n_deferred'] == budget
    assert rows['conformal_3way']['n_deferred'] == budget
    assert rows['plug_in']['n_deferred'] == 0
    # deferring only removes decisions of the fixed threshold: misses and false sprays cannot grow
    for p in ('entropy_defer', 'margin_defer'):
        assert rows[p]['n_missed'] <= rows['plug_in']['n_missed']
        assert rows[p]['n_false_spray'] <= rows['plug_in']['n_false_spray']


def test_margin_defers_the_scores_closest_to_tau():
    s = np.array([0.0, 0.004, 0.0009, 0.0013, 0.0, 0.004, 0.0002, 0.0011])
    d = defer_most_uncertain(np.full(8, SPRAY), margin_uncertainty(s, 0.001), 3)
    # |s - tau|: 0.0009 and 0.0011 are 0.0001 away, 0.0013 is 0.0003 away, 0.0002 is 0.0008 away
    assert np.flatnonzero(d == DEFER).tolist() == [2, 3, 7]


def test_aggregators_by_hand():
    u = np.array([[0.0, 0.2, 0.4, 0.6],
                  [0.1, 0.3, 0.5, 0.7],
                  [0.0, 0.0, 0.8, 0.9],
                  [0.0, 0.0, 0.0, 1.0]])
    k = np.array([[0, 0, 1, 1],
                  [0, 0, 1, 1],
                  [0, 0, 2, 2],
                  [0, 0, 0, 2]])
    assert aggregate(u, k, 'avg') == pytest.approx(u.mean())
    assert aggregate(u, k, 'plm2') == pytest.approx(0.725)       # rows 1-2, columns 2-3: (0.5 + 0.7 + 0.8 + 0.9) / 4
    assert aggregate(u, k, 'aqa0.75') == pytest.approx(0.85)     # top 4 of 16: 1.0, 0.9, 0.8, 0.7
    assert aggregate(u, k, 'ata0.5') == pytest.approx(0.8)       # 0.6 ... 1.0; 0.5 is not above 0.5
    assert aggregate(u, k, 'ica') == pytest.approx(0.7)          # the 7 crop and weed pixels
    assert aggregate(u, k, 'bca') == pytest.approx(0.725)        # crop mean 0.55, weed mean 0.9
    assert aggregate(u, k, 'qfr') == pytest.approx(0.7)          # top 7 values (here the crop and weed pixels)
    # QFR takes the top values whatever their class; class averages and ATA fall back to 0
    small, one_crop = np.array([[0.9, 0.1], [0.2, 0.3]]), np.array([[0, 1], [0, 0]])
    assert aggregate(small, one_crop, 'qfr') == pytest.approx(0.9) and aggregate(small, one_crop, 'ica') == 0.1
    bare = np.zeros((2, 2), int)
    assert aggregate(small, bare, 'ica') == aggregate(small, bare, 'bca') == aggregate(small, bare, 'qfr') == 0.0
    assert aggregate(small, bare, 'ata0.95') == 0.0
    assert window_max_mean(small, 50) == pytest.approx(small.mean())  # a window larger than the cell: the cell
    with pytest.raises(ValueError):
        aggregate(small, bare, 'median')


def test_predicted_class_is_the_argmax_of_the_decision_layer():
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1, 1, 1], size=(40, 40))
    p[0, :3] = [[0.2, 0.4, 0.4], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]  # ties: crop = weed, background = crop
    pc, pw = p[..., 1], p[..., 2]
    k = predicted_class(pc, pw)
    assert np.array_equal(k == 2, predicted_weed(pc, pw))           # the weed pixels behind the score s
    c16, w16 = pc.astype(np.float16).astype(np.float32), pw.astype(np.float16).astype(np.float32)
    assert np.array_equal(k, np.argmax(np.stack([1 - c16 - w16, c16, w16]), axis=0))  # ties to the earlier class
    assert k[0, :3].tolist() == [1, 0, 1]


def test_cell_scores_follow_cell_table_order():
    u = np.arange(16, dtype=float).reshape(1, 4, 4) / 16
    z = np.zeros(u.shape, np.float32)
    s = cell_scores(z, z, u * LOG3, 2)
    assert list(s.columns) == list(AGGREGATORS)
    assert s['avg'].tolist() == pytest.approx(cell_mean(u, 2).tolist())
    assert (s[['ica', 'bca', 'qfr']] == 0).all().all()                # no crop or weed predicted


def test_aggregator_rows_share_the_budget_and_avg_is_entropy_defer():
    rng = np.random.default_rng(1)
    n = 200
    w = rng.uniform(0, 0.004, n)
    cells = pd.DataFrame({'w': w, 's': np.clip(w + rng.normal(0, 0.0008, n), 0, None), 'crop': np.zeros(n)})
    fold = np.arange(n) % 2
    u = rng.uniform(size=n)
    scores = pd.DataFrame({'avg': u, 'other': rng.uniform(size=n)})
    rows = {r['aggregator']: r for r in aggregator_rows(cells, scores, fold, 0.001)}
    ref = {r['policy']: r for r in selective_rows(cells, u, fold, 0.001)}
    assert rows['avg']['n_defer_budget'] == rows['other']['n_defer_budget'] == ref['plug_in']['n_defer_budget'] > 0
    assert (rows['avg']['n_missed'], rows['avg']['n_false_spray']) == (ref['entropy_defer']['n_missed'],
                                                                      ref['entropy_defer']['n_false_spray'])
    assert (rows['other']['fixed_missed'], rows['other']['three_level_missed']) == (ref['plug_in']['n_missed'],
                                                                                    ref['conformal_3way']['n_missed'])
    for r in rows.values():
        assert r['n_missed'] <= r['fixed_missed'] and r['n_false_spray'] <= r['fixed_false_spray']


@pytest.mark.skipif(not ZIP.exists() or not (AUTHORS / 'dlv3p_msi_3/probs_test.npz').exists(),
                    reason='dataset zip or stored probability maps not found')
def test_aggregators_on_the_real_cells_keep_the_stored_files(tmp_path):
    model = 'dlv3p_msi_3'
    df = run(AUTHORS / model / 'probs_test.npz', ZIP, tmp_path, aggregators=True)
    stored = Path('results/weeds_uncertainty') / model
    for f in ('uncertainty_baseline.csv', 'cell_uncertainty.csv'):  # --aggregators adds files, changes none
        assert (tmp_path / f).read_bytes() == (stored / f).read_bytes(), f
    agg = pd.read_csv(tmp_path / 'uncertainty_aggregators.csv')
    assert set(agg['aggregator']) == set(AGGREGATORS) and len(agg) == len(AGGREGATORS) * len(TAUS)
    for tau in TAUS:
        ref = df[(df.tau == tau) & (df.policy == 'entropy_defer')].iloc[0]
        avg = agg[np.isclose(agg.tau, tau) & (agg.aggregator == 'avg')].iloc[0]
        assert (avg.n_missed, avg.n_false_spray) == (ref.n_missed, ref.n_false_spray), tau
    cells = pd.read_csv(tmp_path / 'cell_aggregators.csv')
    assert len(cells) == 216 and cells[[f'agg_{n}' for n in AGGREGATORS]].ge(0).all().all()


@pytest.mark.skipif(not ZIP.exists() or not (AUTHORS / 'dlv3p_msi_3/probs_test.npz').exists(),
                    reason='dataset zip or stored probability maps not found')
@pytest.mark.parametrize('model', ['dlv3p_msi_3', 'dlv3p_rgb_3'])
def test_fixed_and_three_level_rows_equal_the_stored_results(model, tmp_path):
    df = run(AUTHORS / model / 'probs_test.npz', ZIP, tmp_path)
    saved = pd.read_csv(AUTHORS / model / 'decision_metrics.csv')
    saved = saved[(saved.score == 'argmax') & (saved.cell_size == PRIMARY['cell_size'])
                  & (saved.scope == PRIMARY['scope']) & (saved.calibration == CAL_TEST_2FOLD)]
    cols = ['spray_reduction', 'deferred', 'missed_need_rate', 'false_spray_rate']
    for tau in TAUS:
        for policy in ('plug_in', 'conformal_3way'):
            mine = df[(df.tau == tau) & (df.policy == policy)].iloc[0]
            ref = saved[np.isclose(saved.tau, tau) & (saved.policy == policy)].iloc[0]
            for c in cols:
                assert mine[c] == pytest.approx(ref[c], abs=1e-12), (model, tau, policy, c)
    assert (tmp_path / 'uncertainty_baseline.csv').exists() and (tmp_path / 'cell_uncertainty.csv').exists()
    assert len(pd.read_csv(tmp_path / 'cell_uncertainty.csv')) == 216


@pytest.mark.skipif(not ZIP.exists() or not (AUTHORS / 'dlv3p_msi_3/probs_test.npz').exists(),
                    reason='dataset zip or stored probability maps not found')
def test_given_uncertainty_maps_replace_the_entropy(tmp_path):
    probs = AUTHORS / 'dlv3p_msi_3/probs_test.npz'
    with np.load(probs) as pz:
        np.savez(tmp_path / 'u.npz', ids=pz['ids'], entropy=pixel_entropy(pz['p_crop'], pz['p_weed']),
                 zeros=np.zeros(pz['p_weed'].shape))
    a = run(probs, ZIP, tmp_path / 'a')
    b = run(probs, ZIP, tmp_path / 'b', tmp_path / 'u.npz', 'entropy')
    cols = ['tau', 'policy', 'n_deferred', 'n_missed', 'n_false_spray']
    assert a[cols].equals(b[cols])
    assert b['uncertainty'].iloc[0] == 'entropy (u.npz)' and a['uncertainty'].iloc[0] == 'entropy of the probabilities'
    # a constant map defers by cell order (ties), so it must differ from the entropy ranking somewhere
    c = run(probs, ZIP, tmp_path / 'c', tmp_path / 'u.npz', 'zeros')
    assert not a[cols].equals(c[cols])
