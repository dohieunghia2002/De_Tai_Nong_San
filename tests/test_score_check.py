"""Cell score on development and evaluation cells (src.weeds.score_check): the floor by hand, and on the real cells
the current score must give the stored decision_metrics.csv of every model, the former score the results committed
with it (git a18280d, computed by the code of that time)."""
import io
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.weeds.analyze import CAL_TEST_2FOLD, PRIMARY, TAUS, per_fold
from src.weeds.decision import cell_table
from src.weeds.score_check import MODELS, SCORES, SPLITS, decision_rows, mean_weed, run, weed_floor

ZIP = Path(os.environ.get('WEEDSGALORE_ZIP', 'data/weedsgalore/weedsgalore-dataset.zip'))
HAVE_DATA = ZIP.exists() and all((d / f'probs_{s}.npz').exists() for d in MODELS.values() for s in SPLITS)
COLS = ['n_cells', 'infestation', 'deferred', 'spray_reduction', 'missed_need_rate', 'false_spray_rate']


def test_floor_is_the_mean_without_the_predicted_weed_pixels():
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1, 1, 1], size=(2, 4, 4)).astype(np.float16)  # (background, crop, weed) per pixel
    p_crop, p_weed = p[..., 1], p[..., 2]
    weed = (p_weed.astype(np.float32) > p_crop.astype(np.float32)) & (
        p_weed.astype(np.float32) > 1 - p_crop.astype(np.float32) - p_weed.astype(np.float32))
    mean, floor = mean_weed(p_weed, 2), weed_floor(p_crop, p_weed, 2)
    in_weed = np.where(weed, p_weed.astype(np.float64), 0).reshape(2, 2, 2, 2, 2).mean(axis=(2, 4)).ravel()
    assert np.allclose(mean, floor + in_weed) and (floor <= mean + 1e-12).all()
    # the score of cell_table counts the same weed pixels
    c = cell_table(np.array(['2023-05-25_0001', '2023-05-25_0002']), np.zeros((2, 4, 4), int), p_crop, p_weed, 2)
    assert np.allclose(c['s'], weed.reshape(2, 2, 2, 2, 2).mean(axis=(2, 4)).ravel())
    # no pixel predicted as weed: the floor is the whole mean
    none = np.zeros_like(p_weed) + np.float16(0.2)
    assert np.allclose(weed_floor(none + np.float16(0.3), none, 2), mean_weed(none, 2))


def test_decision_rows_count_each_cell_once():
    rng = np.random.default_rng(1)
    n = 120
    c = pd.DataFrame({'w': rng.uniform(0, 0.004, n), 'crop': rng.uniform(0, 0.1, n), 's': rng.uniform(0, 0.004, n),
                      's_mean': rng.uniform(0, 0.004, n), 'fold': np.arange(n) % 2})
    for score in SCORES:
        for r in decision_rows(c, score, taus=(0.001,)):
            assert r['n_need'] + r['n_no_need'] == n and r['n_cells'] == n
            assert r['n_missed'] <= r['n_need'] and r['n_false_spray'] <= r['n_no_need']
            assert r['deferred'] == pytest.approx(r['n_deferred'] / n)


def former_results(model):
    """decision_metrics.csv of an author's model as committed with the former score (git a18280d), or None."""
    try:
        out = subprocess.run(['git', 'show', f'a18280d:results/weeds_authors/{model}/decision_metrics.csv'],
                             capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return pd.read_csv(io.BytesIO(out.stdout))


@pytest.mark.skipif(not HAVE_DATA, reason='dataset zip or stored probability maps not found')
def test_on_the_real_cells(tmp_path):
    df, wf = run(ZIP, tmp_path)
    assert (tmp_path / 'decisions_by_score.csv').exists() and (tmp_path / 'weed_free_cells.csv').exists()
    assert len(df) == len(MODELS) * len(SPLITS) * len(SCORES) * len(TAUS) * 5
    key = {k: PRIMARY[k] for k in ('cell_size', 'scope')}
    # the current score on the test cells: the stored results of every model, row by row
    for model, folder in MODELS.items():
        saved = pd.read_csv(folder / 'decision_metrics.csv')
        saved = saved[(saved.score == 'argmax') & (saved.cell_size == key['cell_size']) & (saved.scope == key['scope'])
                      & (saved.calibration == CAL_TEST_2FOLD)]
        mine = df[(df.model == model) & (df.split == 'test') & (df.score == 'argmax')]
        assert len(mine) == len(saved) == len(TAUS) * 5, model
        for _, r in mine.iterrows():
            ref = saved[np.isclose(saved.tau, r.tau) & (saved.policy == r.policy)].iloc[0]
            for c in COLS:
                assert r[c] == pytest.approx(ref[c], abs=1e-12, nan_ok=True), (model, r.tau, r.policy, c)
            assert np.allclose(per_fold(ref.lam_lo), r.lam_lo) and np.allclose(per_fold(ref.lam_hi), r.lam_hi)
    # the former score on the test cells: the results committed with it, wherever both have the setting
    for model in ('dlv3p_msi_3', 'dlv3p_rgb_3'):
        old = former_results(model)
        if old is None:
            pytest.skip('git a18280d not available')
        old = old[(old.cell_size == key['cell_size']) & (old.scope == key['scope'])
                  & (old.calibration == CAL_TEST_2FOLD)]
        mine = df[(df.model == model) & (df.split == 'test') & (df.score == 'mean P(weed)')]
        compared = 0
        for _, ref in old.iterrows():
            m = mine[np.isclose(mine.tau, ref.tau) & (mine.policy == ref.policy)]
            if m.empty:
                continue
            for c in COLS:
                assert m.iloc[0][c] == pytest.approx(ref[c], abs=1e-12, nan_ok=True), (model, ref.tau, ref.policy, c)
            compared += 1
        assert compared >= 15, (model, compared)
    # the floor: every weed-free cell of the pre-herbicide flights, both splits; the floor never exceeds the mean
    assert set(wf.split) == set(SPLITS) and (wf.floor_cm2 <= wf.mean_p_weed_cm2 + 1e-9).all()
    assert len(wf[(wf.model == 'dlv3p_msi_3') & (wf.split == 'val')]) == 16
    assert len(wf[(wf.model == 'dlv3p_msi_3') & (wf.split == 'test')]) == 7
