"""Progress demo (demo/): its recomputed decisions must equal the saved results, and every page must run.
Needs the dataset zip and the unpacked Colab results (probs_*.npz, xai_maps.npz are not in git); skipped otherwise.
The page test drives the real Streamlit app headless (about 30 s, longer on the very first run), so it runs only with
WEEDS_SLOW_TESTS=1."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('streamlit')
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / 'demo'))
import core as C  # noqa: E402

HAVE_RESULTS = C.ZIP.exists() and C.MAIN_MODEL in C.available_models()
needs_results = pytest.mark.skipif(not HAVE_RESULTS, reason='dataset zip or saved probability maps not found')


def test_numbers_round_halves_up():
    """Shares of 40 000 pixels whose percentage ends in 5 (0,145 %, 0,405 %, 0,075 %, 0,195 %) sit just below the half
    as binary floats, and Python's own formatting rounded them down; the demo, like the figures, rounds halves up."""
    import figures as F
    import ui as U
    assert (f'{100 * (58 / 40000):.2f}', f'{100 * (78 / 40000):.2f}', f'{2.25:.1f}') == ('0.14', '0.19', '2.2')
    assert U.pct(58 / 40000, 2) == '0,15%' and U.pct(162 / 40000, 2) == '0,41%' and U.pct(78 / 40000, 2) == '0,20%'
    assert F.pct(30 / 40000, 2) == '0,08%' and U.num(2.25, 1) == '2,3' and C.CF.cm2(2.25) == '2,3'
    assert U.num(40000) == '40 000' and U.pct(0.1620370370370371) == '16,2%' and U.num(float('nan')) == '–'


def tables(key, cell):
    ids = C.dataset_ids()
    out = {}
    for split in ('val', 'test'):
        tiles, p_crop, p_weed = C.load_probs(key, split)
        C.check_order(tiles, ids[split])
        out[split] = C.cell_table(tiles, C.to_3class(C.read_masks(tiles)), p_crop, p_weed, cell)
    return out, C.locations(ids['test'])[1]


@needs_results
@pytest.mark.parametrize('cell, tau, scope, calibration', [
    (200, C.PRIMARY['tau'], 'pre-herbicide pooled', C.CAL_TEST_2FOLD),   # the primary setting
    (200, C.ANY_WEED, 'pre-herbicide pooled', C.CAL_TEST_2FOLD),  # "spray any weed": a cell needs it when w > 0
    (100, 0.005, 'pre-herbicide pooled', C.CAL_TEST_2FOLD),
    (200, 0.02, '2023-05-30', C.CAL_TEST_2FOLD),
    (200, 0.01, 'pre-herbicide pooled', C.CAL_VAL),
])
def test_decisions_equal_saved_results(cell, tau, scope, calibration):
    t, fold_of = tables(C.MAIN_MODEL, cell)
    cells, metrics, parts = C.decide(t['test'], t['val'], fold_of, tau, C.ALPHA, C.BETA, C.SCOPES[scope], calibration)
    diff = C.saved_difference(metrics, C.saved_metrics(C.MAIN_MODEL), cell, tau, C.ALPHA, C.BETA, scope, calibration)
    assert diff is not None and diff < 1e-9
    m = metrics.set_index('policy')
    for name in C.POLICIES:  # the counts the pages show agree with the rates of decision_metrics.csv
        r = m.loc[name]
        assert r['n_deferred'] == round(r['deferred'] * r['n_cells'])
        if r['n_need']:
            assert r['n_missed'] == round(r['missed_need_rate'] * r['n_need'])
        if r['n_cells'] > r['n_need']:
            assert r['n_false_spray'] == round(r['false_spray_rate'] * (r['n_cells'] - r['n_need']))
    assert len(parts) == (2 if calibration == C.CAL_TEST_2FOLD else 1)
    # the truth src.weeds.decision uses; w >= tau would make every cell need spraying at tau = ANY_WEED
    assert set(cells['need']) <= {True, False} and (cells['need'] == C.needs_spray(cells['w'], tau)).all()


@needs_results
def test_every_tau_of_the_slider_counts_and_decides_as_shown():
    """Main model, every tau of the decision page's slider, both cell sizes of the saved results and both
    calibrations: the truth is needs_spray, every count agrees with its rate, every conformal decision follows the two
    thresholds the page shows (the larger bounds SPRAY, the smaller NO_SPRAY) and the plug-in rule is the page's."""
    from src.weeds.decision import TIE
    taus = sorted(set(C.TAUS) | {0.002, 0.015, 0.03, 0.05})  # views/decision.py
    for cell in (100, 200):
        t, fold_of = tables(C.MAIN_MODEL, cell)
        for tau in taus:
            for cal in (C.CAL_TEST_2FOLD, C.CAL_VAL):
                cells, metrics, _ = C.decide(t['test'], t['val'], fold_of, tau, C.ALPHA, C.BETA,
                                             C.SCOPES[C.PRIMARY['scope']], cal)
                need = C.needs_spray(cells['w'], tau)
                assert (cells['need'] == need).all(), (cell, tau, cal)
                m = metrics.set_index('policy')
                for name in C.POLICIES:
                    d, r = cells[name].to_numpy(), m.loc[name]
                    assert r['n_need'] == need.sum() and r['n_missed'] == ((d == C.NO_SPRAY) & need).sum()
                    assert r['n_false_spray'] == ((d == C.SPRAY) & ~need).sum()
                    assert math.isclose(r['missed_need_rate'], r['n_missed'] / r['n_need'], abs_tol=1e-12)
                    if r['n_cells'] > r['n_need']:
                        assert math.isclose(r['false_spray_rate'], r['n_false_spray'] / (r['n_cells'] - r['n_need']),
                                            abs_tol=1e-12)
                s, d = cells['s'].to_numpy(), cells['conformal_3way'].to_numpy()
                sp_thr = np.maximum(cells['lam_lo'], cells['lam_hi']).to_numpy()
                no_thr = np.minimum(cells['lam_lo'], cells['lam_hi']).to_numpy()
                assert (s[d == C.SPRAY] >= sp_thr[d == C.SPRAY] - TIE).all(), (cell, tau, cal)
                assert (s[d == C.NO_SPRAY] <= no_thr[d == C.NO_SPRAY] + TIE).all(), (cell, tau, cal)
                plug = np.where(s > 0 if tau == C.ANY_WEED else s >= tau - TIE, C.SPRAY, C.NO_SPRAY)
                assert (cells['plug_in'].to_numpy() == plug).all(), (cell, tau, cal)


@needs_results
def test_explanation_sentences_agree_with_the_data():
    """Every cell of the explanation page: each statement of its sentences holds on the data it was made from."""
    cells, steps = C.explanation_cells()
    for _, c in cells.iterrows():
        st = steps[(steps['tile'] == c['tile']) & (steps['cell'] == c['cell'])].sort_values('k')
        why, what, tail = C.CF.text_lines(None, c, st, c['add_to_spray_cm2'])
        s, (no_thr, sp_thr) = c['s_model'] * C.cell_cm2(200), C.CF.thresholds_cm2(c)
        dm = st['decision_model'].to_numpy()
        if c['decision_rescored'] == C.SPRAY:
            assert s >= sp_thr - 1e-6 and 'từ ngưỡng phun' in why
            k = int(np.argmax(dm != C.SPRAY))
            assert f'bỏ {C.CF.patch_words(k)} (' in what
            assert (dm[k] == C.NO_SPRAY) == ('chuyển thẳng sang KHÔNG PHUN' in what)
        else:
            assert no_thr < s < sp_thr and 'nằm giữa' in why
            if (dm == C.NO_SPRAY).any():
                assert f'bỏ {C.CF.patch_words(int(np.argmax(dm == C.NO_SPRAY)))} (' in what
            assert abs(s + c['add_to_spray_cm2'] - sp_thr) < 0.13  # 2 px: the stored map and the Colab rescore
        assert bool(C.needs_spray(c['w'], C.PRIMARY['tau'])) == ('ô thực sự cần phun' in tail)
    for _, r in C.no_spray_cells().iterrows():  # the page's own sentences for NO_SPRAY cells
        no_thr, sp_thr = C.CF.thresholds_cm2(r)
        assert r['s'] * C.cell_cm2(200) < no_thr                     # "dưới ngưỡng không phun"
        assert math.isclose(r['s'] * C.cell_cm2(200) + r['add_to_spray_cm2'], sp_thr, abs_tol=1e-6)


@needs_results
def test_primary_decisions_equal_the_explained_ones():
    """The cells the explanation pages describe (results/weeds_xai/decisions.csv) are the primary decisions."""
    t, fold_of = tables(C.MAIN_MODEL, C.PRIMARY['cell_size'])
    s = C.PRIMARY_SETTING
    cells = C.decide(t['test'], t['val'], fold_of, s['tau'], s['alpha'], s['beta'], C.SCOPES[s['scope']],
                     s['calibration'])[0]
    saved = pd.read_csv(C.RESULTS / 'weeds_xai/decisions.csv')
    merged = cells.merge(saved, on=['tile', 'cell'], suffixes=('', '_saved'))
    assert len(merged) == len(cells) == len(saved)
    assert (merged['conformal_3way'] == merged['decision']).all()
    assert np.allclose(merged['lam_lo'], merged['lam_lo_saved']) and np.allclose(merged['lam_hi'], merged['lam_hi_saved'])


@needs_results
def test_go_no_go_is_what_the_xai_notebook_checks_against():
    """colab_weeds_xai.ipynb embeds the main model's go_no_go.json and checks its own decisions against it
    (src.weeds.explain.decision_check): from the saved maps, the primary decisions must give it back exactly. On
    14/11/2026 the thresholds in that file were text, and the notebook stopped with a numpy error."""
    from src.weeds.analyze import primary_decisions
    from src.weeds.explain import decision_check
    t, fold_of = tables(C.MAIN_MODEL, C.PRIMARY['cell_size'])
    rep = C.read_json(C.model_dir(C.MAIN_MODEL) / 'go_no_go.json')
    assert rep['info']['primary_setting'] == C.PRIMARY
    assert all(isinstance(v, float) for k in ('lam_lo', 'lam_hi') for v in rep['info'][k])
    assert decision_check(primary_decisions(t['test'], fold_of), rep)['max_abs_diff'] < 1e-12


@needs_results
def test_authors_models_show_the_reported_miou():
    """Every table shows the authors' models with the float32 mIoU of authors_vs_paper.json (the report's numbers)."""
    paper = C.authors_vs_paper().set_index('model')
    for key in ('authors_msi', 'authors_rgb'):
        name = C.MODELS[key]['dir'].split('/')[-1]
        assert C.test_iou(key)['miou'] == paper.loc[name, 'ours']
    seg = C.segmentation_table().set_index('key')
    assert seg.loc['authors_rgb', 'miou'] == paper.loc['dlv3p_rgb_3', 'ours']


def test_saved_difference_is_none_off_the_saved_grid():
    saved = pd.DataFrame([{'cell_size': 200, 'scope': 'x', 'calibration': 'c', 'policy': p, 'tau': 0.01,
                           **{k: 0.5 for k in C.METRICS}} for p in C.POLICIES])
    metrics = saved.drop(columns=['cell_size', 'scope', 'calibration'])
    assert C.saved_difference(metrics, saved, 200, 0.01, C.ALPHA, C.BETA, 'x', 'c') == 0.0
    assert C.saved_difference(metrics, saved, 200, 0.015, C.ALPHA, C.BETA, 'x', 'c') is None   # tau not saved
    assert C.saved_difference(metrics, saved, 200, 0.01, 0.05, C.BETA, 'x', 'c') is None        # alpha not saved
    assert C.saved_difference(metrics, None, 200, 0.01, C.ALPHA, C.BETA, 'x', 'c') is None
    changed = metrics.copy()
    changed.loc[0, 'deferred'] = 0.25
    assert math.isclose(C.saved_difference(changed, saved, 200, 0.01, C.ALPHA, C.BETA, 'x', 'c'), 0.25)


def test_in_cell_share_and_within_tile_correlation():
    m = np.zeros((2, 150, 150), dtype=np.float32)
    m[0, 50:100, 50:100] = 1          # all inside cell 4 (the centre)
    m[1] = 1                          # spread evenly over the tile
    share = C.in_cell_share(m, np.array([4, 4]))
    assert share[0] == 1 and math.isclose(share[1], 1 / 9)
    rng = np.random.default_rng(0)
    same = np.repeat(rng.random((1, 150, 150)), 3, axis=0)
    corr = C.within_tile_correlation(np.concatenate([same, rng.random((3, 150, 150))]),
                                     np.array(['a'] * 3 + ['b'] * 3))
    assert math.isclose(corr['a'], 1) and abs(corr['b']) < 0.05


@needs_results
def test_every_page_runs(tmp_path, monkeypatch):
    if os.environ.get('WEEDS_SLOW_TESTS') != '1':
        pytest.skip('drives the Streamlit app: set WEEDS_SLOW_TESTS=1')
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT_DIR / 'demo/app.py'), default_timeout=300)
    pages = ['overview', 'dataset', 'segmentation', 'decision', 'explanation', 'faithfulness']
    ckpts = C.IMAGES / 'ckpts'
    if (ckpts / 'dlv3p_msi_3.pth').exists() or (ckpts / 'ckpts.zip').exists():  # these pages run the model
        import store  # its real database is left alone; what these pages do is in test_demo_system.py
        monkeypatch.setattr(store, 'FOLDER', tmp_path)
        pages[:0] = ['pipeline', 'flight', 'review', 'settings']  # the model runs only when a button is pressed
    for page in pages:
        at.switch_page(f'views/{page}.py')
        at.run()
        assert not at.exception, (page, [e.message for e in at.exception])
        assert not at.error, (page, [e.value for e in at.error])
    at.switch_page('views/decision.py')
    at.session_state['dec_tau'] = 0.015          # a setting that is not saved: the page must say so
    at.run()
    assert not at.exception and any('Đang khám phá' in w.value for w in at.warning)
    at.session_state['dec_tau'] = C.ANY_WEED     # "spray any weed": a reported level; the plug-in rule in words
    at.run()
    assert not at.exception and not at.error
    assert any('Phun khi mô hình thấy cỏ trong ô' in df.value.to_string() for df in at.dataframe)
    # the explanation of a SPRAY cell that no removal takes to NO_SPRAY (the model never gives it)
    cc = pd.read_csv(C.RESULTS / 'weeds_cfcheck/cfcheck_cells.csv')
    never = cc[(cc['decision_rescored'] == C.SPRAY) & cc['k_no_spray_model'].isna()]
    if len(never):
        at.switch_page('views/explanation.py')
        at.run()
        next(b for b in at.button_group if b.label == 'Chọn ô').set_value('pick').run()
        pool = cc[cc['decision_rescored'] == C.SPRAY].sort_values(['date', 'tile', 'cell']).reset_index(drop=True)
        j = int(pool.index[(pool['tile'] == never.iloc[0]['tile']) & (pool['cell'] == never.iloc[0]['cell'])][0])
        next(s for s in at.selectbox if s.label.startswith('Ô (')).set_value(j).run()
        assert not at.exception and not at.error, ([e.message for e in at.exception], [e.value for e in at.error])
        assert any('bỏ hết các vùng của ô vẫn chưa thành KHÔNG PHUN' in m.value for m in at.markdown)
