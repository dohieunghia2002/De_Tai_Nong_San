"""Rules of the paper figures (scripts/make_paper_figures.py): the dot layouts, the decision zones of the conformal
figure, the patch sums and tile of the xai figure, the model list of the sensitivity figure, and the number text.
Synthetic inputs: they test the rules, never results."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('PIL')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import make_paper_figures as F  # noqa: E402
from src.weeds.decision import DEFER, NO_SPRAY, SPRAY  # noqa: E402


def test_stack_levels_never_overlap_and_use_the_lowest_free_level():
    rng = np.random.default_rng(0)
    x = np.sort(np.round(rng.uniform(0, 3, 60) / 0.0625) * 0.0625)  # whole pixels, many ties as in real scores
    width = 0.1
    lev = F.stack_levels(x, width)
    for a, b in itertools.combinations(range(len(x)), 2):
        if lev[a] == lev[b]:
            assert abs(x[a] - x[b]) >= width - 1e-12
    for i, li in enumerate(lev):  # a dot is above level k only because level k was taken near it
        for k in range(li):
            assert any(lev[j] == k and x[i] - x[j] < width - 1e-12 for j in range(i))
    assert F.stack_levels([0, 0, 0, 0.5], 0.1) == [0, 1, 2, 0]


def test_swarm_keeps_dots_apart():
    y = np.array([10, 10, 10, 10.02, 30, 9.99, 50, 10])
    d = 0.5
    off = F.swarm(y, d)
    for a, b in itertools.combinations(range(len(y)), 2):
        assert (off[a] - off[b]) ** 2 + (y[a] - y[b]) ** 2 >= d * d - 1e-9
    assert off[np.argmin(y)] == 0 and off[4] == 0 and off[6] == 0  # lone dots stay on the centre line


@pytest.mark.parametrize('lo, hi, want', [
    (3.4375, 2.125, [(0.0, 2.125, NO_SPRAY), (2.125, 3.4375, DEFER), (3.4375, 8.0, SPRAY)]),  # crossed thresholds
    (0.0, 4.0625, [(0.0, 4.0625, DEFER), (4.0625, 8.0, SPRAY)]),                             # "need" never ruled out
    (2.0, 3.0, [(0.0, 2.0, NO_SPRAY), (2.0, 3.0, DEFER), (3.0, 8.0, SPRAY)]),
    (2.0, np.inf, [(0.0, 2.0, NO_SPRAY), (2.0, 8.0, DEFER)]),                                # too few no-need cells
    (-np.inf, 9.0, [(0.0, 8.0, DEFER)]),
])
def test_zones_follow_the_three_level_rule(lo, hi, want):
    assert F.zones(lo, hi, 8.0) == want


def test_patch_sums_match_the_deletion_ranking():
    m = np.arange(150 * 150, dtype=np.float32).reshape(150, 150)
    s = F.patch_sums(m)
    assert s.shape == (30, 30)  # 5 cm patches of a 1.5 m tile
    assert np.isclose(s.sum(), m.astype(np.float64).sum())
    assert s[1, 2] == m[5:10, 10:15].astype(np.float64).sum()


def test_pick_tile_is_the_lower_median():
    corr = pd.Series({'a': 0.9, 'b': 0.5, 'c': 0.99, 'd': 0.7})
    assert F.pick_tile(corr) == 'd'
    many = pd.Series({f't{i:02d}': v for i, v in enumerate(np.linspace(0.8, 1.0, 24))})
    assert F.pick_tile(many) == 't11'  # 12th of 24


def test_model_dirs_drop_a_last_epoch_that_is_the_best_one(tmp_path, monkeypatch):
    def seg(d, epoch):
        d.mkdir(parents=True, exist_ok=True)
        (d / 'segmentation_metrics.json').write_text(json.dumps({'model': {'epoch': epoch}}))
    seg(tmp_path / 'weeds_runs/run_a', 99)
    seg(tmp_path / 'weeds_runs/run_a/last', 99)   # stopped at its best epoch: one model
    seg(tmp_path / 'weeds_runs/run_b', 71)
    seg(tmp_path / 'weeds_runs/run_b/last', 101)  # two models
    monkeypatch.setattr(F, 'RESULTS', tmp_path)
    monkeypatch.setattr(F, 'AUTHORS', {'msi': tmp_path / 'm', 'rgb': tmp_path / 'r'})
    keys = list(F.model_dirs())
    # run 2 (weeds_pilot_b8) is not a model of the paper any more: es_seed0, a run of weeds_runs, replaced it
    assert keys == ['msi', 'rgb', 'b2', 'run_a (best val)', 'run_b (best val)', 'run_b (last epoch)']


def test_model_dirs_of_the_paper_are_the_15_models():
    keys = list(F.model_dirs())
    assert len(keys) == 15 and 'b8' not in keys and 'es_seed0 (best val)' in keys and 'es_seed0 (last epoch)' in keys


@pytest.fixture
def agg():
    import matplotlib
    matplotlib.use('Agg')


def conformal_panel(lo, hi, need, no, k_lo, k_hi):
    need = np.sort(np.asarray(need, dtype=float))
    return {'need': need, 'no': np.sort(np.asarray(no, dtype=float)), 'lo': lo, 'hi': hi, 'k_lo': k_lo, 'k_hi': k_hi,
            'n_ev': 10, 'need_ev': 8, 'count': {SPRAY: 6, DEFER: 2, NO_SPRAY: 2}, 'miss': 1, 'fixed_miss': 2,
            'zeros': int((need == 0).sum())}


def test_conformal_figure_draws_and_refuses_cells_off_its_axis(tmp_path, agg):
    need, no = [0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0, 9.0, 20.0], [0.0, 0.0, 0.2, 1.0, 2.0]
    data = {'msi': conformal_panel(1.0, 2.0, need, no, 2, 5),            # lo = 2nd need score, hi = 5th no-need score
            'rgb': conformal_panel(0.0, 2.0, [0.0, 0.0, 0.0] + need, no, 2, 5)}
    F.draw_conformal(data, tmp_path / 'ok.png')
    assert (tmp_path / 'ok.png').stat().st_size > 0
    data['msi'] = conformal_panel(1.0, 9.5, need, no + [9.5], 2, 6)       # a no-need cell beyond the 8 cm2 axis
    with pytest.raises(ValueError, match='widen the axis'):
        F.draw_conformal(data, tmp_path / 'off.png')


def test_above_limit_counts_a_case_only_beyond_ten_percent():
    assert F.above_limit(0.1, 0.0) == (0.1, False)                 # at the limit: within it
    assert F.above_limit(0.0, 21 / 209)[1]                         # 10.05 %: above (as Table 4 marks it)
    assert F.above_limit(0.05, float('nan')) == (0.05, False)      # no cell free of the need to spray
    assert F.above_limit(19 / 194, 1 / 22) == (19 / 194, False)    # the larger rate decides


def test_sensitivity_figure_counts_the_cases_above_the_limit(tmp_path, agg):
    rows = [{'model': m, 'tau': t, 'policy': p, 'miss': e, 'false_spray': 0.0, 'deferred': 0.4 if t == 0 else 0.1,
             **dict(zip(('err', 'over'), F.above_limit(e, 0.0)))}
            for m in ('a', 'b') for t in F.TAUS for p in F.POLICY
            for e in [0.2 if (m, p) == ('a', 'plug_in') else F.ALPHA]]      # exactly at the limit is not above it
    over = F.draw_sensitivity(pd.DataFrame(rows), tmp_path / 's.png')
    assert over == {'plug_in': len(F.TAUS), 'conformal_3way': 0}


def test_number_text_in_both_languages(monkeypatch):
    monkeypatch.setattr(F, 'LANG', 'vi')
    assert F.num(2.125, 2) == '2,13' and F.pct_text(0.31) == '0,31' and F.pct_text(1.0) == '1'
    assert F.pct_text(0.1) == '0,1' and F.tau_label(0.0006) == '0,06%' and F.tau_label(0.0).startswith('0\n')
    monkeypatch.setattr(F, 'LANG', 'en')
    assert F.num(2.125, 2) == '2.13' and F.pct_text(3.4375) == '3.44' and F.pct_text(0.0) == '0'
    assert [F.ordinal_en(k) for k in (1, 2, 3, 9, 11, 12, 13, 21, 22)] == \
        ['1st', '2nd', '3rd', '9th', '11th', '12th', '13th', '21st', '22nd']


def test_out_path_takes_the_format(monkeypatch):
    monkeypatch.setattr(F, 'LANG', 'en')
    assert F.out_path('d', 'sensitivity', 'pdf').name == 'do_nhay_tau_en.pdf'
    assert F.out_path('d', 'sensitivity').name == 'do_nhay_tau_en.png'  # png unless asked: the 29/11 files
    assert F.LNCS_WIDTH_IN == pytest.approx(12.2 / 2.54) and not F.LNCS
