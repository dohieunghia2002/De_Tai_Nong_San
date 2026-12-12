"""Timing of the system's steps (src.weeds.timing), on CPU in seconds. The steps must be those of the demo's pipeline
page (demo/pipeline.py), which scripts/time_pipeline.py times on the laptop, and give the reported decisions from the
saved maps. Every reported figure is checked with a fake clock, and the whole measurement runs with a per-pixel fake
model on a few real tiles. No test looks at real timings."""
import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')

from src.weeds import timing as T  # noqa: E402
from src.weeds.decision import DEFER  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
XAI = ROOT_DIR / 'results/weeds_xai'
ZIP = Path(os.environ.get('WEEDSGALORE_ZIP', ROOT_DIR / 'data/weedsgalore/weedsgalore-dataset.zip'))
MAPS = ROOT_DIR / 'results/weeds_authors/dlv3p_msi_3/probs_test.npz'
needs_zip = pytest.mark.skipif(not ZIP.exists(), reason=f'dataset zip not found: {ZIP}')
needs_maps = pytest.mark.skipif(not (ZIP.exists() and MAPS.exists()), reason='dataset zip or saved maps not found')


class VegetationModel(torch.nn.Module):
    """Weed logit from NIR - R of each pixel alone: vegetation is weed, bare soil (NIR < R) background."""

    def forward(self, x):
        w = 20 * (x[:, 3] - x[:, 0] - 0.1)
        z = torch.zeros_like(w)
        return torch.stack([z + 0.1, z, w], 1)


def test_one_hectare_holds_4444_tiles_and_40000_cells():
    assert T.tiles_per_hectare() == pytest.approx(10_000 / 1.5 ** 2)
    assert T.tiles_per_hectare() * (600 // 200) ** 2 == pytest.approx(40_000)


@needs_maps
def test_steps_are_the_demo_steps_and_give_the_saved_decisions():
    """From the saved Colab map of a tile and the reported thresholds, decide() and explain() give exactly what the
    demo's functions give, and decide() the decisions of results/weeds_xai/decisions.csv."""
    sys.path.insert(0, str(ROOT_DIR / 'demo'))
    import core as C
    import pipeline as PL
    tiles, p_crop, p_weed = C.load_probs(C.MAIN_MODEL, 'test')
    saved = pd.read_csv(XAI / 'decisions.csv')
    checked = 0
    for tile in saved['tile'].unique():
        i = list(tiles).index(tile)
        pc, pw = p_crop[i].astype(np.float32), p_weed[i].astype(np.float32)
        s = saved[saved['tile'] == tile].sort_values('cell')
        lo, hi = float(s['lam_lo'].iloc[0]), float(s['lam_hi'].iloc[0])
        ours = T.decide(tile, pc, pw, lo, hi, PL.CELL)
        demo = PL.decide_tile(pc, pw, None, tile, {'lam_lo': lo, 'lam_hi': hi})
        assert np.array_equal(ours['decision'], s['decision']) and np.array_equal(ours['decision'], demo['decision'])
        assert np.array_equal(ours['s'], demo['s']) and np.allclose(ours['s'], s['s'], atol=1e-12)
        if (s['decision'] == DEFER).any() or checked < 2:  # the explanation of a few tiles, every DEFER tile among them
            pd.testing.assert_frame_equal(T.explain(tile, pc, pw, ours, PL.CELL), PL.explain_estimate(pc, pw, demo))
            checked += 1
    assert checked >= 3
    with zipfile.ZipFile(ZIP) as zf:
        x, _ = T.read_tile(zf, tile)
    p = T.probabilities(VegetationModel(), x[None], torch.device('cpu'), False)[0]
    assert np.array_equal(p, PL.segment(VegetationModel(), x)[0]) and p[2].max() > 0.5 > p[2].min()


def test_every_figure_with_a_known_clock(tmp_path, monkeypatch):
    """No step does real work here: each only advances a fake clock by a known amount for its tile, so every figure of
    the report can be computed by hand. One tile has two DEFER cells, and the last batch of tiles is a partial one."""
    saved = pd.read_csv(XAI / 'decisions.csv')
    tile = saved.loc[saved['decision'] == DEFER, 'tile'].iloc[0]
    saved.loc[saved.index[(saved['tile'] == tile) & (saved['decision'] != DEFER)][0], 'decision'] = DEFER
    saved.to_csv(tmp_path / 'decisions.csv', index=False)
    zipfile.ZipFile(tmp_path / 'empty.zip', 'w').close()
    tiles = list(dict.fromkeys(saved['tile']))
    n_defer = int((saved['decision'] == DEFER).sum())
    defer_tiles = saved[saved['decision'] == DEFER].groupby('tile', sort=False).size()
    assert (len(tiles), len(saved), n_defer, len(defer_tiles)) == (24, 216, 8, 7)
    rng = np.random.default_rng(0)
    cost = {t: dict(zip(T.STEPS, rng.uniform(0.1, 1, len(T.STEPS)))) for t in tiles}
    check_cost = {t: rng.uniform(1, 9) for t in defer_tiles.index}
    clock, last_read, checks = [0.0], [None], []

    def spend(seconds):
        clock[0] += seconds

    def read_tile(zf, tile):
        last_read[0] = tile
        spend(cost[tile]['read'])
        return np.zeros((len(T.BANDS), 2, 2), np.uint16), None

    def probabilities(model, xs, dev, amp):
        spend(cost[last_read[0]]['segment'] if len(xs) == 1 else 0.02 + 0.05 * len(xs))
        return np.zeros((len(xs), 3, 2, 2), np.float32)

    def decide(tile, p_crop, p_weed, lam_lo, lam_hi, cell):
        spend(cost[tile]['decide'])
        table = saved[saved['tile'] == tile].copy()
        assert (lam_lo, lam_hi, cell) == (table['lam_lo'].iloc[0], table['lam_hi'].iloc[0], 200)
        if tile == tiles[5]:  # one cell that differs from the saved decisions
            table.iloc[0, table.columns.get_loc('decision')] = (table['decision'].iloc[0] + 1) % 3
            table.iloc[0, table.columns.get_loc('s')] += 0.25
        return table

    def verify_tile(model, x, base, defer, cell, batch, extra, amp):
        spend(check_cost[last_read[0]] if checks else 1000)  # the first call is the warm-up
        checks.append((last_read[0], len(defer), batch, extra))
        return [], [{'decision_rescored': DEFER}] * len(defer), 3

    monkeypatch.setattr(T, 'time', argparse.Namespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(T, 'explain', lambda tile, *args: spend(cost[tile]['explain']))
    for f in (read_tile, probabilities, decide, verify_tile):
        monkeypatch.setattr(T, f.__name__, f)
    args = argparse.Namespace(zip=tmp_path / 'empty.zip', ckpt=None, decisions=tmp_path / 'decisions.csv',
                              soil=XAI / 'soil_baseline.json', out=tmp_path / 'timing.json', device='cpu', warmup=2,
                              limit_tiles=0, batch=7, repeats=2, check=True, check_cells=0, check_batch=2)
    rep = T.run(args, model=torch.nn.Identity())

    per_ha = 10_000 / 1.5 ** 2 / 60  # minutes per hectare for one second per tile
    measured = [cost[t] for t in tiles[2:]]
    median = {k: np.median([m[k] for m in measured]) for k in T.STEPS}
    median['total'] = np.median([sum(m.values()) for m in measured])
    assert median['total'] != pytest.approx(sum(median[k] for k in T.STEPS))
    r = rep['precision']['float32']
    assert r['median_s_per_tile'] == pytest.approx(median)
    assert r['minutes_per_ha'] == pytest.approx({k: v * per_ha for k, v in median.items()})
    assert r['mean_s_per_tile']['segment'] == pytest.approx(np.mean([m['segment'] for m in measured]))
    assert r['saved_decisions'] == {'cells': 216, 'decisions_differ': 1, 'max_score_diff': pytest.approx(0.25)}
    b, segment = rep['batched'], (24 * 0.05 + 4 * 0.02) / 24  # batches of 7, 7, 7 and 3
    assert b['s_per_tile_each_repeat'] == pytest.approx([segment] * 2)
    assert b['segment_minutes_per_ha'] == pytest.approx(segment * per_ha)
    assert b['pipeline_minutes_per_ha'] == pytest.approx(
        (segment + median['read'] + median['decide'] + median['explain']) * per_ha)
    c, seconds = rep['check'], sum(check_cost.values())
    assert checks[1:] == [(t, n, 2, 0) for t, n in defer_tiles.items()]  # every DEFER tile once, scanned as the demo
    assert c['mean_s_per_defer_cell'] == pytest.approx(seconds / 8)
    assert c['minutes_per_ha'] == pytest.approx(seconds / 8 * 8 / 216 * 40_000 / 60)


@needs_zip
def test_whole_measurement_with_a_fake_model(tmp_path):
    out = tmp_path / 'timing.json'
    args = argparse.Namespace(zip=ZIP, ckpt=None, decisions=XAI / 'decisions.csv', soil=XAI / 'soil_baseline.json',
                              out=out, device='cpu', warmup=1, limit_tiles=4, batch=2, repeats=1, check=True,
                              check_cells=1, check_batch=4)
    rep = T.run(args, model=VegetationModel())
    saved = pd.read_csv(XAI / 'decisions.csv')
    assert list(rep['precision']) == ['float32']  # no float16 autocast on a CPU
    r = rep['precision']['float32']
    assert len(r['warmup']) == 1 and [t['tile'] for t in r['tiles']] == list(dict.fromkeys(saved['tile']))[1:4]
    assert all(v > 0 for v in r['median_s_per_tile'].values())
    assert r['saved_decisions']['cells'] == 36 and 0 <= r['saved_decisions']['decisions_differ'] <= 36
    b = rep['batched']
    assert (b['batch'], b['tiles'], len(b['s_per_tile_each_repeat'])) == (2, 4, 1)
    c = rep['check']
    first = saved[saved['decision'] == DEFER].iloc[0]
    assert c['defer_cells'] == 1 and [t['tile'] for t in c['tiles']] == [first['tile']]
    assert c['tiles'][0]['passes'] >= 1 and c['defer_share'] == pytest.approx((saved['decision'] == DEFER).mean())
    raw = out.read_bytes()
    assert b'\r\n' not in raw and json.loads(raw)['tiles'] == 4


def test_check_batch_is_the_one_of_the_demo(monkeypatch):
    """The laptop's figure (results/weeds_timing/cpu.json) comes from the demo's button."""
    sys.path.insert(0, str(ROOT_DIR / 'demo'))
    import pipeline as PL
    seen = []
    monkeypatch.setattr(T, 'run', seen.append)
    T.main(['--zip', 'z', '--ckpt', 'c', '--decisions', 'd', '--soil', 's', '--out', 'o'])
    assert seen[0].check_batch == PL.CHECK_BATCH


@needs_zip
def test_thresholds_must_be_those_of_the_tile(tmp_path):
    saved = pd.read_csv(XAI / 'decisions.csv')
    saved.loc[1, 'lam_lo'] += 0.01  # one cell of the first tile with another threshold
    bad = tmp_path / 'decisions.csv'
    saved.to_csv(bad, index=False)
    args = argparse.Namespace(zip=ZIP, ckpt=None, decisions=bad, soil=XAI / 'soil_baseline.json',
                              out=tmp_path / 'timing.json', device='cpu', warmup=1, limit_tiles=2, batch=0, repeats=1,
                              check=False, check_cells=0, check_batch=4)
    with pytest.raises(ValueError, match='thresholds of a tile differ'):
        T.run(args, model=VegetationModel())
