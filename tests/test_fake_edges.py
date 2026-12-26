"""The false-edge test (src.weeds.fake_edges) with per-pixel fake models whose answers are known by hand, on CPU in
seconds. The arrays are synthetic: they test the computations, never results."""
import argparse
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')

from src.weeds import fake_edges as FE  # noqa: E402
from src.weeds import fake_edges_by_content as BC  # noqa: E402
from src.weeds.data import BANDS  # noqa: E402
from src.weeds.explain import soil_patch_fill  # noqa: E402

CELL, PATCH, SIZE = 32, 8, 64  # 2 x 2 cells of 4 x 4 patches
REAL_TO_CSV = pd.DataFrame.to_csv
BASE = torch.tensor([0.2, 0.25, 0.3, 0.35, 0.4])


class Model(torch.nn.Module):
    """Weed where R > 0.5, maize where G > 0.5, else soil. false_weed: it also sees weed on pixels that hold exactly
    the bare-soil values, as if every patch filled with them had false edges."""

    def __init__(self, false_weed):
        super().__init__()
        self.false_weed = false_weed

    def forward(self, x):
        weed = x[:, 0] > 0.5
        if self.false_weed:
            weed = weed | (x[:, 0] == BASE[0].to(x))
        maize = (x[:, 1] > 0.5) & ~weed
        return 20.0 * torch.stack([~weed & ~maize, maize, weed], 1).float()


def tile():
    x = torch.full((5, SIZE, SIZE), 0.22)  # soil, not exactly the bare-soil values
    x[0, 0:8, 0:8] = 1.0  # cell 0: weed in patch (0, 0) and in one pixel of patch (1, 1)
    x[0, 8, 8] = 1.0
    x[1, :32, 32:] = 1.0  # cell 1: all maize
    x[0, 32:, :32] = 1.0  # cell 2: all weed, so no patch may be removed
    return x


def rows_of(model, **kw):
    rows, fallback, spread = FE.remove_from_tile(model, tile(), BASE, CELL, PATCH, np.random.default_rng(0),
                                         **({'sizes': (1, 4, 15), 'draws': 2, 'batch': 4} | kw))
    assert not fallback and spread == 0
    return pd.DataFrame(rows)


def textured():
    """tile() with a different soil value in every patch, so that swapping two soil patches shows."""
    x = tile()
    x[4] = (torch.arange(64.0).reshape(8, 8) / 100).repeat_interleave(8, 0).repeat_interleave(8, 1)
    return x


class SeesEdits(Model):
    """Also weed on every pixel that differs from the unedited tile."""

    def __init__(self):
        super().__init__(false_weed=False)

    def forward(self, x):
        out = super().forward(x)
        edited = (x != textured().to(x)).any(1)
        out[:, 2] = torch.where(edited, 40.0, out[:, 2])
        return out


def test_only_patches_without_predicted_weed_are_removed():
    t = rows_of(Model(false_weed=False))
    assert t.groupby('cell')['clear_patches'].first().to_dict() == {0: 14, 1: 16, 3: 16}  # cell 2 has none
    assert set(t.loc[t['cell'] == 0, 'size']) == {'1', '4', 'all'} and set(t.loc[t['cell'] == 1, 'size']) == {'1', '4', '15', 'all'}
    assert (t['s_after'] == t['s_before']).all()  # the weed stays, and nothing else looks like weed to this model
    assert t.groupby('cell')['s_before'].first().to_dict() == {0: 65 / 1024, 1: 0.0, 3: 0.0}
    n = t[t['fill'] == 'bare_soil'].groupby(['cell', 'size']).size()
    assert n[0].to_dict() == {'1': 2, '4': 2, 'all': 1}


def test_a_false_edge_is_counted_only_where_the_filling_makes_one():
    t = rows_of(Model(false_weed=True)).assign(split='val', tile='t')
    bare, soil = t[t['fill'] == 'bare_soil'], t[t['fill'] == 'nearest_soil_patch']
    patches = bare['size'].where(bare['size'] != 'all', bare['clear_patches']).astype(int)
    assert np.allclose(bare['s_after'] - bare['s_before'], patches * 64 / 1024)  # each removed patch reads as weed
    assert (soil['s_after'] == soil['s_before']).all()
    s = FE.summarize(t, cell_cm2=1024.0)
    # cells 1 and 3: sizes 1, 4 and 15; cell 0: sizes 1 and 4 only; every cell counts the same, 'all' does not count
    assert s['val']['bare_soil']['mean_rise_cm2'] == pytest.approx(64 * np.mean([2.5, 20 / 3, 20 / 3]))
    assert s['val']['bare_soil']['by_size']['all'] == {
        'cells': 3, 'removals': 3, 'mean_rise_cm2': pytest.approx(64 * 46 / 3), 'share_rising': 1.0, 'max_rise_cm2': 1024.0,
        'mean_change_cm2': pytest.approx(64 * 46 / 3)}
    assert s['val']['nearest_soil_patch']['mean_rise_cm2'] == 0 and s['chosen_on_val'] == 'nearest_soil_patch'
    same = FE.summarize(rows_of(Model(false_weed=False)).assign(split='val', tile='t'), 1024.0)
    assert same['chosen_on_val'] == 'bare_soil'  # equal: the removal in use


def test_every_removal_edits_every_chosen_patch():
    # with explain's fill an all-soil patch would take itself, and 'nearest_soil_patch' could never show a false edge
    rows, fallback, _ = FE.remove_from_tile(SeesEdits(), textured(), BASE, CELL, PATCH, np.random.default_rng(0),
                                            (1, 4), 3, 4)
    t = pd.DataFrame(rows)
    patches = t['size'].where(t['size'] != 'all', t['clear_patches']).astype(int)
    assert not fallback and set(t['fill']) == set(FE.FILLS)
    assert np.allclose(t['s_after'] - t['s_before'], patches * 64 / 1024)


def test_a_soil_patch_takes_the_nearest_other_soil_patch():
    x = textured()
    classes = Model(False)(x[None]).argmax(1)[0]
    got, explained = (f(x, classes, PATCH)[4, ::PATCH, ::PATCH] for f in (FE.soil_fill, soil_patch_fill))
    value = x[4, ::PATCH, ::PATCH]
    soil = (classes.reshape(8, 8, 8, 8) == 0).all(3).all(1)
    places = [tuple(p) for p in soil.nonzero().tolist()]
    for r in range(8):
        for c in range(8):
            others = [p for p in places if p != (r, c)]
            near = min(others, key=lambda p: ((p[0] - r) ** 2 + (p[1] - c) ** 2, p))
            assert got[r, c] == value[near]
            assert explained[r, c] == (value[r, c] if soil[r, c] else got[r, c])  # the same fill elsewhere
    assert torch.equal(x, textured())  # the tile itself is not edited
    one = torch.ones(64, 64, dtype=torch.long)
    one[:8, :8] = 0
    assert FE.soil_fill(x, one, PATCH) is None


def test_a_fall_of_the_score_is_no_rise():
    t = pd.DataFrame({'split': 'val', 'tile': 't', 'cell': 0, 'size': '1', 'draw': [0, 1] * 2, 's_before': 0.5,
                      'fill': ['bare_soil'] * 2 + ['nearest_soil_patch'] * 2, 's_after': [0.6, 0.1, 0.5, 0.5]})
    s = FE.summarize(t, 100.0)['val']['bare_soil']
    assert s['mean_rise_cm2'] == pytest.approx(5.0) and s['by_size']['1']['mean_change_cm2'] == pytest.approx(-15.0)


def test_both_removals_edit_the_same_patches_whatever_the_batch():
    a, b = rows_of(Model(True), batch=4), rows_of(Model(True), batch=3)
    pd.testing.assert_frame_equal(a, b)
    key = ['cell', 'size', 'draw', 'clear_patches']
    f = [g[key].reset_index(drop=True) for _, g in a.groupby('fill')]
    assert f[0].equals(f[1])


def test_run_resumes_and_keeps_to_the_pre_herbicide_tiles(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(FE, 'SIZES', (1,))
    monkeypatch.setattr(FE, 'DRAWS', 1)
    monkeypatch.setattr(FE, 'load_checkpoint', lambda *a: Model(True))
    for split, dates in (('val', ('2023-05-25', '2023-06-15')), ('test', ('2023-06-06',))):
        x = np.full((len(dates), 5, 600, 600), 15000, np.uint16)
        np.savez(tmp_path / f'weedsgalore_{split}.npz', ids=np.array([f'{d}_0001' for d in dates]), x=x,
                 y=np.zeros((len(dates), 600, 600), np.uint8))
    (tmp_path / 'soil.json').write_text(json.dumps({'bands': list(BANDS), 'values': BASE.tolist()}))
    args = argparse.Namespace(data=tmp_path, ckpt='m.pth', soil=tmp_path / 'soil.json', out=tmp_path / 'out', batch=8,
                              amp=False, budget_hours=1.0, limit_tiles=1)
    dev = torch.device('cpu')
    assert FE.run(args, dev) is None and not (tmp_path / 'out/summary.json').exists()  # the smoke test
    assert 'smoke test passed: 72 removals' in capsys.readouterr().out  # it goes through the summary as well
    args.limit_tiles = 0
    monkeypatch.setattr(FE, 'remove_from_tile', lambda *a: pytest.fail('every tile was already done'))
    s = FE.run(args, dev)
    assert s['tiles'] == 2 and s['tiles_without_all_soil_patch'] == s['max_copy_spread_cm2'] == 0 and s['chosen_on_val'] == 'nearest_soil_patch'
    t = pd.read_csv(tmp_path / 'out/removals.csv')
    assert sorted(t['tile'].unique()) == ['2023-05-25_0001', '2023-06-06_0001'] and len(t) == 2 * 9 * 2 * 2
    assert s['val']['bare_soil']['by_size']['1']['mean_rise_cm2'] == pytest.approx(25.0)  # a 5 cm x 5 cm patch
    args.batch = 4
    with pytest.raises(ValueError, match='other settings'):
        FE.run(args, dev)


def test_the_draws_are_repeated_from_the_seed():
    """A 600 x 600 map with weed in one corner and maize on the right half of the tile; the 'Colab run' is drawn here."""
    weed, crop = np.zeros((1, 600, 600), np.float16), np.zeros((1, 600, 600), np.float16)
    weed[0, :20, :40], crop[0, :, 300:] = 0.9, 0.9
    maps = {split: (['t'], crop, weed) for split in FE.SPLITS}
    rng, rows, want = np.random.default_rng([FE.SEED, 1, 0]), [], []  # split 1 (test), tile 0
    for k in range(9):
        r, c = divmod(k, 3)
        region = np.zeros((30, 30), bool)
        region[r * 10:r * 10 + 10, c * 10:c * 10 + 10] = True
        region[0, :2] = False
        for size in FE.SIZES:
            for d in range(FE.DRAWS):
                m = FE.random_mask(rng, (30, 30), size, region).numpy()
                rows.append({'split': 'test', 'fill': 'bare_soil', 'tile': 't', 'cell': k, 'size': str(size), 'draw': d,
                             'clear_patches': int(region.sum()), 's_before': 0.0, 's_after': 0.001 * size})
                want.append(int(m[:, 15:].sum()))
    t = pd.DataFrame(rows)
    got = BC.maize_patches(t, maps)
    assert got['maize'].tolist() == want and len(got) == 9 * 20
    b = BC.by_content(t, got, 2500.0).set_index(['size', 'content'])
    assert b['removals'].sum() == 180 and np.allclose(b['mean_rise_cm2'], 2.5 * b.index.get_level_values('size'))
    assert b.loc[(1, 'soil only'), 'removals'] == sum(w == 0 for w, r in zip(want, rows) if r['size'] == '1')
    t.loc[t['cell'] == 4, 'clear_patches'] = 99  # the Colab run saw another map there: the draws from cell 4 on are lost
    assert BC.maize_patches(t, maps)['cell'].max() == 3


@pytest.mark.skipif(not (BC.RESULTS / 'weeds_authors/dlv3p_msi_3/probs_val.npz').exists(), reason='maps not on GitHub')
def test_the_stored_results_are_consistent(tmp_path, monkeypatch, capsys):
    out = BC.RESULTS / 'weeds_fake_edges'
    t = pd.read_csv(out / 'removals.csv', dtype={'size': str})
    saved = json.loads((out / 'summary.json').read_text())
    again = FE.summarize(t, 2500.0)
    assert again['chosen_on_val'] == saved['chosen_on_val']
    for split in FE.SPLITS:
        for fill in FE.FILLS:
            assert again[split][fill]['mean_rise_cm2'] == pytest.approx(saved[split][fill]['mean_rise_cm2'])
    monkeypatch.setattr(pd.DataFrame, 'to_csv', lambda self, path, **k: (tmp_path / path.name).write_text(
        REAL_TO_CSV(self, None, **k), newline=''))
    BC.main()
    for name in ('by_content.csv', 'margin.csv'):
        assert (tmp_path / name).read_bytes() == (out / name).read_bytes()
    m = pd.read_csv(out / 'margin.csv').set_index('split')
    for split in FE.SPLITS:
        for fill in FE.FILLS:
            assert m.loc[split, f'{fill}_cm2'] == pytest.approx(saved[split][fill]['mean_rise_cm2'], rel=1e-5)


def test_the_margin_counts_cells_and_draws_whole_locations():
    """Location (a, b) has a difference of 1 cm2 in every cell, location (c,) one of -1: the interval spans both."""
    rows = [{'split': 'val', 'fill': fill, 'tile': tile, 'cell': k, 'size': '1', 'draw': 0, 's_before': 0.0,
             's_after': 0.01 + (d if fill == 'bare_soil' else 0)}
            for fill in FE.FILLS for tile, d in (('a', 0.001), ('b', 0.001), ('c', -0.001)) for k in range(2)]
    m = BC.margin(pd.DataFrame(rows), {'val': [['a', 'b'], ['c', 'not in the test']]}, 1000.0).iloc[0]
    assert (m['locations'], m['cells'], m['cells_nearest_lower'], m['cells_bare_lower']) == (2, 6, 4, 2)
    assert m['difference_cm2'] == pytest.approx(1 / 3) and (m['ci_low'], m['ci_high']) == pytest.approx((-1, 1))
