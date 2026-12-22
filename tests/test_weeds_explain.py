"""Explanations and the deletion test (src.weeds.explain) on a small randomly initialised model (CPU, seconds).
The arrays here are synthetic: they test the computations, never results."""
import copy

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')

from src.weeds import explain as E  # noqa: E402
from src.weeds.decision import DEFER, NO_SPRAY, SPRAY, cell_table  # noqa: E402
from src.weeds.model import DeepLabV3Plus  # noqa: E402

CELL, PATCH, SIZE = 32, 8, 64
BASE = torch.tensor([0.2, 0.25, 0.3, 0.35, 0.4])


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    m = DeepLabV3Plus(5, 3, pretrained_backbone=False).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture(scope='module')
def tile():
    return torch.rand(5, SIZE, SIZE, generator=torch.Generator().manual_seed(1))


def soil_image():
    return BASE.view(-1, 1, 1).expand(5, SIZE, SIZE).clone()


def test_features_and_head_are_the_forward_pass(model, tile):
    with torch.no_grad():
        assert torch.equal(model.head(model.features(tile[None]), tile.shape[-2:]), model(tile[None]))


def test_cell_scores_are_shares_of_weed_pixels(model, tile):
    """s counts the pixels whose most probable class is weed, to the bit as decision.cell_table does on the stored
    (float16) maps; the gradient methods explain the cell's mean P(weed) instead."""
    with torch.no_grad():
        probs = torch.softmax(model(tile[None]).float(), 1)[0]
        s = E.cell_scores(model, tile[None], CELL, amp=False)[0]
        p = E.cell_prob_scores(model, tile[None], CELL, amp=False)[0]
    stored = probs[1:].half().numpy()  # P(crop), P(weed) as train.evaluate keeps them
    t = cell_table(np.array(['2023-05-30_0001']), np.zeros((1, SIZE, SIZE), np.uint8), stored[0][None],
                   stored[1][None], CELL)
    assert s.shape == (2, 2) and s.dtype == torch.float64
    assert s.flatten().tolist() == t['s'].tolist() and float(s.max()) > 0  # this tile has weed pixels in cell 3
    assert p[1, 0] == pytest.approx(float(probs[2, CELL:, :CELL].mean()), rel=1e-5)
    assert float(E.cell_sum(probs[2], (1, 0), CELL)) == pytest.approx(float(p[1, 0]) * CELL * CELL, rel=1e-5)
    # a cell without a weed pixel scores 0, while its mean P(weed) is small but not 0: the floor the score removes
    assert float(s[0, 0]) == 0 and float(p[0, 0]) > 0


def test_integrated_gradients_completeness(model, tile):
    attr, gap = E.integrated_gradients(model, tile, BASE, (0, 1), CELL, steps=64, batch=8, amp=False)
    assert attr.shape == tile.shape
    assert float(attr.sum()) == pytest.approx(gap, rel=0.05, abs=1e-4)  # attributions add up to s(x) - s(soil)
    same, gap0 = E.integrated_gradients(model, soil_image(), BASE, (0, 1), CELL, steps=4, amp=False)
    assert gap0 == 0 and float(same.abs().max()) == 0  # nothing to attribute when the tile is bare soil


def test_grad_cams(model, tile):
    cams = E.grad_cams(model, tile, [(0, 0), (1, 1)], CELL, amp=False)
    assert len(cams) == 2 and all(c.shape == (SIZE, SIZE) and float(c.min()) >= 0 for c in cams)
    assert not torch.equal(cams[0], cams[1])  # each cell gets its own map


def test_masks_occlusion_and_grid():
    scores = torch.arange(16.0).view(4, 4)
    assert E.top_mask(scores, 3).flatten().nonzero().flatten().tolist() == [13, 14, 15]
    region = E.cell_region((4, 4), (1, 0), cell=16, patch=8)  # cell (1, 0) of a 32 px tile = patches rows 2-3, cols 0-1
    assert region.sum() == 4 and region[2:, :2].all()
    m1, m2 = (E.random_mask(np.random.default_rng(5), (4, 4), 3, region) for _ in range(2))
    assert torch.equal(m1, m2) and int(m1.sum()) == 3 and bool(m1[torch.from_numpy(~region)].any()) is False
    x = torch.rand(5, 32, 32)
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[0, 3] = True
    y = E.occlude(x, BASE, mask, 8)
    assert torch.equal(y[:, :8, 24:], BASE.view(-1, 1, 1).expand(5, 8, 8))
    y[:, :8, 24:] = x[:, :8, 24:]
    assert torch.equal(y, x)  # nothing else changed
    for h, cell, patch in ((600, 200, 30), (600, 200, 16), (64, 24, 8)):
        with pytest.raises(ValueError):
            E.check_grid(h, h, cell, patch)
    E.check_grid(600, 600, 200, 20)


def test_deletion_tile(model, tile):
    maps = {'integrated_gradients': torch.rand(SIZE, SIZE), 'predicted_weed': torch.rand(SIZE, SIZE)}
    tested = {0: ((0, 0), maps), 3: ((1, 1), maps)}
    rows = E.deletion_tile(model, tile, BASE, tested, CELL, PATCH, np.random.default_rng(0), fractions=(0.05, 1.0),
                           draws=2, amp=False)
    df = pd.DataFrame(rows)
    # per fraction: 2 shared random-tile occlusions scored for both cells, and per cell 2 maps + 2 random-in-cell
    assert len(df) == 2 * (2 * 2 + 2 * (2 + 2))
    sizes = df.groupby(['method', 'cell']).size()  # 2 fractions: 1 row each per map, `draws` rows each per control
    assert (sizes.loc[list(maps)] == 2).all() and (sizes.loc[['random_tile', 'random_cell']] == 4).all()
    # removing every patch leaves bare soil, whatever ranked the patches
    with torch.no_grad():
        s_soil = E.cell_scores(model, soil_image()[None], CELL, amp=False)[0]
    full = df[(df['fraction'] == 1.0) & (df['method'] != 'random_cell')]
    for _, r in full.iterrows():
        assert r['s_after'] == pytest.approx(float(s_soil[(0, 0) if r['cell'] == 0 else (1, 1)]), abs=1e-6)


def test_soil_patch_fill_takes_the_nearest_all_soil_patch():
    x = torch.rand(5, 32, 32, generator=torch.Generator().manual_seed(2))
    classes = torch.zeros(32, 32, dtype=torch.long)  # a 4 x 4 grid of 8 px patches, all soil but three
    classes[3, 3] = 2   # patch (0, 0): one weed pixel
    classes[0, 8] = 2   # patch (0, 1): one weed pixel
    classes[8, 15] = 1  # patch (1, 1): one maize pixel
    f = E.soil_patch_fill(x, classes, 8)

    def at(img, r, c):
        return img[:, 8 * r:8 * (r + 1), 8 * c:8 * (c + 1)]

    assert torch.equal(at(f, 0, 0), at(x, 1, 0))  # (0, 1) is not soil: (1, 0) is the only soil patch a step away
    assert torch.equal(at(f, 0, 1), at(x, 0, 2))  # (0, 0) and (1, 1) are not soil
    assert torch.equal(at(f, 1, 1), at(x, 1, 0))  # (1, 0), (1, 2), (2, 1) tie: the earliest in row-major order
    for r in range(4):
        for c in range(4):
            if (r, c) not in {(0, 0), (0, 1), (1, 1)}:
                assert torch.equal(at(f, r, c), at(x, r, c))  # an all-soil patch takes itself
    assert E.soil_patch_fill(x, torch.ones(32, 32, dtype=torch.long), 8) is None  # no all-soil patch
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[0, 0] = mask[2, 3] = True
    y = E.occlude(x, f, mask, 8)  # a fill image is taken at the same places
    assert torch.equal(at(y, 0, 0), at(x, 1, 0)) and torch.equal(at(y, 2, 3), at(x, 2, 3))
    assert torch.equal(at(y, 0, 1), at(x, 0, 1))  # not removed: unchanged, although its fill differs
    assert E.removal_fill(x, BASE, classes, 8, 'bare_soil') == (BASE, False)
    img, fallback = E.removal_fill(x, BASE, classes, 8, 'nearest_soil_patch')
    assert torch.equal(img, f) and fallback is False
    img, fallback = E.removal_fill(x, BASE, torch.ones(32, 32, dtype=torch.long), 8, 'nearest_soil_patch')
    assert img is BASE and fallback is True
    with pytest.raises(ValueError):
        E.removal_fill(x, BASE, classes, 8, 'blur')


@pytest.fixture(scope='module')
def soil_model(model, tile):
    """The small model with its soil logit raised by the median margin over `tile`: about half its pixels become
    soil, so the tile has all-soil patches (the random model predicts none)."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        lg = m(tile[None])[0]
        dict(m.named_parameters())['classifier.3.bias'][0] += float((lg[1:].max(0).values - lg[0]).median())
    return m


def test_nearest_soil_patch_fill_changes_only_the_deletion_test(model, soil_model, tile):
    cells = pd.DataFrame({'tile': 't', 'cell': [0, 1, 2, 3], 'decision': [SPRAY, DEFER, NO_SPRAY, SPRAY]})

    def explain(m, fill):
        return E.explain_tile(m, tile, BASE, cells, CELL, PATCH, np.random.default_rng(0), steps=2, draws=2,
                              amp=False, fill=fill)

    def key(r):
        return r['cell'], r['method'], r['fraction'], r['draw']

    a, b = explain(soil_model, 'bare_soil'), explain(soil_model, 'nearest_soil_patch')
    assert a[3]['fill_fallback'] is False and b[3]['fill_fallback'] is False
    assert a[0] == b[0] and all(np.array_equal(a[2][k], b[2][k]) for k in a[2])  # IG, Grad-CAM, bands: bare soil
    assert [key(r) for r in a[1]] == [key(r) for r in b[1]]  # the same removals, from the same random draws
    assert any(ra['s_after'] != rb['s_after'] for ra, rb in zip(a[1], b[1]))  # filled differently
    # a model that sees no all-soil patch: bare soil fills the removed patches, as in the reported test
    a, b = explain(model, 'bare_soil'), explain(model, 'nearest_soil_patch')
    assert b[3]['fill_fallback'] is True and a[1] == b[1]


def test_band_ablation(model, tile):
    x = tile.clone()
    x[0] = BASE[0]  # band R already bare soil everywhere: setting it to soil changes nothing
    drop = E.band_ablation(model, x, BASE, CELL, amp=False)
    # (a batch of 5 and a batch of 1 round differently, by about 1e-8)
    assert drop.shape == (5, 2, 2) and float(drop[0].abs().max()) < 1e-6


def test_soil_values():
    x = np.full((2, 2, 8, 8), 1000, dtype=np.uint16)
    y = np.zeros((2, 8, 8), dtype=np.uint8)
    y[:, :4] = 2  # weed on the top half, whose values must not count
    x[:, :, :4] = 60000
    x[:, 1, 4:] = 3000
    assert E.soil_values(x, y, step=1) == pytest.approx([1000 / 65535, 3000 / 65535])


def test_explain_tile_and_faithfulness(model, tile):
    cells = pd.DataFrame({'tile': 't', 'cell': [0, 1, 2, 3], 'decision': [SPRAY, DEFER, NO_SPRAY, SPRAY]})
    rows, dels, maps, timing = E.explain_tile(model, tile, BASE, cells, CELL, PATCH, np.random.default_rng(0), steps=4,
                                              draws=2, amp=False)
    assert [r['cell'] for r in rows] == [0, 1, 2, 3] and timing['tested'] == 3
    assert {r['cell'] for r in dels} == {0, 1, 3}  # SPRAY and DEFER cells only
    assert maps['integrated_gradients'].dtype == np.float32  # float16 would flush these small values to zero
    assert maps['integrated_gradients'].shape == maps['grad_cam'].shape == (4, SIZE // E.MAP_POOL, SIZE // E.MAP_POOL)
    assert {f'ablate_{b}' for b in 'R G B NIR RE'.split()} <= set(rows[0])
    s = np.array([r['s_model'] for r in rows])
    # thresholds around the rescored scores: cell 0 is SPRAY by its own s_model, cell 3 is not
    lam = pd.DataFrame({'cell': [0, 1, 2, 3], 'lam_lo': [s[0] - 1e-3, 1, 1, s[3] + 1e-3],
                        'lam_hi': [s[0] - 2e-3, 1, 1, s[3] + 2e-3]})
    xai = cells.merge(pd.DataFrame(rows).assign(tile='t'), on=['tile', 'cell']).merge(lam, on='cell')
    out = E.faithfulness(pd.DataFrame(dels).assign(tile='t'), xai)
    assert set(out) == set(E.METHODS + E.CONTROLS)
    for m in E.METHODS:
        for res in out[m].values():
            assert res['cells'] == 3 and 0 <= res['beats_random_tile'] <= 1 and 0 <= res['beats_random_cell'] <= 1
    # spray flips are counted only over cell 0, the one cell that is SPRAY on its rescored score
    one = E.faithfulness(pd.DataFrame(dels).assign(tile='t').query('cell == 0'), xai)
    assert out['grad_cam']['0.1']['spray_flip_rate'] == one['grad_cam']['0.1']['spray_flip_rate']
    assert E.faithfulness(pd.DataFrame(), xai) == {}


def test_faithfulness_counts_a_tie_as_not_beating_the_control():
    """s is a share of pixels, so a method's drop can equal the mean drop of a random control exactly. Rounding in
    the mean must not turn the tie into a win: for these numbers it did, by 5e-20, before the tolerance."""
    px = 1 / 40000  # one pixel of a 200 px cell
    rows = [{'method': 'integrated_gradients', 'draw': 0, 's_after': 19 * px},  # 1 pixel removed: a tie
            {'method': 'grad_cam', 'draw': 0, 's_after': 19 * px},
            {'method': 'predicted_weed', 'draw': 0, 's_after': 17 * px}]  # 3 pixels removed: beats the controls
    rows += [{'method': c, 'draw': d, 's_after': (20 if d % 2 == 0 else 18) * px}  # 0 or 2 removed, 1 on average
             for c in E.CONTROLS for d in range(10)]
    deletion = pd.DataFrame(rows).assign(tile='t', cell=0, fraction=0.01)
    cells = pd.DataFrame({'tile': ['t'], 'cell': [0], 's_model': [20 * px], 'lam_lo': [10 * px], 'lam_hi': [5 * px]})
    res = E.faithfulness(deletion, cells)
    for ctrl in E.CONTROLS:
        assert res['integrated_gradients']['0.01'][f'beats_{ctrl}'] == 0
        assert res['grad_cam']['0.01'][f'beats_{ctrl}'] == 0
        assert res['predicted_weed']['0.01'][f'beats_{ctrl}'] == 1


def test_decision_check():
    t = pd.DataFrame({'decision': [SPRAY, NO_SPRAY, DEFER, NO_SPRAY], 'w': [0.02, 0.0, 0.02, 0.0],
                      'crop': 0.1, 'fold': [0, 0, 1, 1], 'lam_lo': [0.01, 0.01, 0.02, 0.02],
                      'lam_hi': [0.005, 0.005, 0.006, 0.006]})
    reported = {'checks': {'C2_spray_reduction': {'value': 0.5}, 'C3_deferred': {'value': 0.25}},
                'info': {'missed_need_rate': 0.0, 'false_spray_rate': 0.0, 'lam_lo': [0.01, 0.02],
                         'lam_hi': [0.005, 0.006]}}
    assert E.decision_check(t, reported)['max_abs_diff'] == pytest.approx(0)
    reported['info']['lam_hi'] = [0.005, 0.007]
    assert E.decision_check(t, reported)['max_abs_diff'] == pytest.approx(0.001)
    assert 'reported' not in E.decision_check(t, None)


def test_run_end_to_end(tmp_path, monkeypatch):
    """The whole run on real test tiles cropped to one 200 px cell, with a random model: decisions, per-tile parts,
    resuming, merged outputs and the summary. About 2 minutes on CPU, so it runs only with WEEDS_SLOW_TESTS=1
    (run it before sending changed XAI code to Colab)."""
    import argparse
    import json
    import os
    import zipfile
    from pathlib import Path
    from src.weeds.data import read_tile, split_ids
    if os.environ.get('WEEDS_SLOW_TESTS') != '1':
        pytest.skip('slow end-to-end test: set WEEDS_SLOW_TESTS=1')
    zip_path = Path(os.environ.get('WEEDSGALORE_ZIP', 'data/weedsgalore/weedsgalore-dataset.zip'))
    if not zip_path.exists():
        pytest.skip(f'dataset zip not found: {zip_path}')
    data = tmp_path / 'data'
    data.mkdir()
    with zipfile.ZipFile(zip_path) as zf:
        for split, n in (('train', 2), ('test', None)):  # every test tile: the location folds need all of them
            ids = split_ids(zf, split)[:n]
            tiles = [read_tile(zf, t) for t in ids]
            np.savez_compressed(data / f'weedsgalore_{split}.npz', ids=np.array(ids),
                                x=np.stack([t[0][:, 200:400, 200:400] for t in tiles]),
                                y=np.stack([t[1][200:400, 200:400] for t in tiles]))
    torch.manual_seed(0)
    small = DeepLabV3Plus(5, 3, pretrained_backbone=False).eval()
    monkeypatch.setattr(E, 'load_checkpoint', lambda *a: small)
    out = tmp_path / 'xai'
    args = argparse.Namespace(data=str(data), ckpt='fake.pth', out=str(out), expect=None, steps=2, patch=20, draws=1,
                              ig_batch=2, batch=8, seed=0, amp=True, budget_hours=3.0, limit_tiles=2,
                              fill='bare_soil')
    E.run(args, torch.device('cpu'))
    decisions = pd.read_csv(out / 'decisions.csv')
    assert len(decisions) == 24  # 24 pre-herbicide test tiles, one 200 px cell each
    cells = pd.read_csv(out / 'xai_cells.csv')
    assert len(cells) == 2 and (cells['s_model'] - cells['s']).abs().max() < 1e-3
    with np.load(out / 'xai_maps.npz') as m:
        assert list(m['tile']) == list(cells['tile']) and m['integrated_gradients'].shape == (2, 50, 50)
    summary = json.loads((out / 'xai_summary.json').read_text())
    assert summary['cells'] == 2 and len(summary['soil_baseline']) == 5 and summary['decision_check'] is not None
    # a second run reuses the decisions and every finished tile, and only merges again
    before = {p.name: p.stat().st_mtime_ns for p in [*(out / 'parts').iterdir(), out / 'decisions.csv']}
    E.run(args, torch.device('cpu'))
    assert {p.name: p.stat().st_mtime_ns for p in [*(out / 'parts').iterdir(), out / 'decisions.csv']} == before
    # other settings in the same folder are refused
    args.steps = 4
    with pytest.raises(ValueError):
        E.run(args, torch.device('cpu'))
    args.steps = 2
    assert 'fill' not in json.loads((out / 'xai_config.json').read_text())  # as the reported runs' config
    # the gentler removal, as colab_weeds_fill.ipynb runs it: a new folder given the decisions and bare-soil values
    # of the first run; the same decisions, the same IG (bare-soil baseline), another fill in the deletion test
    other = tmp_path / 'xai_fill'
    other.mkdir()
    for name in ('decisions.csv', 'soil_baseline.json'):
        (other / name).write_bytes((out / name).read_bytes())
    args.out, args.fill = str(other), 'nearest_soil_patch'
    E.run(args, torch.device('cpu'))
    assert json.loads((other / 'xai_config.json').read_text())['fill'] == 'nearest_soil_patch'
    s2 = json.loads((other / 'xai_summary.json').read_text())
    assert s2['fill'] == 'nearest_soil_patch' and isinstance(s2['tiles_filled_with_bare_soil_instead'], list)
    assert s2['decisions'] == summary['decisions'] and s2['decision_check'] is None
    c2 = pd.read_csv(other / 'xai_cells.csv')
    assert (c2['ig_sum'] - cells['ig_sum']).abs().max() < 1e-6
    d1, d2 = pd.read_csv(out / 'xai_deletion.csv'), pd.read_csv(other / 'xai_deletion.csv')
    assert d1[['tile', 'cell', 'method', 'fraction', 'draw']].equals(d2[['tile', 'cell', 'method', 'fraction', 'draw']])
    args.out = str(out)  # a fill other than the folder's is refused
    with pytest.raises(ValueError):
        E.run(args, torch.device('cpu'))
