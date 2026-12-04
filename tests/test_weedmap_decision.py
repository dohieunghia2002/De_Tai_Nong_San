"""Decision layer on WeedMap (src.weeds.weedmap_decision) on small arrays written here (CPU, seconds): where the cells
are cut, which cells are kept, that their values are those of the WeedsGalore functions on the same pixels, that each
fold is calibrated on the other, and that a run writes every result file."""
import numpy as np
import pandas as pd

from src.weeds import weedmap_decision as WD
from src.weeds.analyze import ALPHA, BETA, TAUS
from src.weeds.baselines import POLICIES as BASELINE_POLICIES
from src.weeds.baselines import softmax_response
from src.weeds.decision import cell_table as square_cell_table
from src.weeds.decision import lower_threshold, needs_spray, upper_threshold
from src.weeds.uncertainty import LOG3, cell_mean, cell_scores, pixel_entropy
from src.weeds.weedmap import GRID, IGNORE, TILE_H, TILE_W

PLACES = [(0, 0), (0, 1), (1, 0), (1, 1)]  # tile row, column in the grid of 003


def tiles(h, w, seed=0):
    """Four tiles of h x w: random class probabilities (float16) and labels drawn from them, numbered by their place in
    the grid of 003 as src.weeds.weedmap names them."""
    rng = np.random.default_rng(seed)
    r = rng.random((3, len(PLACES), h, w)) ** 3  # uneven, so that every class wins somewhere
    p = r / r.sum(axis=0)
    y = np.argmax(p + 0.3 * rng.random(p.shape), axis=0).astype(np.uint8)
    cols = GRID['003'][1]
    return {'ids': np.array([f'003_frame{a * cols + b:04d}' for a, b in PLACES]),
            'row': np.array([a for a, _ in PLACES]), 'col': np.array([b for _, b in PLACES]), 'y': y,
            'p_crop': p[1].astype(np.float16), 'p_weed': p[2].astype(np.float16)}


def test_cells_are_cut_from_the_top_left_of_each_tile():
    a = (np.arange(110)[:, None] * 1000 + np.arange(160)[None, :])[None]  # pixel value = row * 1000 + column
    c = WD.cells_of(a)
    assert c.shape == (1, 2, 3, 50, 50)
    for r in range(2):
        for k in range(3):
            assert np.array_equal(c[0, r, k], a[0, r * 50:(r + 1) * 50, k * 50:(k + 1) * 50])
    assert c.max() == 99 * 1000 + 149  # the last 10 pixel rows and columns are in no cell
    assert WD.cells_of(np.zeros((1, TILE_H, TILE_W))).shape == (1, 7, 9, 50, 50)  # 7 x 9 cells of a WeedMap tile


def test_cell_values_are_those_of_the_weedsgalore_functions_on_the_same_pixels():
    d = tiles(110, 160)
    d['y'][1, 60, 120] = IGNORE     # tile 1, cell (1, 2): dropped
    d['y'][2, 105, :] = IGNORE      # tile 2: below the cells, drops nothing
    d['y'][3, :, 155] = IGNORE      # tile 3: right of the cells, drops nothing
    c = WD.cell_table(d)
    assert len(c) == 4 * 6 - 1
    assert not ((c['tile'] == d['ids'][1]) & (c['cell_row'] == 1) & (c['cell_col'] == 2)).any()
    assert c.groupby('tile', sort=False)['fold'].first().tolist() == [0, 1, 1, 0]  # (row + column) mod 2

    # the same pixels through decision.cell_table and the pixel maps of src.weeds.baselines and src.weeds.uncertainty
    crop = {k: d[k][:, :100, :150] for k in ('y', 'p_crop', 'p_weed')}
    ref = square_cell_table(d['ids'], crop['y'], crop['p_crop'], crop['p_weed'], 50)
    ref['sr'] = softmax_response(crop['p_crop'], crop['p_weed'], 50)
    h = pixel_entropy(crop['p_crop'], crop['p_weed'])
    ref['uncertainty'] = cell_mean(h, 50)
    ref['agg_qfr'] = cell_scores(crop['p_crop'], crop['p_weed'], h, 50, ('qfr',))['qfr'].to_numpy()
    keep = np.ones(len(ref), dtype=bool)
    keep[6 + 1 * 3 + 2] = False  # tile 1, cell (1, 2)
    ref = ref[keep].reset_index(drop=True)
    for k in ('w', 'crop', 's'):  # shares of pixels: exact
        assert np.array_equal(c[k].to_numpy(), ref[k].to_numpy()), k
    for k in ('sr', 'uncertainty', 'agg_qfr'):  # means of real numbers, summed in another order
        assert np.allclose(c[k].to_numpy(), ref[k].to_numpy(), rtol=1e-12, atol=0), k
    assert np.allclose(c['agg_avg'], c['uncertainty'] / LOG3)
    assert c['s'].gt(0).any() and c['w'].gt(0).any()


def test_each_fold_is_decided_with_thresholds_of_the_other():
    c = WD.cell_table(tiles(360, 480, seed=1))
    dm = WD.decision_rows(c, taus=(0.01,))
    three = dm[dm['policy'] == 'conformal_3way'].iloc[0]
    need = needs_spray(c['w'], 0.01)
    expected_lo, expected_hi = [], []
    for k in (0, 1):  # fold k is decided with the cells of the other fold
        other = (c['fold'] != k).to_numpy()
        expected_lo.append(lower_threshold(c['s'][other & need], ALPHA))
        expected_hi.append(upper_threshold(c['s'][other & ~need], BETA))
    assert list(three['lam_lo']) == expected_lo and list(three['lam_hi']) == expected_hi
    assert dm['calibration'].eq(WD.CALIBRATION).all() and dm['cell_size'].eq(50).all()


def test_run_writes_every_result(tmp_path):
    d = tiles(TILE_H, TILE_W, seed=2)
    d['y'][0, :, :40] = IGNORE  # the first 40 pixel columns of tile 0 lie outside the orthomosaic
    np.savez_compressed(tmp_path / 'probs_test.npz', ids=d['ids'], p_crop=d['p_crop'], p_weed=d['p_weed'])
    labels = tmp_path / 'labels.npz'
    np.savez_compressed(labels, **{k: d[k] for k in ('ids', 'row', 'col', 'y')})
    res = WD.run(tmp_path, labels)
    cells = pd.read_csv(tmp_path / 'cells.csv')
    assert len(cells) == 4 * 63 - 7  # tile 0 loses its first column of cells
    dm = pd.read_csv(tmp_path / 'decision_metrics.csv')
    assert len(dm) == len(TAUS) * 5 and set(dm['policy']) == {'broadcast', 'oracle', 'plug_in', 'conformal_miss_only',
                                                              'conformal_3way'}
    bl = pd.read_csv(tmp_path / 'baselines.csv')
    assert len(bl) == len(TAUS) * len(BASELINE_POLICIES) and bl['model'].eq(tmp_path.name).all()
    un = pd.read_csv(tmp_path / 'uncertainty_baseline.csv')
    assert len(un) == len(TAUS) * 4
    ag = pd.read_csv(tmp_path / 'uncertainty_aggregators.csv')
    assert sorted(ag['aggregator'].unique()) == ['avg', 'qfr'] and len(ag) == len(TAUS) * 2
    # deferral by the mean entropy is the 'avg' ranking: the same errors
    e = un[un['policy'] == 'entropy_defer'].set_index('tau')
    a = ag[ag['aggregator'] == 'avg'].set_index('tau')
    assert (e['n_missed'] == a['n_missed']).all() and (e['n_false_spray'] == a['n_false_spray']).all()
    assert 'orthomosaic 003' in WD.summary(res, tau=0.01)


def test_tiles_in_another_order_are_refused(tmp_path):
    d = tiles(TILE_H, TILE_W)
    np.savez_compressed(tmp_path / 'probs_test.npz', ids=d['ids'][::-1], p_crop=d['p_crop'], p_weed=d['p_weed'])
    np.savez_compressed(tmp_path / 'labels.npz', **{k: d[k] for k in ('ids', 'row', 'col', 'y')})
    try:
        WD.load(tmp_path, tmp_path / 'labels.npz')
    except ValueError:
        return
    raise AssertionError('tiles in another order were accepted')
