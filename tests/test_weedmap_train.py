"""WeedMap training (src.weeds.weedmap_train) on small arrays written here in the format of src.weeds.weedmap (CPU, a
few seconds): the checks before training, the augmentation of non-square tiles, training that resumes and refuses
other settings, and the test stage, which evaluates only the finished final-epoch model and which a smoke test never
runs on the test orthomosaic. Tiles are cut row by row from smooth random images (unrelated beyond a tile), so that
the edges of neighbouring tiles join up exactly when the grid numbering is right."""
import argparse
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from src.weeds import weedmap_train as WT  # noqa: E402
from src.weeds.weedmap import GRID, IGNORE, MAPS, PREP_VERSION, TEST_MAPS, TRAIN_MAPS  # noqa: E402

SHAPE = (24, 32)  # tile height, width: not square, like 360 x 480
CHECK_BLOCKS = {m: (3, 3) for m in MAPS}  # tile rows, columns taken from the top-left of each grid
TRAIN_BLOCKS = {'000': (2, 2), '001': (1, 2), '002': (1, 2), '003': (1, 3), '004': (1, 2)}  # 10 training tiles


@pytest.fixture(autouse=True)
def small_tiles(monkeypatch):
    monkeypatch.setattr(WT, 'SHAPE', SHAPE)


def smooth_image(h, w, seed, sigma=3.0):
    """Values in [0, 1], smooth over a few pixels and unrelated a tile apart."""
    rng = np.random.default_rng(seed)
    t = np.arange(-3 * sigma, 3 * sigma + 1)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    k /= k.sum()
    pad = len(k)
    f = rng.normal(size=(h + 2 * pad, w + 2 * pad))
    f = np.apply_along_axis(np.convolve, 0, f, k, mode='same')
    f = np.apply_along_axis(np.convolve, 1, f, k, mode='same')[pad:pad + h, pad:pad + w]
    return (f - f.min()) / (f.max() - f.min())


def cut_map(m, block, seed):
    """Tiles of orthomosaic m on the top-left block (rows, columns) of its grid, cut row by row from one smooth image
    and named by their frame (row * grid columns + column). Labels: weed above the image's 85th percentile, crop above
    its 70th, background elsewhere; the last three pixel columns of the first tile are invalid (black, IGNORE)."""
    rows, cols = block
    h, w = SHAPE
    f = smooth_image(rows * h, cols * w, seed)
    bands = np.stack([np.clip(np.round(f * 200) + 10 * b, 0, 255) for b in range(5)]).astype(np.uint8)
    lab = np.zeros(f.shape, dtype=np.uint8)
    lab[f > np.quantile(f, 0.7)] = 1
    lab[f > np.quantile(f, 0.85)] = 2
    places = [(r, c) for r in range(rows) for c in range(cols)]
    x = np.stack([bands[:, r * h:(r + 1) * h, c * w:(c + 1) * w] for r, c in places])
    y = np.stack([lab[r * h:(r + 1) * h, c * w:(c + 1) * w] for r, c in places])
    x[0][:, :, -3:] = 0
    y[0][:, -3:] = IGNORE
    return {'ids': np.array([f'{m}_frame{r * GRID[m][1] + c:04d}' for r, c in places]),
            'row': np.array([r for r, _ in places]), 'col': np.array([c for _, c in places]), 'x': x, 'y': y}


def write_data(folder, blocks, edit=None):
    """weedmap_<map>.npz of every orthomosaic and a prep_summary.json counting them as src.weeds.weedmap does."""
    folder.mkdir(parents=True, exist_ok=True)
    summary, data = {'prep_version': PREP_VERSION, 'maps': {}}, {}
    for i, m in enumerate(MAPS):
        d = cut_map(m, blocks[m], seed=i)
        if edit:
            edit(m, d)
        np.savez_compressed(folder / f'weedmap_{m}.npz', **d)
        counts = {name: int((d['y'] == k).sum()) for k, name in ((0, 'background'), (1, 'crop'), (2, 'weed'),
                                                                 (IGNORE, 'ignored'))}
        summary['maps'][m] = {'effective_tiles': len(d['ids']), 'pixels': counts}
        data[m] = d
    (folder / 'prep_summary.json').write_text(json.dumps(summary))
    return data


def make_args(data, out, **kw):
    a = argparse.Namespace(stage='train', data=str(data), out=str(out), epochs=2, batch=2, lr=1e-3, seed=0,
                           ckpt_every=100, workers=0, budget_hours=3.5, max_iters=0, limit=None, smoke=False,
                           no_pretrained=True)
    vars(a).update(kw)
    return a


def test_checks_confirm_the_grid_and_count_the_tiles_with_crop_or_weed(tmp_path, monkeypatch):
    def background_only(m, d):
        if m == '000':  # its last tile holds no crop or weed: not counted
            d['y'][-1][d['y'][-1] != IGNORE] = 0
    data = write_data(tmp_path / 'data', CHECK_BLOCKS, edit=background_only)
    rep = WT.check(make_args(tmp_path / 'data', tmp_path / 'out', stage='check'))
    assert json.loads((tmp_path / 'out' / 'data_checks.json').read_text()) == json.loads(json.dumps(rep))
    for m in MAPS:
        v, y = rep['maps'][m], data[m]['y']
        assert v['role'] == ('test' if m in TEST_MAPS else 'train') and v['tiles'] == 9
        assert v['tiles_with_crop_or_weed'] == int(((y == 1) | (y == 2)).any(axis=(1, 2)).sum())
        assert v['tiles_with_weed'] == int((y == 2).any(axis=(1, 2)).sum())
        for name, e in v['edges'].items():
            # the first tile's right edge is invalid, so its seam with the next tile is not measured
            assert e['pairs'] == (5 if name == 'horizontal' else 6), (m, name)
            assert e['joined'] is True and e['seam'] < 0.5 * e['two_apart'], (m, name, e)
    assert rep['maps']['000']['tiles_with_crop_or_weed'] <= 8
    assert rep['grid_numbering_confirmed'] is True
    assert rep['readme_counts_tiles_with_crop_or_weed'] is False  # the README's counts are of the real orthomosaics
    monkeypatch.setattr(WT, 'EFFECTIVE_TILES', {m: v['tiles_with_crop_or_weed'] for m, v in rep['maps'].items()})
    assert WT.data_checks(tmp_path / 'data')['readme_counts_tiles_with_crop_or_weed'] is True


def test_edges_do_not_join_when_tiles_are_placed_column_by_column():
    d = cut_map('003', (3, 4), seed=7)
    assert all(e['joined'] is True for e in WT.edge_continuity(d).values())
    rows = 3
    i = np.arange(len(d['ids']))
    wrong = dict(d, row=i % rows, col=i // rows)  # the same tiles numbered down the columns
    e = WT.edge_continuity(wrong)
    assert e['horizontal']['joined'] is False and e['vertical']['joined'] is False, e


def test_check_arrays_refuses_malformed_data():
    def bad(change):
        d = cut_map('003', (2, 2), seed=1)
        change(d)
        with pytest.raises(ValueError):
            WT.check_arrays(d, '003')

    WT.check_arrays(cut_map('003', (2, 2), seed=1), '003')  # the unchanged arrays pass
    bad(lambda d: d['y'][0].__setitem__((0, 0), 7))                         # unknown label
    bad(lambda d: d.__setitem__('x', d['x'].astype(np.uint16)))            # 16-bit bands
    bad(lambda d: d.__setitem__('x', d['x'][:, :3]))                       # three bands
    bad(lambda d: d.__setitem__('row', d['row'][::-1].copy()))             # ids no longer match their place
    bad(lambda d: d.__setitem__('col', d['col'] + GRID['003'][1]))         # outside the grid
    bad(lambda d: d['y'][1].__setitem__(slice(None), IGNORE))              # a tile without a valid pixel


def test_stale_or_truncated_data_are_refused(tmp_path):
    write_data(tmp_path, TRAIN_BLOCKS)
    WT.load_maps(tmp_path, TEST_MAPS)
    path = tmp_path / 'prep_summary.json'
    good = json.loads(path.read_text())
    for change in (lambda s: s.__setitem__('prep_version', PREP_VERSION - 1),
                   lambda s: s['maps']['003'].__setitem__('effective_tiles', 4),
                   lambda s: s['maps']['003']['pixels'].__setitem__('weed', 0)):
        s = json.loads(json.dumps(good))
        change(s)
        path.write_text(json.dumps(s))
        with pytest.raises(ValueError):
            WT.load_maps(tmp_path, TEST_MAPS)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        WT.load_maps(tmp_path, TEST_MAPS)


def test_augmentation_flips_and_half_turns_keep_shape_and_alignment(monkeypatch):
    # jitter off and band 0 set to the label: every transform must move image and label alike, keep the tile's shape,
    # and be one of identity, vertical flip, horizontal flip, half turn (the first tile is not symmetric)
    monkeypatch.setattr(WT.np.random, 'randn', lambda *shape: np.zeros(shape))
    d = cut_map('000', (1, 1), seed=3)
    d['x'][:, 0] = d['y']
    y0 = d['y'][0]
    forms = {'identity': y0, 'vertical': y0[::-1, :], 'horizontal': y0[:, ::-1], 'half turn': y0[::-1, ::-1]}
    assert len({f.tobytes() for f in forms.values()}) == 4
    ds = WT.WeedMapTiles(d, augment=True)
    np.random.seed(0)
    seen = set()
    for _ in range(60):
        img, lab = ds[0]
        assert img.shape == (5, *SHAPE) and img.dtype == torch.float32 and lab.dtype == torch.int64
        assert torch.equal(torch.round(img[0] * 255).long(), lab)
        seen |= {k for k, f in forms.items() if np.array_equal(lab.numpy(), f)}
    assert seen == set(forms)


def test_train_resume_and_test_the_final_epoch_model(tmp_path):
    data = write_data(tmp_path / 'data', TRAIN_BLOCKS)
    out, cpu = tmp_path / 'run', torch.device('cpu')
    # stopped by the time budget after the first epoch: not finished, and the test orthomosaic cannot be evaluated
    WT.train(make_args(tmp_path / 'data', out, epochs=3, budget_hours=1e-9), cpu)
    assert not (out / 'train_done.json').exists()
    assert torch.load(out / 'last.pt', weights_only=False)['epoch'] == 0
    with pytest.raises(RuntimeError):
        WT.test(make_args(tmp_path / 'data', out, stage='test'), cpu)
    for change in ({'epochs': 4}, {'seed': 1}, {'batch': 3}, {'lr': 1e-4}):  # resuming with other settings
        with pytest.raises(ValueError):
            WT.train(make_args(tmp_path / 'data', out, **{'epochs': 3, **change}), cpu)

    WT.train(make_args(tmp_path / 'data', out, epochs=3), cpu)
    hist = json.loads((out / 'history.json').read_text())
    assert [h['epoch'] for h in hist] == [0, 1, 2] and not (out / 'best.pt').exists()
    done = json.loads((out / 'train_done.json').read_text())
    assert 'reached 3 epochs' in done['reason']
    assert (done['epochs_run'], done['batch'], done['lr'], done['seed'], done['train_tiles']) == (3, 2, 1e-3, 0, 10)
    assert done['train_maps'] == list(TRAIN_MAPS) and done['prep_version'] == PREP_VERSION
    WT.train(make_args(tmp_path / 'data', out, epochs=3), cpu)  # a finished run is not trained again
    assert len(json.loads((out / 'history.json').read_text())) == 3

    WT.test(make_args(tmp_path / 'data', out, stage='test'), cpu)
    d = data['003']
    with np.load(out / 'probs_test.npz') as p:
        assert list(p['ids'].astype(str)) == list(d['ids'])
        assert p['p_weed'].shape == (3, *SHAPE) and p['p_weed'].dtype == np.float16
        assert np.all(p['p_crop'].astype(float) + p['p_weed'].astype(float) <= 1.001)
    with np.load(out / WT.TEST_LABELS) as lab:
        for k in ('ids', 'row', 'col', 'y'):
            assert np.array_equal(lab[k], d[k]), k
    seg = json.loads((out / 'segmentation_metrics.json').read_text())
    assert seg['model'] == {'weights': 'last', 'epoch': 2} and seg['test_maps'] == ['003'] and seg['test_tiles'] == 3
    cm = np.array(seg['test']['confusion'])
    # only the valid pixels are counted, each once, under its own label
    assert cm.sum() == seg['test']['valid_pixels'] == int((d['y'] != IGNORE).sum())
    assert cm.sum(1).tolist() == [int((d['y'] == k).sum()) for k in (0, 1, 2)]

    # a checkpoint that is not the final epoch is refused
    (out / 'train_done.json').write_text(json.dumps({**done, 'epochs': 4}))
    with pytest.raises(RuntimeError):
        WT.test(make_args(tmp_path / 'data', out, stage='test'), cpu)


def test_each_checkpoint_is_written_once(tmp_path, monkeypatch):
    # each save writes 0.5 GB to Drive: when the epoch that stops the loop was just checkpointed, the exit does not
    # write it again, whether training finished or the time budget stopped it
    write_data(tmp_path / 'data', TRAIN_BLOCKS)
    saves, save = [], torch.save
    monkeypatch.setattr(WT.torch, 'save', lambda obj, path: (saves.append(obj['epoch']), save(obj, path)))
    cpu = torch.device('cpu')
    WT.train(make_args(tmp_path / 'data', tmp_path / 'stopped', epochs=3, ckpt_every=1, budget_hours=1e-9), cpu)
    assert saves == [0]
    saves.clear()
    WT.train(make_args(tmp_path / 'data', tmp_path / 'done', epochs=2, ckpt_every=1), cpu)
    assert saves == [0, 1]
    done = json.loads((tmp_path / 'done' / 'train_done.json').read_text())
    assert done['torch_version'] == torch.__version__ and done['device'] == 'cpu'


def test_smoke_test_never_runs_a_model_on_the_test_orthomosaic(tmp_path):
    write_data(tmp_path / 'data', TRAIN_BLOCKS)
    out, cpu = tmp_path / 'smoke', torch.device('cpu')
    smoke = {'smoke': True, 'epochs': 1, 'max_iters': 2, 'limit': 2}
    WT.train(make_args(tmp_path / 'data', out, **smoke), cpu)
    assert not (out / 'train_done.json').exists()
    assert len(json.loads((out / 'history.json').read_text())) == 1
    WT.test(make_args(tmp_path / 'data', out, stage='test', **smoke), cpu)
    seg = json.loads((out / 'segmentation_metrics.json').read_text())
    assert seg['test_maps'] == [TRAIN_MAPS[0]] and seg['test_tiles'] == 2
    with np.load(out / 'probs_test.npz') as p:
        assert all(t.startswith(f'{TRAIN_MAPS[0]}_') for t in p['ids'].astype(str))
    assert not (out / WT.TEST_LABELS).exists() and (out / WT.labels_name(TRAIN_MAPS[0])).exists()
