"""WeedMap with a validation orthomosaic (src.weeds.weedmap_val) on the small arrays of test_weedmap_train (CPU, a few
seconds): 004 is held out of training and used only to select the epoch (highest validation mIoU, the earliest on
ties), the selected weights are those of that epoch even across a resumed session, and the test stage evaluates both
the selected and the final-epoch model on 003 only once training has finished; a smoke test never touches 003."""
import json
import random

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from src.weeds import weedmap_train as WT  # noqa: E402
from src.weeds import weedmap_val as WV  # noqa: E402
from src.weeds.weedmap import IGNORE, TEST_MAPS  # noqa: E402
from test_weedmap_train import SHAPE, TRAIN_BLOCKS, make_args, write_data  # noqa: E402

CPU = torch.device('cpu')


@pytest.fixture(autouse=True)
def small_tiles(monkeypatch):
    monkeypatch.setattr(WT, 'SHAPE', SHAPE)


def fake_validation(monkeypatch, mious):
    """The validation mIoU of the k-th validation call is mious[k] (the real one otherwise); the weights seen at each
    validation call and the maps every load asks for are recorded."""
    seen, loads = [], []
    predict, load_maps = WT.predict, WT.load_maps

    def fake(model, d, dev, **kw):
        res, probs = predict(model, d, dev, **kw)
        if all(t.startswith(f'{WV.VAL_MAPS[0]}_') for t in d['ids'].astype(str)):
            seen.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            res = dict(res, miou=mious[len(seen) - 1])
        return res, probs

    monkeypatch.setattr(WT, 'predict', fake)
    monkeypatch.setattr(WT, 'load_maps', lambda data, maps: (loads.append(tuple(maps)), load_maps(data, maps))[1])
    return seen, loads


def same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def test_validation_selects_the_earliest_best_epoch_across_a_resumed_session(tmp_path, monkeypatch):
    data = write_data(tmp_path / 'data', TRAIN_BLOCKS)
    seen, loads = fake_validation(monkeypatch, [50.0, 70.0, 70.0])  # epoch 1 and 2 tie: epoch 1 is selected
    out = tmp_path / 'run'
    # stopped by the time budget after the first epoch: not finished, and 003 cannot be evaluated
    WV.train(make_args(tmp_path / 'data', out, epochs=3, budget_hours=1e-9), CPU)
    assert not (out / 'train_done.json').exists()
    ck = torch.load(out / 'last.pt', weights_only=False)
    assert ck['epoch'] == 0 and ck['best']['epoch'] == 0 and same_weights(ck['best']['model'], seen[0])
    with pytest.raises(RuntimeError):
        WV.test(make_args(tmp_path / 'data', out, stage='test'), CPU)
    with pytest.raises(ValueError):  # resuming with other settings
        WV.train(make_args(tmp_path / 'data', out, epochs=3, seed=1), CPU)

    WV.train(make_args(tmp_path / 'data', out, epochs=3), CPU)
    hist = json.loads((out / 'history.json').read_text())
    assert [h['epoch'] for h in hist] == [0, 1, 2] and [h['val_miou'] for h in hist] == [50.0, 70.0, 70.0]
    ck = torch.load(out / 'last.pt', weights_only=False)
    assert ck['best']['epoch'] == 1 and ck['best']['val_miou'] == 70.0
    assert same_weights(ck['best']['model'], seen[1]) and not same_weights(ck['best']['model'], seen[2])
    assert same_weights(ck['model'], seen[2])
    done = json.loads((out / 'train_done.json').read_text())
    assert (done['selected_epoch'], done['selected_val_miou']) == (1, 70.0)
    assert done['train_maps'] == ['000', '001', '002'] and done['val_maps'] == ['004']
    n_fit = sum(r * c for m, (r, c) in TRAIN_BLOCKS.items() if m in WV.FIT_MAPS)
    assert (done['train_tiles'], done['val_tiles']) == (n_fit, TRAIN_BLOCKS['004'][0] * TRAIN_BLOCKS['004'][1])
    # training read only 000-002 and 004, never 003; 004 only as the validation set
    assert set(loads) == {WV.FIT_MAPS, WV.VAL_MAPS} and WV.VAL_MAPS[0] not in WV.FIT_MAPS
    WV.train(make_args(tmp_path / 'data', out, epochs=3), CPU)  # a finished run is not trained again
    assert len(json.loads((out / 'history.json').read_text())) == 3

    WV.test(make_args(tmp_path / 'data', out, stage='test'), CPU)
    d = data['003']
    probs = {}
    for name, folder, epoch in (('selected', out, 1), ('last', out / 'last', 2)):
        seg = json.loads((folder / 'segmentation_metrics.json').read_text())
        assert seg['model']['weights'] == name and seg['model']['epoch'] == epoch
        assert seg['model']['val_miou'] == hist[epoch]['val_miou'] and seg['test_maps'] == list(TEST_MAPS)
        cm = np.array(seg['test']['confusion'])
        assert cm.sum() == seg['test']['valid_pixels'] == int((d['y'] != IGNORE).sum())
        with np.load(folder / 'probs_test.npz') as p:
            assert list(p['ids'].astype(str)) == list(d['ids']) and p['p_weed'].dtype == np.float16
            probs[name] = p['p_weed'].astype(float)
        with np.load(folder / WT.TEST_LABELS) as lab:
            assert all(np.array_equal(lab[k], d[k]) for k in ('ids', 'row', 'col', 'y'))
    assert not np.array_equal(probs['selected'], probs['last'])  # two different models were evaluated

    (out / 'train_done.json').write_text(json.dumps({**done, 'epochs': 4}))  # not the final epoch: refused
    with pytest.raises(RuntimeError):
        WV.test(make_args(tmp_path / 'data', out, stage='test'), CPU)


def test_training_is_the_frozen_protocol_plus_a_validation(tmp_path, monkeypatch):
    """Given the same training orthomosaics, WV.train updates the weights exactly as WT.train, the code of the
    reported 100-epoch run: the validation after each epoch draws no random number and changes nothing in training.
    So the only differences of this analysis are the ones of its protocol (004 held out, the epoch selected)."""
    write_data(tmp_path / 'data', TRAIN_BLOCKS)
    monkeypatch.setattr(WV, 'FIT_MAPS', WT.TRAIN_MAPS)  # 000, 001, 002 and 004, as the reported run

    def train(f, out):
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        f(make_args(tmp_path / 'data', out, epochs=2), CPU)
        return torch.load(out / 'last.pt', weights_only=False)

    a, b = train(WT.train, tmp_path / 'reported'), train(WV.train, tmp_path / 'with_validation')
    assert same_weights(a['model'], b['model'])
    keys = ['train_loss', 'train_miou_running', 'train_weed_running']
    assert [[h[k] for k in keys] for h in a['history']] == [[h[k] for k in keys] for h in b['history']]
    assert all('val_miou' in h for h in b['history'])


def test_smoke_test_never_runs_a_model_on_the_test_orthomosaic(tmp_path, monkeypatch):
    write_data(tmp_path / 'data', TRAIN_BLOCKS)
    _, loads = fake_validation(monkeypatch, [60.0])
    out = tmp_path / 'smoke'
    smoke = {'smoke': True, 'epochs': 1, 'max_iters': 2, 'limit': 2}
    WV.train(make_args(tmp_path / 'data', out, **smoke), CPU)
    assert not (out / 'train_done.json').exists()
    WV.test(make_args(tmp_path / 'data', out, stage='test', **smoke), CPU)
    assert all(TEST_MAPS[0] not in maps for maps in loads)
    for folder in (out, out / 'last'):
        seg = json.loads((folder / 'segmentation_metrics.json').read_text())
        assert seg['test_maps'] == [WV.FIT_MAPS[0]] and seg['test_tiles'] == 2
        assert not (folder / WT.TEST_LABELS).exists()
