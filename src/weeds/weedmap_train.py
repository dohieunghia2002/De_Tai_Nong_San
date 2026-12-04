"""Train DeepLabv3+ on WeedMap, the second dataset, and save the class probabilities of its test orthomosaic for the
decision layer. Step (b) of plan B1, with the protocol frozen before any WeedMap result (docs/BAN_GIAO_SESSION.md,
section 0, item 9, agreed with the user on 02/12/2026; no setting is changed after seeing WeedMap results):
  - data: weedmap_<map>.npz of src.weeds.weedmap (the five RedEdge-M orthomosaics); the authors' split, training on
    000, 001, 002, 004 and test on 003;
  - model and training as our own WeedsGalore runs (src.weeds.train, src.weeds.runs): DeepLabv3+ ResNet-50 with five
    input bands (here B, G, R, RE, NIR), ImageNet backbone with a new first convolution, batch 8, Adam lr 1e-3
    constant, unweighted cross-entropy, seed 0, float16 mixed precision, Gaussian jitter (sd 1/25) on inputs scaled
    to [0, 1];
  - what WeedMap changes: the bands are uint8, scaled by 1/255; tiles are 360 x 480, so the augmentation rotates by 0
    or 180 degrees only (then no flip, a vertical or a horizontal flip, as src.weeds.train); pixels outside the valid
    mask (IGNORE) count in neither the loss nor any metric;
  - no validation split and no model selection: 100 epochs, and the final-epoch model is the one evaluated. No model
    is run on the test orthomosaic before that evaluation (the smoke test of the test stage uses training tiles).

Stages (python -m src.weeds.weedmap_train --stage ... --data <dir with weedmap_<map>.npz, prep_summary.json> --out <dir>):
  check  before training (CPU, seconds): the arrays as src.weeds.weedmap writes them and as prep_summary.json counts
         them (an error stops here), then two checks that change nothing and are recorded in data_checks.json: the
         tiles with crop or weed labels per orthomosaic against the README's effective tiles (hypothesis of
         03/12/2026: the README counts only those), and whether the edges of tiles that the grid places side by side
         join up (frame = row * columns + column, which the checkerboard calibration split of step (c) relies on).
  train  100 epochs; resumes from <out>/last.pt and stops safely before --budget-hours. No best.pt: last.pt is the
         model.
  test   the final-epoch model on 003, once training has finished: IoU per class and mIoU over the valid pixels
         (segmentation_metrics.json), probs_test.npz (ids, p_crop, p_weed in float16, as for WeedsGalore) and
         weedmap_003_labels.npz (ids, row, col, y of 003) for the decision layer, which runs locally (step c).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.weeds.data import CLASSES3
from src.weeds.model import DeepLabV3Plus
from src.weeds.train import confusion, grad_scaler, iou_from_confusion, seed_worker, torch_load
from src.weeds.weedmap import (BANDS, EFFECTIVE_TILES, GRID, IGNORE, MAPS, PREP_VERSION, TEST_MAPS, TILE_H, TILE_W,
                               TRAIN_MAPS)

SHAPE = (TILE_H, TILE_W)  # read when called, so that tests can use small tiles
EPOCHS, BATCH, LR, SEED = 100, 8, 1e-3, 0  # the frozen protocol
LABEL_VALUES = (0, 1, 2, IGNORE)
KEYS = ('ids', 'row', 'col', 'x', 'y')


def labels_name(m):
    """File of the labels of orthomosaic m written by the test stage (the decision layer reads it locally)."""
    return f'weedmap_{m}_labels.npz'


TEST_LABELS = labels_name(TEST_MAPS[0])


def write_json(path, obj):
    Path(path).write_bytes((json.dumps(obj, indent=1) + '\n').encode('utf-8'))  # LF on every OS


# ----------------------------------------------------------------------------------------------------------- data
def load_map(data_dir, m):
    with np.load(Path(data_dir) / f'weedmap_{m}.npz') as d:
        return {'ids': d['ids'].astype(str), 'row': d['row'], 'col': d['col'], 'x': d['x'], 'y': d['y']}


def label_counts(y):
    """Pixels per label, named as in prep_summary.json."""
    n = np.bincount(y.ravel(), minlength=256)
    return {'background': int(n[0]), 'crop': int(n[1]), 'weed': int(n[2]), 'ignored': int(n[IGNORE])}


def check_arrays(d, m):
    """Raise unless the arrays of orthomosaic m are as src.weeds.weedmap writes them: x (N, 5, H, W) uint8, y (N, H, W)
    uint8 holding only 0, 1, 2 and IGNORE, a valid pixel in every tile, and ids named after the tile's place in the
    grid (frame = row * columns + column), each once."""
    n, (rows, cols) = len(d['ids']), GRID[m]
    x, y, row, col = d['x'], d['y'], np.asarray(d['row']), np.asarray(d['col'])
    if n == 0:
        raise ValueError(f'{m}: no tile')
    if x.dtype != np.uint8 or x.shape != (n, len(BANDS), *SHAPE):
        raise ValueError(f'{m}: x {x.shape} {x.dtype}, expected ({n}, {len(BANDS)}, {SHAPE[0]}, {SHAPE[1]}) uint8')
    if y.dtype != np.uint8 or y.shape != (n, *SHAPE):
        raise ValueError(f'{m}: y {y.shape} {y.dtype}, expected ({n}, {SHAPE[0]}, {SHAPE[1]}) uint8')
    values = np.flatnonzero(np.bincount(y.ravel(), minlength=256)).tolist()
    if not set(values) <= set(LABEL_VALUES):
        raise ValueError(f'{m}: label values {values}, expected only {LABEL_VALUES}')
    if row.shape != (n,) or col.shape != (n,) or row.min() < 0 or row.max() >= rows or col.min() < 0 or \
            col.max() >= cols:
        raise ValueError(f'{m}: row or col missing or outside the {rows} x {cols} grid')
    names = [f'{m}_frame{r * cols + c:04d}' for r, c in zip(row.tolist(), col.tolist())]
    if list(d['ids']) != names or len(set(names)) != n:
        raise ValueError(f'{m}: tile ids that do not follow the tile\'s place in the grid, or repeat')
    empty = np.flatnonzero(~(y != IGNORE).any(axis=(1, 2)))
    if len(empty):
        raise ValueError(f'{m}: tiles without a valid pixel: {d["ids"][empty].tolist()}')


def check_prep(data_dir, parts):
    """Raise unless prep_summary.json, written with the npz files, is of this PREP_VERSION and counts the same tiles and
    label pixels as the arrays read (parts: {map: arrays}), so that a stale or truncated file is never used."""
    path = Path(data_dir) / 'prep_summary.json'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: copy it with the npz files')
    s = json.loads(path.read_text(encoding='utf-8'))
    if s.get('prep_version') != PREP_VERSION:
        raise ValueError(f'{path}: preparation version {s.get("prep_version")}, expected {PREP_VERSION}: prepare the '
                         'data again (colab_weedmap_data.ipynb)')
    for m, d in parts.items():
        saved, counts = s['maps'][m], label_counts(d['y'])
        if saved['effective_tiles'] != len(d['ids']) or saved['pixels'] != counts:
            raise ValueError(f'{m}: the npz file holds {len(d["ids"])} tiles and pixels {counts}, prep_summary.json '
                             f'{saved["effective_tiles"]} and {saved["pixels"]}')


def load_maps(data_dir, maps):
    """The tiles of the given orthomosaics, checked (check_arrays, check_prep) and joined in the given order."""
    parts = {m: load_map(data_dir, m) for m in maps}
    for m, d in parts.items():
        check_arrays(d, m)
    check_prep(data_dir, parts)
    return {k: np.concatenate([d[k] for d in parts.values()]) for k in KEYS}


class WeedMapTiles(Dataset):
    """Training tiles, inputs scaled to [0, 1] (uint8 / 255), labels as stored (IGNORE kept). The augmentation of
    src.weeds.train with the rotations that keep a 360 x 480 tile's shape: 0 or 180 degrees, then no flip, a vertical
    or a horizontal flip, then Gaussian jitter of sd 1/25."""

    def __init__(self, d, augment):
        self.x, self.y, self.augment = d['x'], d['y'], augment

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.x[i].astype(np.float32) / 255.0
        lab = self.y[i]
        if self.augment:
            k = 2 * np.random.randint(2)  # 0 or 180 degrees: 90 would turn a 360 x 480 tile into 480 x 360
            img, lab = np.rot90(img, k, axes=(1, 2)), np.rot90(lab, k)
            flip = np.random.randint(3)  # 0 none, 1 vertical, 2 horizontal
            if flip == 1:
                img, lab = img[:, ::-1, :], lab[::-1, :]
            elif flip == 2:
                img, lab = img[:, :, ::-1], lab[:, ::-1]
            img = img + np.random.randn(*img.shape).astype(np.float32) / 25
        return (torch.from_numpy(np.ascontiguousarray(img)),
                torch.from_numpy(np.ascontiguousarray(lab).astype(np.int64)))


# ---------------------------------------------------------------------------------------------- checks (stage check)
def _line(d, valid, i, k, across_columns):
    """Bands (5, L) as int16 and validity (L,) of the k-th pixel column (across_columns) or row of tile i."""
    if across_columns:
        return d['x'][i][:, :, k].astype(np.int16), valid[i][:, k]
    return d['x'][i][:, k, :].astype(np.int16), valid[i][k, :]


def edge_continuity(d):
    """Whether the edges of tiles that the grid places side by side join up. For each tile and its right neighbour
    (row, col + 1), and its lower neighbour (row + 1, col), the mean absolute difference (uint8 units, over the five
    bands and the edge pixels valid in all tiles compared) between: the two pixel lines that meet at the seam
    ('seam'); the last two pixel lines inside the tile at the same places ('inner'); the tile's last line and the
    first line of the tile two places further on, which is never its neighbour ('two_apart'). With the right numbering
    (frame = row * columns + column, src.weeds.weedmap) a seam differs about as little as two neighbouring lines inside
    a tile; with a wrong one, as much as lines that do not meet. joined: the seam difference is nearer 'inner' than
    'two_apart' (None when no pair could be compared)."""
    valid = d['y'] != IGNORE
    at = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(d['row'], d['col']))}
    bands = d['x'].shape[1]
    out = {}
    for name, (dr, dc) in (('horizontal', (0, 1)), ('vertical', (1, 0))):
        across = dc == 1  # horizontal neighbours meet along pixel columns
        total = {'seam': 0, 'inner': 0, 'two_apart': 0}
        pixels = {'seam': 0, 'two_apart': 0}
        pairs = 0
        for (r, c), i in at.items():
            last, v_last = _line(d, valid, i, -1, across)
            j = at.get((r + dr, c + dc))
            if j is not None:
                prev, v_prev = _line(d, valid, i, -2, across)
                first, v_first = _line(d, valid, j, 0, across)
                ok = v_last & v_prev & v_first
                total['seam'] += int(np.abs(last - first)[:, ok].sum())
                total['inner'] += int(np.abs(last - prev)[:, ok].sum())
                pixels['seam'] += int(ok.sum())
                pairs += bool(ok.any())  # pairs with an edge pixel valid in both tiles
            k = at.get((r + 2 * dr, c + 2 * dc))
            if k is not None:
                far, v_far = _line(d, valid, k, 0, across)
                ok = v_last & v_far
                total['two_apart'] += int(np.abs(last - far)[:, ok].sum())
                pixels['two_apart'] += int(ok.sum())
        denom = {'seam': pixels['seam'], 'inner': pixels['seam'], 'two_apart': pixels['two_apart']}
        mean = {key: total[key] / (bands * denom[key]) if denom[key] else None for key in total}
        joined = (None if None in mean.values() else
                  bool(abs(mean['seam'] - mean['inner']) < abs(mean['seam'] - mean['two_apart'])))
        out[name] = {'pairs': pairs, 'seam_pixels': pixels['seam'], 'two_apart_pixels': pixels['two_apart'], **mean,
                     'joined': joined}
    return out


def data_checks(data_dir, maps=MAPS):
    """Every orthomosaic: the arrays checked (an error raises), the tiles with crop or weed labels against the README's
    effective tiles, and edge_continuity. Neither of the last two changes the protocol."""
    parts = {m: load_map(data_dir, m) for m in maps}
    for m, d in parts.items():
        check_arrays(d, m)
    check_prep(data_dir, parts)
    report = {'prep_version': PREP_VERSION, 'maps': {}}
    for m, d in parts.items():
        y = d['y']
        crop, weed = (y == 1).any(axis=(1, 2)), (y == 2).any(axis=(1, 2))
        report['maps'][m] = {'role': 'test' if m in TEST_MAPS else 'train', 'tiles': len(y),
                             'tiles_with_crop_or_weed': int((crop | weed).sum()), 'tiles_with_weed': int(weed.sum()),
                             'effective_tiles_readme': EFFECTIVE_TILES[m], 'pixels': label_counts(y),
                             'edges': edge_continuity(d)}
    found = report['maps'].values()
    report['readme_counts_tiles_with_crop_or_weed'] = all(v['tiles_with_crop_or_weed'] == v['effective_tiles_readme']
                                                          for v in found)
    report['grid_numbering_confirmed'] = all(e['joined'] is True for v in found for e in v['edges'].values())
    return report


def check(args):
    report = data_checks(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'data_checks.json', report)

    def num(v):
        return '-' if v is None else f'{v:.2f}'

    for m, v in report['maps'].items():
        print(f"{m} ({v['role']}): {v['tiles']} tiles, {v['tiles_with_crop_or_weed']} with crop or weed (README: "
              f"{v['effective_tiles_readme']} effective tiles), {v['tiles_with_weed']} with weed")
        for name, e in v['edges'].items():
            print(f"    {name} edges, mean |difference| over {e['pairs']} pairs: seam {num(e['seam'])}, inside a tile "
                  f"{num(e['inner'])}, two tiles apart {num(e['two_apart'])} -> "
                  f"{'joined' if e['joined'] else 'NOT joined' if e['joined'] is False else 'not measured'}")
    print('README effective tiles = tiles with crop or weed:', report['readme_counts_tiles_with_crop_or_weed'])
    print('grid numbering (frame = row * columns + column) confirmed by the tile edges:',
          report['grid_numbering_confirmed'])
    print('(neither check stops training or changes the protocol) | written:', out / 'data_checks.json')
    return report


# ---------------------------------------------------------------------------------------------------- stage train
def train(args, dev):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'train_done.json').exists():
        print('training already finished:', (out / 'train_done.json').read_text())
        return
    tr = load_maps(args.data, TRAIN_MAPS)
    model = DeepLabV3Plus(len(BANDS), 3, pretrained_backbone=not args.no_pretrained).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = grad_scaler()
    # settings a resumed run must share with the checkpoint it resumes from
    config = {'batch': args.batch, 'lr': args.lr, 'seed': args.seed, 'epochs': args.epochs,
              'train_maps': list(TRAIN_MAPS), 'pretrained_backbone': not args.no_pretrained}
    gen = torch.Generator().manual_seed(args.seed)  # draws the shuffling order and the worker seeds; saved in last.pt
    start, history = 0, []
    if (out / 'last.pt').exists():
        ck = torch_load(out / 'last.pt', dev)
        if ck['config'] != config:
            raise ValueError(f'{out / "last.pt"} was written with settings {ck["config"]}, this run has {config}: '
                             'use a new output folder')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        scaler.load_state_dict(ck['scaler'])
        gen.set_state(ck['gen'].cpu())  # map_location moved it to the GPU; a CPU generator needs a CPU tensor
        start, history = ck['epoch'] + 1, ck['history']
        print(f'resumed after epoch {ck["epoch"]}')
    loader = DataLoader(WeedMapTiles(tr, augment=True), batch_size=args.batch, shuffle=True, drop_last=True,
                        num_workers=args.workers, worker_init_fn=seed_worker, pin_memory=dev.type == 'cuda',
                        generator=gen)
    if len(loader) == 0:
        raise ValueError(f'{len(tr["ids"])} training tiles do not fill one batch of {args.batch}')
    print(f'training on {len(tr["ids"])} tiles of {", ".join(TRAIN_MAPS)}: {len(loader)} iterations per epoch')

    saved = None  # the epoch last.pt was last written at in this session

    def save_last(epoch):
        nonlocal saved
        tmp = out / 'last.tmp'
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(),
                    'gen': gen.get_state(), 'config': config, 'epoch': epoch, 'history': history}, tmp)
        tmp.replace(out / 'last.pt')
        saved = epoch

    t0, finished, reason, epoch = time.time(), False, '', None
    for epoch in range(start, args.epochs):
        model.train()
        te, losses = time.time(), []
        cm = torch.zeros(3, 3, dtype=torch.long, device=dev)  # running confusion over the augmented batches
        for it, (x, y) in enumerate(loader):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
                logits = model(x)
                loss = F.cross_entropy(logits, y, ignore_index=IGNORE)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
            with torch.no_grad():
                keep = y != IGNORE
                cm += confusion(logits.argmax(1)[keep], y[keep])
            if args.max_iters and it + 1 >= args.max_iters:
                break
        secs = time.time() - te
        fit = iou_from_confusion(cm.cpu())
        history.append({'epoch': epoch, 'lr': args.lr, 'train_loss': float(np.mean(losses)),
                        'train_miou_running': fit['miou'], **{f'train_{c}_running': fit[c] for c in CLASSES3},
                        'seconds': secs})
        if (epoch + 1) % args.ckpt_every == 0:
            save_last(epoch)
        write_json(out / 'history.json', history)
        mem = f' | peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB' if dev.type == 'cuda' else ''
        print(f'epoch {epoch:3d} | loss {history[-1]["train_loss"]:.4f} | running train mIoU {fit["miou"]:.2f} '
              f'(crop {fit["crop"]:.1f}, weed {fit["weed"]:.1f}) | {secs:.0f} s{mem}', flush=True)
        if epoch == start and epoch + 1 < args.epochs:
            left = args.epochs - epoch - 1
            print(f'one epoch took {secs:.0f} s: the {left} epochs left need about {left * secs / 60:.0f} min; this '
                  f'session trains for at most {args.budget_hours:.2f} h', flush=True)
        # (the last epoch is done whatever the clock says: it ends the loop through the else below)
        if epoch + 1 < args.epochs and time.time() - t0 + 1.5 * secs > args.budget_hours * 3600:
            reason = f'time budget of {args.budget_hours} h reached: rerun to resume'
            break
    else:
        finished, reason = True, f'reached {args.epochs} epochs'
    if epoch is not None and epoch != saved:
        save_last(epoch)  # checkpoint on exit, whatever stopped the loop (once: each save is 0.5 GB on Drive)
    print(reason)
    if finished and not args.smoke:
        write_json(out / 'train_done.json', {
            'reason': reason, 'epochs_run': len(history), 'epochs': args.epochs, 'batch': args.batch, 'lr': args.lr,
            'lr_schedule': 'constant', 'seed': args.seed, 'train_maps': list(TRAIN_MAPS),
            'train_tiles': len(tr['ids']), 'prep_version': PREP_VERSION,
            'model': f'DeepLabv3+ ResNet-50, input bands {", ".join(BANDS)}',
            'pretrained_backbone': not args.no_pretrained, 'input_scaling': 'uint8 / 255',
            'augmentation': 'rotation by 0 or 180 degrees, then no / vertical / horizontal flip, Gaussian jitter sd 1/25',
            'loss': 'unweighted cross-entropy over the valid pixels', 'mixed_precision': 'float16 autocast on GPU',
            'evaluated_model': 'final epoch (no validation split, no model selection)',
            # the session that finished training (the notebook's printed output is not kept)
            'torch_version': torch.__version__,
            'device': torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})


# ----------------------------------------------------------------------------------------------------- stage test
@torch.no_grad()
def predict(model, d, dev, batch=2, limit=None):
    """Confusion matrix over the valid pixels (IoU per class, mIoU) and P(crop), P(weed) of every pixel in float16;
    float16 autocast on a GPU, as in training and in src.weeds.train.evaluate."""
    model.eval()
    n = len(d['x']) if limit is None else min(limit, len(d['x']))
    cm = torch.zeros(3, 3, dtype=torch.long, device=dev)
    probs = []
    for i in range(0, n, batch):
        x = torch.from_numpy(d['x'][i:i + batch].astype(np.float32) / 255.0).to(dev)
        lab = torch.from_numpy(d['y'][i:i + batch].astype(np.int64)).to(dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
            logits = model(x)
        p = torch.softmax(logits.float(), dim=1)
        keep = lab != IGNORE
        cm += confusion(p.argmax(1)[keep], lab[keep])
        probs.append(p[:, 1:].half().cpu().numpy())  # P(crop), P(weed)
    res = iou_from_confusion(cm.cpu())
    res['confusion'] = cm.cpu().tolist()
    res['valid_pixels'] = int(cm.sum())
    return res, np.concatenate(probs)


def test(args, dev):
    """The final-epoch model (last.pt) on the test orthomosaic, only once training has finished. A smoke test runs the
    same code on the first training tiles instead, so that no model sees the test orthomosaic before the real
    evaluation."""
    out = Path(args.out)
    ck = torch_load(out / 'last.pt', torch.device('cpu'))
    if args.smoke:
        maps = TRAIN_MAPS[:1]
    else:
        done = out / 'train_done.json'
        if not done.exists():
            raise RuntimeError(f'{done} not found: the test orthomosaic is evaluated with the final-epoch model only, '
                               'after training has finished')
        epochs = json.loads(done.read_text(encoding='utf-8'))['epochs']
        if ck['epoch'] != epochs - 1:
            raise RuntimeError(f'{out / "last.pt"} holds epoch {ck["epoch"]}, not the final epoch {epochs - 1}')
        maps = TEST_MAPS
    model = DeepLabV3Plus(len(BANDS), 3, pretrained_backbone=False)
    model.load_state_dict(ck['model'])
    model.to(dev)
    d = load_maps(args.data, maps)
    res, probs = predict(model, d, dev, limit=args.limit)
    n = len(probs)
    np.savez_compressed(out / 'probs_test.npz', ids=d['ids'][:n], p_crop=probs[:, 0], p_weed=probs[:, 1])
    np.savez_compressed(out / labels_name(maps[0]), **{k: d[k][:n] for k in ('ids', 'row', 'col', 'y')})
    write_json(out / 'segmentation_metrics.json', {'model': {'weights': 'last', 'epoch': ck['epoch']},
                                                   'test_maps': list(maps), 'test_tiles': n, 'test': res})
    print(f'{"smoke test on training tiles " if args.smoke else ""}{", ".join(maps)}, {n} tiles, model of epoch '
          f'{ck["epoch"]}: mIoU {res["miou"]:.2f} | background {res["background"]:.2f}, crop {res["crop"]:.2f}, '
          f'weed {res["weed"]:.2f} over {res["valid_pixels"]} valid pixels')


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--stage', choices=['check', 'train', 'test'], required=True)
    ap.add_argument('--data', required=True, help='folder with weedmap_<map>.npz and prep_summary.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--batch', type=int, default=BATCH)
    ap.add_argument('--lr', type=float, default=LR)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--ckpt-every', type=int, default=10,
                    help='write last.pt (about 0.5 GB) every N epochs and on exit; on Drive each replaced copy may '
                         'stay in the Trash, so not every epoch')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--budget-hours', type=float, default=3.5)
    ap.add_argument('--max-iters', type=int, default=0, help='stop each epoch after this many iterations (smoke test)')
    ap.add_argument('--limit', type=int, default=None, help='test stage: only the first N tiles (smoke test)')
    ap.add_argument('--smoke', action='store_true',
                    help='1 epoch of 2 iterations, nothing marked finished; the test stage runs on 2 training tiles')
    ap.add_argument('--no-pretrained', action='store_true', help='random backbone (local tests only; skips download)')
    return ap


def main():
    args = parser().parse_args()
    if args.smoke:
        args.epochs, args.max_iters, args.limit = 1, 2, 2
    if args.stage == 'check':
        check(args)
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '')
    if args.stage == 'train':
        train(args, dev)
    else:
        test(args, dev)


if __name__ == '__main__':
    main()
