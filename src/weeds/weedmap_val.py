"""WeedMap with a validation orthomosaic: the training of src.weeds.weedmap_train with 004 held out to select the epoch,
as reviewer 4 of FTNCT-09 asked (Sect. 4.2 of the Procedia paper). Protocol frozen on 22/12/2026, before this code
and any of its results (docs/BAN_GIAO_SESSION.md, section 0, item 12); the reported 100-epoch run of
src.weeds.weedmap_train is unchanged:
  - every setting of src.weeds.weedmap_train (model, batch 8, Adam lr 1e-3 constant, seed 0, augmentation, float16,
    100 epochs), but trained on 000, 001 and 002 only; 004, the smallest training orthomosaic (82 of its 455 tiles),
    is the validation set, chosen by its size before any result;
  - after every epoch, the mIoU over the valid pixels of 004 (no augmentation); the selected model is the epoch with
    the highest validation mIoU (the earliest on ties);
  - once training has finished, 003 is evaluated once with the selected model (the main result of this analysis) and
    with this run's final-epoch model (to separate the effect of training without 004 from that of the selection).

Stages (python -m src.weeds.weedmap_val --stage ... --data <dir with weedmap_<map>.npz, prep_summary.json> --out <dir>):
  train  100 epochs, each followed by the validation mIoU; resumes from <out>/last.pt, which also holds the weights
         of the model selected so far, and stops safely before --budget-hours.
  test   both models on 003, once training has finished: probs_test.npz, segmentation_metrics.json and
         weedmap_003_labels.npz of the selected model in <out>, the same of the final-epoch model in <out>/last.
         The decision layer then runs locally on each folder: python -m src.weeds.weedmap_decision --run <folder>.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.weeds import weedmap_train as WT
from src.weeds.data import CLASSES3
from src.weeds.model import DeepLabV3Plus
from src.weeds.train import confusion, grad_scaler, iou_from_confusion, seed_worker, torch_load
from src.weeds.weedmap import BANDS, IGNORE, PREP_VERSION, TEST_MAPS, TRAIN_MAPS

VAL_MAPS = ('004',)  # the smallest training orthomosaic
FIT_MAPS = tuple(m for m in TRAIN_MAPS if m not in VAL_MAPS)
SELECTION = 'highest validation mIoU over the epochs (the earliest on ties)'


def cpu_copy(state):
    return {k: v.detach().to('cpu', copy=True) for k, v in state.items()}


# ---------------------------------------------------------------------------------------------------- stage train
def train(args, dev):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'train_done.json').exists():
        print('training already finished:', (out / 'train_done.json').read_text())
        return
    tr, va = WT.load_maps(args.data, FIT_MAPS), WT.load_maps(args.data, VAL_MAPS)
    model = DeepLabV3Plus(len(BANDS), 3, pretrained_backbone=not args.no_pretrained).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = grad_scaler()
    # settings a resumed run must share with the checkpoint it resumes from
    config = {'batch': args.batch, 'lr': args.lr, 'seed': args.seed, 'epochs': args.epochs,
              'train_maps': list(FIT_MAPS), 'val_maps': list(VAL_MAPS),
              'pretrained_backbone': not args.no_pretrained}
    gen = torch.Generator().manual_seed(args.seed)  # draws the shuffling order and the worker seeds; saved in last.pt
    start, history, best = 0, [], {'epoch': None, 'val_miou': -1.0, 'model': None}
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
        best = {**ck['best'], 'model': cpu_copy(ck['best']['model'])}
        print(f'resumed after epoch {ck["epoch"]} (selected so far: epoch {best["epoch"]}, validation mIoU '
              f'{best["val_miou"]:.2f})')
    loader = DataLoader(WT.WeedMapTiles(tr, augment=True), batch_size=args.batch, shuffle=True, drop_last=True,
                        num_workers=args.workers, worker_init_fn=seed_worker, pin_memory=dev.type == 'cuda',
                        generator=gen)
    if len(loader) == 0:
        raise ValueError(f'{len(tr["ids"])} training tiles do not fill one batch of {args.batch}')
    print(f'training on {len(tr["ids"])} tiles of {", ".join(FIT_MAPS)}: {len(loader)} iterations per epoch; '
          f'validation on {len(va["ids"])} tiles of {", ".join(VAL_MAPS)}')

    saved = None  # the epoch last.pt was last written at in this session

    def save_last(epoch):
        nonlocal saved
        tmp = out / 'last.tmp'
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(),
                    'gen': gen.get_state(), 'config': config, 'epoch': epoch, 'history': history, 'best': best}, tmp)
        tmp.replace(out / 'last.pt')  # one file, so the selected weights always match the history saved with them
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
        val, _ = WT.predict(model, va, dev, batch=args.batch, limit=args.limit)  # model.eval(); no augmentation
        if val['miou'] > best['val_miou']:  # strictly higher: the earliest epoch wins a tie
            best = {'epoch': epoch, 'val_miou': val['miou'], 'model': cpu_copy(model.state_dict())}
        history.append({'epoch': epoch, 'lr': args.lr, 'train_loss': float(np.mean(losses)),
                        'train_miou_running': fit['miou'], **{f'train_{c}_running': fit[c] for c in CLASSES3},
                        'val_miou': val['miou'], **{f'val_{c}': val[c] for c in CLASSES3},
                        'seconds': secs, 'seconds_with_val': time.time() - te})
        if (epoch + 1) % args.ckpt_every == 0:
            save_last(epoch)
        WT.write_json(out / 'history.json', history)
        mem = f' | peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB' if dev.type == 'cuda' else ''
        print(f'epoch {epoch:3d} | loss {history[-1]["train_loss"]:.4f} | running train mIoU {fit["miou"]:.2f} | '
              f'val mIoU {val["miou"]:.2f} (weed {val["weed"]:.1f}; best {best["val_miou"]:.2f} at epoch '
              f'{best["epoch"]}) | {history[-1]["seconds_with_val"]:.0f} s{mem}', flush=True)
        secs = history[-1]['seconds_with_val']
        if epoch == start and epoch + 1 < args.epochs:
            left = args.epochs - epoch - 1
            print(f'one epoch with its validation took {secs:.0f} s: the {left} epochs left need about '
                  f'{left * secs / 60:.0f} min; this session trains for at most {args.budget_hours:.2f} h', flush=True)
        # (the last epoch is done whatever the clock says: it ends the loop through the else below)
        if epoch + 1 < args.epochs and time.time() - t0 + 1.5 * secs > args.budget_hours * 3600:
            reason = f'time budget of {args.budget_hours} h reached: rerun to resume'
            break
    else:
        finished, reason = True, f'reached {args.epochs} epochs'
    if epoch is not None and epoch != saved:
        save_last(epoch)  # checkpoint on exit, whatever stopped the loop (once: each save is about 0.7 GB on Drive)
    print(reason)
    if finished and not args.smoke:
        WT.write_json(out / 'train_done.json', {
            'reason': reason, 'epochs_run': len(history), 'epochs': args.epochs, 'batch': args.batch, 'lr': args.lr,
            'lr_schedule': 'constant', 'seed': args.seed, 'train_maps': list(FIT_MAPS), 'val_maps': list(VAL_MAPS),
            'train_tiles': len(tr['ids']), 'val_tiles': len(va['ids']), 'prep_version': PREP_VERSION,
            'model': f'DeepLabv3+ ResNet-50, input bands {", ".join(BANDS)}',
            'pretrained_backbone': not args.no_pretrained, 'input_scaling': 'uint8 / 255',
            'augmentation': 'rotation by 0 or 180 degrees, then no / vertical / horizontal flip, Gaussian jitter sd 1/25',
            'loss': 'unweighted cross-entropy over the valid pixels', 'mixed_precision': 'float16 autocast on GPU',
            'selection': SELECTION, 'selected_epoch': best['epoch'], 'selected_val_miou': best['val_miou'],
            'evaluated_models': 'selected (main) and final epoch (in last/)',
            # the session that finished training (the notebook's printed output is not kept)
            'torch_version': torch.__version__,
            'device': torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})


# ----------------------------------------------------------------------------------------------------- stage test
def test(args, dev):
    """The selected and the final-epoch model on the test orthomosaic, only once training has finished. A smoke test
    runs the same code on the first training tiles instead, so that no model sees 003 before the real evaluation."""
    out = Path(args.out)
    ck = torch_load(out / 'last.pt', torch.device('cpu'))
    if args.smoke:
        maps = FIT_MAPS[:1]
    else:
        done = out / 'train_done.json'
        if not done.exists():
            raise RuntimeError(f'{done} not found: 003 is evaluated only after training has finished')
        epochs = json.loads(done.read_text(encoding='utf-8'))['epochs']
        if ck['epoch'] != epochs - 1:
            raise RuntimeError(f'{out / "last.pt"} holds epoch {ck["epoch"]}, not the final epoch {epochs - 1}')
        maps = TEST_MAPS
    d = WT.load_maps(args.data, maps)
    model = DeepLabV3Plus(len(BANDS), 3, pretrained_backbone=False)
    val_of = {h['epoch']: h['val_miou'] for h in ck['history']}
    for name, state, epoch, folder in (('selected', ck['best']['model'], ck['best']['epoch'], out),
                                       ('last', ck['model'], ck['epoch'], out / 'last')):
        folder.mkdir(parents=True, exist_ok=True)
        model.load_state_dict(state)
        model.to(dev)
        res, probs = WT.predict(model, d, dev, limit=args.limit)
        n = len(probs)
        np.savez_compressed(folder / 'probs_test.npz', ids=d['ids'][:n], p_crop=probs[:, 0], p_weed=probs[:, 1])
        np.savez_compressed(folder / WT.labels_name(maps[0]), **{k: d[k][:n] for k in ('ids', 'row', 'col', 'y')})
        WT.write_json(folder / 'segmentation_metrics.json', {
            'model': {'weights': name, 'epoch': epoch, 'val_miou': val_of[epoch], 'selection': SELECTION,
                      'train_maps': list(FIT_MAPS), 'val_maps': list(VAL_MAPS)},
            'test_maps': list(maps), 'test_tiles': n, 'test': res})
        print(f'{"smoke test on training tiles " if args.smoke else ""}{", ".join(maps)}, {n} tiles, {name} model '
              f'(epoch {epoch}, validation mIoU {val_of[epoch]:.2f}): mIoU {res["miou"]:.2f} | background '
              f'{res["background"]:.2f}, crop {res["crop"]:.2f}, weed {res["weed"]:.2f} over {res["valid_pixels"]} '
              'valid pixels')


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--stage', choices=['train', 'test'], required=True)
    ap.add_argument('--data', required=True, help='folder with weedmap_<map>.npz and prep_summary.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=WT.EPOCHS)
    ap.add_argument('--batch', type=int, default=WT.BATCH)
    ap.add_argument('--lr', type=float, default=WT.LR)
    ap.add_argument('--seed', type=int, default=WT.SEED)
    ap.add_argument('--ckpt-every', type=int, default=25,
                    help='write last.pt (about 0.7 GB with the selected weights) every N epochs and on exit')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--budget-hours', type=float, default=3.5)
    ap.add_argument('--max-iters', type=int, default=0, help='stop each epoch after this many iterations (smoke test)')
    ap.add_argument('--limit', type=int, default=None,
                    help='only the first N tiles in the validation and the test stage (smoke test)')
    ap.add_argument('--smoke', action='store_true',
                    help='1 epoch of 2 iterations, nothing marked finished; validation and test on 2 tiles, the '
                         'test stage on training tiles')
    ap.add_argument('--no-pretrained', action='store_true', help='random backbone (local tests only; skips download)')
    return ap


def main():
    args = parser().parse_args()
    if args.smoke:
        args.epochs, args.max_iters, args.limit = 1, 2, 2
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
