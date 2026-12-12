"""Time each step of the system per tile on a GPU (Colab T4) or on the CPU, and extrapolate to one hectare. Inference
only: nothing is trained. scripts/time_pipeline.py measures the same steps on the laptop with the demo's functions;
this module runs them with src.weeds alone, so that a Colab notebook can embed it.

Steps per tile, as demo/pipeline.py runs them:
  read     the five 16-bit band PNGs and the label of a tile from the dataset zip (on local disk);
  segment  the authors' 5-band model (dlv3p_msi_3): uint16 tile -> class probabilities on the CPU, one tile per pass;
  decide   cell scores (src.weeds.decision.cell_table) and the three-level decision of the 9 cells, with the reported
           thresholds of the tile's location part (the lam_lo, lam_hi of results/weeds_xai/decisions.csv);
  explain  the fast counterfactual estimate of every cell (src.weeds.counterfactual.counterfactual_table), no model run.
The steps run in float32 (as on the laptop) and, on a GPU, again with float16 autocast (as the reported decisions). Then
segment runs on all tiles in batches (throughput; float16 on a GPU), and check, for the DEFER cells of decisions.csv:
the model rescores the tile with the cell's ranked patches removed (src.weeds.counterfactual_check.verify_tile, with
extra=0 and 2 images per pass as the demo's button: the scan stops once the model gives NO_SPRAY and both estimates
are reached. Most DEFER cells need one patch removed, so larger batches would score images that are not needed).

Each timed step ends with its results on the CPU, after a CUDA synchronisation. The first `warmup` tiles of each
precision are timed apart and left out of the statistics (the first passes load kernels and allocate memory); the
batched run and the check are each run once untimed first. Per hectare: the median seconds per tile times the tiles of
one hectare (600 px x 2.5 mm = 1.5 m tiles, each ground point covered once); `total` is the sum of the four steps,
without the check. For the check: the mean seconds per DEFER cell (the number of images differs between cells, and a
total is the mean times the count) times the DEFER cells of one hectare at their share of the cells of decisions.csv.
Also reported, as a check that the timed pipeline is the reported one: the cells whose decision differs from
decisions.csv with each precision, and the largest score difference.

  python -m src.weeds.timing --zip <weedsgalore-dataset.zip> --ckpt <dlv3p_msi_3.pth>
      --decisions <decisions.csv of src.weeds.explain> --soil <its soil_baseline.json> --out <file.json>
"""
import argparse
import json
import os
import platform
import statistics
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.weeds.analyze import clean
from src.weeds.authors import load_checkpoint
from src.weeds.counterfactual import GSD_CM, counterfactual_table
from src.weeds.counterfactual_check import verify_tile
from src.weeds.data import BANDS, TILE, read_tile
from src.weeds.decision import DEFER, cell_table, decide_conformal, predicted_weed
from src.weeds.explain import autocast

STEPS = ('read', 'segment', 'decide', 'explain')


def tiles_per_hectare(tile_px=TILE, gsd_cm=GSD_CM):
    """Tiles of tile_px x tile_px pixels in one hectare."""
    return 10_000 / (tile_px * gsd_cm / 100) ** 2


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)


def timed(dev, f, *args, **kwargs):
    """f(*args, **kwargs) and the seconds it took, the device's queued work included."""
    sync(dev)
    t0 = time.perf_counter()
    out = f(*args, **kwargs)
    sync(dev)
    return out, time.perf_counter() - t0


def to_device(x, dev):
    """uint16 tiles (..., bands, H, W) -> float32 tensor in [0, 1] on dev, as the model was trained."""
    return torch.from_numpy(x.astype(np.float32) / 65535.0).to(dev)


def probabilities(model, xs, dev, amp):
    """Class probabilities (n, 3, H, W) float32 on the CPU (background, crop, weed) of uint16 tiles xs
    (n, bands, H, W), in one forward pass; softmax in float32 as demo/pipeline.segment, float16 autocast when amp
    (CUDA only)."""
    x = to_device(xs, dev)
    with torch.no_grad(), autocast(x, amp):
        logits = model(x)
    return torch.softmax(logits.float(), dim=1).cpu().numpy()


def decide(tile, p_crop, p_weed, lam_lo, lam_hi, cell):
    """One row per cell of one tile (row-major): score s and decision, as demo/pipeline.decide_tile computes them for
    an image without labels (the label columns w and crop are then meaningless)."""
    t = cell_table([tile], np.zeros((1, *p_weed.shape), np.uint8), p_crop[None], p_weed[None], cell)
    t['cell'] = np.arange(len(t))
    t['lam_lo'], t['lam_hi'] = lam_lo, lam_hi
    t['decision'] = decide_conformal(t['s'].to_numpy(), lam_lo, lam_hi)
    return t


def explain(tile, p_crop, p_weed, cells, cell):
    """The fast counterfactual estimate of every cell, as demo/pipeline.explain_estimate (no model run)."""
    return counterfactual_table([tile], predicted_weed(p_crop, p_weed)[None],
                                cells[['tile', 'date', 's', 'lam_lo', 'lam_hi', 'decision', 'cell']], cell,
                                tie=p_weed[None])


def run_tile(zf, model, tile, lam_lo, lam_hi, dev, amp, cell):
    """Seconds of each step for one tile, and its decision table."""
    sec = {}
    (x, _), sec['read'] = timed(dev, read_tile, zf, tile)
    p, sec['segment'] = timed(dev, lambda: probabilities(model, x[None], dev, amp)[0])
    cells, sec['decide'] = timed(dev, decide, tile, p[1], p[2], lam_lo, lam_hi, cell)
    _, sec['explain'] = timed(dev, explain, tile, p[1], p[2], cells, cell)
    return sec, cells


def step_summary(rows):
    """Median and mean seconds per tile of each step and of their sum, and minutes per hectare from the median."""
    totals = [sum(r[k] for k in STEPS) for r in rows]
    med = {**{k: statistics.median(r[k] for r in rows) for k in STEPS}, 'total': statistics.median(totals)}
    mean = {**{k: statistics.fmean(r[k] for r in rows) for k in STEPS}, 'total': statistics.fmean(totals)}
    return {'median_s_per_tile': med, 'mean_s_per_tile': mean,
            'minutes_per_ha': {k: v * tiles_per_hectare() / 60 for k, v in med.items()}}


def agreement(tables, saved):
    """Cells of the timed run whose decision differs from the saved decisions, and the largest score difference."""
    m = pd.concat(tables)[['tile', 'cell', 's', 'decision']].merge(
        saved[['tile', 'cell', 's', 'decision']], on=['tile', 'cell'], suffixes=('', '_saved'))
    return {'cells': len(m), 'decisions_differ': int((m['decision'] != m['decision_saved']).sum()),
            'max_score_diff': float((m['s'] - m['s_saved']).abs().max())}


def peak_mb(dev):
    return torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else None


def reset_peak(dev):
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)


def machine(dev):
    cpu = platform.processor()
    info = Path('/proc/cpuinfo')
    if info.exists():  # Linux (Colab): platform.processor() only says x86_64
        cpu = next((line.split(':', 1)[1].strip() for line in info.read_text().splitlines()
                    if line.startswith('model name')), cpu)
    return {'device': dev.type, 'gpu': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
            'cpu': cpu, 'logical_cpus': os.cpu_count(), 'system': platform.platform(),
            'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'torch_threads': torch.get_num_threads(), 'cudnn_benchmark': torch.backends.cudnn.benchmark}


def run(args, model=None):
    """The whole measurement; returns the report it writes to args.out. model: a loaded model (tests), or None to load
    args.ckpt."""
    dev = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    saved = pd.read_csv(args.decisions)
    soil = json.loads(Path(args.soil).read_text())
    if list(soil['bands']) != list(BANDS):
        raise ValueError(f'soil values are for bands {soil["bands"]}, the model takes {BANDS}')
    cell = int(saved['cell_size'].iloc[0])
    thr = saved.groupby('tile')[['lam_lo', 'lam_hi']]
    if (thr.nunique() > 1).any().any():
        raise ValueError('the thresholds of a tile differ between its cells in ' + str(args.decisions))
    thr = thr.first()
    tiles = list(dict.fromkeys(saved['tile']))[:args.limit_tiles or None]
    if len(tiles) <= args.warmup:
        raise ValueError(f'{len(tiles)} tiles: more than the {args.warmup} warm-up tiles are needed')
    if model is None:
        model, load_s = timed(dev, load_checkpoint, args.ckpt, len(BANDS), 3, dev)
    else:
        model, load_s = model.to(dev).eval(), None
    for p in model.parameters():
        p.requires_grad_(False)
    per_ha = tiles_per_hectare()
    cells_per_ha = per_ha * (TILE // cell) ** 2
    precisions = [('float32', False)] + ([('float16', True)] if dev.type == 'cuda' else [])
    report = {'machine': machine(dev), 'model': Path(args.ckpt).name if args.ckpt else type(model).__name__,
              'load_model_s': load_s, 'cell': cell, 'tiles': len(tiles), 'warmup_tiles': args.warmup,
              'tiles_per_ha': per_ha, 'cells_per_ha': cells_per_ha, 'precision': {}}

    with zipfile.ZipFile(args.zip) as zf:
        for name, amp in precisions:
            reset_peak(dev)
            rows, tables = [], []
            for tile in tiles:
                sec, cells = run_tile(zf, model, tile, thr.loc[tile, 'lam_lo'], thr.loc[tile, 'lam_hi'], dev, amp,
                                      cell)
                rows.append({'tile': tile, **sec})
                tables.append(cells)
                print(f'  {name} {tile}: ' + ', '.join(f'{k} {sec[k]:.4f} s' for k in STEPS), flush=True)
            report['precision'][name] = {'warmup': rows[:args.warmup], 'tiles': rows[args.warmup:],
                                         **step_summary(rows[args.warmup:]),
                                         'saved_decisions': agreement(tables, saved), 'peak_gpu_mb': peak_mb(dev)}

        name, amp = precisions[-1]  # float16 on a GPU
        if args.batch:
            xs = np.stack([read_tile(zf, t)[0] for t in tiles])
            timed(dev, probabilities, model, xs[:args.batch], dev, amp)  # warm-up at this batch size
            reset_peak(dev)
            per_tile = []
            for _ in range(args.repeats):
                _, sec = timed(dev, lambda: [probabilities(model, xs[i:i + args.batch], dev, amp)
                                             for i in range(0, len(xs), args.batch)])
                per_tile.append(sec / len(xs))
            s = statistics.median(per_tile)
            med = report['precision'][name]['median_s_per_tile']
            pipeline = med['read'] + s + med['decide'] + med['explain']
            report['batched'] = {'precision': name, 'batch': args.batch, 'tiles': len(xs), 'repeats': args.repeats,
                                 's_per_tile_each_repeat': per_tile, 'segment_s_per_tile': s,
                                 'segment_minutes_per_ha': s * per_ha / 60,
                                 'pipeline_s_per_tile': pipeline, 'pipeline_minutes_per_ha': pipeline * per_ha / 60,
                                 'peak_gpu_mb': peak_mb(dev)}

        if args.check:
            base = torch.tensor(soil['values'], dtype=torch.float32, device=dev)
            todo = saved[saved['decision'] == DEFER]
            todo = todo.iloc[:args.check_cells or None]

            def check_tile(tile):
                x, _ = read_tile(zf, tile)
                defer = todo[todo['tile'] == tile]
                return defer, *timed(dev, lambda: verify_tile(model, to_device(x, dev), base, defer, cell,
                                                              batch=args.check_batch, extra=0, amp=amp))

            checked, check_tiles = [], list(dict.fromkeys(todo['tile']))
            for tile in check_tiles[:1]:  # warm-up at this batch size
                check_tile(tile)
            for tile in check_tiles:
                defer, (_, cells, passes), sec = check_tile(tile)
                checked.append({'tile': tile, 'cells': len(defer), 'passes': passes, 'seconds': sec,
                                'still_defer': sum(c['decision_rescored'] == DEFER for c in cells)})
                print(f'  check {tile}: {len(defer)} DEFER cells, {passes} images, {sec:.3f} s', flush=True)
            per_cell = [c['seconds'] / c['cells'] for c in checked for _ in range(c['cells'])]
            share = float((saved['decision'] == DEFER).mean())
            report['check'] = {'precision': name, 'batch': args.check_batch, 'extra': 0, 'tiles': checked,
                               'defer_cells': len(per_cell), 'defer_share': share}
            if per_cell:
                s = statistics.fmean(per_cell)
                report['check'] |= {'median_s_per_defer_cell': statistics.median(per_cell), 'mean_s_per_defer_cell': s,
                                    'minutes_per_ha': s * share * cells_per_ha / 60}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(clean(report), indent=1, ensure_ascii=False) + '\n').encode('utf-8'))
    print_summary(report)
    print('written:', out)
    return report


def print_summary(report):
    print(f'\n{report["machine"]["gpu"] or report["machine"]["cpu"]}, {report["tiles"]} tiles '
          f'({report["warmup_tiles"]} warm-up), one hectare = {report["tiles_per_ha"]:.0f} tiles')
    for name, r in report['precision'].items():
        a = r['saved_decisions']
        print(f'{name}, one tile per pass (median s per tile): '
              + ', '.join(f'{k} {v:.4f}' for k, v in r['median_s_per_tile'].items()))
        print('  per hectare, without the check: '
              + ', '.join(f'{k} {v:.1f} min' for k, v in r['minutes_per_ha'].items()))
        print(f'  decisions differing from the saved ones: {a["decisions_differ"]} of {a["cells"]} cells '
              f'(largest score difference: {a["max_score_diff"] * report["cell"] ** 2:.0f} pixels of a cell)')
    if 'batched' in report:
        b = report['batched']
        print(f'{b["precision"]}, batches of {b["batch"]}: segment {b["segment_s_per_tile"]:.4f} s per tile '
              f'({b["segment_minutes_per_ha"]:.1f} min per hectare); with read, decide and explain '
              f'{b["pipeline_minutes_per_ha"]:.1f} min per hectare')
    if report.get('check', {}).get('defer_cells'):
        c = report['check']
        print(f'check of {c["defer_cells"]} DEFER cells ({sum(t["still_defer"] for t in c["tiles"])} still DEFER when '
              f'rescored): {c["mean_s_per_defer_cell"]:.3f} s per cell (mean); {c["defer_share"]:.1%} of the cells are '
              f'DEFER -> {c["minutes_per_ha"]:.1f} min per hectare')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zip', required=True, help='weedsgalore-dataset.zip, best on local disk')
    ap.add_argument('--ckpt', required=True, help="the authors' dlv3p_msi_3.pth")
    ap.add_argument('--decisions', required=True, help='decisions.csv written by src.weeds.explain for this model')
    ap.add_argument('--soil', required=True, help='soil_baseline.json written by src.weeds.explain')
    ap.add_argument('--out', required=True, help='the report (.json)')
    ap.add_argument('--device', default=None, help='cuda or cpu (default: cuda when available)')
    ap.add_argument('--warmup', type=int, default=2, help='first tiles of each precision left out of the statistics')
    ap.add_argument('--limit-tiles', type=int, default=0, help='only the first N tiles of decisions.csv (0: all)')
    ap.add_argument('--batch', type=int, default=8, help='batch size of the throughput run (0: skip)')
    ap.add_argument('--repeats', type=int, default=3, help='passes over the tiles in the throughput run')
    ap.add_argument('--no-check', dest='check', action='store_false', help='skip the model check of DEFER cells')
    ap.add_argument('--check-cells', type=int, default=0, help='check only the first N DEFER cells (0: all)')
    ap.add_argument('--check-batch', type=int, default=2, help="images per forward pass of the check (the demo's: 2)")
    args = ap.parse_args(argv)
    run(args)


if __name__ == '__main__':
    main()
