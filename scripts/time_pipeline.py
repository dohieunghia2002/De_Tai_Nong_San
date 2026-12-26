"""Time each step of the system on this machine's CPU, on WeedsGalore test tiles (inference only, no training), and
extrapolate to one hectare.

Per-tile steps, with the functions the demo's pipeline page runs (demo/pipeline.py):
  read     the five bands of a tile from the dataset zip;
  segment  the authors' 5-band model (dlv3p_msi_3), float32 on CPU;
  decide   cell scores and the three-level decision of the 9 cells (thresholds already calibrated);
  explain  the fast counterfactual estimate of every cell, from the model's maps alone (no model run);
and, for DEFER cells only, check: the model rescores the tile with the cell's ranked patches removed
(src.weeds.counterfactual_check, as the demo's button runs it; when cpu.json was measured, on 12/12/2026, removed
patches were bare soil, and one of the 7 cells needed 2 images more than now).
One-time steps, timed once: loading the model, and calibrating the thresholds from the saved test maps.

The first tile is a warm-up (the first forward pass allocates memory) and is reported apart. Per hectare: the median
seconds per tile times the tiles in one hectare (600 px x 2.5 mm = 1.5 m tiles); the check: the mean seconds per DEFER
cell (the number of images differs between cells) times the DEFER cells of one hectare at the share of the reported test
cells (results/weeds_xai/decisions.csv). This script measures this machine only; src/weeds/timing.py measures a Colab
GPU.

    .venv/Scripts/python scripts/time_pipeline.py [--tiles 5] [--check 2] [--out results/weeds_timing/cpu.json]
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / 'demo'))
import core as C  # noqa: E402
import pipeline as PL  # noqa: E402

STEPS = ('read', 'segment', 'decide', 'explain')


def timed(f, *args, **kwargs):
    """f(*args, **kwargs) and the seconds it took."""
    t0 = time.perf_counter()
    out = f(*args, **kwargs)
    return out, time.perf_counter() - t0


def tiles_per_hectare(tile_px=C.TILE, gsd_cm=C.GSD_CM):
    side_m = tile_px * gsd_cm / 100
    return 10_000 / side_m ** 2


def pooled_test_tiles(ids):
    """Test tiles of the flights before spraying (the main scope), in the order of the split file."""
    dates = set(C.SCOPES[C.PRIMARY['scope']])
    return [t for t in ids['test'] if t[:10] in dates]


def run_tile(model, tile, test_cells, fold_of):
    """Seconds of each per-tile step for one test tile, its bands and its cells (decisions on this machine's map)."""
    sec = {}
    (x, _), sec['read'] = timed(C.read_bands, tile)
    (probs, _), sec['segment'] = timed(PL.segment, model, x)
    thr = PL.thresholds(tile, 'test', test_cells, fold_of)  # calibrated before the flight is processed: not timed
    cells, sec['decide'] = timed(PL.decide_tile, probs[1], probs[2], None, tile, thr)
    _, sec['explain'] = timed(PL.explain_estimate, probs[1], probs[2], cells)
    return sec, x, probs, cells


def check_defer_cells(model, test_cells, fold_of, limit):
    """Model check of up to `limit` DEFER cells, taken from the tiles with reported DEFER cells; a cell counts when
    this machine's map also decides it DEFER. One dict per checked cell: tile, cell, forward passes, seconds."""
    saved = pd.read_csv(C.RESULTS / 'weeds_xai/decisions.csv')
    out = []
    for tile in dict.fromkeys(saved.loc[saved['decision'] == C.DEFER, 'tile']):
        if len(out) >= limit:
            break
        _, x, probs, cells = run_tile(model, tile, test_cells, fold_of)
        for _, row in cells[cells['decision'] == C.DEFER].iterrows():
            if len(out) >= limit:
                break
            _, _, passes, sec = PL.model_check(model, x, probs, row)
            out.append({'tile': tile, 'cell': int(row['cell']), 'passes': int(passes), 'seconds': sec})
            print(f'  check {tile} cell {int(row["cell"])}: {passes} images, {sec:.1f} s', flush=True)
    return out, float((saved['decision'] == C.DEFER).mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--tiles', type=int, default=5, help='tiles timed after the warm-up tile (default 5)')
    ap.add_argument('--check', type=int, default=2, help='DEFER cells checked with the model (default 2; 0: skip)')
    ap.add_argument('--out', type=Path, default=ROOT_DIR / 'results/weeds_timing/cpu.json')
    a = ap.parse_args(argv)
    import torch

    ids = C.dataset_ids()
    pool = pooled_test_tiles(ids)
    if not 1 <= a.tiles <= len(pool) - 1:
        ap.error(f'--tiles must be between 1 and {len(pool) - 1}')
    model, load_s = timed(PL.load_model)
    saved_ids, p_crop, p_weed = C.load_probs(C.MAIN_MODEL, 'test')
    fold_of = C.locations(ids['test'])[1]
    t0 = time.perf_counter()
    test_cells = C.cell_table(saved_ids, C.to_3class(C.read_masks(saved_ids)), p_crop, p_weed, PL.CELL)
    PL.thresholds(pool[0], 'test', test_cells, fold_of)
    calibrate_s = time.perf_counter() - t0
    print(f'model loaded in {load_s:.1f} s; thresholds calibrated in {calibrate_s:.1f} s; '
          f'torch {torch.__version__}, {torch.get_num_threads()} threads', flush=True)

    rows = []
    for i, tile in enumerate(pool[:a.tiles + 1]):
        sec, *_ = run_tile(model, tile, test_cells, fold_of)
        rows.append({'tile': tile, **sec})
        print(f'  {"warm-up " if i == 0 else ""}{tile}: ' + ', '.join(f'{k} {sec[k]:.3f} s' for k in STEPS),
              flush=True)
    timed_rows = rows[1:]
    median = {k: statistics.median(r[k] for r in timed_rows) for k in STEPS}
    median['total'] = statistics.median(sum(r[k] for k in STEPS) for r in timed_rows)
    per_ha = tiles_per_hectare()
    report = {
        'machine': {'cpu': platform.processor(), 'logical_cpus': os.cpu_count(), 'system': platform.platform(),
                    'python': platform.python_version(), 'torch': torch.__version__,
                    'torch_threads': torch.get_num_threads()},
        'model': PL.MODEL_NAME, 'precision': 'float32, CPU',
        'load_model_s': load_s, 'calibrate_s': calibrate_s,
        'warmup': rows[0], 'tiles': timed_rows,
        'median_s_per_tile': median,
        'tiles_per_ha': per_ha,
        'minutes_per_ha': {k: v * per_ha / 60 for k, v in median.items()},
    }

    if a.check > 0:
        checked, defer_share = check_defer_cells(model, test_cells, fold_of, a.check)
        cells_per_ha = per_ha * (C.TILE // PL.CELL) ** 2
        report['check'] = {'cells': checked, 'defer_share': defer_share, 'cells_per_ha': cells_per_ha}
        if checked:
            seconds = [c['seconds'] for c in checked]
            s = statistics.fmean(seconds)
            report['check'] |= {'median_s_per_defer_cell': statistics.median(seconds), 'mean_s_per_defer_cell': s,
                                'minutes_per_ha': s * defer_share * cells_per_ha / 60}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes((json.dumps(report, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))
    print(f'\nmedian over {len(timed_rows)} tiles (s per tile): '
          + ', '.join(f'{k} {v:.3f}' for k, v in median.items()))
    print(f'one hectare = {per_ha:.0f} tiles: ' + ', '.join(f'{k} {v:.1f} min'
                                                           for k, v in report['minutes_per_ha'].items()))
    if report.get('check', {}).get('cells'):
        c = report['check']
        print(f'check of DEFER cells: {c["mean_s_per_defer_cell"]:.1f} s per cell (mean of {len(c["cells"])}); '
              f'{c["defer_share"]:.1%} of the cells are DEFER -> {c["minutes_per_ha"]:.1f} min per hectare')
    print(f'written: {a.out}')


if __name__ == '__main__':
    main()
