"""Does removing a patch make the model see weed that is not there (a false edge)? Promised in the thesis proposal;
protocol locked on 26/12/2026 before writing this module (docs/BAN_GIAO_SESSION.md, section 0, item 13, analysis 4).

Removing patches of a cell in which the model predicts no weed should not raise the cell's score s (its share of
predicted weed pixels). For every cell of the main setting (0.5 m cells of the pre-herbicide tiles) of the validation
and test splits, random sets of 1, 4, 9 and 22 such patches (SIZES: one patch, and the quartiles of the number of
patches the verified explanations remove) are removed DRAWS times each, and all of them at once ('all'); a cell with
fewer such patches skips the size. Both removals of src.weeds.explain (FILLS) edit exactly the same patches.

About nine in ten of these patches are all soil. In src.weeds.explain an all-soil patch is its own nearest soil patch, so
'nearest_soil_patch' would leave it as it is and win whatever its edges do. The explanations never meet this case: they
remove patches with weed. Here an all-soil patch therefore takes the nearest OTHER all-soil patch (soil_fill), so that
every removal edits the image (amended on 26/12/2026, before the first run on Colab).

The main figure of a removal is the rise max(0, s after - s before) in cm2: the mean over the draws, then the sizes
(without 'all', reported apart), then the cells. The system uses the removal with the smaller figure on the validation
split (equal: bare soil, the one in use); the test split only reports both.

Every forward pass has the same batch size (the last batch is filled up with the unedited tile), and s before the
removal comes from a batch of unedited copies, because the batch size alone can move a cell by one or two pixels on a
GPU. The largest difference of s between those copies is reported (max_copy_spread_cm2): a rise below it means nothing.

  python -m src.weeds.fake_edges --data <dir with weedsgalore_val.npz, _test.npz> --ckpt <dlv3p_msi_3.pth>
      --soil <soil_baseline.json of src.weeds.explain> --out <dir>

About 18,000 forward passes for both splits, 15 minutes on a T4. Per-tile results go to <out>/parts/, so an
interrupted run resumes; settings are fixed per output folder. Writes removals.csv and summary.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.weeds.analyze import PRIMARY, SCOPES, clean
from src.weeds.authors import load_checkpoint
from src.weeds.counterfactual import GSD_CM, PATCH
from src.weeds.data import BANDS, load_npz, tile_date
from src.weeds.explain import (FILLS, autocast, cell_region, cell_scores, check_grid, occlude, random_mask,
                               soil_patch_fill, weed_pixels)

SPLITS = ('val', 'test')
SIZES = (1, 4, 9, 22)
DRAWS = 5
SEED = 0
VERSION = 2  # bump when the test changes: parts of another version are not merged


def soil_fill(x, classes, patch):
    """The fill image of explain.soil_patch_fill, except that an all-soil patch takes the nearest other all-soil patch
    instead of itself. None when the tile has fewer than two such patches (the caller then uses bare soil)."""
    img = soil_patch_fill(x, classes, patch)
    gh, gw = x.shape[1] // patch, x.shape[2] // patch
    soil = (classes.reshape(gh, patch, gw, patch) == 0).all(3).all(1).cpu().numpy()
    src = np.argwhere(soil)
    if len(src) < 2:
        return None
    dist = ((src[:, None] - src[None]) ** 2).sum(2)
    np.fill_diagonal(dist, dist.max() + 1)
    for (r, c), (fr, fc) in zip(src, src[dist.argmin(1)]):  # ties to the earliest in row-major order, as in explain
        img[:, r * patch:(r + 1) * patch, c * patch:(c + 1) * patch] = \
            x[:, fr * patch:(fr + 1) * patch, fc * patch:(fc + 1) * patch]
    return img


@torch.no_grad()
def remove_from_tile(model, x, base, cell, patch, rng, sizes, draws, batch, amp=True):
    """One row per (removal, cell, size, draw) of the tile x (bands, H, W) in [0, 1], whether bare soil had to stand in
    for the nearest all-soil patch, and the largest difference of s between unedited copies in one batch."""
    check_grid(x.shape[1], x.shape[2], cell, patch)
    same = x[None].repeat(batch, 1, 1, 1)
    with autocast(x, amp):
        logits = model(same)
    weed, classes = weed_pixels(logits)[0], logits.argmax(1)[0]
    copies = cell_scores(model, same, cell, amp)
    before, spread = copies[0], float((copies - copies[0]).abs().max())
    grid = x.shape[1] // patch, x.shape[2] // patch
    clear = ~weed.reshape(grid[0], patch, grid[1], patch).any(3).any(1).cpu().numpy()  # patches without weed pixels
    jobs = []
    for k in range(before.numel()):
        rc = divmod(k, before.shape[1])
        region = cell_region(grid, rc, cell, patch) & clear
        n = int(region.sum())
        jobs += [(k, rc, n, str(size), d, random_mask(rng, grid, size, region)) for size in sizes if size <= n
                 for d in range(draws)]
        if n:
            jobs.append((k, rc, n, 'all', 0, torch.from_numpy(region)))
    image = soil_fill(x, classes, patch)
    rows = []
    for fill, removed in zip(FILLS, (base, base if image is None else image)):  # bare_soil, nearest_soil_patch
        for i in range(0, len(jobs), batch):
            part = jobs[i:i + batch]
            images = [occlude(x, removed, j[-1], patch) for j in part] + [x] * (batch - len(part))
            s = cell_scores(model, torch.stack(images), cell, amp).cpu()
            rows += [{'fill': fill, 'cell': k, 'size': size, 'draw': d, 'clear_patches': n,
                      's_before': float(before[rc]), 's_after': float(sj[rc])}
                     for (k, rc, n, size, d, _), sj in zip(part, s)]
    return rows, image is None, spread


def cell_rise(t, cell_cm2):
    """The rise of s in cm2, meaned over the draws: one value per (split, fill, tile, cell, size)."""
    rise = (t['s_after'] - t['s_before']).clip(lower=0) * cell_cm2
    return rise.groupby([t[c] for c in ('split', 'fill', 'tile', 'cell', 'size')]).mean()


def summarize(t, cell_cm2):
    """Per split and removal: the main figure, the rise by size, and how often s rises at all; then the choice."""
    rise = cell_rise(t, cell_cm2)
    drawn = rise[rise.index.get_level_values('size') != 'all']
    main = drawn.groupby(['split', 'fill', 'tile', 'cell']).mean().groupby(['split', 'fill']).mean()
    out = {}
    for (split, fill), g in t.groupby(['split', 'fill'], sort=False):
        change = (g['s_after'] - g['s_before']) * cell_cm2
        by_size = {}
        for size, c in change.groupby(g['size'], sort=False):
            by_size[size] = {'cells': int(g.loc[c.index, ['tile', 'cell']].drop_duplicates().shape[0]),
                             'removals': len(c), 'mean_rise_cm2': float(rise[split, fill].xs(size, level='size').mean()),
                             'share_rising': float((c > 0).mean()), 'max_rise_cm2': float(max(c.max(), 0.0)),
                             'mean_change_cm2': float(c.mean())}
        out.setdefault(split, {})[fill] = {'mean_rise_cm2': float(main[split, fill]), 'by_size': by_size}
    if 'val' in out:
        v = {fill: r['mean_rise_cm2'] for fill, r in out['val'].items()}
        out['chosen_on_val'] = min(FILLS, key=lambda f: v[f])  # the first of equals: bare soil
    return out


def run(args, dev):
    out = Path(args.out)
    parts = out / 'parts'
    parts.mkdir(parents=True, exist_ok=True)
    soil = json.loads(Path(args.soil).read_text())
    if list(soil['bands']) != list(BANDS):
        raise ValueError(f'soil values are for bands {soil["bands"]}, the model takes {BANDS}')
    config = {'version': VERSION, 'ckpt': Path(args.ckpt).name, 'cell': PRIMARY['cell_size'], 'patch': PATCH,
              'sizes': list(SIZES), 'draws': DRAWS, 'seed': SEED, 'batch': args.batch, 'amp': args.amp,
              'soil': [float(v) for v in soil['values']]}
    cfg = out / 'config.json'
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise ValueError(f'{out} holds results made with other settings ({cfg.read_text()}); this run has {config}: '
                         'use a new output folder')
    cfg.write_text(json.dumps(config))
    base = torch.tensor(soil['values'], dtype=torch.float32, device=dev)
    model = load_checkpoint(args.ckpt, len(BANDS), 3, dev)
    names, t0, done = [], time.time(), []
    for si, split in enumerate(SPLITS):
        data = load_npz(Path(args.data) / f'weedsgalore_{split}.npz')
        keep = [i for i, t in enumerate(data['ids']) if tile_date(t) in SCOPES[PRIMARY['scope']]]
        total = len(keep)
        for i in keep[:args.limit_tiles or None]:
            tile = str(data['ids'][i])
            part = parts / f'{split}_{tile}.json'
            names.append(part)
            if part.exists():
                continue
            if time.time() - t0 > args.budget_hours * 3600:
                print('time budget reached: rerun to resume', flush=True)
                return None
            t1 = time.time()
            x = torch.from_numpy(data['x'][i].astype(np.float32) / 65535.0).to(dev)
            rows, fallback, spread = remove_from_tile(model, x, base, PRIMARY['cell_size'], PATCH,
                                                      np.random.default_rng([SEED, si, i]), SIZES, DRAWS, args.batch,
                                                      args.amp)
            tmp = part.with_suffix('.tmp')
            tmp.write_text(json.dumps({'rows': [{'split': split, 'tile': tile, **r} for r in rows],
                                       'fallback': fallback, 'spread': spread, 'seconds': time.time() - t1}))
            tmp.replace(part)
            done.append(time.time() - t1)
            print(f'{split} {tile}: {len(rows)} removals in {done[-1]:.0f} s', flush=True)
        if args.limit_tiles and done:
            print(f'estimated time for the {split} split: about {total * np.mean(done) / 60:.0f} min', flush=True)
    loaded = [json.loads(p.read_text()) for p in names]
    t = pd.DataFrame([r for d in loaded for r in d['rows']])
    cell_cm2 = config['cell'] ** 2 * GSD_CM ** 2
    summary = {'config': config, 'tiles': len(loaded), 'tiles_without_all_soil_patch': sum(d['fallback'] for d in loaded),
               'max_copy_spread_cm2': max(d['spread'] for d in loaded) * cell_cm2,
               'seconds': sum(d['seconds'] for d in loaded), **summarize(t, cell_cm2)}
    t.to_csv(out / 'removals.csv', index=False, lineterminator='\n')
    text = json.dumps(clean(summary), indent=1)
    if args.limit_tiles:  # every step has run, but a few tiles are no result
        print(f'smoke test passed: {len(t)} removals; unedited copies differ by at most '
              f'{summary["max_copy_spread_cm2"]:.4f} cm2', flush=True)
        return None
    (out / 'summary.json').write_text(text)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--soil', required=True, help='soil_baseline.json written by src.weeds.explain')
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--no-amp', dest='amp', action='store_false', help='float32 throughout (slower, more memory)')
    ap.add_argument('--budget-hours', type=float, default=3.0)
    ap.add_argument('--limit-tiles', type=int, default=0, help='only the first N tiles of each split (smoke test)')
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '')
    summary = run(args, dev)
    if summary:
        print(json.dumps(clean(summary), indent=1))


if __name__ == '__main__':
    main()
