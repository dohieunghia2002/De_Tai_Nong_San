"""Where the rise of s in the false-edge test comes from (results/weeds_fake_edges, src.weeds.fake_edges): removals of
all-soil patches only, against removals with at least one patch that holds predicted maize. Added on 26/12/2026 after
seeing the results, to explain them; the choice of the removal does not use it. Runs locally in seconds:

  python -m src.weeds.fake_edges_by_content

The test did not save which patches it drew. They are drawn again here from the same seed on the stored maps, which can
differ from the Colab run by a pixel or two: from the first cell of a tile with another number of patches without weed,
the draws cannot be repeated and are left out (the 'removals' column shows how many remain). Writes next to the results:
  by_content.csv  one row per split, removal, size and content of the removed patches;
  margin.csv      per split, the main figure of both removals and their difference (bare soil minus nearest soil patch,
                  cm2), in how many cells each is lower, and the 95 % interval of the difference when the field
                  locations are drawn again with replacement (BOOT times).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.weeds import fake_edges as FE
from src.weeds.analyze import val_location_blocks
from src.weeds.counterfactual import GSD_CM, PATCH
from src.weeds.data import location_blocks
from src.weeds.explain import cell_region, random_mask

RESULTS = Path(__file__).resolve().parents[2] / 'results'
KEYS = ['split', 'tile', 'cell', 'size', 'draw']
BOOT = 10000


def maize_patches(removals, maps, cell=200, patch=PATCH):
    """The number of removed patches that hold predicted maize, for every draw of `removals` that can be repeated: rows
    of KEYS plus 'maize'. maps: {split: (ids, p_crop, p_weed)} of the stored float16 maps."""
    rows = []
    for si, split in enumerate(FE.SPLITS):
        ids, p_crop, p_weed = maps[split]
        for tile, t in removals[removals['split'] == split].groupby('tile'):
            i = list(ids).index(tile)
            c, w = p_crop[i].astype(np.float32), p_weed[i].astype(np.float32)
            weed = (w > c) & (w > 1 - c - w)
            grid = c.shape[0] // patch, c.shape[1] // patch
            any_of = lambda m: m.reshape(grid[0], patch, grid[1], patch).any((1, 3))  # noqa: E731
            clear, maize = ~any_of(weed), any_of(~weed & (c > 1 - c - w))
            on_colab = t.drop_duplicates('cell').set_index('cell')['clear_patches']
            rng = np.random.default_rng([FE.SEED, si, i])
            for k in range((c.shape[0] // cell) * (c.shape[1] // cell)):
                region = cell_region(grid, divmod(k, c.shape[1] // cell), cell, patch) & clear
                if region.sum() != on_colab.get(k, 0):
                    break
                for size in (s for s in FE.SIZES if s <= region.sum()):
                    for d in range(FE.DRAWS):
                        mask = random_mask(rng, grid, size, region).numpy()
                        rows.append((split, tile, k, str(size), d, int((mask & maize).sum())))
    return pd.DataFrame(rows, columns=[*KEYS, 'maize'])


def by_content(removals, maize, cell_cm2):
    """Mean rise max(0, s after - s before) in cm2 and share of removals that raise s, by content of the patches."""
    t = removals.merge(maize, on=KEYS)
    change = (t['s_after'] - t['s_before']) * cell_cm2
    t = t.assign(size=t['size'].astype(int), content=np.where(t['maize'] == 0, 'soil only', 'with maize'),
                 rise=change.clip(lower=0), rising=change > 0)
    return (t.groupby(['split', 'fill', 'size', 'content'])
            .agg(removals=('rise', 'size'), mean_rise_cm2=('rise', 'mean'), share_rising=('rising', 'mean')).reset_index())


def margin(removals, blocks, cell_cm2):
    """How much lower the main figure of the nearest soil patch is than that of bare soil. blocks: {split: lists of the
    tile ids of one location}."""
    rise = FE.cell_rise(removals[removals['size'] != 'all'], cell_cm2)
    cells = rise.groupby(['split', 'fill', 'tile', 'cell']).mean().unstack('fill')
    rows = []
    for split, places in blocks.items():
        c = cells.loc[split]
        d = c['bare_soil'] - c['nearest_soil_patch']
        by_place = np.array([[d.loc[t].sum(), len(d.loc[t])] for t in
                             ([k for k in b if k in d.index.get_level_values('tile')] for b in places) if t])
        draws = by_place[np.random.default_rng(0).integers(0, len(by_place), (BOOT, len(by_place)))].sum(axis=1)
        low, high = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
        rows.append({'split': split, 'locations': len(by_place), 'cells': len(d), 'bare_soil_cm2': c['bare_soil'].mean(),
                     'nearest_soil_patch_cm2': c['nearest_soil_patch'].mean(), 'difference_cm2': d.mean(),
                     'ci_low': low, 'ci_high': high, 'cells_nearest_lower': int((d > 1e-9).sum()),
                     'cells_bare_lower': int((d < -1e-9).sum())})
    return pd.DataFrame(rows)


def main():
    out = RESULTS / 'weeds_fake_edges'
    removals = pd.read_csv(out / 'removals.csv', dtype={'size': str})
    maps = {}
    for split in FE.SPLITS:
        with np.load(RESULTS / f'weeds_authors/dlv3p_msi_3/probs_{split}.npz') as z:
            maps[split] = [str(i) for i in z['ids']], z['p_crop'], z['p_weed']
    maize = maize_patches(removals, maps)
    cell_cm2 = 200 ** 2 * GSD_CM ** 2
    table = by_content(removals, maize, cell_cm2)
    both = margin(removals, {'val': val_location_blocks(maps['val'][0]), 'test': location_blocks(maps['test'][0])}, cell_cm2)
    for t, name in ((table, 'by_content.csv'), (both, 'margin.csv')):
        t.to_csv(out / name, index=False, lineterminator='\n', float_format='%.6g')
    drawn = int((removals['size'] != 'all').sum())
    print(f'{table["removals"].sum()} of {drawn} random removals repeated')
    print(table.to_string(index=False))
    print(both.to_string(index=False))


if __name__ == '__main__':
    main()
