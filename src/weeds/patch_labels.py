"""Are the patches named by the verified counterfactual explanations weeds by the labels? Asked by the FTNCT-09
reviewers on 22/12/2026 (reviewer 4, point 5: distinguish the check of the model's response from evidence that the
explanation is agronomically meaningful). An analysis added after the results were known: it sets nothing new.

For every SPRAY cell of a counterfactual check run (cfcheck_cells.csv of src.weeds.counterfactual_check), the
explanation as shown is its first k_not_spray_model ranked patches ("remove these k patches and the cell is no longer
sprayed"); for every DEFER cell, its first k_no_spray_model patches. Inside these 20 x 20 px patches the model's weed
pixels (decision.predicted_weed on the stored test probability maps of the model the run checked) are compared with
the labels: how many are labelled weed, how many maize, and how many patches hold any labelled weed. Reference: the
same shares over every predicted weed pixel of the same cells, i.e. how right the model's weed pixels are anyway. The
stored maps may differ from the model run on Colab by 1-2 weed pixels in a few cells (explain.check_example), so the
patches are those of the run and the pixels those of the stored maps.

Runs: the reported one (patches replaced by the bare-soil spectrum, results/weeds_cfcheck) and the one with the
nearest all-soil patch (results/weeds_cfcheck_soilpatch). Writes to --out patch_labels_cells.csv (one row per run and
cell) and patch_labels.csv (pooled per run and decision). Needs only numpy and pandas: seconds on a CPU.

  python -m src.weeds.patch_labels --zip data/weedsgalore/weedsgalore-dataset.zip --out results/weeds_patch_labels
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.weeds.data import load_split, to_3class
from src.weeds.decision import DEFER, SPRAY, predicted_weed

RUNS = {'bare_soil': Path('results/weeds_cfcheck'), 'nearest_soil_patch': Path('results/weeds_cfcheck_soilpatch')}
PROBS = Path('results/weeds_authors')  # <ckpt name>/probs_test.npz
K_COLUMN = {SPRAY: 'k_not_spray_model', DEFER: 'k_no_spray_model'}  # the explanation shown for each decision
WEED, CROP = 2, 1  # classes of data.to_3class


def explanation_patches(row, k_col):
    """The first k ranked patches of a cfcheck_cells.csv row (tile patch indices), or None when k is not finite."""
    k = row[k_col]
    if not np.isfinite(k):
        return None
    patches = [int(p) for p in str(row['patches']).split()]
    if len(patches) < int(k):
        raise ValueError(f"{row['tile']} cell {row['cell']}: k = {k} but only {len(patches)} patches listed")
    return patches[:int(k)]


def cell_row(y3, pred, cell_idx, patches, cell, patch):
    """Counts for one cell of one tile: y3 and pred are that tile's label (0, 1, 2) and predicted weed maps."""
    cols, grid_cols = y3.shape[1] // cell, y3.shape[1] // patch
    r, c = divmod(int(cell_idx), cols)
    ys, ps = [], []
    for p in patches:
        pr, pc = divmod(p, grid_cols)
        if not (r * cell <= pr * patch < (r + 1) * cell and c * cell <= pc * patch < (c + 1) * cell):
            raise ValueError(f'patch {p} is outside cell {cell_idx}')
        ys.append(y3[pr * patch:(pr + 1) * patch, pc * patch:(pc + 1) * patch])
        ps.append(pred[pr * patch:(pr + 1) * patch, pc * patch:(pc + 1) * patch])
    yp, pp = np.stack(ys).reshape(len(patches), -1), np.stack(ps).reshape(len(patches), -1)
    yc = y3[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
    pcl = pred[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
    return {'k': len(patches), 'pixels': int(yp.size), 'labelled_weed': int((yp == WEED).sum()),
            'pred': int(pp.sum()), 'pred_weed': int((pp & (yp == WEED)).sum()),
            'pred_crop': int((pp & (yp == CROP)).sum()), 'patches_labelled_weed': int((yp == WEED).any(1).sum()),
            'patches_pred': int(pp.any(1).sum()), 'cell_pred': int(pcl.sum()),
            'cell_pred_weed': int((pcl & (yc == WEED)).sum()), 'cell_pred_crop': int((pcl & (yc == CROP)).sum()),
            'cell_labelled_weed': int((yc == WEED).sum())}


def run_rows(name, cf, ids, y3, pred, cell, patch):
    index = {t: i for i, t in enumerate(ids)}
    rows = []
    for _, r in cf.iterrows():
        k_col = K_COLUMN.get(int(r['decision']))
        if k_col is None:
            continue
        patches = explanation_patches(r, k_col)
        base = {'run': name, 'tile': r['tile'], 'cell': int(r['cell']), 'decision': int(r['decision'])}
        if patches is None:
            rows.append({**base, 'k': np.nan})  # no finite k: no explanation of this kind to compare
            continue
        i = index[r['tile']]
        rows.append({**base, **cell_row(y3[i], pred[i], r['cell'], patches, cell, patch)})
    return rows


def pooled(cells):
    """One row per run and decision: pooled shares, and the per-cell share of predicted weed pixels labelled weed."""
    out = []
    for (name, dec), g in cells.groupby(['run', 'decision'], sort=False):
        n_all = len(g)
        g = g[g['k'].notna()]
        share = g['pred_weed'] / g['pred'].where(g['pred'] > 0)
        out.append({'run': name, 'decision': dec, 'cells': n_all, 'cells_with_k': len(g), 'patches': int(g['k'].sum()),
                    'pred': int(g['pred'].sum()), 'pred_labelled_weed': g['pred_weed'].sum() / g['pred'].sum(),
                    'pred_labelled_crop': g['pred_crop'].sum() / g['pred'].sum(),
                    'cell_share_median': share.median(), 'cell_share_q1': share.quantile(0.25),
                    'cell_share_q3': share.quantile(0.75), 'cells_share_below_half': int((share < 0.5).sum()),
                    'patches_with_labelled_weed': int(g['patches_labelled_weed'].sum()),
                    'patches_with_pred': int(g['patches_pred'].sum()),
                    'pixels_labelled_weed': g['labelled_weed'].sum() / g['pixels'].sum(),
                    'reference_pred_labelled_weed': g['cell_pred_weed'].sum() / g['cell_pred'].sum(),
                    'reference_pred_labelled_crop': g['cell_pred_crop'].sum() / g['cell_pred'].sum()})
    return pd.DataFrame(out)


def run(zip_path, out_dir, runs=None, probs_dir=PROBS):
    runs = runs or RUNS
    test = load_split(zip_path, 'test')
    ids = list(test['ids'])
    y3 = to_3class(test['y'])
    rows, preds = [], {}
    for name, folder in runs.items():
        folder = Path(folder)
        cfg = json.loads((folder / 'cfcheck_config.json').read_text())
        model = Path(cfg['ckpt']).stem
        if model not in preds:
            with np.load(Path(probs_dir) / model / 'probs_test.npz') as z:
                if list(z['ids'].astype(str)) != ids:
                    raise ValueError(f'{model}: probabilities and labels are not in the same tile order')
                preds[model] = predicted_weed(z['p_crop'], z['p_weed'])
        cf = pd.read_csv(folder / 'cfcheck_cells.csv')
        rows += run_rows(name, cf, ids, y3, preds[model], cfg['cell'], cfg['patch'])
    cells = pd.DataFrame(rows)
    res = {'patch_labels_cells': cells, 'patch_labels': pooled(cells)}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for key, d in res.items():
        d.to_csv(out / f'{key}.csv', index=False, lineterminator='\n')
    return res


def summary(res):
    lines = []
    for r in res['patch_labels'].itertuples():
        kind = {SPRAY: 'SPRAY', DEFER: 'DEFER'}[r.decision]
        lines.append(f'{r.run}, {kind}: {r.cells_with_k} of {r.cells} cells with a finite k, {r.patches} patches')
        lines.append(f'  predicted weed pixels in the patches: labelled weed {r.pred_labelled_weed:.1%}, maize '
                     f'{r.pred_labelled_crop:.1%} (reference, every predicted weed pixel of these cells: '
                     f'{r.reference_pred_labelled_weed:.1%}, {r.reference_pred_labelled_crop:.1%})')
        lines.append(f'  per cell: median {r.cell_share_median:.1%}, quartiles {r.cell_share_q1:.1%}-'
                     f'{r.cell_share_q3:.1%}, below 50 %: {r.cells_share_below_half} cells')
        lines.append(f'  patches with labelled weed: {r.patches_with_labelled_weed}/{r.patches} '
                     f'({r.patches_with_labelled_weed / r.patches:.1%}); with predicted weed: {r.patches_with_pred}; '
                     f'all pixels of the patches labelled weed: {r.pixels_labelled_weed:.1%}')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--zip', required=True, help='weedsgalore-dataset.zip (test labels)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    print(summary(run(a.zip, a.out)))


if __name__ == '__main__':
    main()
