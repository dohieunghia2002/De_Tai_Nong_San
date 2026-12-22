"""Explanations of the per-cell spraying decisions, and a test of whether they are faithful.

A cell's decision depends only on its score s, the share of its pixels whose most probable class is weed
(src.weeds.decision), so explaining the decision means explaining s: which input pixels and which spectral bands
raise it. The model has a large receptive field, so pixels outside the cell can matter too; attributions cover the
whole tile.

s counts pixels, so it has no gradient. The gradient methods explain the cell's mean P(weed) instead, the smooth
quantity whose argmax gives the weed pixels (a surrogate of s); everything tied to the decision (s, the deletion test,
SPRAY flips, band importance) uses s itself. Attributions compared:
  integrated_gradients   Sundararajan et al. 2017 (ICML), from a 'bare soil' baseline: every band of every pixel set
                         to the band's median over background pixels of the training split. Attributions per pixel
                         and band sum to p(x) - p(baseline), p the cell's mean P(weed) (completeness, checked).
  grad_cam               Selvaraju et al. 2017 (ICCV), on the decoder features (stride 4) that feed the classifier.
  predicted_weed         the model's own weed pixels inside the cell (ties: the larger P(weed) mass), a reference
                         that needs no explanation method; the ranking of the counterfactuals of src.weeds.counterfactual.
Band importance: each band in turn is replaced by its bare-soil value over the whole tile, and the drop in s recorded.
Gradients are taken of the cell's SUM of P(weed) (cell^2 times its mean) and scaled back: under float16 autocast the
gradient of a 40 000-pixel mean underflows to zero.

Faithfulness (deletion test, Petsiuk et al. 2018, with random controls), for the SPRAY and DEFER cells: the patches
an explanation ranks highest are replaced by bare soil and s is recomputed; the same number of patches drawn at
random over the whole tile, and inside the cell, gives the controls. A faithful explanation removes the weed evidence:
s drops more than under the random controls, and SPRAY decisions flip sooner. --fill nearest_soil_patch replaces a
removed patch with the nearest patch of the same tile that the model sees as all soil (soil_patch_fill) instead of
the flat bare-soil spectrum: a gentler removal, added for reviewer 4 of FTNCT-09 (protocol of 22/12/2026,
docs/BAN_GIAO_SESSION.md, section 0, item 12). Run on Colab GPU:

  python -m src.weeds.explain --data <dir with weedsgalore_<split>.npz> --ckpt <dlv3p_msi_3.pth> --out <dir>
                              [--expect <go_no_go.json reported for this model>] [--fill nearest_soil_patch]

The decisions are computed once (decisions.csv) and reused by later sessions; per-tile results go to <out>/parts/, so
an interrupted run resumes, and settings are fixed per output folder (xai_config.json). When every tile is done the
parts are merged into xai_cells.csv, xai_deletion.csv, xai_maps.npz and xai_summary.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.weeds.analyze import PRIMARY, clean, primary_decisions, test_location_folds
from src.weeds.authors import load_checkpoint
from src.weeds.data import BANDS, load_npz, to_3class
from src.weeds.decision import (DEFER, NO_SPRAY, SPRAY, TIE, cell_table, decide_conformal, decision_metrics,
                                needs_spray)
from src.weeds.train import evaluate

XAI_VERSION = 3  # bump when an explanation or the deletion test changes: parts of another version are not merged
# (3, 15/11/2026: s is the share of weed pixels; the deletion test and band importance measure it)
WEED = 2
METHODS = ('integrated_gradients', 'grad_cam', 'predicted_weed')
CONTROLS = ('random_tile', 'random_cell')
FRACTIONS = (0.005, 0.01, 0.02, 0.05, 0.1)  # share of the tile's patches removed in the deletion test
MAP_POOL = 4  # attribution maps are stored average-pooled 4 x 4 (600 -> 150 px)
WEED_RANK = 1024  # predicted_weed ranking: weed pixels x WEED_RANK + P(weed) mass (a 20 px patch has at most 400)
# what a removed patch is replaced with in the deletion test: bare soil (reported), or the nearest all-soil patch of
# the tile (added for reviewer 4 of FTNCT-09, protocol of 22/12/2026; IG's baseline and band importance keep bare soil)
FILLS = ('bare_soil', 'nearest_soil_patch')


def autocast(x, amp):
    return torch.autocast('cuda', dtype=torch.float16, enabled=amp and x.is_cuda)


def check_grid(height, width, cell, patch):
    if height % cell or width % cell or cell % patch:
        raise ValueError(f'the cell ({cell} px) must divide the tile ({height} x {width}), and the patch ({patch} px) '
                         'the cell')


def soil_values(x, y, step=4):
    """Bare-soil value per band, scaled to [0, 1] like the model input: the median over background pixels (label 0)
    of uint16 tiles x (n, bands, H, W) with labels y (n, H, W), on every step-th pixel."""
    xs, bg = x[:, :, ::step, ::step], y[:, ::step, ::step] == 0
    return np.array([np.median(xs[:, b][bg]) for b in range(x.shape[1])], dtype=np.float32) / 65535.0


def weed_prob(logits):
    return torch.softmax(logits.float(), dim=1)[:, WEED]


def weed_pixels(logits):
    """Pixels whose most probable class is weed, (n, H, W) bool, exactly as decision.predicted_weed finds them on the
    stored maps: softmax in float32, P(crop) and P(weed) rounded to float16 (as train.evaluate stores them), argmax
    with ties going to the earlier class (background, crop, weed)."""
    p = torch.softmax(logits.float(), dim=1)[:, 1:].half().float()
    pc, pw = p[:, 0], p[:, 1]
    return (pw > pc) & (pw > 1 - pc - pw)


def cell_fractions(weed, cell):
    """Share of weed pixels in every cell, (n, H / cell, W / cell) in float64: pixel counts, then one division, the
    same number decision.cell_table gives for the stored maps."""
    n, h, w = weed.shape
    return weed.double().view(n, h // cell, cell, w // cell, cell).sum((2, 4)) / (cell * cell)


def cell_scores(model, x, cell, amp=True):
    """Decision score s of every cell, (n, H / cell, W / cell) in float64, for a batch x (n, bands, H, W) in [0, 1]."""
    with autocast(x, amp):
        logits = model(x)
    return cell_fractions(weed_pixels(logits), cell)


def cell_prob_scores(model, x, cell, amp=True):
    """Mean P(weed) of every cell, (n, H / cell, W / cell): the smooth surrogate of s that the gradient methods
    explain."""
    with autocast(x, amp):
        logits = model(x)
    return F.avg_pool2d(weed_prob(logits)[:, None], cell)[:, 0]


def cell_sum(p, rc, cell):
    """Sum of a map (..., H, W) over cell rc = (row, col)."""
    r, c = rc
    return p[..., r * cell:(r + 1) * cell, c * cell:(c + 1) * cell].sum((-2, -1))


def integrated_gradients(model, x, base, rc, cell, steps=32, batch=4, amp=True):
    """Attributions (bands, H, W) of the mean P(weed) of cell rc for one tile x (bands, H, W), from the bare-soil
    image, by the midpoint rule over `steps` points; also p(x) - p(baseline), which the attributions should sum to."""
    base_img = base.view(-1, 1, 1).expand_as(x)
    diff = x - base_img
    grad_sum = torch.zeros_like(x)
    alphas = (torch.arange(steps, device=x.device, dtype=torch.float32) + 0.5) / steps
    for i in range(0, steps, batch):
        xi = (base_img + alphas[i:i + batch].view(-1, 1, 1, 1) * diff).detach().requires_grad_(True)
        with autocast(xi, amp):
            logits = model(xi)
        total = cell_sum(weed_prob(logits), rc, cell).sum()  # cell^2 * s per image, kept large for float16
        grad_sum += torch.autograd.grad(total, xi)[0].float().sum(0)
    with torch.no_grad():
        s_x, s_base = cell_prob_scores(model, torch.stack([x, base_img]), cell, amp)[:, rc[0], rc[1]].tolist()
    return diff * grad_sum / (steps * cell * cell), s_x - s_base


def grad_cams(model, x, cells_rc, cell, amp=True):
    """Grad-CAM map (H, W) of the mean P(weed) of each cell in cells_rc, on decoder features computed once for the
    tile."""
    with torch.no_grad(), autocast(x, amp):
        feat = model.features(x[None])
    maps = []
    for rc in cells_rc:
        f = feat.float().detach().requires_grad_(True)
        with autocast(x, amp):
            logits = model.head(f, x.shape[-2:])
        g = torch.autograd.grad(cell_sum(weed_prob(logits), rc, cell).sum(), f)[0].float() / (cell * cell)
        cam = F.relu((g.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True))
        maps.append(F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[0, 0].detach())
    return maps


def patch_sums(m, patch):
    """Sum of a map (H, W) over each patch: (H / patch, W / patch), in float64 so that the predicted_weed ranking
    (weed pixels x WEED_RANK + P(weed) mass) keeps its tie-break."""
    return F.avg_pool2d(m[None, None].double(), patch)[0, 0] * patch * patch


def top_mask(scores, n):
    """The n patches with the highest scores, as a boolean mask of the patch grid."""
    mask = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
    mask[torch.topk(scores.flatten(), n).indices] = True
    return mask.view_as(scores)


def random_mask(rng, shape, n, region=None):
    """n patches drawn without replacement, from the whole grid or from the patches where `region` is True."""
    cand = np.flatnonzero(np.ones(shape, bool) if region is None else region)
    mask = np.zeros(int(np.prod(shape)), bool)
    mask[rng.choice(cand, size=n, replace=False)] = True
    return torch.from_numpy(mask.reshape(shape))


def occlude(x, base, mask, patch):
    """x (bands, H, W) with the patches of `mask` (H / patch, W / patch) replaced by `base`: the bare-soil value per
    band (bands,), or a fill image (bands, H, W) such as soil_patch_fill gives, whose pixels are taken at the same
    places."""
    up = mask.to(x.device).repeat_interleave(patch, 0).repeat_interleave(patch, 1)
    return torch.where(up[None], base if base.dim() == 3 else base.view(-1, 1, 1), x)


def soil_patch_fill(x, classes, patch):
    """The fill image of the 'nearest_soil_patch' removal (protocol of 22/12/2026, docs/BAN_GIAO_SESSION.md, section
    0, item 12): every patch of tile x (bands, H, W) takes the five bands of the nearest patch of the same tile in which
    the model, on the unedited tile, predicts no maize or weed pixel (classes (H, W), 0 = soil); nearest by Euclidean
    distance between places on the patch grid, ties to the earliest in row-major order. A patch that is all soil takes
    itself, so removing it changes nothing. None when the tile has no such patch (the caller then uses bare soil)."""
    bands, h, w = x.shape
    gh, gw = h // patch, w // patch
    soil = (classes.reshape(gh, patch, gw, patch) == 0).all(dim=3).all(dim=1).flatten().cpu().numpy()
    src = np.flatnonzero(soil)
    if len(src) == 0:
        return None
    r, c = np.divmod(np.arange(gh * gw), gw)
    sr, sc = np.divmod(src, gw)
    nearest = src[((r[:, None] - sr[None]) ** 2 + (c[:, None] - sc[None]) ** 2).argmin(axis=1)]  # first minimum
    tiles = x.reshape(bands, gh, patch, gw, patch).permute(1, 3, 0, 2, 4).reshape(gh * gw, bands, patch, patch)
    filled = tiles[torch.from_numpy(nearest).to(x.device)]
    return filled.reshape(gh, gw, bands, patch, patch).permute(2, 0, 3, 1, 4).reshape(bands, h, w)


def removal_fill(x, base, classes, patch, fill):
    """What a removed patch is replaced with: the bare-soil values `base` ('bare_soil', the reported test), or the
    image of soil_patch_fill ('nearest_soil_patch'; bare soil if the tile has no all-soil patch). Also returns whether
    that fallback was needed."""
    if fill not in FILLS:
        raise ValueError(f'unknown fill {fill!r}: one of {FILLS}')
    if fill == 'bare_soil':
        return base, False
    img = soil_patch_fill(x, classes, patch)
    return (base, True) if img is None else (img, False)


def cell_region(shape, rc, cell, patch):
    """Patches of the grid that lie inside cell rc."""
    k = cell // patch
    region = np.zeros(shape, bool)
    region[rc[0] * k:(rc[0] + 1) * k, rc[1] * k:(rc[1] + 1) * k] = True
    return region


@torch.no_grad()
def deletion_tile(model, x, base, tested, cell, patch, rng, fractions=FRACTIONS, draws=10, batch=8, amp=True):
    """Deletion test for the tested cells of one tile. tested: {cell index: ((row, col), {method: map (H, W)})}.
    At each fraction, every tested cell is scored after removing the top patches of each of its maps, and random
    patches inside it (`draws` times); random patches over the whole tile (`draws` times) are drawn once per tile,
    since one occluded image gives every cell's score. One row per (cell, occluded image)."""
    check_grid(x.shape[1], x.shape[2], cell, patch)
    grid = (x.shape[1] // patch, x.shape[2] // patch)
    ranked = {k: {name: patch_sums(m, patch) for name, m in maps.items()} for k, (_, maps) in tested.items()}
    jobs = []  # (cell index, or None for an occlusion shared by every tested cell; method; fraction; draw; mask)
    for f in fractions:
        n = int(math.ceil(f * grid[0] * grid[1]))
        jobs += [(None, 'random_tile', f, d, random_mask(rng, grid, n)) for d in range(draws)]
        for k, (rc, _) in tested.items():
            region = cell_region(grid, rc, cell, patch)
            jobs += [(k, name, f, 0, top_mask(sc, n)) for name, sc in ranked[k].items()]
            jobs += [(k, 'random_cell', f, d, random_mask(rng, grid, min(n, int(region.sum())), region))
                     for d in range(draws)]
    rows = []
    for i in range(0, len(jobs), batch):
        part = jobs[i:i + batch]
        s = cell_scores(model, torch.stack([occlude(x, base, j[-1], patch) for j in part]), cell, amp).cpu()
        for (k, name, f, d, _), sj in zip(part, s):
            for kk in (tested if k is None else [k]):
                rc = tested[kk][0]
                rows.append({'cell': kk, 'method': name, 'fraction': f, 'draw': d, 's_after': float(sj[rc])})
    return rows


@torch.no_grad()
def band_ablation(model, x, base, cell, amp=True):
    """Drop in every cell's score when one band at a time is set to its bare-soil value over the whole tile:
    (bands, H / cell, W / cell)."""
    xb = x.repeat(len(base), 1, 1, 1)
    for b in range(len(base)):
        xb[b, b] = base[b]
    s0 = cell_scores(model, x[None], cell, amp)[0]
    return s0[None] - cell_scores(model, xb, cell, amp)


def explain_tile(model, x, base, cells, cell, patch, rng, steps=32, draws=10, ig_batch=4, batch=8, amp=True,
                 fill='bare_soil'):
    """Explanations for the cells of one tile. x: tile (bands, H, W) in [0, 1] on the model's device; cells: rows of
    the decision table for this tile (columns cell, decision); fill: what the deletion test puts in a removed patch
    (FILLS; IG's baseline and band importance always use bare soil). Returns one row per cell, the deletion rows of
    the SPRAY and DEFER cells, maps {name: (n_cells, H / 4, W / 4)} in float32, and the time spent (with
    'fill_fallback': bare soil had to replace the nearest soil patch)."""
    check_grid(x.shape[1], x.shape[2], cell, patch)
    t0 = time.time()
    n_cols = x.shape[2] // cell
    with torch.no_grad():
        with autocast(x, amp):
            logits = model(x[None])
        pred, weed = weed_prob(logits)[0], weed_pixels(logits)[0]
        removed, fallback = removal_fill(x, base, logits.argmax(1)[0], patch, fill)
        s_model = cell_fractions(weed[None], cell)[0]  # the decision score, rescored here
        p_model = F.avg_pool2d(pred[None, None], cell)[0, 0]  # what the gradient methods explain
    ablation = band_ablation(model, x, base, cell, amp)
    rcs = [divmod(int(k), n_cols) for k in cells['cell']]
    cams = grad_cams(model, x, rcs, cell, amp)
    cell_rows, ig_maps, cam_maps, tested = [], [], [], {}
    for (_, c), rc, cam in zip(cells.iterrows(), rcs, cams):
        attr, gap = integrated_gradients(model, x, base, rc, cell, steps, ig_batch, amp)
        ig_map = attr.sum(0)
        ig_maps.append(F.avg_pool2d(ig_map[None, None], MAP_POOL)[0, 0].cpu().numpy())
        cam_maps.append(F.avg_pool2d(cam[None, None], MAP_POOL)[0, 0].cpu().numpy())
        k = int(c['cell'])
        cell_rows.append({'cell': k, 's_model': float(s_model[rc]), 'p_model': float(p_model[rc]), 'ig_gap': gap,
                          'ig_sum': float(ig_map.sum()),
                          **{f'ig_{b}': v for b, v in zip(BANDS, attr.sum((1, 2)).tolist())},
                          **{f'ablate_{b}': float(ablation[i][rc]) for i, b in enumerate(BANDS)}})
        if c['decision'] in (SPRAY, DEFER):
            in_cell = torch.zeros_like(pred, dtype=torch.float64)
            in_cell[rc[0] * cell:(rc[0] + 1) * cell, rc[1] * cell:(rc[1] + 1) * cell] = 1
            own = (weed.double() * WEED_RANK + pred.double()) * in_cell  # weed pixels first, then P(weed) mass
            tested[k] = (rc, {'integrated_gradients': ig_map, 'grad_cam': cam, 'predicted_weed': own})
    t1 = time.time()
    dels = deletion_tile(model, x, removed, tested, cell, patch, rng, draws=draws, batch=batch, amp=amp) if tested \
        else []
    maps = {'integrated_gradients': np.stack(ig_maps), 'grad_cam': np.stack(cam_maps)}
    return cell_rows, dels, maps, {'explain_s': t1 - t0, 'deletion_s': time.time() - t1, 'tested': len(tested),
                                   'fill_fallback': fallback}


def decisions_for_test(model, test, dev):
    """The model's decisions in the primary setting, from its probabilities on the test split (src.weeds.analyze)."""
    _, probs = evaluate(model, test, dev, keep_probs=True)  # P(crop), P(weed) in float16, as stored
    cells = cell_table(test['ids'], to_3class(test['y']), probs[:, 0], probs[:, 1], PRIMARY['cell_size'])
    return primary_decisions(cells, test_location_folds(list(test['ids'])))


def decision_check(t, expected):
    """Decision metrics and thresholds of table t next to those reported for the same model (a go_no_go.json)."""
    m = decision_metrics(t['decision'].to_numpy(), needs_spray(t['w'], PRIMARY['tau']), t['w'].to_numpy(),
                         t['crop'].to_numpy())
    lam = t.groupby('fold')[['lam_lo', 'lam_hi']].first()
    got = {'spray_reduction': m['spray_reduction'], 'deferred': m['deferred'],
           'missed_need_rate': m['missed_need_rate'], 'false_spray_rate': m['false_spray_rate'],
           'lam_lo': lam['lam_lo'].tolist(), 'lam_hi': lam['lam_hi'].tolist()}
    if expected is None:
        return {'computed': got}
    want = {'spray_reduction': expected['checks']['C2_spray_reduction']['value'],
            'deferred': expected['checks']['C3_deferred']['value'],
            **{k: expected['info'][k] for k in ('missed_need_rate', 'false_spray_rate', 'lam_lo', 'lam_hi')}}
    diff = max(float(np.max(np.abs(np.subtract(got[k], want[k])))) for k in want)
    return {'computed': got, 'reported': want, 'max_abs_diff': diff}


def faithfulness(deletion, cells):
    """Per method and removed fraction: mean relative drop of s, share of cells where the drop beats the mean drop of
    each random control (a tie does not count), and the share of SPRAY cells that are no longer SPRAY. SPRAY is judged on the rescored s
    (s_model) with the cell's thresholds, so that a cell sitting on a threshold does not count as flipped by
    rounding alone."""
    if deletion.empty:  # no SPRAY or DEFER cell among those explained
        return {}
    df = deletion.merge(cells[['tile', 'cell', 's_model', 'lam_lo', 'lam_hi']], on=['tile', 'cell'])
    df['spray_before'] = decide_conformal(df['s_model'], df['lam_lo'], df['lam_hi']) == SPRAY
    df['drop'] = df['s_model'] - df['s_after']
    df['rel_drop'] = df['drop'] / df['s_model'].where(df['s_model'] > 0)  # a DEFER cell may have no weed pixel
    df['flipped'] = decide_conformal(df['s_after'], df['lam_lo'], df['lam_hi']) != SPRAY
    per_cell = df.groupby(['tile', 'cell', 'spray_before', 'method', 'fraction'], as_index=False)[
        ['drop', 'rel_drop', 'flipped']].mean()
    out = {}
    for f, g in per_cell.groupby('fraction'):
        rand = {ctrl: g[g['method'] == ctrl].set_index(['tile', 'cell'])['drop'] for ctrl in CONTROLS}
        for m in METHODS + CONTROLS:
            gm = g[g['method'] == m].set_index(['tile', 'cell'])
            res = {'cells': len(gm), 'mean_rel_drop': float(gm['rel_drop'].mean()),
                   'spray_flip_rate': float(gm[gm['spray_before']]['flipped'].mean())}
            if m in METHODS:
                for ctrl in CONTROLS:
                    # s is a share of pixels, so a drop can equal the mean drop of the draws exactly (they differ by a
                    # multiple of 1 / (draws x cell^2)): a tie, up to rounding (decision.TIE), is not a win
                    res[f'beats_{ctrl}'] = float((gm['drop'] > rand[ctrl].loc[gm.index] + TIE).mean())
            out.setdefault(m, {})[str(f)] = res
    return out


def run(args, dev):
    out = Path(args.out)
    parts = out / 'parts'
    parts.mkdir(parents=True, exist_ok=True)
    # the primary setting too (tau, ...): its decisions fix which cells are explained, so a folder never mixes two
    config = {'version': XAI_VERSION, 'ckpt': Path(args.ckpt).name,
              **{k: getattr(args, k) for k in ('steps', 'patch', 'draws', 'seed', 'amp')}, 'primary': PRIMARY,
              **({'fill': args.fill} if args.fill != 'bare_soil' else {})}  # the reported runs' config has no 'fill'
    if (out / 'xai_config.json').exists() and json.loads((out / 'xai_config.json').read_text()) != config:
        raise ValueError(f'{out} holds results made with other settings ({(out / "xai_config.json").read_text()}); '
                         f'this run has {config}: use a new output folder')
    (out / 'xai_config.json').write_text(json.dumps(config))

    model = load_checkpoint(args.ckpt, len(BANDS), 3, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    if (out / 'soil_baseline.json').exists():
        soil = np.array(json.loads((out / 'soil_baseline.json').read_text())['values'], dtype=np.float32)
    else:
        tr = load_npz(Path(args.data) / 'weedsgalore_train.npz')
        soil = soil_values(tr['x'], tr['y'])
        del tr
        (out / 'soil_baseline.json').write_text(json.dumps({'bands': BANDS, 'values': soil.tolist(),
                                                            'source': 'median of background pixels, train split'}))
    base = torch.from_numpy(soil).to(dev)

    test = load_npz(Path(args.data) / 'weedsgalore_test.npz')
    if (out / 'decisions.csv').exists():  # fixed by the first session, so every tile explains the same decisions
        cells = pd.read_csv(out / 'decisions.csv')
    else:
        cells = decisions_for_test(model, test, dev)
        expected = json.loads(Path(args.expect).read_text()) if args.expect else None
        check = decision_check(cells, expected)
        (out / 'decision_check.json').write_text(json.dumps(clean(check), indent=1))
        if check.get('max_abs_diff', 0) > 1e-6:
            print(f'WARNING: decisions differ from the reported ones (max abs diff {check["max_abs_diff"]:.2e}); '
                  'see decision_check.json', flush=True)
        cells.to_csv(out / 'decisions.csv', index=False)
    counts = {name: int((cells['decision'] == k).sum()) for k, name in ((SPRAY, 'spray'), (NO_SPRAY, 'no_spray'),
                                                                         (DEFER, 'defer'))}
    print(f'{len(cells)} cells, decisions {counts}', flush=True)

    tiles = list(dict.fromkeys(cells['tile']))[:args.limit_tiles or None]
    if not all((parts / f'{t}.npz').exists() for t in tiles):
        (out / 'xai_summary.json').unlink(missing_ok=True)  # only a finished run has a summary
    index = {t: i for i, t in enumerate(test['ids'])}
    t0 = time.time()
    for k, tile in enumerate(tiles):
        part = parts / f'{tile}.npz'
        if part.exists():
            continue
        if time.time() - t0 > args.budget_hours * 3600:
            print('time budget reached: rerun to resume', flush=True)
            return
        x = torch.from_numpy(test['x'][index[tile]].astype(np.float32) / 65535.0).to(dev)
        tile_cells = cells[cells['tile'] == tile]
        rows, dels, maps, timing = explain_tile(model, x, base, tile_cells, PRIMARY['cell_size'], args.patch,
                                                np.random.default_rng([args.seed, k]), args.steps, args.draws,
                                                args.ig_batch, args.batch, args.amp, args.fill)
        for r, (_, c) in zip(rows, tile_cells.iterrows()):
            r['decision'] = int(c['decision'])  # kept with the part, checked when merging
        tmp = parts / f'{tile}.tmp.npz'
        np.savez_compressed(tmp, cells=json.dumps(rows), deletion=json.dumps(dels), **maps,
                            fill_fallback=np.array(timing['fill_fallback']))
        if timing['fill_fallback']:
            print(f'{tile}: no patch of the tile is all soil for the model: bare soil fills its removed patches',
                  flush=True)
        tmp.replace(part)
        err = max(abs(r['ig_sum'] - r['ig_gap']) for r in rows)
        print(f'{tile}: {len(rows)} cells ({timing["tested"]} tested) in {timing["explain_s"]:.0f} s + deletion '
              f'{timing["deletion_s"]:.0f} s | integrated gradients completeness: max abs error {err:.2e}', flush=True)
        if args.limit_tiles:
            tested_all = int(cells['decision'].isin([SPRAY, DEFER]).sum())
            per_tested = timing['deletion_s'] / max(timing['tested'], 1)
            est = timing['explain_s'] * cells['tile'].nunique() + per_tested * tested_all
            print(f'estimated full run: {est / 60:.0f} min ({cells["tile"].nunique()} tiles, {tested_all} tested '
                  'cells)', flush=True)

    cell_rows, del_rows, maps = [], [], {m: [] for m in ('integrated_gradients', 'grad_cam')}
    fallback_tiles = []
    for tile in tiles:
        with np.load(parts / f'{tile}.npz') as p:
            cell_rows += [{'tile': tile, **r} for r in json.loads(str(p['cells']))]
            del_rows += [{'tile': tile, **r} for r in json.loads(str(p['deletion']))]
            for m in maps:
                maps[m].append(p[m])
            if 'fill_fallback' in p and bool(p['fill_fallback']):
                fallback_tiles.append(tile)
    merged = pd.DataFrame(cell_rows).rename(columns={'decision': 'decision_part'})
    xai = cells.merge(merged, on=['tile', 'cell'])
    if (xai['decision'] != xai['decision_part']).any():
        raise ValueError('parts were computed for other decisions than decisions.csv: use a new output folder')
    xai = xai.drop(columns='decision_part')
    deletion = pd.DataFrame(del_rows)
    xai.to_csv(out / 'xai_cells.csv', index=False)
    deletion.to_csv(out / 'xai_deletion.csv', index=False)
    # maps are stacked in the order of cell_rows: one map per (tile, cell)
    np.savez_compressed(out / 'xai_maps.npz', tile=np.array([r['tile'] for r in cell_rows]),
                        cell=np.array([r['cell'] for r in cell_rows]), **{m: np.concatenate(v) for m, v in maps.items()})
    err = (xai['ig_sum'] - xai['ig_gap']).abs()
    rescored = decide_conformal(xai['s_model'], xai['lam_lo'], xai['lam_hi'])
    summary = {'config': config, 'cells': len(xai), 'decisions': counts,
               'decision_check': json.loads((out / 'decision_check.json').read_text())
               if (out / 'decision_check.json').exists() else None,
               'rescored_decision_differs': int((rescored != xai['decision']).sum()),
               'score_check_max_abs_diff': float((xai['s_model'] - xai['s']).abs().max()),
               'soil_baseline': dict(zip(BANDS, soil.tolist())),
               'fill': args.fill, 'tiles_filled_with_bare_soil_instead': fallback_tiles if args.fill != 'bare_soil'
               else None,
               'ig_completeness_abs_error': {'median': float(err.median()), 'max': float(err.max())},
               'ig_completeness_rel_error_median': float((err / xai['ig_gap'].abs().clip(lower=1e-6)).median()),
               'faithfulness': faithfulness(deletion, xai)}
    (out / 'xai_summary.json').write_text(json.dumps(clean(summary), indent=1))
    print(json.dumps(clean({k: summary[k] for k in ('decisions', 'rescored_decision_differs',
                                                    'ig_completeness_abs_error')}), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--expect', default=None, help='go_no_go.json reported for this model, to check the decisions')
    ap.add_argument('--steps', type=int, default=32, help='integrated gradients: points on the path')
    ap.add_argument('--patch', type=int, default=20, help='deletion test: patch size in pixels (5 cm)')
    ap.add_argument('--draws', type=int, default=10, help='deletion test: random draws per control and fraction')
    ap.add_argument('--ig-batch', type=int, default=4)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fill', choices=FILLS, default='bare_soil',
                    help='deletion test: what replaces a removed patch (IG baseline and band importance: bare soil)')
    ap.add_argument('--no-amp', dest='amp', action='store_false', help='float32 throughout (slower, more memory)')
    ap.add_argument('--budget-hours', type=float, default=3.0)
    ap.add_argument('--limit-tiles', type=int, default=0, help='explain only the first N tiles (smoke test)')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '')
    run(args, dev)


if __name__ == '__main__':
    main()
