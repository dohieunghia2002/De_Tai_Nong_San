"""Decision rules from other papers, on the cells and calibration of the three-level rule (asked in the professor's
review of 28/11/2026 and in his reply of 02/12/2026: compare with more papers).

Main setting only: 0.5 m cells, the three pre-herbicide flights pooled, the test cells cross-calibrated in two parts by
location (each part is decided with what is learnt on the other part, analyze.test_location_folds), every tau of
analyze.TAUS. The rules, next to the policies of src.weeds.decision:
  weed_top1, weed_singleton   Melki et al. 2025 (arXiv 2501.07185), Sec. 2.3: the two rules besides Weed in set
                              (conformal_miss_only). The conformal set of a cell is that of the three-level rule over
                              {need, no need}; Weed top-1 sprays when "need" is in the set and ranks first in it, the
                              base model's ranking being the fixed threshold's call (s >= tau); Weed singleton sprays
                              when the set is {need}. Both decide every cell (no DEFER).
  sgr_<kappa>_d<delta>        Geifman and El-Yaniv 2017 (NeurIPS), Algorithm 1, selection with guaranteed risk: the
                              fixed threshold is the classifier, and a cell is decided only when its confidence kappa
                              reaches theta, chosen on the calibration cells by their binary search (the midpoint
                              rounded up, as in their line 5; floor until 06/12/2026) so that the selective
                              risk (the error rate among decided cells, both kinds of error) is below r* = 0.1 with
                              probability at least 1 - delta (binomial tail bound of their Lemma 3.1, delta divided by
                              the ceil(log2 m) steps); the other cells are DEFER. kappa 'sr': the softmax response,
                              their choice, as the cell mean of each pixel's largest class probability; 'margin':
                              |s - tau|. delta = 0.001, as in all their experiments, and 0.1. Their Algorithm 1 outputs
                              the threshold of its last step; we output the passing step with the largest coverage
                              (their Theorem 3.2 bounds all steps at once) and defer every cell when no step passes.
  crc_fnr                     Angelopoulos et al. 2024 (ICLR), conformal risk control with the false-negative-rate loss
                              of their Sec. 3.1, per tile: the share of the weed of the tile's cells that need spraying
                              that lies in cells left unsprayed. A cell is sprayed when s >= t; t is the largest
                              threshold whose mean calibration loss is at most alpha - (B - alpha) / n (their eq. 4,
                              B = 1, n calibration tiles), so that the expected loss on a new tile is at most
                              alpha = 0.1. No DEFER.
These settings were fixed on 02/12/2026 before the rules were run on any cell.

  python -m src.weeds.baselines --zip data/weedsgalore/weedsgalore-dataset.zip --out results/weeds_baselines

Writes baselines.csv: one row per model, tau and policy, with the metrics of decision_metrics.csv, the cell counts,
the per-fold threshold of each rule and the tile false-negative rate (the CRC loss, averaged over the test tiles).
Needs only numpy, pandas and the stored test probability maps: runs on a CPU in seconds.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.weeds.analyze import ALPHA, BETA, PRIMARY, SCOPES, TAUS, test_location_folds
from src.weeds.data import load_split, to_3class
from src.weeds.decision import (DEFER, NO_SPRAY, SPRAY, TIE, cell_table, cell_view, crossfit_decisions,
                                decide_threshold, decision_metrics, needs_spray)
from src.weeds.score_check import MODELS

R_STAR = 0.1           # SGR: target selective risk
DELTAS = (0.001, 0.1)  # SGR: confidence parameters (0.001: Geifman and El-Yaniv's value)
KAPPAS = ('sr', 'margin')
CRC_ALPHA = 0.1        # CRC: target expected tile false-negative rate
CRC_B = 1.0            # CRC: bound of the loss
BASE = ('plug_in', 'conformal_miss_only', 'conformal_3way')
POLICIES = BASE + ('weed_top1', 'weed_singleton') + tuple(f'sgr_{k}_d{d:g}' for k in KAPPAS for d in DELTAS) + (
    'crc_fnr',)


# ------------------------------------------------------------------------------------------- Melki et al. 2025
def melki_rules(s, lam_lo, lam_hi, base_spray):
    """Weed top-1 and Weed singleton on the three-level rule's conformal set: 'need' is in the set when s >= lam_lo,
    'no need' when s <= lam_hi (equal up to decision.TIE, as decide_conformal); base_spray: the fixed threshold."""
    s = np.asarray(s, dtype=float)
    need_in = s >= np.asarray(lam_lo, dtype=float) - TIE
    no_in = s <= np.asarray(lam_hi, dtype=float) + TIE
    top1 = need_in & (~no_in | np.asarray(base_spray, dtype=bool))
    single = need_in & ~no_in
    return np.where(top1, SPRAY, NO_SPRAY), np.where(single, SPRAY, NO_SPRAY)


# ------------------------------------------------------------------------------------ Geifman and El-Yaniv 2017
def binomial_upper(errors, n, delta, iters=200):
    """B* of their Lemma 3.1: the b solving sum_{j <= errors} C(n, j) b^j (1 - b)^(n - j) = delta, the tightest upper
    bound on the true error given `errors` errors among n (1 when nothing can be certified)."""
    if n <= 0 or errors >= n:
        return 1.0

    def cdf(b):
        lb, l1b = math.log(b), math.log1p(-b)
        return sum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lb + (n - j) * l1b)
                   for j in range(errors + 1))
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if mid <= 0.0 or mid >= 1.0:
            break
        if cdf(mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def sgr_threshold(kappa, error, r_star=R_STAR, delta=0.001):
    """Their Algorithm 1 on calibration cells with confidence kappa and 0/1 error of the classifier: the confidence
    threshold theta of the passing step (bound b* < r*) with the largest coverage, or +inf when no step passes.
    Returns (theta, bound) with the bound of that step (1.0 when none passes)."""
    kappa, error = np.asarray(kappa, dtype=float), np.asarray(error, dtype=bool)
    m = len(kappa)
    if m == 0:
        return math.inf, 1.0
    order = np.sort(kappa)
    k = max(1, math.ceil(math.log2(m)))
    zmin, zmax = 1, m
    best = (math.inf, 1.0)
    for _ in range(k):
        z = (zmin + zmax + 1) // 2  # their line 5: the midpoint rounded up, so z = 1 (every cell decided) never comes
        theta = float(order[z - 1])
        accepted = kappa >= theta - TIE  # equal confidences (e.g. |s - tau| on both sides of tau) up to rounding
        b = binomial_upper(int(error[accepted].sum()), int(accepted.sum()), delta / k)
        if b < r_star:
            zmax = z
            if theta < best[0]:
                best = (theta, b)
        else:
            zmin = z
    return best


def softmax_response(p_crop, p_weed, cell):
    """Cell mean of each pixel's largest class probability, (background = 1 - crop - weed, crop, weed), after the
    float16 rounding of decision.predicted_weed; one value per cell in cell_table's row order."""
    pc = np.asarray(p_crop, dtype=np.float16).astype(np.float64)
    pw = np.asarray(p_weed, dtype=np.float16).astype(np.float64)
    sr = np.maximum(np.maximum(np.clip(1 - pc - pw, 0, 1), pc), pw)
    return cell_view(sr, cell).mean(axis=(2, 4)).ravel()


# ------------------------------------------------------------------------------------- Angelopoulos et al. 2024
def tile_fnr(tiles, w, need, sprayed):
    """Per tile: the share of the weed of its cells that need spraying lying in cells not sprayed (0 without such
    weed); the FNR loss of their Sec. 3.1 with the cells as the predicted set. Returns a Series indexed by tile."""
    df = pd.DataFrame({'tile': tiles, 'need_w': np.where(need, w, 0.0),
                       'missed_w': np.where(np.asarray(need) & ~np.asarray(sprayed), w, 0.0)})
    g = df.groupby('tile', sort=False)[['need_w', 'missed_w']].sum()
    return (g['missed_w'] / g['need_w'].where(g['need_w'] > 0)).fillna(0.0)


def crc_threshold(tiles, s, w, need, alpha=CRC_ALPHA, b=CRC_B):
    """Their eq. 4 for the spraying rule s >= t on calibration cells: the largest t (fewest sprayed cells) whose mean
    tile FNR is at most alpha - (b - alpha) / n, n the number of tiles; -inf (spray every cell, their lambda_max) when
    no t qualifies."""
    s = np.asarray(s, dtype=float)
    n = len(pd.unique(np.asarray(tiles)))
    target = alpha - (b - alpha) / n
    for t in np.r_[math.inf, np.unique(s)[::-1]]:  # from spraying nothing to spraying every cell
        if tile_fnr(tiles, w, need, decide_threshold(s, t) == SPRAY).mean() <= target + 1e-12:
            return float(t)
    return -math.inf


# ------------------------------------------------------------------------------------------------- all rules
def test_cells(zip_path, probs_path, cell=None):
    """The main-setting test cells (pre-herbicide flights) with the softmax response and the location fold."""
    cell = cell or PRIMARY['cell_size']
    lab = load_split(zip_path, 'test')
    with np.load(probs_path) as pz:
        if list(pz['ids'].astype(str)) != list(lab['ids']):
            raise ValueError(f'{probs_path}: probabilities and labels are not in the same tile order')
        p_crop, p_weed = pz['p_crop'], pz['p_weed']
    c = cell_table(np.asarray(lab['ids']), to_3class(lab['y']), p_crop, p_weed, cell)
    c['sr'] = softmax_response(p_crop, p_weed, cell)
    c = c[c['date'].isin(SCOPES[PRIMARY['scope']])].reset_index(drop=True)
    c['fold'] = c['tile'].map(test_location_folds(list(dict.fromkeys(lab['ids']))))
    return c


def decide_all(c, tau):
    """Decisions of every policy of POLICIES, each fold decided with what is learnt on the other folds; and the
    per-fold threshold of each learnt rule (lam_lo / lam_hi for the conformal ones)."""
    fold = c['fold'].to_numpy()
    s, w = c['s'].to_numpy(), c['w'].to_numpy()
    need = needs_spray(w, tau)
    policies, per_row, per_fold = crossfit_decisions(c, fold, tau, ALPHA, BETA)
    out = {p: policies[p] for p in BASE}
    out['weed_top1'], out['weed_singleton'] = melki_rules(s, per_row['lam_lo'], per_row['lam_hi'],
                                                          policies['plug_in'] == SPRAY)
    info = {p: () for p in POLICIES}
    info['conformal_3way'] = tuple((i['lam_lo'], i['lam_hi']) for i in per_fold)
    base_error = (policies['plug_in'] == SPRAY) != need
    kappas = {'sr': c['sr'].to_numpy(), 'margin': np.abs(s - tau)}
    folds = np.unique(fold)
    for kappa_name, kappa in kappas.items():
        for delta in DELTAS:
            name = f'sgr_{kappa_name}_d{delta:g}'
            d = np.full(len(c), DEFER)
            thetas = []
            for k in folds:
                ev, cal = fold == k, fold != k
                theta, _ = sgr_threshold(kappa[cal], base_error[cal], R_STAR, delta)
                thetas.append(theta)
                keep = ev & (kappa >= theta - TIE)
                d[keep] = policies['plug_in'][keep]
            out[name], info[name] = d, tuple(thetas)
    d = np.full(len(c), NO_SPRAY)
    ts = []
    for k in folds:
        ev, cal = fold == k, fold != k
        t = crc_threshold(c['tile'].to_numpy()[cal], s[cal], w[cal], need[cal])
        ts.append(t)
        d[ev] = decide_threshold(s[ev], t)
    out['crc_fnr'], info['crc_fnr'] = d, tuple(ts)
    return out, info, need


def rows_of(c, taus=TAUS):
    rows = []
    for tau in taus:
        decided, info, need = decide_all(c, tau)
        for p in POLICIES:
            d = decided[p]
            fnr = tile_fnr(c['tile'].to_numpy(), c['w'].to_numpy(), need, (d == SPRAY) | (d == DEFER))
            rows.append({'tau': tau, 'policy': p, 'thresholds': info[p],
                         **decision_metrics(d, need, c['w'].to_numpy(), c['crop'].to_numpy()),
                         'n_need': int(need.sum()), 'n_no_need': int((~need).sum()),
                         'n_missed': int((need & (d == NO_SPRAY)).sum()),
                         'n_false_spray': int((~need & (d == SPRAY)).sum()), 'n_deferred': int((d == DEFER).sum()),
                         'tile_fnr': float(fnr.mean())})
    return rows


def run(zip_path, out_dir, models=None):
    models = models or MODELS
    rows = []
    for name, folder in models.items():
        c = test_cells(zip_path, Path(folder) / 'probs_test.npz')
        rows += [{'model': name, **r} for r in rows_of(c)]
    df = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'baselines.csv', index=False, lineterminator='\n')
    return df


def summary(df, tau=None):
    tau = PRIMARY['tau'] if tau is None else tau
    d = df[np.isclose(df['tau'], tau)]
    lines = []
    for model, g in d.groupby('model', sort=False):
        lines.append(f'{model} (tau = {tau:g}; need {g.n_need.iloc[0]}, no {g.n_no_need.iloc[0]}):')
        for _, r in g.iterrows():
            lines.append(f'  {r.policy:22s} missed {r.n_missed:3d}  false {r.n_false_spray:2d}  deferred '
                         f'{r.n_deferred:3d}  reduction {r.spray_reduction:.4f}  tile FNR {r.tile_fnr:.4f}')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--zip', required=True, help='weedsgalore-dataset.zip (test labels)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    print(summary(run(a.zip, a.out)))


if __name__ == '__main__':
    main()
