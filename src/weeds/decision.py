"""Spraying decision layer on top of the segmentation output (numpy only, runs anywhere).

Each 600x600 tile is split into square cells of `cell` pixels (200 px = 0.5 m at the 2.5 mm GSD of WeedsGalore).
  truth  w     : labelled weed fraction of the cell; the cell needs spraying if w >= tau (tau = 0: any weed, w > 0)
  score  s     : predicted weed fraction of the cell: the share of its pixels whose most probable class is weed
                 (predicted_weed), the weed cover of prescription maps made from segmentations. Until 15/11/2026 s was
                 the mean P(weed); summed over a cell, the small P(weed) of every soil and crop pixel added about
                 3 cm^2 of 'weed' to a cell of bare soil, as much as the thresholds at tau = 0.1 %.
Decisions per cell: NO_SPRAY, SPRAY or DEFER (scout the cell; scouting is assumed to reveal the true need).

Class-conditional split conformal thresholds, calibrated on held-out cells that played no part in training or model
selection (Vovk et al.; as used per class by Melki et al. 2025 for weeding), give for an exchangeable new cell
  P(s < lam_lo | need)   <= alpha   -> NO_SPRAY only when s < lam_lo   (missed spraying is bounded)
  P(s > lam_hi | no need) <= beta   -> SPRAY only when s > lam_hi      (unneeded spraying is bounded)
and cells in between are deferred. Cells of one tile are spatially correlated, so exchangeability, and with it the
guarantee, holds only approximately; the empirical rates are reported next to alpha and beta.
"""
import math

import numpy as np
import pandas as pd

NO_SPRAY, SPRAY, DEFER = 0, 1, 2
_EPS = 1e-9  # guards floor/ceil against floating-point error in alpha * (n + 1)
ANY_WEED = 0.0  # tau meaning "spray any weed": a cell needs spraying as soon as one of its pixels is weed
# Scores and thresholds are shares of a cell's pixels, multiples of 1 / cell^2 (2.5e-5 for 200 px cells): two of them
# are equal or at least that far apart. Equal ones can still reach a comparison with different rounding errors (a
# score minus the pixels of removed patches, a threshold read back from a csv file), so the decision rules treat values
# closer than TIE as equal; no two different shares are that close.
TIE = 1e-9


def needs_spray(w, tau):
    """Ground truth of each cell: its labelled weed fraction w reaches tau. tau = ANY_WEED means any weed at all
    (w > 0); w >= 0 would also count the cells without weed."""
    w = np.asarray(w, dtype=float)
    return w > 0 if tau == ANY_WEED else w >= tau


def cell_view(a, cell):
    n, h, w = a.shape
    if h % cell or w % cell:
        raise ValueError(f'tile size {h}x{w} is not a multiple of the cell size {cell}')
    return a.reshape(n, h // cell, cell, w // cell, cell)


def predicted_weed(p_crop, p_weed):
    """Pixels whose most probable class is weed: argmax over (background = 1 - crop - weed, crop, weed), a tie going to
    the earlier class. The probabilities are first rounded to float16, as train.evaluate stores them, so that stored
    maps (this machine), live model outputs (Colab, the demo) and every module give the same pixels."""
    pc = np.asarray(p_crop, dtype=np.float16).astype(np.float32)
    pw = np.asarray(p_weed, dtype=np.float16).astype(np.float32)
    return (pw > pc) & (pw > 1 - pc - pw)


def cell_table(ids, y3, p_crop, p_weed, cell):
    """One row per cell: tile id, acquisition date, true weed and crop fractions, and the score s (the predicted weed
    fraction, from the model's P(crop) and P(weed) maps)."""
    ids = np.asarray(ids)
    if len(ids) != len(y3) or y3.shape != p_weed.shape or p_crop.shape != p_weed.shape:
        raise ValueError(f'misaligned inputs: ids {len(ids)}, labels {y3.shape}, probabilities {p_crop.shape} and '
                         f'{p_weed.shape}')
    w = cell_view(y3 == 2, cell).mean(axis=(2, 4))
    crop = cell_view(y3 == 1, cell).mean(axis=(2, 4))
    # float64: a float32 mean turns an exact 1 % cover (400 / 40000) into 0.0099999998 and flips a decision at tau
    s = cell_view(predicted_weed(p_crop, p_weed).astype(np.float64), cell).mean(axis=(2, 4))
    tile = np.repeat(np.arange(len(ids)), w.shape[1] * w.shape[2])
    return pd.DataFrame({'tile': ids[tile], 'date': [t[:10] for t in ids[tile]], 'cell_size': cell,
                         'w': w.ravel(), 'crop': crop.ravel(), 's': s.ravel()})


def lower_threshold(pos_scores, alpha):
    """floor(alpha (n+1))-th smallest score of calibration cells that need spraying; -inf when there are too few,
    so that 'need' is never ruled out."""
    s = np.sort(np.asarray(pos_scores, dtype=float))
    k = math.floor(alpha * (len(s) + 1) + _EPS)
    return float(s[k - 1]) if k >= 1 else -np.inf


def upper_threshold(neg_scores, beta):
    """ceil((1-beta)(n+1))-th smallest score of calibration cells that do not need spraying; +inf when there are
    too few, so that 'no need' is never ruled out."""
    s = np.sort(np.asarray(neg_scores, dtype=float))
    k = math.ceil((1 - beta) * (len(s) + 1) - _EPS)
    return float(s[k - 1]) if k <= len(s) else np.inf


def decide_conformal(s, lam_lo, lam_hi):
    s = np.asarray(s, dtype=float)
    need_possible = s >= np.asarray(lam_lo, dtype=float) - TIE  # equal up to rounding is equal (TIE)
    no_need_possible = s <= np.asarray(lam_hi, dtype=float) + TIE
    d = np.full(s.shape, DEFER)
    d[need_possible & ~no_need_possible] = SPRAY
    d[~need_possible & no_need_possible] = NO_SPRAY
    return d  # both possible, or neither (lam_hi < s < lam_lo): DEFER


def decide_threshold(s, t):
    return np.where(np.asarray(s, dtype=float) >= np.asarray(t, dtype=float) - TIE, SPRAY, NO_SPRAY)


def decision_metrics(d, need, w, crop):
    d, need, w, crop = map(np.asarray, (d, need, w, crop))
    spray, defer, no_spray = d == SPRAY, d == DEFER, d == NO_SPRAY
    effective = spray | (defer & need)  # deferred cells are scouted and sprayed only if needed

    def share(mask, among=None):
        if among is None:
            return float(mask.mean()) if mask.size else math.nan
        return float(mask[among].mean()) if among.any() else math.nan

    return {
        'n_cells': int(d.size),
        'infestation': share(need),
        'sprayed': share(spray),
        'deferred': share(defer),
        'effective_sprayed': share(effective),
        'spray_reduction': 1 - share(effective),
        'missed_need_rate': share(no_spray, need),       # P(NO_SPRAY | needs spraying)
        'false_spray_rate': share(spray, ~need),         # P(SPRAY | does not need spraying)
        'missed_weed_area': float(w[no_spray].sum() / w.sum()) if w.sum() > 0 else math.nan,
        'crop_area_sprayed': float(crop[spray].sum() / crop.sum()) if crop.sum() > 0 else math.nan,
        'spray_surplus': share(spray) - share(need),     # Melki et al. 2025, eq. 13 (before scouting)
    }


def policy_decisions(cal, test, tau, alpha, beta):
    """Thresholds from `cal` cells, decisions of every policy on `test` cells (DataFrames from cell_table)."""
    need_cal = needs_spray(cal['w'], tau)
    s_cal = cal['s'].to_numpy()
    lam_lo = lower_threshold(s_cal[need_cal], alpha)
    lam_hi = upper_threshold(s_cal[~need_cal], beta)
    s = test['s'].to_numpy()
    need = needs_spray(test['w'], tau)
    policies = {
        'broadcast': np.full(s.shape, SPRAY),
        'oracle': np.where(need, SPRAY, NO_SPRAY),
        # the predicted weed fraction read as the truth is (needs_spray): it reaches tau, or at tau = ANY_WEED the model
        # predicts any weed pixel (s >= 0 would spray every cell)
        'plug_in': np.where(s > 0, SPRAY, NO_SPRAY) if tau == ANY_WEED else decide_threshold(s, tau),
        'conformal_miss_only': decide_threshold(s, lam_lo),  # spray unless 'need' is ruled out (no deferral)
        'conformal_3way': decide_conformal(s, lam_lo, lam_hi),
    }
    info = {'lam_lo': lam_lo, 'lam_hi': lam_hi, 'n_cal_need': int(need_cal.sum()),
            'n_cal_no_need': int((~need_cal).sum())}
    return policies, info


def evaluate_policies(cal, test, tau, alpha, beta):
    """Calibrate on `cal` cells and evaluate every policy on `test` cells."""
    policies, info = policy_decisions(cal, test, tau, alpha, beta)
    need = needs_spray(test['w'], tau)
    w, crop = test['w'].to_numpy(), test['crop'].to_numpy()
    return [{'policy': k, 'tau': tau, 'alpha': alpha, 'beta': beta, **info, **decision_metrics(d, need, w, crop)}
            for k, d in policies.items()]


def crossfit_decisions(cells, fold, tau, alpha, beta):
    """Decide each fold with thresholds calibrated on the other folds, so calibration cells never come from the
    evaluated locations. `fold` gives one fold label per row of `cells`. Returns None when there is only one fold,
    else (policies, per_row, per_fold): policies maps each policy to decisions aligned with the rows of `cells`;
    per_row has the lam_lo / lam_hi applied to each row; per_fold lists policy_decisions' info in sorted fold order."""
    fold = np.asarray(fold)
    folds = np.unique(fold)
    if len(folds) < 2:
        return None  # nothing left to calibrate on (e.g. a date whose tiles all fall in one fold)
    policies, per_fold = {}, []
    per_row = {'lam_lo': np.empty(len(cells)), 'lam_hi': np.empty(len(cells))}
    for k in folds:
        ev = fold == k
        pol, info = policy_decisions(cells[~ev], cells[ev], tau, alpha, beta)
        for name, d in pol.items():
            policies.setdefault(name, np.empty(len(cells), dtype=int))[ev] = d
        per_row['lam_lo'][ev], per_row['lam_hi'][ev] = info['lam_lo'], info['lam_hi']
        per_fold.append(info)
    return policies, per_row, per_fold


def evaluate_crossfit(cells, fold, tau, alpha, beta):
    """Every policy decided by crossfit_decisions, then all cells scored together. lam_lo / lam_hi are tuples of the
    thresholds applied to each fold, in sorted fold order."""
    res = crossfit_decisions(cells, fold, tau, alpha, beta)
    if res is None:
        return []
    policies, _, per_fold = res
    need = needs_spray(cells['w'], tau)
    w, crop = cells['w'].to_numpy(), cells['crop'].to_numpy()
    info = {'lam_lo': tuple(i['lam_lo'] for i in per_fold), 'lam_hi': tuple(i['lam_hi'] for i in per_fold),
            'n_cal_need': min(i['n_cal_need'] for i in per_fold),
            'n_cal_no_need': min(i['n_cal_no_need'] for i in per_fold)}
    return [{'policy': name, 'tau': tau, 'alpha': alpha, 'beta': beta, **info, **decision_metrics(d, need, w, crop)}
            for name, d in policies.items()]


def fallback_decisions(cal, test, tau, alpha, beta):
    """Two ways, suggested in the review of the paper (28/11/2026), to keep SPRAY possible when the calibration cells
    that do not need spraying are too few for upper_threshold (fewer than 9 at beta = 0.1, so lam_hi = +inf); neither
    keeps the false-spray guarantee:
      one_sided  decide with lam_lo alone, SPRAY when s >= lam_lo (the 'Weed in set' rule, conformal_miss_only);
      max_score  lam_hi = the highest score of those cells, which bounds false sprays only by 1 / (n0 + 1).
    Where lam_hi is finite, or there is no such cell at all, both are the three-level rule."""
    need_cal = needs_spray(cal['w'], tau)
    s_cal = cal['s'].to_numpy()
    lam_lo = lower_threshold(s_cal[need_cal], alpha)
    lam_hi = upper_threshold(s_cal[~need_cal], beta)
    s = test['s'].to_numpy()
    three = decide_conformal(s, lam_lo, lam_hi)
    if np.isfinite(lam_hi) or not (~need_cal).any():
        return {'one_sided': three, 'max_score': three}
    return {'one_sided': decide_threshold(s, lam_lo), 'max_score': decide_conformal(s, lam_lo, s_cal[~need_cal].max())}


def crossfit_fallback(cells, fold, tau, alpha, beta):
    """fallback_decisions cross-fitted as crossfit_decisions: each fold decided with thresholds of the other folds."""
    fold = np.asarray(fold)
    out = {}
    for k in np.unique(fold):
        ev = fold == k
        for name, d in fallback_decisions(cells[~ev], cells[ev], tau, alpha, beta).items():
            out.setdefault(name, np.empty(len(cells), dtype=int))[ev] = d
    return out
