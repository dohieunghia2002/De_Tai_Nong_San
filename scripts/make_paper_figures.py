"""Draw the three figures added to the paper on 21/11/2026, from the saved results (no model is run):

  conformal    how the two conformal thresholds come from real calibration cells (the authors' 5-band and RGB
               models, first location part of the test set, main setting), and what they decide on the other part;
  sensitivity  the larger of the two error rates, and the deferral rate, of every model at the 7 spraying thresholds
               (fixed threshold against the three-level rule; 15 models, 105 cases, since es_seed0 replaced run 2 on
               01/12/2026; the figures of the 29/11 draft were drawn with run 2: 14 models, 98 cases);
  xai          Grad-CAM and integrated-gradients maps of the 9 cells of one tile, each map drawn at its cell's place.

Every number drawn is computed here from results/; the decisions of `conformal` are checked against
decision_metrics.csv before drawing, and the tile of `xai` is picked by a fixed rule (pick_tile). Text is Vietnamese;
--lang en draws the English version (decimal points) for the English paper. Drawn at the text width of the A4 paper
(6.5 in), so the text stays at least about 7 pt in print.

  python scripts/make_paper_figures.py [--fig all|conformal|sensitivity|xai] [--lang vi|en]
                                       [--out-dir data/bai_bao_procedia/hinh]
"""
import argparse
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / 'scripts')]
from export_weeds_images import B, G, R, band_limits, composite, date_en, fixed_half_up  # noqa: E402
from src.weeds.analyze import (ALPHA, BETA, CRITERIA, PRIMARY, TAUS, pick, per_fold, primary_decisions,  # noqa: E402
                               test_location_folds)
from src.weeds.counterfactual import GSD_CM, PATCH  # noqa: E402
from src.weeds.data import SPLITS, TILE, load_split, read_tile, split_ids, to_3class  # noqa: E402
from src.weeds.decision import (ANY_WEED, DEFER, NO_SPRAY, SPRAY, TIE, cell_table, decide_conformal,  # noqa: E402
                                decide_threshold, lower_threshold, needs_spray, upper_threshold)

RESULTS = ROOT_DIR / 'results'
ZIP = ROOT_DIR / 'data/weedsgalore/weedsgalore-dataset.zip'
AUTHORS = {'msi': RESULTS / 'weeds_authors/dlv3p_msi_3', 'rgb': RESULTS / 'weeds_authors/dlv3p_rgb_3'}
NAMES = {'conformal': 'nguong_conformal', 'sensitivity': 'do_nhay_tau', 'xai': 'ig_gradcam'}
KEY = {k: PRIMARY[k] for k in ('cell_size', 'scope', 'calibration')}
CELL = PRIMARY['cell_size']
CELL_CM2 = (CELL * GSD_CM) ** 2  # 2500 cm^2: a 50 cm x 50 cm cell
FIG_W = 6.5  # inches: the text width of the paper

# colours of the other figures: the decisions as in make_counterfactual_figure.DECISION (checked as a set with the
# dataviz palette validator: lightness, chroma, colour-blind and normal-vision separation pass; the amber is just below
# 3:1 on white, so every amber zone also carries its name), and the two decision rules as categorical slots 1-2
# (blue, orange: all checks pass), told apart by marker shape too
DECISION_COLOUR = {SPRAY: '#d7301f', NO_SPRAY: '#3182bd', DEFER: '#c98500'}
DECISION_NAME = {SPRAY: ('PHUN', 'SPRAY'), NO_SPRAY: ('KHÔNG PHUN', 'NO SPRAY'), DEFER: ('CHƯA CHẮC', 'DEFER')}
POLICY = {'plug_in': (('Ngưỡng cố định', 'Fixed threshold'), '#eb6834', 's'),
          'conformal_3way': (('Quy tắc ba mức (đề xuất)', 'Three-level rule (proposed)'), '#2a78d6', 'o')}
INK, INK2, MUTED, GRID, BAND = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#f1f0ec'
LANG = 'vi'
# --lncs (sensitivity figure only): drawn at the 12.2 cm text width of the LNCS template (the professor's, 30/11/2026),
# with shorter panel titles, lower panels (8.5 cm high in all, 05/12/2026) and the 30 % deferral line without the name
# of the pilot criterion C3
LNCS = False
LNCS_WIDTH_IN = 12.2 / 2.54


def T(vi, en):
    """The text in the figure's language."""
    return en if LANG == 'en' else vi


def num(v, digits=0):
    """v with `digits` decimals, halves rounded up (export_weeds_images.fixed_half_up), decimal comma in Vietnamese."""
    s = fixed_half_up(v, digits)
    return s if LANG == 'en' else s.replace('.', ',')


def pct_text(v):
    """A percentage with at most 2 decimals and no trailing zeros: 0.31, 0.1, 1 (decimal comma in Vietnamese)."""
    s = fixed_half_up(v, 2).rstrip('0').rstrip('.')
    return s if LANG == 'en' else s.replace('.', ',')


def tau_label(tau):
    return T('0\n(có cỏ)', '0\n(any weed)') if tau == ANY_WEED else pct_text(100 * tau) + '%'


def dname(d):
    return T(*DECISION_NAME[d])


def ordinal_en(k):
    return f'{k}{"th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")}'


# ------------------------------------------------------------------------------------------------ layout helpers


def stack_levels(x, width):
    """Dot-plot stacking: x sorted increasingly; each dot goes to the lowest level whose last dot is at least
    `width` to its left, so dots of one level never overlap. Returns the level of each dot, in the order of x."""
    last, out = [], []
    for v in x:
        for lev, prev in enumerate(last):
            if v - prev >= width - 1e-12:
                last[lev] = v
                out.append(lev)
                break
        else:
            last.append(v)
            out.append(len(last) - 1)
    return out


def swarm(y, d):
    """Horizontal offsets (same unit as y and d) that keep dots of diameter d at heights y from overlapping: each
    dot, lowest first, takes the nearest free place of 0, -d, +d, -2d, +2d, ..."""
    order = np.argsort(np.asarray(y, dtype=float), kind='stable')
    placed, off = [], np.zeros(len(y))
    for i in order:
        k = 0
        while True:
            o = 0.0 if k == 0 else ((k + 1) // 2) * d * (-1 if k % 2 else 1)
            if all((o - px) ** 2 + (y[i] - py) ** 2 >= d * d - 1e-12 for px, py in placed):
                break
            k += 1
        placed.append((o, y[i]))
        off[i] = o
    return off


def zones(lo, hi, x_max):
    """(start, end, decision) of the three-level rule for a new cell over predicted weed 0..x_max (cm^2), with the
    thresholds lo, hi in cm^2 (may be infinite)."""
    cuts = sorted({0.0, x_max, *[v for v in (lo, hi) if 0 < v < x_max]})
    out = []
    for a, b in zip(cuts, cuts[1:]):
        d = int(decide_conformal(np.array([(a + b) / 2]), lo, hi)[0])
        if out and out[-1][2] == d:
            out[-1] = (out[-1][0], b, d)
        else:
            out.append((a, b, d))
    return out


def model_dirs():
    """The result folders of every distinct model of the paper: the authors' 5-band and RGB models, the batch-2
    pilot, and each self-trained run of src/weeds/runs.py at its best validation epoch and at its last epoch (the
    last epoch only when it is another epoch than the best one). The batch-8 pilot (run 2, results/weeds_pilot_b8) is
    left out: its folder was lost with its final-epoch model, and es_seed0, which retrains it, replaces it in the paper
    (decided on 01/12/2026 before es_seed0 was trained)."""
    out = {'msi': AUTHORS['msi'], 'rgb': AUTHORS['rgb'], 'b2': RESULTS / 'weeds_pilot'}
    epoch = lambda d: json.loads((d / 'segmentation_metrics.json').read_text()).get('model', {}).get('epoch')  # noqa
    for run in sorted(p for p in (RESULTS / 'weeds_runs').iterdir() if p.is_dir()):
        out[f'{run.name} (best val)'] = run
        if epoch(run / 'last') != epoch(run):
            out[f'{run.name} (last epoch)'] = run / 'last'
    return out


def patch_sums(m, tile=TILE, patch=PATCH):
    """Sum of a tile map over each 5 cm patch, the scores by which the deletion test ranks the patches
    (src.weeds.explain.patch_sums), for a map stored at a coarser resolution than the tile."""
    k = patch * m.shape[0] // tile
    n = m.shape[0] // k
    return m.astype(np.float64).reshape(n, k, n, k).sum(axis=(1, 3))


def pick_tile(corr):
    """The tile of the xai figure: the lower median of the tiles ranked by the mean Grad-CAM correlation between
    their cells' maps (12th of 24), i.e. a typical tile, not the clearest one."""
    s = corr.sort_values(kind='stable')
    return s.index[(len(s) - 1) // 2]


def style(plt):
    from matplotlib import font_manager
    if any('arial' in f.name.lower() for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.family'] = 'Arial'  # as the other figures; it has the Vietnamese letters
        plt.rcParams.update({'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic'})
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2,
                         'ytick.color': INK2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})


def out_path(out_dir, key, ext='png'):
    return Path(out_dir) / (NAMES[key] + ('_en' if LANG == 'en' else '') + '.' + ext)


# ------------------------------------------------------------------------------------------------ figure: conformal


def conformal_data():
    """Per authors' model: the calibration scores of the first location part (fold 0), the thresholds they give,
    and what those thresholds decide on the other part, checked against decision_metrics.csv."""
    test = load_split(ZIP, 'test')
    folds = test_location_folds(list(dict.fromkeys(test['ids'])))
    out = {}
    for m, d in AUTHORS.items():
        with np.load(d / 'probs_test.npz') as pz:
            if list(pz['ids'].astype(str)) != list(test['ids']):
                raise ValueError(f'{d}: maps and labels are not in the same tile order')
            cells = cell_table(test['ids'], to_3class(test['y']), pz['p_crop'].astype(np.float32),
                               pz['p_weed'].astype(np.float32), CELL)
        t = primary_decisions(cells, folds)
        t['need'] = needs_spray(t['w'], PRIMARY['tau'])
        saved = pick(pd.read_csv(d / 'decision_metrics.csv'), policy=PRIMARY['policy'], tau=PRIMARY['tau'], **KEY)
        need, dec = t['need'].to_numpy(), t['decision'].to_numpy()
        for got, key in ((((dec == NO_SPRAY) & need).sum() / need.sum(), 'missed_need_rate'),
                         ((dec == DEFER).mean(), 'deferred'), (((dec == SPRAY) & ~need).sum() / (~need).sum(),
                                                               'false_spray_rate')):
            if not np.isclose(got, saved[key], atol=1e-12):
                raise ValueError(f'{m}: {key} {got} recomputed, {saved[key]} in decision_metrics.csv')
        cal, ev = t[t['fold'] == 0], t[t['fold'] == 1]
        s_need = np.sort(cal.loc[cal['need'], 's'].to_numpy())
        s_no = np.sort(cal.loc[~cal['need'], 's'].to_numpy())
        lo, hi = lower_threshold(s_need, ALPHA), upper_threshold(s_no, BETA)
        k_lo = math.floor(ALPHA * (len(s_need) + 1) + 1e-9)        # as decision.lower_threshold
        k_hi = math.ceil((1 - BETA) * (len(s_no) + 1) - 1e-9)       # as decision.upper_threshold
        for v, saved_v, applied in ((lo, per_fold(saved['lam_lo'])[1], ev['lam_lo']),
                                    (hi, per_fold(saved['lam_hi'])[1], ev['lam_hi'])):
            if not (np.isclose(v, saved_v, atol=1e-12) and np.allclose(applied, v, atol=1e-12)):
                raise ValueError(f'{m}: threshold {v} recomputed, {saved_v} in decision_metrics.csv')
        if not (1 <= k_lo <= len(s_need) and s_need[k_lo - 1] == lo
                and 1 <= k_hi <= len(s_no) and s_no[k_hi - 1] == hi):
            raise ValueError(f'{m}: the marked calibration cells do not give the thresholds')
        e_need, e_dec = ev['need'].to_numpy(), ev['decision'].to_numpy()
        fixed = decide_threshold(ev['s'].to_numpy(), PRIMARY['tau'])
        out[m] = {'need': s_need * CELL_CM2, 'no': s_no * CELL_CM2, 'lo': lo * CELL_CM2, 'hi': hi * CELL_CM2,
                  'k_lo': k_lo, 'k_hi': k_hi, 'n_ev': len(ev), 'need_ev': int(e_need.sum()),
                  'count': {x: int((e_dec == x).sum()) for x in (SPRAY, DEFER, NO_SPRAY)},
                  'miss': int(((e_dec == NO_SPRAY) & e_need).sum()),
                  'fixed_miss': int(((fixed == NO_SPRAY) & e_need).sum()), 'zeros': int((s_need == 0).sum())}
    return out


def draw_conformal(data, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    x_min, x_max = -0.35, 8.0
    lm, rm, aw = 1.02, 0.12, FIG_W - 1.02 - 0.12       # inches: left margin for the row names, right margin, width
    dot = 0.064                                          # dot diameter, inches
    width = dot * (x_max - x_min) / aw * 1.06            # the same in cm^2, with a hairline gap
    tau_cm2 = PRIMARY['tau'] * CELL_CM2
    panels = []
    for m in ('msi', 'rgb'):
        d = data[m]
        # the cells beyond x_max are only counted, so they must be cells that need spraying above both thresholds
        if (d['no'] > x_max).any() or d['need'][d['k_lo'] - 1] > x_max or max(d['lo'], d['hi']) > x_max:
            raise ValueError(f'{m}: a threshold or a no-need cell lies beyond {x_max} cm²; widen the axis')
        up = stack_levels(d['need'][d['need'] <= x_max], width)
        down = stack_levels(d['no'], width)
        panels.append((d, up, down))
    # heights, inches, top to bottom: title (3 lines), threshold names, zone bar, dots, x axis; the dots get at least
    # 3 levels on each side, so that the notes on the marked cells clear the dots
    h_title, h_lab, h_bar, h_axis, h_gap, h_legend = 0.5, 0.17, 0.16, 0.24, 0.1, 0.42
    lev_up = [max(max(up, default=0), 3) for _, up, _ in panels]
    lev_dn = [max(max(down, default=0), 3) for _, _, down in panels]
    dots_h = [(u + 1 + dn + 1 + 2.4) * dot * 1.06 for u, dn in zip(lev_up, lev_dn)]
    fig_h = sum(h_title + h_lab + h_bar + h + h_axis for h in dots_h) + h_gap + h_legend
    fig = plt.figure(figsize=(FIG_W, fig_h), dpi=300, facecolor='white')
    top = fig_h - 0.05
    for i, ((d, up, down), hd) in enumerate(zip(panels, dots_h)):
        name = T(('(a) Mô hình 5 dải của tác giả', '(b) Mô hình RGB của tác giả')[i],
                 ("(a) The authors' 5-band model", "(b) The authors' RGB model")[i])
        if d['hi'] < d['lo']:
            what = T(r'hai ngưỡng bắt chéo ($\lambda_{\mathrm{c}} < \lambda_{\mathrm{th}}$)',
                     r'the two thresholds cross ($\lambda_{\mathrm{c}} < \lambda_{\mathrm{th}}$)')
            why = T('Ô nằm giữa hai ngưỡng có tập dự đoán rỗng, nên thành ' + dname(DEFER) + '.',
                    'A cell between them has an empty prediction set, so it is ' + dname(DEFER) + '.')
        elif d['lo'] == 0:
            what = r'$\lambda_{\mathrm{th}} = 0$'
            why = T(f'{d["zeros"]}/{len(d["need"])} ô cần phun có điểm 0, nên "cần phun" không bao giờ bị loại và '
                    'không ô nào là ' + dname(NO_SPRAY) + '.',
                    f'{d["zeros"]}/{len(d["need"])} cells that need spraying score 0, so "need" is never ruled out '
                    'and no cell is ' + dname(NO_SPRAY) + '.')
        else:
            what, why = '', ''
        c, n = d['count'], d['need_ev']
        result = T(f'Áp cho {d["n_ev"]} ô của phần vị trí còn lại: {c[SPRAY]} {dname(SPRAY)}, {c[DEFER]} '
                   f'{dname(DEFER)}, {c[NO_SPRAY]} {dname(NO_SPRAY)}; bỏ sót {d["miss"]}/{n} ô cần phun '
                   f'(ngưỡng cố định: {d["fixed_miss"]}/{n}).',
                   f'Other half of the locations ({d["n_ev"]} cells): {c[SPRAY]} {dname(SPRAY)}, {c[DEFER]} '
                   f'{dname(DEFER)}, '
                   f'{c[NO_SPRAY]} {dname(NO_SPRAY)}; missed {d["miss"]}/{n} cells that need spraying '
                   f'(fixed threshold: {d["fixed_miss"]}/{n}).')
        fig.text(0.06 / FIG_W, (top - 0.02) / fig_h, f'{name}: {what}' if what else name, fontsize=8.5,
                 fontweight='bold', color=INK, va='top')
        fig.text(0.06 / FIG_W, (top - 0.19) / fig_h, why, fontsize=7.5, color=INK, va='top')
        fig.text(0.06 / FIG_W, (top - 0.34) / fig_h, result, fontsize=7.5, color=INK2, va='top')
        y_bar = top - h_title - h_lab - h_bar
        bar = fig.add_axes([lm / FIG_W, y_bar / fig_h, aw / FIG_W, h_bar / fig_h])
        y_dots = y_bar - hd
        ax = fig.add_axes([lm / FIG_W, y_dots / fig_h, aw / FIG_W, hd / fig_h])
        # zones of the decision for a new cell
        for a, b, z in zones(d['lo'], d['hi'], x_max):
            bar.axvspan(a, b, color=DECISION_COLOUR[z], lw=0)
            ax.axvspan(a, b, color=DECISION_COLOUR[z], alpha=0.07, lw=0)
            label = dname(z)
            if (b - a) / (x_max - x_min) * aw > 0.07 * len(label) + 0.06:
                bar.text((a + b) / 2, 0.5, label, ha='center', va='center', fontsize=7, fontweight='bold',
                         color=INK if z == DEFER else 'white')
        bar.text(1.0, 1.35, T('quyết định cho một ô mới', 'decision for a new cell'), transform=bar.transAxes,
                 ha='right', va='bottom', fontsize=7, color=MUTED)
        for a in (bar, ax):
            a.set_xlim(x_min, x_max)
            for v in (d['lo'], d['hi']):
                if np.isfinite(v):
                    a.axvline(v, color=INK, lw=0.9, zorder=4)
        bar.set_ylim(0, 1)
        bar.axis('off')
        # threshold names above the bar: the spray threshold to the right of its line, the no-spray one to the left
        names = []
        for v, sym, side in ((d['lo'], r'\lambda_{\mathrm{th}}', 'left'), (d['hi'], r'\lambda_{\mathrm{c}}', 'right')):
            if np.isfinite(v):
                names.append(bar.text(v, 1.25, f'${sym}$ = {pct_text(v)} cm²', ha=side, va='bottom', fontsize=7.5,
                                      color=INK))
        # tau in the darker grey of the text (in the light grey of the line it read as a 'T'); its unit is in the
        # legend, as a longer label would touch the threshold names, which the check below guards against
        label = bar.text(tau_cm2, 1.25, r'$\tau$ = ' + num(tau_cm2, 1), ha='center', va='bottom', fontsize=7.5,
                         color=INK2)
        renderer = fig.canvas.get_renderer()
        if any(label.get_window_extent(renderer).overlaps(t.get_window_extent(renderer)) for t in names):
            raise ValueError('the tau label touches a threshold name')
        ax.axvline(tau_cm2, color=MUTED, lw=0.9, ls=(0, (3, 2)), zorder=3)
        # the calibration cells: those that need spraying stacked up, the others down (one level = one dot)
        y_up = [0.7 + lev for lev in up]
        y_dn = [-0.7 - lev for lev in down]
        need, no = d['need'][d['need'] <= x_max], d['no']
        ax.scatter(need, y_up, s=(dot * 72) ** 2, color=INK2, lw=0, zorder=5)
        ax.scatter(no, y_dn, s=(dot * 72) ** 2, facecolor='white', edgecolor=INK2, lw=0.7, zorder=5)
        ax.set_ylim(-(lev_dn[i] + 2.2), lev_up[i] + 2.2)
        # the cells that give the thresholds (k-th lowest score of their class, equation 1 of the paper)
        for vals, levels, k, sign, sym in ((need, up, d['k_lo'], 1, r'\lambda_{\mathrm{th}}'),
                                            (no, down, d['k_hi'], -1, r'\lambda_{\mathrm{c}}')):
            x, lev = vals[k - 1], levels[k - 1]
            y = sign * (0.7 + lev)
            ax.scatter([x], [y], s=(dot * 72 * 1.9) ** 2, facecolor='none', edgecolor=INK, lw=1.1, zorder=6)
            total = len(d['need'] if sign > 0 else d['no'])
            text = T(f'ô thứ {k}/{total} → ${sym}$', f'{ordinal_en(k)} lowest of {total} → ${sym}$')
            y_text = (lev_up[i] + 1.4) if sign > 0 else -(lev_dn[i] + 1.4)
            other = d['lo'] if sign < 0 else d['hi']  # the note goes left when the other threshold line is in its way
            span = 0.075 * len(re.sub(r'\$[^$]*\$', 'xx', text))  # cm^2 that the note takes at 7 pt
            left = x + 0.35 < other < x + 0.35 + span and x - 0.35 - span > x_min
            ax.annotate(text, xy=(x, y), xytext=(x - 0.35 if left else x + 0.35, y_text), fontsize=7, color=INK,
                        ha='right' if left else 'left', va='center',
                        arrowprops=dict(arrowstyle='-', color=INK, lw=0.6, shrinkA=1, shrinkB=4))
        over = int((d['need'] > x_max).sum())
        ax.text(x_max - 0.05, lev_up[i] + 1.4,
                T(f'+{over} ô > {num(x_max)} cm² →', f'+{over} cells > {num(x_max)} cm² →'),
                ha='right', va='center', fontsize=7, color=INK2)
        ax.axhline(0, color=GRID, lw=0.6, zorder=1)
        ax.set_yticks([])
        for s_ in ('left', 'right', 'top'):
            ax.spines[s_].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        ax.set_xticks(range(0, int(x_max) + 1))
        ax.set_xticklabels([num(v) for v in range(0, int(x_max) + 1)])
        ax.text(-0.012, 0.75, T(f'cần phun\n({len(d["need"])} ô)', f'need spraying\n({len(d["need"])} cells)'),
                transform=ax.transAxes, ha='right', va='center', fontsize=7.5, color=INK)
        ax.text(-0.012, 0.2, T(f'không cần phun\n({len(d["no"])} ô)', f'no need\n({len(d["no"])} cells)'),
                transform=ax.transAxes, ha='right', va='center', fontsize=7.5, color=INK)
        if i == len(panels) - 1:
            ax.set_xlabel(T('Lượng cỏ dự đoán trong ô 50 cm × 50 cm (cm²); mỗi chấm là một ô hiệu chỉnh của phần '
                            'vị trí thứ nhất', 'Predicted weed in the 50 cm × 50 cm cell (cm²); each dot is a '
                            'calibration cell of the first half of the locations'), fontsize=7.5, color=INK2,
                      labelpad=3)
        top = y_dots - h_axis - (h_gap if i == 0 else 0)
    handles = [Line2D([], [], ls='', marker='o', ms=4, color=INK2, label=T('ô cần phun', 'needs spraying')),
               Line2D([], [], ls='', marker='o', ms=4, mfc='white', mec=INK2, label=T('ô không cần phun', 'no need')),
               Line2D([], [], color=MUTED, lw=0.9, ls=(0, (3, 2)), label=T(r'ngưỡng cố định $\tau$ (cm²)',
                                                                         r'fixed threshold $\tau$ (cm²)')),
               Line2D([], [], ls='', marker='o', ms=7.5, mfc='none', mec=INK, mew=1.1,
                      label=T('ô cho ra ngưỡng', 'cell that gives a threshold'))]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.01), ncol=4, frameon=False, fontsize=7,
               handlelength=1.6, columnspacing=1.2)
    fig.savefig(out, dpi=300, facecolor='white')
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure: sensitivity


def above_limit(miss, false_spray):
    """The larger of the two error rates (a false-spray rate is NaN when no cell is free of the need to spray), and
    whether it is above the 10 % limit; a rate equal to the limit is within it, as the paper counts the 98 cases."""
    err = float(np.nanmax([miss, false_spray]))
    return err, err > ALPHA + TIE


def sensitivity_data():
    """One row per (model, tau, decision rule) of the main setting: miss rate, false-spray rate, the larger one,
    deferral rate, and whether the larger one exceeds the 10 % limit."""
    rows = []
    for name, d in model_dirs().items():
        df = pd.read_csv(d / 'decision_metrics.csv')
        for tau in TAUS:
            for p in POLICY:
                r = pick(df, policy=p, tau=tau, **KEY)
                err, over = above_limit(r['missed_need_rate'], r['false_spray_rate'])
                rows.append({'model': name, 'tau': tau, 'policy': p, 'miss': r['missed_need_rate'],
                             'false_spray': r['false_spray_rate'], 'err': err, 'deferred': r['deferred'],
                             'over': over})
    return pd.DataFrame(rows)


def draw_sensitivity(df, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    n_models, n_cases = df['model'].nunique(), df['model'].nunique() * len(TAUS)
    lm, aw = 0.55, FIG_W - 0.55 - 0.1
    # --lncs: lower panels and title bands, 8.5 instead of 12.2 cm (05/12/2026, to fit the 15-page paper)
    h_a, h_b = (1.25, 0.8) if LNCS else (2.05, 1.3)
    top, gap = (0.32, 0.34) if LNCS else (0.42, 0.42)  # above panel (a); between the panels, with title (b)
    fig_h = top + h_a + gap + h_b + 0.62
    fig = plt.figure(figsize=(FIG_W, fig_h), dpi=300, facecolor='white')
    y_a = fig_h - top - h_a
    y_b = y_a - gap - h_b
    ax_a = fig.add_axes([lm / FIG_W, y_a / fig_h, aw / FIG_W, h_a / fig_h])
    ax_b = fig.add_axes([lm / FIG_W, y_b / fig_h, aw / FIG_W, h_b / fig_h])
    dot = 0.055  # inches
    x = {t: i for i, t in enumerate(TAUS)}
    main = x[PRIMARY['tau']]
    limits = {ax_a: (-2, max(90.0, 100 * df['err'].max() + 4)), ax_b: (-3, 103)}
    for ax, h in ((ax_a, h_a), (ax_b, h_b)):
        ax.axvspan(main - 0.5, main + 0.5, color=BAND, lw=0, zorder=0)
        ax.set_xlim(-0.5, len(TAUS) - 0.5)
        ax.set_ylim(*limits[ax])
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s_ in ('right', 'top'):
            ax.spines[s_].set_visible(False)
        ax.set_xticks(range(len(TAUS)))
    per_x = len(TAUS) / aw  # data units per inch along x

    def place(ax, h, values, centre, half=0.17):
        """x of each dot: a swarm, squeezed into centre +- half when it is wider (dots may then overlap a little;
        their white rings keep them apart)."""
        lo, hi = limits[ax]
        y_in = np.asarray(values) * h / (hi - lo)
        off = swarm(y_in, dot * 1.08) * per_x
        widest = np.abs(off).max(initial=0)
        return centre + (off * half / widest if widest > half else off)
    shift = {'plug_in': -0.2, 'conformal_3way': 0.2}
    for p, ((vi, en), colour, marker) in POLICY.items():
        for t in TAUS:
            v = 100 * df[(df.policy == p) & (df.tau == t)]['err'].to_numpy()
            ax_a.scatter(place(ax_a, h_a, v, x[t] + shift[p]), v, s=(dot * 72) ** 2, marker=marker, color=colour,
                         edgecolor='white', lw=0.4, zorder=3)
    s3 = df[df.policy == 'conformal_3way']
    for t in TAUS:
        v = 100 * s3[s3.tau == t]['deferred'].to_numpy()
        ax_b.scatter(place(ax_b, h_b, v, x[t], half=0.38), v, s=(dot * 72) ** 2, marker=POLICY['conformal_3way'][2],
                     color=POLICY['conformal_3way'][1], edgecolor='white', lw=0.4, zorder=3)
    lim, c3 = 100 * ALPHA, 100 * CRITERIA['deferred_max']
    ax_a.axhline(lim, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax_a.text(len(TAUS) - 0.52, lim + 1.2, T(f'giới hạn {num(lim)}%', f'{num(lim)}% limit'), ha='right', va='bottom',
              fontsize=7, color=INK2)
    ax_b.axhline(c3, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax_b.text(len(TAUS) - 0.52, c3 + 2, f'{num(c3)}%' if LNCS else T(f'tiêu chí C3: {num(c3)}%',
                                                                     f'criterion C3: {num(c3)}%'),
              ha='right', va='bottom', fontsize=7, color=INK2)
    # --lncs: the legend spans the top of the narrower axes, so the label goes to the empty middle of its column
    ax_a.text(main, 0.45 * limits[ax_a][1] if LNCS else limits[ax_a][1] - 1.5, T('ngưỡng chính', 'main threshold'),
              ha='center', va='center' if LNCS else 'top', fontsize=7, color=MUTED)
    over = {p: int(df[(df.policy == p)]['over'].sum()) for p in POLICY}
    handles = [Line2D([], [], ls='', marker=mk, ms=4.2, color=col, mec='white', mew=0.4,
                      label=T(f'{vi}: vượt {num(lim)}% ở {over[p]}/{n_cases} trường hợp',
                              f'{en}: above {num(lim)}% in {over[p]}/{n_cases} cases'))
               for p, ((vi, en), col, mk) in POLICY.items()]
    ax_a.legend(handles=handles, loc='upper right', frameon=False, fontsize=7.5, handletextpad=0.4)
    ax_a.set_xticklabels([])
    ax_a.set_yticks(sorted({0, lim, *range(20, int(limits[ax_a][1]), 20)}))
    ax_b.set_yticks(sorted({0, c3, 50, 100}))
    hi30 = s3[s3.deferred > CRITERIA['deferred_max'] + TIE]
    t_low = max(t for t in TAUS if t < PRIMARY['tau'])  # the levels below the main threshold: 0 and 0.06 %
    low = hi30[hi30.tau <= t_low + TIE]
    below = r'$\tau \leq$ ' + pct_text(100 * t_low) + '%'
    ax_b.text(len(TAUS) - 0.52, 92,
              T(f'trên {num(c3)}% ở {len(hi30)}/{n_cases} trường hợp,\n{len(low)} trong số đó ở ' + below,
                f'above {num(c3)}% in {len(hi30)}/{n_cases} cases,\n{len(low)} of them at ' + below),
              ha='right', va='top', fontsize=7.5, color=INK2)
    ax_b.set_xticklabels([tau_label(t) for t in TAUS])
    ax_b.set_xlabel(T(r'Ngưỡng cần phun $\tau$ (tỉ lệ diện tích ô có cỏ)',
                      r'Spraying threshold $\tau$ (share of the cell area covered by weeds)'), fontsize=7.5,
                    color=INK2)
    title_a = (T('(a) Tỉ lệ lớn hơn trong hai tỉ lệ bỏ sót và phun nhầm (%)',
                 '(a) The larger of the miss and false-spray rates (%)') if LNCS else  # the rest is in the caption
               T(f'(a) Tỉ lệ lớn hơn trong hai tỉ lệ bỏ sót và phun nhầm (%), {n_models} mô hình × {len(TAUS)} mức '
                 r'$\tau$; mỗi chấm là một mô hình',
                 f'(a) The larger of the miss rate and the false-spray rate (%), {n_models} models × {len(TAUS)} '
                 r'levels of $\tau$; each dot is one model'))
    fig.text(0.06 / FIG_W, (fig_h - 0.06) / fig_h, title_a, fontsize=8.5, fontweight='bold', color=INK, va='top')
    fig.text(0.06 / FIG_W, (y_a - 0.12) / fig_h, T('(b) Tỉ lệ chưa chắc của quy tắc ba mức (%)',
                                                   '(b) Deferral rate of the three-level rule (%)'),
             fontsize=8.5, fontweight='bold', color=INK, va='top')
    fig.savefig(out, dpi=300, facecolor='white')
    plt.close(fig)
    return over


# ------------------------------------------------------------------------------------------------ figure: xai


def xai_data():
    """The maps of the picked tile, its cells' decisions, the within-tile correlations, the in-cell shares, and the
    tile's colour image (scaled with the dataset-wide band limits, as the other figures)."""
    import demo.core as DC  # numpy / pandas only: the functions the paper's numbers come from
    maps = DC.load_xai_maps()
    corr = {k: DC.within_tile_correlation(maps[k], maps['tile']) for k in ('ig', 'grad_cam')}
    tile = pick_tile(corr['grad_cam'])
    sel = np.flatnonzero(maps['tile'] == tile)
    sel = sel[np.argsort(maps['cell'][sel])]
    if list(maps['cell'][sel]) != list(range((TILE // CELL) ** 2)):
        raise ValueError(f'{tile}: the maps do not cover the {(TILE // CELL) ** 2} cells once each')
    cells = pd.read_csv(RESULTS / 'weeds_xai/xai_cells.csv')
    dec = cells[cells['tile'] == tile].sort_values('cell')['decision'].to_numpy()
    if len(dec) != len(sel):
        raise ValueError(f'{tile}: {len(dec)} decisions in xai_cells.csv for {len(sel)} maps')
    share = {k: DC.in_cell_share(maps[k][sel], maps['cell'][sel]) for k in ('ig', 'grad_cam')}
    with zipfile.ZipFile(ZIP) as zf:
        lo, hi = band_limits(zf, sorted(t for s in SPLITS for t in split_ids(zf, s)))
        rgb = np.asarray(composite(read_tile(zf, tile)[0], (R, G, B), lo, hi))
    return {'tile': tile, 'ig': maps['ig'][sel], 'grad_cam': maps['grad_cam'][sel], 'decision': dec,
            'corr': {k: float(v[tile]) for k, v in corr.items()}, 'share': share, 'rgb': rgb,
            'n_tiles': len(corr['grad_cam'])}


def draw_xai(d, out):
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    per_row = TILE // CELL
    size, thumb, gap = 1.85, 0.6, 0.04
    block = per_row * thumb + (per_row - 1) * gap
    x_rgb, x_gc, x_ig = 0.22, 0.22 + size + 0.25, 0.22 + size + 0.25 + block + 0.2
    y0, fig_h = 0.62, 0.62 + size + 0.42
    fig = plt.figure(figsize=(FIG_W, fig_h), dpi=300, facecolor='white')
    ax = fig.add_axes([x_rgb / FIG_W, y0 / fig_h, size / FIG_W, size / fig_h])
    ax.imshow(d['rgb'])
    for k in range(per_row ** 2):
        r, c = divmod(k, per_row)
        box = Rectangle((c * CELL + 6, r * CELL + 6), CELL - 12, CELL - 12, fill=False,
                        edgecolor=DECISION_COLOUR[int(d['decision'][k])], lw=1.4)
        box.set_path_effects([pe.withStroke(linewidth=2.6, foreground='white')])
        ax.add_patch(box)
        ax.text(c * CELL + 16, r * CELL + 16, str(k + 1), color='white', fontsize=7.5, fontweight='bold', va='top',
                path_effects=[pe.withStroke(linewidth=2, foreground='black')])
    ax.axis('off')
    y_, m_, d_ = d['tile'][:10].split('-')
    date = T(f'{int(d_)}/{int(m_)}/{y_}', date_en(d['tile']))  # 25/5/2023, as the paper writes dates
    fig.text((x_rgb + size / 2) / FIG_W, (y0 + size + 0.08) / fig_h,
             T(f'Ô ảnh {d["tile"]}\n(1,5 m × 1,5 m, bay ngày {date})',
               f'Tile {d["tile"]}\n(1.5 m × 1.5 m, flown on {date})'), ha='center', va='bottom', fontsize=7.5,
             color=INK2)
    handles = [Patch(facecolor='white', edgecolor=DECISION_COLOUR[z], lw=1.4, label=dname(z))
               for z in (SPRAY, DEFER, NO_SPRAY)]
    fig.legend(handles=handles, loc='upper center',
               bbox_to_anchor=((x_rgb + size / 2) / FIG_W, (y0 - 0.06) / fig_h), ncol=3, frameon=False, fontsize=7,
               handlelength=1.0, columnspacing=0.6, handletextpad=0.35)
    lo_ = lambda v: num(100 * np.nanmin(v))  # noqa: E731
    hi_ = lambda v: num(100 * np.nanmax(v))  # noqa: E731
    for key, x0, title, legend in (
            ('grad_cam', x_gc, T('Grad-CAM của 9 ô', 'Grad-CAM of the 9 cells'),
             T('càng đậm, càng "quan trọng"', 'darker: more "important"')),
            ('ig', x_ig, T('Integrated Gradients (IG) của 9 ô', 'Integrated Gradients (IG) of the 9 cells'),
             T('đỏ: đẩy xác suất cỏ lên, xanh: kéo xuống', 'red: raises the weed probability, blue: lowers it'))):
        for k in range(per_row ** 2):
            r, c = divmod(k, per_row)
            a = fig.add_axes([(x0 + c * (thumb + gap)) / FIG_W, (y0 + (per_row - 1 - r) * (thumb + gap)) / fig_h,
                              thumb / FIG_W, thumb / fig_h])
            m = patch_sums(d[key][k])  # 30 x 30 patches of 5 cm, each map on its own colour scale
            if key == 'ig':
                lim = float(np.abs(m).max()) or 1.0
                a.imshow(m, cmap='RdBu_r', vmin=-lim, vmax=lim, interpolation='nearest')
            else:
                a.imshow(m, cmap='Greys', vmin=0, vmax=float(m.max()) or 1.0, interpolation='nearest')
            cpx = CELL * m.shape[0] / TILE
            box = Rectangle((c * cpx - 0.5, r * cpx - 0.5), cpx, cpx, fill=False,
                            edgecolor=DECISION_COLOUR[int(d['decision'][k])], lw=1.1)
            box.set_path_effects([pe.withStroke(linewidth=2.0, foreground='white')])
            a.add_patch(box)
            for s_ in a.spines.values():
                s_.set_color(GRID)
                s_.set_linewidth(0.5)
            a.set_xticks([])
            a.set_yticks([])
        fig.text((x0 + block / 2) / FIG_W, (y0 + block + 0.08) / fig_h, title, ha='center', va='bottom',
                 fontsize=8.5, fontweight='bold', color=INK)
        fig.text((x0 + block / 2) / FIG_W, (y0 - 0.07) / fig_h,
                 T(f'tương quan TB giữa các cặp ô: {num(d["corr"][key], 3)}\n'
                   f'phần dương nằm trong ô: {lo_(d["share"][key])}–{hi_(d["share"][key])}%\n{legend}',
                   f'mean correlation of cell pairs: {num(d["corr"][key], 3)}\n'
                   f'positive part inside the cell: {lo_(d["share"][key])}–{hi_(d["share"][key])}%\n{legend}'),
                 ha='center', va='top', fontsize=7.2, color=INK2, linespacing=1.35)
    fig.savefig(out, dpi=300, facecolor='white')
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main


def main():
    global LANG, LNCS, FIG_W
    ap = argparse.ArgumentParser()
    ap.add_argument('--fig', choices=('all', *NAMES), default='all')
    ap.add_argument('--lang', choices=('vi', 'en'), default='vi', help='language of the text')
    ap.add_argument('--out-dir', default=str(ROOT_DIR / 'data/bai_bao_procedia/hinh'))
    ap.add_argument('--format', choices=('png', 'pdf'), default='png', help='pdf: vector (text and marks)')
    ap.add_argument('--lncs', action='store_true',
                    help=f'the sensitivity figure for the LNCS text width ({LNCS_WIDTH_IN:.2f} in), shorter titles')
    args = ap.parse_args()
    LANG = args.lang
    if args.lncs:
        if args.fig != 'sensitivity':
            ap.error('--lncs draws only the sensitivity figure (the only one of the three kept in the LNCS paper)')
        LNCS, FIG_W = True, LNCS_WIDTH_IN
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)
    if args.lncs:  # TrueType with a Unicode map, so the text of the PDF figure can be read and searched (not Type 3)
        plt.rcParams['pdf.fonttype'] = 42
    figs = list(NAMES) if args.fig == 'all' else [args.fig]
    if 'conformal' in figs:
        data = conformal_data()
        for m, d in data.items():
            print(f'conformal {m}: lam_th {d["lo"]:g} cm2 (cell {d["k_lo"]}/{len(d["need"])}), lam_c {d["hi"]:g} cm2 '
                  f'(cell {d["k_hi"]}/{len(d["no"])}); other part: {d["count"]}, misses {d["miss"]}/{d["need_ev"]}, '
                  f'fixed threshold {d["fixed_miss"]}/{d["need_ev"]}')
        draw_conformal(data, out_path(args.out_dir, 'conformal', args.format))
    if 'sensitivity' in figs:
        df = sensitivity_data()
        over = draw_sensitivity(df, out_path(args.out_dir, 'sensitivity', args.format))
        deferred = df[df.policy == 'conformal_3way'].deferred
        print(f'sensitivity: {df.model.nunique()} models x {len(TAUS)} tau; above the limit {over}; deferral above '
              f'{CRITERIA["deferred_max"]}: {int((deferred > CRITERIA["deferred_max"] + TIE).sum())}')
    if 'xai' in figs:
        d = xai_data()
        print(f'xai: tile {d["tile"]} (of {d["n_tiles"]}), correlation {d["corr"]}, in-cell share grad-cam '
              f'{np.nanmin(d["share"]["grad_cam"]):.3f}-{np.nanmax(d["share"]["grad_cam"]):.3f}, ig '
              f'{np.nanmin(d["share"]["ig"]):.3f}-{np.nanmax(d["share"]["ig"]):.3f}')
        draw_xai(d, out_path(args.out_dir, 'xai', args.format))
    for k in figs:
        p = out_path(args.out_dir, k, args.format)
        print(f'saved {p} ({p.stat().st_size / 1e3:.0f} kB)')


if __name__ == '__main__':
    main()
