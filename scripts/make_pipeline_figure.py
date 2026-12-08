"""Draw the pipeline figure of the decision support system on one real test tile: multispectral input, predicted
segmentation (output 1) and per-cell spray decisions (output 2), with example explanations. Decisions are recomputed
as in src.weeds.analyze for the primary setting (2-fold cross-fit by location on the pre-herbicide test tiles) and
checked against the run's go_no_go.json before drawing. Text in the figure is Vietnamese (the audience); --lang en
draws the English version (English text, decimal points), for the English version of the paper. The narrow figure of
the LNCS paper (--paper --width-in 4.8) shows the explanation of one DEFER cell as output 3, with the patches whose
removal the model itself rescored (results/weeds_cfcheck).

  python scripts/make_pipeline_figure.py [--run results/weeds_pilot_b8] [--tile 2023-05-30_0720] [--lang en]
"""
import argparse
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / 'scripts')]
from export_weeds_images import (B, G, R, band_limits, composite, date_en, date_vi, fixed_half_up,  # noqa: E402
                                 font)
from make_counterfactual_figure import patch_boxes  # noqa: E402
from src.weeds.analyze import ALPHA, BETA, PRIMARY, primary_decisions, test_location_folds  # noqa: E402
from src.weeds.counterfactual import GSD_CM, PATCH  # noqa: E402
from src.weeds.data import BANDS, SPLITS, TILE, load_split, split_ids, to_3class  # noqa: E402
from src.weeds.decision import DEFER, NO_SPRAY, SPRAY, cell_table, decision_metrics, needs_spray  # noqa: E402

GSD_M = 0.0025  # ground size of one pixel: 2.5 mm (Celikkan et al. 2025)
SEG = [('nền đất', (45, 45, 45)), ('ngô', (60, 200, 60)), ('cỏ dại', (235, 50, 50))]
DECISION = {SPRAY: ('PHUN', (215, 48, 39)), NO_SPRAY: ('KHÔNG PHUN', (49, 130, 189)),
            DEFER: ('CHƯA CHẮC', (245, 170, 0))}
DARK, GREY, TAG = (30, 30, 30), (110, 110, 110), (52, 73, 94)
IMG, GAP_X, MARGIN = 440, 270, 40
COLS = [MARGIN + i * (IMG + GAP_X) for i in range(3)]
W, H = COLS[-1] + IMG + MARGIN, 1100
Y_TAG, Y_TITLE, Y_IMG = 92, 128, 210
CFCHECK = ROOT_DIR / 'results/weeds_cfcheck/cfcheck_cells.csv'  # removals rescored by the authors' 5-band model
LANG = 'vi'  # 'en' with --lang en (set_language)
# --paper (set_paper): the figure is printed 6.5 in wide, so a pixel is about 0.24 pt; text sizes are scaled by SCALE
# to about 7 pt, the text is wrapped to its column, and the title and notes are left to the caption of the paper
SCALE, PAPER = 1.0, False
# --paper --width-in w: printed w inches wide instead of 6.5 (the LNCS text width is 12.2 cm = 4.8 in); every text size,
# the decision map's included, grows by ZOOM = 6.5 / w, so the text stays about 7 pt in print
ZOOM = 1.0


def s(v):
    """A size in pixels at the figure's scale (unchanged unless --paper)."""
    return round(v * SCALE)


def set_paper(width_in=6.5):
    global SCALE, PAPER, IMG, GAP_X, COLS, W, Y_TAG, Y_TITLE, Y_IMG, ZOOM
    ZOOM = 6.5 / width_in
    SCALE, PAPER = 1.45 * ZOOM, True
    IMG, GAP_X = 400, 330  # wider gaps for the larger processing-step boxes; the same total width
    COLS = [MARGIN + i * (IMG + GAP_X) for i in range(3)]
    W = COLS[-1] + IMG + MARGIN
    # the image stack (40 px above the image) clear of the larger titles; 14, 66, 162 at 6.5 in (the narrow figure, with
    # output 3 below, has the images closer to the titles)
    Y_TAG, Y_TITLE, Y_IMG = 14, 14 + round(52 * ZOOM), 14 + round((148 if ZOOM == 1 else 134) * ZOOM)


def wrap(d, text, f, max_px):
    """`text` as lines no wider than max_px in font f (words are never split)."""
    lines, cur = [], ''
    for word in text.split():
        trial = f'{cur} {word}'.strip()
        if cur and d.textlength(trial, font=f) > max_px:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def T(vi, en):
    """The text in the figure's language."""
    return en if LANG == 'en' else vi


def set_language(lang):
    """Switch the figure's text to `lang` ('vi' or 'en'); main() calls it once, before drawing."""
    global LANG
    LANG = lang
    if lang == 'en':
        SEG[:] = [('soil', SEG[0][1]), ('maize', SEG[1][1]), ('weed', SEG[2][1])]
        DECISION.update({SPRAY: ('SPRAY', DECISION[SPRAY][1]), NO_SPRAY: ('NO SPRAY', DECISION[NO_SPRAY][1]),
                         DEFER: ('DEFER', DECISION[DEFER][1])})


def num(v, digits=2):
    """v with `digits` decimals, halves rounded up (export_weeds_images.fixed_half_up: 0,145 -> 0,15)."""
    s = fixed_half_up(v, digits)
    return s if LANG == 'en' else s.replace('.', ',')


def pct(v):
    return num(100 * v)


def same(a, b):
    """Equal up to rounding, treating None (NaN written by analyze.clean) and NaN as the same missing value."""
    missing = [x is None or (isinstance(x, float) and math.isnan(x)) for x in (a, b)]
    return all(missing) if any(missing) else math.isclose(a, b, abs_tol=1e-9)


def decisions(zip_path, run):
    """Per-cell conformal_3way decisions on the pre-herbicide test tiles, with the thresholds applied to each cell,
    computed by the same cross-fit as src.weeds.analyze and checked against the run's go_no_go.json."""
    test = load_split(zip_path, 'test')
    with np.load(run / 'probs_test.npz') as p:
        if list(p['ids'].astype(str)) != list(test['ids']):
            raise ValueError('probabilities and labels are not in the same tile order')
        p_crop, p_weed = p['p_crop'].astype(np.float32), p['p_weed'].astype(np.float32)
    cells = cell_table(test['ids'], to_3class(test['y']), p_crop, p_weed, PRIMARY['cell_size'])
    t = primary_decisions(cells, test_location_folds(list(test['ids'])))

    # the figure must show the same decisions as the reported results
    m = decision_metrics(t['decision'].to_numpy(), needs_spray(t['w'], PRIMARY['tau']), t['w'].to_numpy(),
                         t['crop'].to_numpy())
    rep = json.loads((run / 'go_no_go.json').read_text())
    reported = {'spray_reduction': rep['checks']['C2_spray_reduction']['value'],
                'deferred': rep['checks']['C3_deferred']['value'],
                'missed_need_rate': rep['info']['missed_need_rate'],
                'false_spray_rate': rep['info']['false_spray_rate']}
    for k, v in reported.items():
        if not same(m[k], v):
            raise ValueError(f'{k}: recomputed {m[k]} differs from go_no_go.json {v}')
    return test, p_crop, p_weed, t


def centred(d, cx, y, text, f, fill=DARK, **kw):
    d.text((cx - d.textlength(text, font=f) / 2, y), text, font=f, fill=fill, **kw)


def arrow(d, x0, x1, y):
    """A horizontal arrow from x0 to x1 (to the left when x1 < x0)."""
    way = 1 if x1 > x0 else -1
    d.line([(x0, y), (x1 - 18 * way, y)], fill=TAG, width=6)
    d.polygon([(x1, y), (x1 - 24 * way, y - 14), (x1 - 24 * way, y + 14)], fill=TAG)


def step_box(d, cx, bottom, lines, half_width):
    """Processing step drawn just above its arrow, so the arrow stays fully visible; widened when a line is longer."""
    f_b, f = font(s(21), True), font(s(18))
    longest = max(d.textlength(line, font=f_b if i == 0 else f) for i, line in enumerate(lines))
    half_width = max(half_width, math.ceil(longest / 2) + 12)
    h = s(34) + s(26) * (len(lines) - 1) + s(16)
    d.rounded_rectangle([cx - half_width, bottom - h, cx + half_width, bottom], radius=14, fill=(236, 241, 246),
                        outline=TAG, width=3)
    y = bottom - h + s(12)
    for i, line in enumerate(lines):
        centred(d, cx, y, line, f_b if i == 0 else f)
        y += s(30) if i == 0 else s(26)


def dashed_rect(d, box, dash=14, gap=9, width=3, fill=GREY):
    x0, y0, x1, y1 = box
    for a, b, horizontal, at in ((x0, x1, True, y0), (x0, x1, True, y1), (y0, y1, False, x0), (y0, y1, False, x1)):
        s = a
        while s < b:
            e = min(s + dash, b)
            d.line([(s, at), (e, at)] if horizontal else [(at, s), (at, e)], fill=fill, width=width)
            s = e + gap


def header(d, x, tag, title, suffix, dy=0):
    """The tag and title of a column, dy pixels below the top row's."""
    f_tag, y_tag, y_title = font(s(20), True), Y_TAG + dy, Y_TITLE + dy
    w = d.textlength(tag, font=f_tag)
    d.rounded_rectangle([x, y_tag, x + w + 24, y_tag + s(32)], radius=8, fill=TAG)
    d.text((x + 12, y_tag + s(4)), tag, font=f_tag, fill='white')
    d.text((x, y_title), title, font=font(s(25), True), fill=DARK)
    d.text((x + d.textlength(title + ' ', font=font(s(25), True)), y_title + s(4)), suffix, font=font(s(21)), fill=GREY)


def captions(d, x, y, lines, max_px=None, sentence=False):
    """The lines under an image (each wrapped to max_px when given; sentence: the lines are one sentence, joined before
    wrapping); returns the y below them."""
    f = font(s(20))
    if max_px:
        lines = [part for line in ([' '.join(lines)] if sentence else lines) for part in wrap(d, line, f, max_px)]
    for i, line in enumerate(lines):
        d.text((x, y + s(27) * i), line, font=f, fill=DARK)
    return y + s(27) * len(lines)


def legend(d, x, y, items, max_px=None):
    """Colour boxes with their names in a row, starting a new row past max_px when given; returns the y below."""
    f = font(s(19))
    x0 = x
    for name, colour in items:
        width = 30 + d.textlength(name, font=f)
        if max_px and x > x0 and x + width > x0 + max_px:
            x, y = x0, y + s(32)
        d.rectangle([x, y + 2, x + s(22), y + 2 + s(22)], fill=colour, outline='black')
        d.text((x + s(30), y), name, font=f, fill=DARK)
        x += s(30) + d.textlength(name, font=f) + 26
    return y + s(32)


def decision_map(rgb, cells, cell_px, words=True):
    """Field image with each grid cell tinted by its decision, numbered, and labelled with its predicted weed cover.
    words=False (narrow --paper): no decision word in the cell (the tint and the legend give it), a larger cover."""
    base = np.asarray(rgb, dtype=np.float32)
    tint = base.copy()
    n = base.shape[0] // cell_px
    for _, c in cells.iterrows():
        r, k = divmod(int(c['cell']), n)
        tint[r * cell_px:(r + 1) * cell_px, k * cell_px:(k + 1) * cell_px] = DECISION[c['decision']][1]
    im = Image.fromarray((0.55 * base + 0.45 * tint).round().astype(np.uint8))
    d = ImageDraw.Draw(im)
    for i in range(1, n):
        d.line([(i * cell_px, 0), (i * cell_px, n * cell_px)], fill='white', width=4)
        d.line([(0, i * cell_px), (n * cell_px, i * cell_px)], fill='white', width=4)
    # sizes on the 600-pixel tile, which is shrunk to IMG: --paper uses larger text with a thinner outline
    f_num, f_dec, f_cov, step, stroke = ((*(round(v * ZOOM) for v in (40, 42, 36, 46)), 2) if PAPER
                                         else (30, 31, 27, 36, 3))
    shift = round(22 * ZOOM) if PAPER else 10  # the text block sits a little below the centre, clear of the number
    for _, c in cells.iterrows():
        r, k = divmod(int(c['cell']), n)
        d.text((k * cell_px + 12, r * cell_px + 8), str(int(c['cell']) + 1), font=font(f_num, True), fill='white',
               stroke_width=stroke, stroke_fill='black')
        if not words:  # the cover alone, a little below the centre, clear of the number
            centred(d, (k + 0.5) * cell_px, (r + 0.5) * cell_px - round(30 * ZOOM) + shift, f'{pct(c["s"])}%',
                    font(round(44 * ZOOM)), fill='white', stroke_width=stroke, stroke_fill='black')
            continue
        # one word per line, so 'KHÔNG PHUN' and 'CHƯA CHẮC' fit inside a cell
        # --paper: the cover alone ('weed 0.16%' is wider than a cell at print size); the caption says what it is
        lines = [(w, font(f_dec, True)) for w in DECISION[c['decision']][0].split()] + [
            (f'{pct(c["s"])}%' if PAPER else f'{T("cỏ", "weed")} {pct(c["s"])}%', font(f_cov))]
        cx, y = (k + 0.5) * cell_px, (r + 0.5) * cell_px - step * len(lines) / 2 + shift
        for text, f in lines:
            centred(d, cx, y, text, f, fill='white', stroke_width=stroke, stroke_fill='black')
            y += step
    return im


def explanation(c):
    """One sentence that states the rule of decision.decide_conformal for this cell: SPRAY iff s >= lam_lo and
    s > lam_hi, NO_SPRAY iff s < lam_lo and s <= lam_hi, DEFER otherwise. When the thresholds cross (lam_hi < lam_lo)
    the binding ones are lam_lo for spraying and lam_hi for not spraying, otherwise the reverse. lam_lo can be -inf
    and lam_hi +inf when calibration has too few cells; such a threshold never decides, so it only appears for DEFER."""
    lo, hi, s, d = c['lam_lo'], c['lam_hi'], c['s'], c['decision']
    crossed = hi < lo
    n = int(c['cell']) + 1
    head = T(f'Ô {n}, {DECISION[d][0]}: cỏ dại dự đoán chiếm {pct(s)}% diện tích ô',
             f'Cell {n}, {DECISION[d][0]}: predicted weed covers {pct(s)}% of the cell')
    if d == SPRAY:
        return (T(f'{head}, từ ngưỡng phun {pct(lo)}% trở lên.', f'{head}, at or above the spray threshold of {pct(lo)}%.')
                if crossed else T(f'{head}, vượt ngưỡng phun {pct(hi)}%.', f'{head}, above the spray threshold of {pct(hi)}%.'))
    if d == NO_SPRAY:
        return (T(f'{head}, không vượt ngưỡng không phun {pct(hi)}%.',
                  f'{head}, not above the no-spray threshold of {pct(hi)}%.') if crossed
                else T(f'{head}, dưới ngưỡng không phun {pct(lo)}%.', f'{head}, below the no-spray threshold of {pct(lo)}%.'))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        missing = T(' và ', ' and ').join(name for name, v in ((T('không phun', 'no-spray'), lo), (T('phun', 'spray'), hi))
                                          if not math.isfinite(v))
        return T(f'{head}; phần hiệu chỉnh có quá ít ô để đặt ngưỡng {missing}: cần người ra kiểm tra.',
                 f'{head}; too few calibration cells to set the {missing} threshold: an inspector should check the '
                 'cell.')
    no_spray, spray = min(lo, hi), max(lo, hi)
    return T(f'{head}, nằm giữa ngưỡng không phun {pct(no_spray)}% và ngưỡng phun {pct(spray)}%: cần người ra kiểm tra.',
             f'{head}, between the no-spray threshold of {pct(no_spray)}% and the spray threshold of {pct(spray)}%: '
             'an inspector should check the cell.')


def checked_removal(c, path=CFCHECK):
    """The patches whose removal makes the model itself decide NO SPRAY in the DEFER cell c (a row of the decision
    table), from src.weeds.counterfactual_check: their (x, y) pixel corners inside the cell. An error when `path` has no
    such check of this cell under these thresholds, e.g. when the decisions drawn are another model's."""
    t = pd.read_csv(path)
    t = t[(t['tile'] == c['tile']) & (t['cell'] == c['cell'])]
    if len(t) != 1 or not all(same(float(t.iloc[0][k]), float(c[k])) for k in ('lam_lo', 'lam_hi')):
        raise ValueError(f'{path} has no check of cell {c["cell"]} of {c["tile"]} under the thresholds drawn here')
    k = t.iloc[0]['k_no_spray_model']
    if not np.isfinite(k):
        raise ValueError(f'{path}: the model never decides NO SPRAY in cell {c["cell"]} of {c["tile"]}')
    return patch_boxes(t.iloc[0])[:int(k)]


def output3_lines(c, k):
    """Output 3 in words, for a DEFER cell c between two finite thresholds, which the removal of k patches makes NO
    SPRAY: why, and what would change the decision (the weed to add as add_to_spray_cm2 of src.weeds.counterfactual)."""
    add = (max(c['lam_lo'], c['lam_hi']) - c['s']) * (PRIMARY['cell_size'] * GSD_CM) ** 2
    n, patches = int(c['cell']) + 1, 'outlined patch' if k == 1 else f'{k} outlined patches'
    return [T(f'Ô {n}, {DECISION[DEFER][0]}: nằm giữa hai ngưỡng',
              f'Cell {n}, {DECISION[DEFER][0]}: between the two thresholds'),
            T(f'Bỏ {k} vùng đã khoanh: {DECISION[NO_SPRAY][0]} (đã kiểm chứng)',
              f'Without the {patches}: {DECISION[NO_SPRAY][0]} (verified)'),
            T(f'Thêm {num(add)} cm² cỏ: {DECISION[SPRAY][0]}', f'With {num(add)} cm² more weed: {DECISION[SPRAY][0]}')]


def draw_output3(img, rgb, pred, c, y0, size=236):
    """Output 3 (narrow figure) from y0 down, under the input and the segmentation: the explanation of the DEFER cell
    c in words and on its image (the model's weed pixels in the segmentation's colour, the patches to remove outlined),
    reached from output 2 by an arrow. Returns the y below it."""
    d = ImageDraw.Draw(img)
    boxes, cell_px = checked_removal(c), PRIMARY['cell_size']
    header(d, COLS[0], 'OUTPUT 3', T('Giải thích từng ô', 'Explanation per cell'), '', dy=y0 - Y_TAG)
    bottom = captions(d, COLS[0], y0 + Y_TITLE - Y_TAG + s(38), output3_lines(c, len(boxes)))
    x, y = COLS[1] + IMG - size, bottom - size - 6  # its right edge under the segmentation's
    r, k = divmod(int(c['cell']), TILE // cell_px)
    im = np.array(rgb)
    im[pred == 2] = SEG[2][1]
    im = Image.fromarray(im[r * cell_px:(r + 1) * cell_px, k * cell_px:(k + 1) * cell_px])
    img.paste(im.resize((size, size), Image.LANCZOS), (x, y))
    d.rectangle([x - 6, y - 6, x + size + 5, y + size + 5], outline=DECISION[DEFER][1], width=6)
    d.text((x + 8, y + 2), str(int(c['cell']) + 1), font=font(s(19), True), fill='white', stroke_width=2,
           stroke_fill='black')  # the cell's number, as on output 2
    z = size / cell_px
    for bx, by in boxes:
        for grow, colour, width in ((7, 'black', 8), (5, 'white', 4)):
            d.rectangle([round(x + bx * z) - grow, round(y + by * z) - grow, round(x + (bx + PATCH) * z) + grow,
                         round(y + (by + PATCH) * z) + grow], outline=colour, width=width)
    y_arrow = y + round(0.62 * size)  # below the middle, so that the step box clears the legend of output 1
    arrow(d, COLS[2] - 12, x + size + 18, y_arrow)
    step_box(d, (COLS[1] + IMG + COLS[2]) / 2, y_arrow - 18, T(['Mô-đun', 'giải thích'], ['Explanation', 'module']),
             100)
    return bottom


def model_label(run):
    done = run / 'train_done.json'
    if done.exists():
        cfg = json.loads(done.read_text())
        b, s = cfg.get('batch', '?'), cfg.get('seed', '?')
        return T(f'mô hình đề tài tự huấn luyện (batch {b}, seed {s})', f'our own trained model (batch {b}, seed {s})')
    return T(f'mô hình công bố của tác giả ({run.name})', f"the authors' published model ({run.name})")


def g(v):
    s = f'{v:g}'
    return s if LANG == 'en' else s.replace('.', ',')


def pick_tile(t):
    """The illustrated tile, by a fixed rule (not by eye): the first tile of the decision table (the test split file's
    order) with the most kinds of decision, i.e. with SPRAY, NO_SPRAY and DEFER cells when there is one."""
    return t.groupby('tile', sort=False)['decision'].nunique().idxmax()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default=str(ROOT_DIR / 'data/weedsgalore/weedsgalore-dataset.zip'))
    ap.add_argument('--run', default=str(ROOT_DIR / 'results/weeds_pilot_b8'))
    ap.add_argument('--tile', default=None, help='default: pick_tile, the rule above')
    ap.add_argument('--out', default=str(ROOT_DIR / 'data/weedsgalore/so_do_pipeline.png'))
    ap.add_argument('--lang', choices=('vi', 'en'), default='vi', help='language of the text in the figure')
    ap.add_argument('--paper', action='store_true', help='text sized for print at 6.5 in (about 7 pt) and wrapped; '
                                                         'no title or notes (the caption of the paper gives them)')
    ap.add_argument('--width-in', type=float, default=6.5,
                    help='with --paper: printed width in inches (LNCS: 4.8), text scaled to stay about 7 pt')
    args = ap.parse_args()
    set_language(args.lang)
    if args.width_in != 6.5 and not args.paper:
        ap.error('--width-in needs --paper')
    if args.paper:
        set_paper(args.width_in)
    run = Path(args.run)
    test, p_crop, p_weed, t = decisions(args.zip, run)
    args.tile = args.tile or pick_tile(t)
    i = list(test['ids']).index(args.tile)
    cells = t[t['tile'] == args.tile]
    if cells.empty:
        raise ValueError(f'{args.tile} is not a pre-herbicide test tile')
    miou = json.loads((run / 'segmentation_metrics.json').read_text())['test']['miou']
    cell_m, tile_m = PRIMARY['cell_size'] * GSD_M, TILE * GSD_M

    # dataset-wide stretch, as in the preview images (export_weeds_images.py), so the tile looks the same in both
    with zipfile.ZipFile(args.zip) as zf:
        lo, hi = band_limits(zf, sorted(t for s in SPLITS for t in split_ids(zf, s)))
    rgb = composite(test['x'][i], (R, G, B), lo, hi)
    pred = np.argmax(np.stack([1 - p_crop[i] - p_weed[i], p_crop[i], p_weed[i]]), axis=0)
    seg = Image.fromarray(np.array([c for _, c in SEG], dtype=np.uint8)[pred])
    narrow = PAPER and ZOOM > 1  # larger text in the same layout: shorter labels, output 3 for the explanation box
    dmap = decision_map(rgb, cells, PRIMARY['cell_size'], words=not narrow)

    img = Image.new('RGB', (W, 2 * H if PAPER else H), 'white')  # --paper: cropped to its content at the end
    d = ImageDraw.Draw(img)
    if not PAPER:
        d.text((MARGIN, 26), T('Hệ thống hỗ trợ ra quyết định phun thuốc trừ cỏ từ ảnh UAV đa phổ: sơ đồ xử lý',
                               'Decision Support System for herbicide spraying from multispectral UAV images: pipeline'),
               font=font(34, True), fill=DARK)

    # input: the RGB composite in front of four offset layers standing for the other bands
    for k in range(4, 0, -1):
        o = 10 * k
        d.rectangle([COLS[0] + o, Y_IMG - o, COLS[0] + IMG + o, Y_IMG + IMG - o], fill=(215 - 22 * k,) * 3,
                    outline='white', width=2)
    img.paste(rgb.resize((IMG, IMG), Image.LANCZOS), (COLS[0], Y_IMG))
    img.paste(seg.resize((IMG, IMG), Image.LANCZOS), (COLS[1], Y_IMG))
    img.paste(dmap.resize((IMG, IMG), Image.LANCZOS), (COLS[2], Y_IMG))

    header(d, COLS[0], 'INPUT', T('Ảnh drone đa phổ', 'Multispectral UAV image'), '')
    header(d, COLS[1], 'OUTPUT 1', T('Kết quả phân vùng', 'Segmentation'),
           '' if PAPER else T('(segmentation)', '(per pixel)'))
    header(d, COLS[2], 'OUTPUT 2', T('Kết quả phân lớp từng ô', 'Decision per cell'), '' if PAPER else '(classification)')
    mid = Y_IMG + IMG / 2
    arrow(d, COLS[0] + IMG + 52, COLS[1] - 12, mid)
    arrow(d, COLS[1] + IMG + 12, COLS[2] - 12, mid)
    # narrow: two short lines per step, so the boxes stay inside the gaps and under the titles (the caption details them)
    step_box(d, (COLS[0] + IMG + 40 + COLS[1]) / 2, mid - 18,
             T(['DeepLabv3+', 'phân vùng'], ['DeepLabv3+', 'segmentation']) if narrow else
             T(['Mô hình học sâu', 'DeepLabv3+', 'phân vùng ảnh'], ['Deep learning', 'DeepLabv3+', 'segmentation']),
             100)
    step_box(d, (COLS[1] + IMG + COLS[2]) / 2, mid - 18,
             T(['Ngưỡng', 'conformal'], ['Conformal', 'thresholds']) if narrow else
             T(['Mô-đun quyết định', f'chia ô {g(cell_m)} m × {g(cell_m)} m,', 'so % cỏ dự đoán', 'với ngưỡng conformal'],
               ['Decision module', f'{g(cell_m)} m × {g(cell_m)} m cells:', 'predicted weed %',
                'vs. conformal thresholds']),
             115)

    y_cap = Y_IMG + IMG + s(18)
    # --paper: each caption wrapped to its column (up to the next image, or the right margin)
    widths = [COLS[1] - COLS[0] - 30, COLS[2] - COLS[1] - 30, W - MARGIN - COLS[2]] if PAPER else [None] * 3
    ends = [captions(d, COLS[0], y_cap, [T(f'{len(BANDS)} dải phổ: {", ".join(BANDS)} (ảnh 16 bit)',
                                           f'{len(BANDS)} bands: {", ".join(BANDS)}' if narrow else
                                           f'{len(BANDS)} bands: {", ".join(BANDS)} (16-bit image)'),
                                         T(f'{TILE} × {TILE} điểm ảnh ≈ {g(tile_m)} m × {g(tile_m)} m',
                                           f'{TILE} × {TILE} pixels ≈ {g(tile_m)} m × {g(tile_m)} m')], widths[0]),
            captions(d, COLS[1], y_cap, T(['Mỗi điểm ảnh: nền đất / ngô / cỏ dại, kèm', 'xác suất → bản đồ vị trí cỏ dại'],
                                          ['Each pixel: soil / maize / weed, with its',
                                           'probability → map of weed locations']), widths[1], sentence=True),
            captions(d, COLS[2], y_cap,
                     T([f'Mỗi ô {g(cell_m)} m × {g(cell_m)} m, kèm độ phủ cỏ dự đoán'],
                       [f'Each {g(cell_m)} m × {g(cell_m)} m cell with its predicted weed cover']) if narrow else
                     T([f'Mỗi ô {g(cell_m)} m × {g(cell_m)} m: phun, không phun hoặc chưa chắc → bản đồ phun cho cả '
                        'ruộng'], [f'Each {g(cell_m)} m × {g(cell_m)} m cell: spray, no spray or defer → spray map of '
                                   'the whole field']) if PAPER else  # wraps better than the slashes at print size
                     T([f'Mỗi ô {g(cell_m)} m × {g(cell_m)} m: phun / không phun /',
                        'chưa chắc → bản đồ phun cho cả ruộng'],
                       [f'Each {g(cell_m)} m × {g(cell_m)} m cell: spray / no spray /',
                        'defer → spray map of the whole field']), widths[2], sentence=True)]
    y_leg = max(ends) + s(12) if PAPER else y_cap + 66
    y_seg, y_dec = (ends[1] + s(6), ends[2] + s(6)) if narrow else (y_leg, y_leg)  # narrow: room for output 3 below
    y_out3 = ends[0] + s(20)
    ends = [legend(d, COLS[1], y_seg, SEG, widths[1]), legend(d, COLS[2], y_dec, [v for v in DECISION.values()],
                                                               widths[2])]
    if narrow:  # output 3 in the place of the explanation box: the first DEFER cell of the tile, if any
        defer = cells[cells['decision'] == DEFER]
        if len(defer):
            ends.append(draw_output3(img, rgb, pred, defer.iloc[0], y_out3))
        img = img.crop((0, 0, W, max(ends) + s(8)))
        out = Path(args.out)
        img.save(out)
        print(f'saved {out} ({out.stat().st_size / 1e6:.1f} MB, {img.size[0]} x {img.size[1]}); decisions on '
              f'{args.tile}:', {DECISION[k][0]: int((cells['decision'] == k).sum()) for k in DECISION})
        return

    # explanation examples: one cell per decision present on this tile
    examples = [cells[cells['decision'] == SPRAY].nlargest(1, 's'), cells[cells['decision'] == DEFER].head(1),
                cells[cells['decision'] == NO_SPRAY].nsmallest(1, 's')]
    box_title = T('Lời giải thích theo quy tắc ngưỡng. Ví dụ trên ô ảnh này:',
                  'Explanation by the threshold rule. Examples on this tile:')
    closing = T('Mỗi ô PHUN và CHƯA CHẮC còn có giải thích "bỏ những vùng cỏ nào thì quyết định đổi", đã kiểm chứng '
                'bằng mô hình (hình giải thích phản thực).',
                'Every SPRAY and DEFER cell also has a counterfactual explanation ("which weed patches, if removed, '
                'change the decision"), checked by the model.')
    if PAPER:  # the box grows with its wrapped lines; the notes under it are left to the caption of the paper
        y0 = max(ends) + s(20)
        f, x_text, right = font(s(20)), MARGIN + s(54), W - MARGIN - s(20)
        d.text((MARGIN + s(20), y0 + s(16)), box_title, font=font(s(22), True), fill=DARK)
        y = y0 + s(54)
        for ex in examples:
            if ex.empty:
                continue
            c = ex.iloc[0]
            d.rectangle([MARGIN + s(22), y + s(3), MARGIN + s(42), y + s(23)], fill=DECISION[c['decision']][1],
                        outline='black')
            for line in wrap(d, explanation(c), f, right - x_text):
                d.text((x_text, y), line, font=f, fill=DARK)
                y += s(28)
            y += s(6)
        for line in wrap(d, closing, f, right - MARGIN - s(22)):
            d.text((MARGIN + s(22), y + s(4)), line, font=f, fill=GREY)
            y += s(28)
        bottom = y + s(20)
        dashed_rect(d, [MARGIN, y0, W - MARGIN, bottom])
        img = img.crop((0, 0, W, bottom + MARGIN))
        out = Path(args.out)
        img.save(out)
        print(f'saved {out} ({out.stat().st_size / 1e6:.1f} MB, {img.size[0]} x {img.size[1]}); decisions on '
              f'{args.tile}:', {DECISION[k][0]: int((cells['decision'] == k).sum()) for k in DECISION})
        return
    y0 = y_cap + 126
    box = [MARGIN, y0, W - MARGIN, y0 + 206]
    dashed_rect(d, box)
    d.text((MARGIN + 20, y0 + 16), box_title, font=font(22, True), fill=DARK)
    y = y0 + 54
    for ex in examples:
        if ex.empty:
            continue
        c = ex.iloc[0]
        d.rectangle([MARGIN + 22, y + 3, MARGIN + 42, y + 23], fill=DECISION[c['decision']][1], outline='black')
        d.text((MARGIN + 54, y), explanation(c), font=font(20), fill=DARK)
        y += 34
    d.text((MARGIN + 22, y + 6), closing, font=font(20), fill=GREY)

    f_note = font(17)
    y = box[3] + 16
    d.text((MARGIN, y), T(f'Minh họa trên ô ảnh {args.tile} (tập test, bay ngày {date_vi(args.tile)}) với '
                          f'{model_label(run)}, mIoU test {num(miou)}%. Ngưỡng conformal hiệu chỉnh trên các vị trí test '
                          f'khác, α = {g(ALPHA)}, β = {g(BETA)}.',
                          f'Test tile {args.tile} (flown on {date_en(args.tile)}) with {model_label(run)}, test mIoU '
                          f'{num(miou)}%. Conformal thresholds calibrated on the test locations of the other part, '
                          f'α = {g(ALPHA)}, β = {g(BETA)}.'), font=f_note, fill=GREY)
    d.text((MARGIN, y + 24), T(f'Ô cần phun nếu cỏ dại chiếm từ {g(100 * PRIMARY["tau"])}% diện tích ô (trong khoảng '
                               '0,06–0,31% của Longchamps và cộng sự, 2014). Dữ liệu: WeedsGalore (Celikkan và cộng sự, '
                               'WACV 2025), giấy phép CC BY 4.0.',
                               f'A cell needs spraying if weed covers at least {g(100 * PRIMARY["tau"])}% of it (within '
                               'the 0.06–0.31% range of Longchamps et al., 2014). Data: WeedsGalore (Celikkan et al., '
                               'WACV 2025), CC BY 4.0.'), font=f_note, fill=GREY)
    out = Path(args.out)
    img.save(out)
    print(f'saved {out} ({out.stat().st_size / 1e6:.1f} MB); decisions on {args.tile}:',
          {DECISION[k][0]: int((cells['decision'] == k).sum()) for k in DECISION})


if __name__ == '__main__':
    main()
