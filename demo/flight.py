"""Process a whole flight on this machine: the tiles of a flight in, one decision per 0.5 m cell out, with the two files
the operator takes to the field: an Excel list of the cells (to check by a person, to spray, not to spray) and the
decision map of every tile. No Streamlit here, so tests can import it.

Every tile goes through the functions of the single-tile page (demo/pipeline.py), so both pages decide alike. The label
of a tile never reaches its own processing: its thresholds are calibrated on the labels of other tiles (PL.thresholds),
and against_saved compares with its label afterwards. Tiles carry no coordinates: a cell is named by its tile id and its
number in the tile (left to right, top to bottom).
"""
import io
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import core as C
import figures as F
import pipeline as PL

CF = C.CF
CELL, TAU = PL.CELL, PL.TAU
CELL_CM2 = C.cell_cm2(CELL)
CELLS_PER_TILE = (C.TILE // CELL) ** 2
TILE_M2 = (C.TILE * C.GSD_CM / 100) ** 2
PROCEDURE = C.ROOT_DIR / 'docs/QUY_TRINH_VAN_HANH.md'
ANSWER = 'Người kiểm tra ghi (PHUN / KHÔNG PHUN)'  # the column the inspector fills in
SCOPE = C.SCOPES[C.PRIMARY['scope']]  # the flights before spraying, on which the decisions were evaluated


def num(v, digits=1):
    """As ui.num: halves rounded up, thousands spaced, decimal comma."""
    return C.fixed_half_up(v, digits, grouping=True).replace(',', ' ').replace('.', ',')


# ---------------------------------------------------------------- input

def _not_bands(data):
    """Members of an uploaded zip that PL.unpack_zips leaves out because they are not named like a band image (the
    metadata macOS adds aside)."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if not n.endswith('/') and '__MACOSX' not in n]
    return [n for n in names if not Path(n).name.startswith('._') and not PL.BAND_FILE.match(Path(n).name)]


def left_out_note(names):
    return (f'Bỏ qua {len(names)} file vì tên không theo mẫu: ' + ', '.join(f'`{n}`' for n in names[:5])
            + (' …' if len(names) > 5 else ''))


def read_flight(files):
    """Group uploaded band PNGs, loose or in zips, by tile. files: (name, bytes) pairs. Returns {tile id: its five
    (name, bytes)} in the order of the ids, and the names of the files left out because they are not named like a band
    image. Every tile is decoded once here to check it: five 16-bit bands of exactly 600 x 600 px. All problems are
    raised together in one ValueError (Vietnamese, for the page), one per line: a flight never runs with a tile silently
    missing or cropped."""
    groups, left_out, problems = {}, [], []
    for name, data in files:
        try:
            members = PL.unpack_zips([(name, data)])
        except ValueError as e:
            problems.append(str(e))
            continue
        if name.lower().endswith('.zip'):
            left_out += _not_bands(data)
        for member, content in members:
            m = PL.BAND_FILE.match(Path(member).name)
            if m and m['tile']:
                groups.setdefault(m['tile'], []).append((member, content))
            else:
                left_out.append(member)
    for tile, members in sorted(groups.items()):
        try:
            x, _ = PL.read_band_files(members)
            if x.shape[1:] != (C.TILE, C.TILE):
                raise ValueError(f'Ảnh {x.shape[2]} × {x.shape[1]} điểm ảnh, cần đúng {C.TILE} × {C.TILE}.')
        except ValueError as e:
            problems.append(f'Ô ảnh {tile}: {e}')
    if not groups and not problems:
        problems.append('Không có file nào đặt tên theo mẫu `<mã ô ảnh>_R.png`, `_G.png`, `_B.png`, `_NIR.png`, '
                        '`_RE.png`.')
    if problems:
        if left_out:  # often the cause: a band saved as TIFF, or misnamed
            problems.insert(0, left_out_note(left_out) + '.')
        raise ValueError('\n'.join(problems))
    return dict(sorted(groups.items())), left_out


def measured_seconds():
    """(seconds per tile, seconds more per DEFER cell when the model checks it), measured on the project's laptop on
    mains power (results/weeds_timing/cpu.json). How many cells of a flight are DEFER is only known after its run."""
    t = C.read_json(C.RESULTS / 'weeds_timing/cpu.json')
    return t['median_s_per_tile']['total'], t['check']['mean_s_per_defer_cell']


# ---------------------------------------------------------------- processing

def run_tile(model, x, tile, thr, check=True):
    """Decide and explain the cells of one tile from its bands alone: one row per cell, in the columns of
    src.weeds.counterfactual.counterfactual_table (decision, predicted weed area, what would change the decision and
    the patches to remove, by the fast estimate). With check, the model rescores every DEFER cell with its patches
    removed (PL.model_check) and its answer replaces the estimate ('checked'): the inspector is sent to the patches
    the model itself reacts to."""
    probs, _ = PL.segment(model, x)
    cells = PL.explain_estimate(probs[1], probs[2], PL.decide_tile(probs[1], probs[2], None, tile, thr))
    cells['checked'] = False
    if check:
        for i in cells.index[cells['decision'] == C.DEFER]:
            steps, res, _, _ = PL.model_check(model, x, cells.loc[i])
            k = res['k_no_spray_model']
            cells.at[i, 'k_no_spray'] = k
            cells.at[i, 'removed_cm2_no_spray'] = CF.removed_cm2(steps, int(k)) if np.isfinite(k) else np.nan
            if np.isfinite(k):  # else no removal gives NO_SPRAY: the patches of the estimate stay the ones to look at
                cells.at[i, 'patches'] = ' '.join(res['patches'].split()[:int(k)])
            cells.at[i, 'checked'] = True
    return cells


def tile_map(rgb, cells):
    """The tile's decision map as JPEG bytes (a photo: a tenth of the size of a PNG)."""
    fig = F.flight_tile(rgb, cells)
    buf = io.BytesIO()
    fig.savefig(buf, format='jpg', dpi=fig.dpi, bbox_inches='tight', facecolor='white', pil_kwargs={'quality': 92})
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------- output

def change(r):
    """What would change the decision of a cell, in one sentence (the wording of the single-tile page)."""
    tag = 'mô hình đã chấm lại' if r['checked'] else 'ước lượng nhanh'
    add = f'thêm khoảng {num(r["add_to_spray_cm2"])} cm² cỏ thì PHUN'
    if r['decision'] == C.NO_SPRAY:
        return f'T{add[1:]}.'
    k, area, outcome = ((r['k_not_spray'], r['removed_cm2_not_spray'], 'hết PHUN') if r['decision'] == C.SPRAY else
                        (r['k_no_spray'], r['removed_cm2_no_spray'], 'KHÔNG PHUN'))
    if np.isfinite(k):  # a SPRAY cell is never checked by the model here, and its estimate can be far off
        what = (f'khoảng {int(k)} vùng 5 cm nhiều cỏ nhất' if r['decision'] == C.SPRAY else
                f'{CF.patch_words(int(k))} trên bản đồ')
        text = f'Bỏ {what} ({num(area)} cm²) thì {outcome} ({tag})'
    else:
        text = f'Bỏ hết các vùng của ô vẫn chưa {outcome} ({tag})'
    return f'{text}; {add}.' if r['decision'] == C.DEFER else f'{text}.'


def cell_list(cells, decision):
    """The cells with one decision, with the columns the operator reads. Areas are whole pixels of 1/16 cm^2, so four
    decimals keep them exact."""
    t = cells[cells['decision'] == decision]
    thr = np.array([CF.thresholds_cm2(r) for _, r in t.iterrows()]).reshape(-1, 2)
    return pd.DataFrame({
        'Ô ảnh': t['tile'].to_numpy(), 'Ô số': t['cell'].to_numpy() + 1,
        'Cỏ dự đoán (cm²)': t['weed_cm2'].to_numpy().round(4),
        'Ngưỡng không phun (cm²)': thr[:, 0].round(4), 'Ngưỡng phun (cm²)': thr[:, 1].round(4),
        'Đổi gì thì quyết định đổi': [change(r) for _, r in t.iterrows()]})


def kind(tile, split):
    """What the results on a tile are worth: 'evaluated' (a test tile of a flight before spraying: the reported cells),
    'learned' (the model was trained or chosen on it) or 'outside' (another field, or a flight after spraying). split:
    its split in the dataset, None for an image that is not in WeedsGalore."""
    if split in ('train', 'val'):
        return 'learned'
    return 'evaluated' if split == 'test' and C.tile_date(tile) in SCOPE else 'outside'


def scope_note(kinds):
    """What the results of these tiles are worth, for the page and for the Excel file. kinds: kind() of every tile. The
    error limits were checked on the test tiles of the three flights before spraying, all together (a single flight can
    do worse: 12 of the 52 cells of 25/5 that need spraying are missed)."""
    scope, limit = 'tập kiểm tra của ba đợt bay trước ngày phun, WeedsGalore', F.pct(C.ALPHA, 0)
    n, outside, learned = len(kinds), kinds.count('outside'), kinds.count('learned')
    if not outside and not learned:
        return (f'Mọi ô ảnh thuộc phạm vi đề tài đã đánh giá ({scope}). Hai giới hạn sai {limit} tính chung cho cả ba đợt; '
                'riêng một đợt có thể sai nhiều hơn.')
    notes = []
    if outside:
        notes.append(f'{outside}/{n} ô ảnh nằm ngoài phạm vi đề tài đã đánh giá ({scope}): với các ô ảnh này, mô hình có thể '
                     f'tìm cỏ kém hơn, và hai giới hạn sai {limit} không được bảo đảm. Trước khi dùng thật cho ruộng mới, '
                     'phải gán nhãn một số ô và hiệu chỉnh lại hai ngưỡng.')
    if learned:
        notes.append(f'{learned}/{n} ô ảnh thuộc tập huấn luyện hoặc tập chọn mô hình của WeedsGalore: mô hình đã thấy các ô '
                     'ảnh này nên kết quả ở đó có thể tốt hơn thực tế, không dùng để đánh giá hệ thống.')
    return ' '.join(notes)


def explanation_note():
    """How far the sentences of change() can be trusted: the fast estimate against the model check of the reported SPRAY
    cells (results/weeds_cfcheck)."""
    d = pd.read_csv(C.RESULTS / 'weeds_cfcheck/cfcheck_cells.csv')
    d = d[d['decision'] == C.SPRAY]
    gap = (d['k_not_spray_model'] - d['k_not_spray_estimate']).abs()
    return ('Ghi "mô hình đã chấm lại" khi đã xóa thật các vùng đó khỏi ảnh rồi chạy lại mô hình. Ghi "ước lượng nhanh" thì '
            f'chỉ để tham khảo: ở {len(d)} ô PHUN của tập kiểm tra, số vùng ước lượng trùng với mô hình ở {int((gap == 0).sum())} '
            f'ô, lệch nhiều nhất {int(gap.max())} vùng. Quyết định của ô không phụ thuộc vào cột này.')


def span(tiles):
    """The tiles of a run by the first and the last id (they are in order), which tells one run from another."""
    return f'ô ảnh {tiles[0]}' if len(tiles) == 1 else f'từ ô ảnh {tiles[0]} đến ô ảnh {tiles[-1]}'


def summary(cells, name, finished, kinds):
    """First sheet of the Excel file: what was processed, with which settings, and what came out. (label, text) rows.
    kinds: kind() of every tile."""
    tiles, count = cells['tile'].unique(), cells['decision'].value_counts()

    def cells_of(d):
        n = int(count.get(d, 0))
        return f'{n} ô ({num(n * CELL_CM2 / 1e4, 2)} m²)'

    return [
        ('Đợt bay', name),
        ('Xử lý xong lúc', finished.strftime('%H:%M ngày %d/%m/%Y')),
        ('Ảnh đã xử lý', f'{len(tiles)} ô ảnh 1,5 m × 1,5 m ({num(len(tiles) * TILE_M2, 2)} m²), {span(tiles)}'),
        (C.DECISION_VI[C.DEFER], cells_of(C.DEFER) + f', người ra kiểm tra rồi ghi vào cột "{ANSWER}"'),
        (C.DECISION_VI[C.SPRAY], cells_of(C.SPRAY)),
        (C.DECISION_VI[C.NO_SPRAY], cells_of(C.NO_SPRAY)),
        ('Cách đánh số ô', f'ô vuông 50 cm, số 1–{CELLS_PER_TILE} trong mỗi ô ảnh, từ trái sang phải, trên xuống dưới '
                           '(xem bản đồ của ô ảnh)'),
        ('Khi nào cần phun', f'cỏ che từ {num(TAU * CELL_CM2)} cm² trở lên trong ô ({F.pct(TAU)} diện tích ô)'),
        ('Mô hình tìm cỏ', f'DeepLabv3+ do tác giả WeedsGalore công bố ({PL.MODEL_NAME}), ảnh 5 dải'),
        ('Hai ngưỡng', f'conformal, để bỏ sót không quá {F.pct(C.ALPHA, 0)} số ô cần phun và phun nhầm không quá '
                       f'{F.pct(C.BETA, 0)} số ô không cần phun'),
        ('Phạm vi', scope_note(kinds)),
        ('Đổi gì thì quyết định đổi', explanation_note()),
    ]


def workbook(cells, rows):
    """The Excel file as bytes: the summary (rows: label, text), then one sheet per decision, the cells to check first
    with an empty column for the inspector's answer (a drop-down list). Set up to be printed: landscape, one page wide,
    the header on every page."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    def write(ws, row, col, value):
        c = ws.cell(row, col, value)
        text = isinstance(value, str)
        c.alignment = Alignment(wrap_text=True, vertical='top', horizontal='left' if text else 'center')
        if text:
            c.data_type = 's'  # a tile id starting with '=' stays a text, not a formula
        elif isinstance(value, float):
            c.number_format = '0.0'
        return c

    def page_setup(ws):
        ws.page_setup.orientation, ws.page_setup.paperSize = 'landscape', ws.PAPERSIZE_A4
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToHeight = 0  # as many pages as it takes
        ws.print_options.gridLines = True

    wb = Workbook()
    ws = wb.active
    ws.title = 'Tóm tắt'
    ws.column_dimensions['A'].width, ws.column_dimensions['B'].width = 20, 95
    for i, (label, text) in enumerate(rows, 1):
        write(ws, i, 1, label).font = Font(bold=True)
        write(ws, i, 2, text)
    page_setup(ws)
    for d in (C.DEFER, C.SPRAY, C.NO_SPRAY):
        t = cell_list(cells, d)
        if d == C.DEFER:
            t[ANSWER] = None
        ws = wb.create_sheet(C.DECISION_VI[d])
        for j, (name, width) in enumerate(zip(t.columns, (20, 8, 13, 15, 13, 78, 22)), 1):
            c = write(ws, 1, j, name)
            c.font, c.fill = Font(bold=True, color='FFFFFF'), PatternFill('solid', fgColor=C.DECISION_COLOR[d][1:])
            ws.column_dimensions[c.column_letter].width = width
        for i, r in enumerate(t.itertuples(index=False), 2):
            for j, v in enumerate(r, 1):
                write(ws, i, j, v.item() if isinstance(v, np.generic) else v)
        if d == C.DEFER and len(t):
            spray, no_spray = C.DECISION_VI[C.SPRAY], C.DECISION_VI[C.NO_SPRAY]
            answer = DataValidation(type='list', formula1=f'"{spray},{no_spray}"', allow_blank=True, showErrorMessage=True,
                                    errorTitle='Chưa ghi được', error=f'Chọn {spray} hoặc {no_spray} trong danh sách.')
            ws.add_data_validation(answer)
            answer.add(f'G2:G{len(t) + 1}')
        ws.freeze_panes = 'A2'
        ws.print_title_rows = '1:1'
        page_setup(ws)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def maps_zip(maps):
    """{tile id: JPEG bytes} as one zip with a file per tile."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        for tile, data in maps.items():
            zf.writestr(f'{tile}.jpg', data)
    return buf.getvalue()


def against_saved(cells):
    """The decisions of evaluated test cells next to the reported decisions and the labels, both in
    results/weeds_xai/decisions.csv. Counts; 'cells' is 0 when none of these cells was evaluated. Only pass cells of
    tiles whose bands are exactly a test tile of the dataset."""
    saved = pd.read_csv(C.RESULTS / 'weeds_xai/decisions.csv')[['tile', 'cell', 'decision', 'w']]
    m = cells.merge(saved, on=['tile', 'cell'], suffixes=('', '_reported'))
    d, need = m['decision'].to_numpy(), C.needs_spray(m['w'], TAU)
    return {'cells': len(m), 'same': int((d == m['decision_reported'].to_numpy()).sum()),
            'need': int(need.sum()), 'missed': int(((d == C.NO_SPRAY) & need).sum()),
            'no_need': int((~need).sum()), 'false_spray': int(((d == C.SPRAY) & ~need).sum())}
