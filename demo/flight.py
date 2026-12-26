"""Process a whole flight on this machine: the tiles of a flight in, one decision per 0.5 m cell out, with the two files
the operator takes to the field: an Excel list of the cells (to check by a person, to spray, not to spray) and the
decision map of every tile. Every decision is kept in the database (demo/store.py); once people have decided the cells
the system left open, the final spray map is made from it. No Streamlit here, so tests can import it.

Every tile goes through the functions of the single-tile page (demo/pipeline.py), so both pages decide alike. The label
of a tile never reaches its own processing: its thresholds are calibrated on the labels of other tiles (PL.thresholds),
and against_saved compares with its label afterwards. Tiles carry no coordinates: a cell is named by its tile id and its
number in the tile (left to right, top to bottom).
"""
import io
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import core as C
import figures as F
import pipeline as PL
import store as ST

CF = C.CF
CELL, TAU = PL.CELL, PL.TAU
CELL_CM2 = C.cell_cm2(CELL)
CELLS_PER_TILE = (C.TILE // CELL) ** 2
TILE_M2 = (C.TILE * C.GSD_CM / 100) ** 2
PROCEDURE = C.ROOT_DIR / 'docs/QUY_TRINH_VAN_HANH.md'
ANSWER = 'Người kiểm tra ghi (PHUN / KHÔNG PHUN)'  # the column the inspector fills in
SCOPE = C.SCOPES[C.PRIMARY['scope']]  # the flights before spraying, on which the decisions were evaluated
CHECK_SPRAY_K = 2  # SPRAY cells that so few removed patches would change, by the estimate, are rescored by the model too
TEST_CELLS = 'ô ảnh kiểm tra của WeedsGalore, ba đợt bay trước ngày phun'  # what the project's thresholds come from
PROJECT = {'tau': TAU, 'alpha': C.ALPHA, 'beta': C.BETA}  # the settings of the report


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


def seconds_per_spray_check(timing):
    """Seconds to check one SPRAY cell of up to CHECK_SPRAY_K patches, worked out, not timed: the images such cells of
    the test tiles need (results/<PL.CHECK_RUN>) times the seconds per image of the timed DEFER cells. timing: 'cpu' or
    'colab', a file of results/weeds_timing."""
    d = pd.read_csv(C.RESULTS / PL.CHECK_RUN / 'cfcheck_cells.csv')
    d = d[(d['decision'] == C.SPRAY) & (d['k_not_spray_estimate'] <= CHECK_SPRAY_K)]
    last = d[['k_not_spray_estimate', 'k_no_spray_estimate', 'k_no_spray_model']].max(axis=1)
    images = 1 + np.ceil(last / PL.CHECK_BATCH) * PL.CHECK_BATCH  # the map, then whole batches (PL.model_check)
    t = C.read_json(C.RESULTS / f'weeds_timing/{timing}.json')['check']
    t = t['cells'] if timing == 'cpu' else t['tiles']  # what was timed: single cells, or the DEFER cells of a tile
    return float(images.mean()) * sum(c['seconds'] for c in t) / sum(c['passes'] for c in t)


# ---------------------------------------------------------------- the settings behind the decisions

def with_source(thr, tile, fold_of):
    """The project's thresholds for a tile (PL.thresholds) with their settings and the data they were calibrated on,
    ready for store.add_thresholds."""
    part = f' ở phần vị trí {2 - fold_of[tile]}' if thr['how'] == 'crossfit' else ''  # the part the tile is not in
    return thr | PROJECT | {'calibration': f'{thr["locations"]} {TEST_CELLS}{part}'}


def is_project(t):
    """Whether a row of store.threshold_sets (or store.job_cells) is the project's setting, the one the report evaluates,
    and not one a technician calibrated."""
    return (t['model'] == PL.MODEL_NAME and TEST_CELLS in t['calibration']
            and all(np.isclose(t[k], v, rtol=0, atol=1e-12) for k, v in PROJECT.items()))


# ---------------------------------------------------------------- processing

def cells_to_check(cells):
    """The cells whose explanation the model checks: DEFER, and SPRAY that the estimate ends with CHECK_SPRAY_K patches or
    fewer. None when the thresholds allow no NO_SPRAY at all (lam_lo <= 0): the check removes patches until the model
    gives NO_SPRAY, so it would go through all of them for nothing."""
    near = (cells['decision'] == C.SPRAY) & (cells['k_not_spray'] <= CHECK_SPRAY_K)
    return cells.index[((cells['decision'] == C.DEFER) | near) & (cells['lam_lo'] > 0)]


def run_tile(model, x, tile, thr, check=True):
    """Decide and explain the cells of one tile from its bands alone: one row per cell, in the columns of
    src.weeds.counterfactual.counterfactual_table (decision, predicted weed area, what would change the decision and
    the patches to remove, by the fast estimate). With check, the model rescores the cells_to_check with their patches
    removed (PL.model_check) and its answer replaces the estimate ('checked'): the inspector is sent to the patches
    the model itself reacts to."""
    probs, _ = PL.segment(model, x)
    cells = PL.explain_estimate(probs[1], probs[2], PL.decide_tile(probs[1], probs[2], None, tile, thr))
    cells['checked'] = False
    if check:
        for i in cells_to_check(cells):
            steps, res, _, _ = PL.model_check(model, x, probs, cells.loc[i])
            goal = 'not_spray' if cells.at[i, 'decision'] == C.SPRAY else 'no_spray'
            k = res[f'k_{goal}_model']
            cells.at[i, f'k_{goal}'] = k
            cells.at[i, f'removed_cm2_{goal}'] = CF.removed_cm2(steps, int(k)) if np.isfinite(k) else np.nan
            if np.isfinite(k):  # else no removal is enough: the patches of the estimate stay the ones to look at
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
    """What would change the decision of a cell, in one sentence (the wording of the single-tile page). The weed to add is
    also given as a square, which is easier to picture than an area."""
    tag = 'mô hình đã chấm lại' if r['checked'] else 'ước lượng nhanh'
    more = r['add_to_spray_cm2']
    add = (f'thêm khoảng {num(more)} cm² cỏ (một hình vuông cạnh {num(max(more, 0) ** 0.5)} cm) thì PHUN'
           if np.isfinite(more) else 'thêm bao nhiêu cỏ cũng không thành PHUN, vì chưa có ngưỡng phun')
    if r['decision'] == C.NO_SPRAY:
        return f'T{add[1:]}.'
    k, area, outcome = ((r['k_not_spray'], r['removed_cm2_not_spray'], 'hết PHUN') if r['decision'] == C.SPRAY else
                        (r['k_no_spray'], r['removed_cm2_no_spray'], 'KHÔNG PHUN'))
    if np.isfinite(k):  # the map numbers the patches of DEFER cells only; an estimate for SPRAY can be far off
        what = (f'{"" if r["checked"] else "khoảng "}{int(k)} vùng 5 cm nhiều cỏ nhất' if r['decision'] == C.SPRAY else
                f'{CF.patch_words(int(k))} trên bản đồ')
        text = f'Bỏ {what} ({num(area)} cm²) thì {outcome} ({tag})'
    else:
        text = f'Bỏ hết các vùng của ô vẫn chưa {outcome} ({tag})'
    return f'{text}; {add}.' if r['decision'] == C.DEFER else f'{text}.'


def cell_list(cells, decision):
    """The cells with one decision, with the columns the operator reads. Areas are whole pixels of 1/16 cm^2, so four
    decimals keep them exact. A threshold the calibration data were too few for is left empty."""
    t = cells[cells['decision'] == decision]
    thr = np.array([CF.thresholds_cm2(r) for _, r in t.iterrows()], dtype=float).reshape(-1, 2)
    thr[~np.isfinite(thr)] = np.nan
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


def own_note(t):
    """As scope_note, for thresholds a technician calibrated (a row of store.threshold_sets or store.job_cells)."""
    return (f'Hai ngưỡng do kỹ thuật viên hiệu chỉnh với mô hình {t["model"]} (phiên bản {t["version"]}) trên '
            f'{t["calibration"]}: {t["n_need"]} ô cần phun, {t["n_no_need"]} ô không cần phun. Đề tài chưa đánh giá thiết lập '
            'này; hai giới hạn sai chỉ đáng tin khi ruộng đang xử lý giống dữ liệu hiệu chỉnh.')


def explanation_note():
    """How far the sentences of change() can be trusted: the fast estimate against the model check of the reported SPRAY
    cells (results/<PL.CHECK_RUN>)."""
    d = pd.read_csv(C.RESULTS / PL.CHECK_RUN / 'cfcheck_cells.csv')
    d = d[d['decision'] == C.SPRAY]
    gap = (d['k_not_spray_model'] - d['k_not_spray_estimate']).abs()
    return ('Ghi "mô hình đã chấm lại" khi đã xóa thật các vùng đó khỏi ảnh rồi chạy lại mô hình. Ghi "ước lượng nhanh" thì '
            f'chỉ để tham khảo: ở {len(d)} ô PHUN của tập kiểm tra, số vùng ước lượng trùng với mô hình ở {int((gap == 0).sum())} '
            f'ô, lệch nhiều nhất {int(gap.max())} vùng. Quyết định của ô không phụ thuộc vào cột này.')


def span(tiles):
    """The tiles of a run by the first and the last id (they are in order), which tells one run from another."""
    return f'ô ảnh {tiles[0]}' if len(tiles) == 1 else f'từ ô ảnh {tiles[0]} đến ô ảnh {tiles[-1]}'


def when(t):
    """A time of the database (ISO text) or a datetime, for people."""
    return (datetime.fromisoformat(t) if isinstance(t, str) else t).strftime('%H:%M ngày %d/%m/%Y')


def flight_name(field, flown_on):
    return field + (f', bay ngày {C.date_vi(flown_on)}' if flown_on else '')


def cells_and_area(decisions, d):
    n = int((np.asarray(decisions) == d).sum())
    return f'{n} ô ({num(n * CELL_CM2 / 1e4, 2)} m²)'


def spray_from(tau):
    """When a cell needs spraying, in words."""
    return ('có cỏ là cần phun' if tau == C.ANY_WEED else
            f'cỏ che từ {num(tau * CELL_CM2)} cm² trở lên trong ô ({100 * tau:g}% diện tích ô)'.replace('.', ','))


def settings_rows(name, started, tiles, kinds, own):
    """What was processed and with which settings: (label, text) rows at the head and at the foot of a first sheet.
    kinds: kind() of every tile; own: the thresholds a technician calibrated (own_note), None for the project's."""
    t = own if own is not None else PROJECT
    model = (f'DeepLabv3+ do tác giả WeedsGalore công bố ({PL.MODEL_NAME}), ảnh 5 dải' if own is None else
             f'{own["model"]} (phiên bản {own["version"]}), ảnh 5 dải')
    return ([('Đợt bay', name),
             ('Bắt đầu xử lý lúc', when(started)),
             ('Ảnh đã xử lý', f'{len(tiles)} ô ảnh 1,5 m × 1,5 m ({num(len(tiles) * TILE_M2, 2)} m²), {span(tiles)}')],
            [('Cách đánh số ô', f'ô vuông 50 cm, số 1–{CELLS_PER_TILE} trong mỗi ô ảnh, từ trái sang phải, trên xuống dưới '
                                '(xem bản đồ của ô ảnh)'),
             ('Khi nào cần phun', spray_from(t['tau'])),
             ('Mô hình tìm cỏ', model),
             ('Hai ngưỡng', f'conformal, để bỏ sót không quá {F.pct(t["alpha"], 0)} số ô cần phun và phun nhầm không quá '
                            f'{F.pct(t["beta"], 0)} số ô không cần phun'),
             ('Phạm vi', scope_note(kinds) if own is None else own_note(own))])


def summary(cells, name, started, kinds, own=None):
    """First sheet of the list of cells: settings_rows and what came out."""
    head, foot = settings_rows(name, started, cells['tile'].unique(), kinds, own)
    d = cells['decision']
    return head + [
        (C.DECISION_VI[C.DEFER], cells_and_area(d, C.DEFER) + f', người ra kiểm tra rồi ghi vào cột "{ANSWER}"'),
        (C.DECISION_VI[C.SPRAY], cells_and_area(d, C.SPRAY)),
        (C.DECISION_VI[C.NO_SPRAY], cells_and_area(d, C.NO_SPRAY)),
    ] + foot + [('Đổi gì thì quyết định đổi', explanation_note())]


def _excel(rows, sheets):
    """An Excel file as bytes: a first sheet of (label, text) rows, then sheets of (title, header colour, column widths,
    table, whether its last column takes the inspector's answer from a drop-down list). Set up to be printed: landscape,
    one page wide, the header on every page."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    def write(ws, row, col, value):
        value = value.item() if isinstance(value, np.generic) else value
        c = ws.cell(row, col, None if isinstance(value, float) and np.isnan(value) else value)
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
    for title, colour, widths, t, asks in sheets:
        ws = wb.create_sheet(title)
        for j, (name, width) in enumerate(zip(t.columns, widths), 1):
            c = write(ws, 1, j, name)
            c.font, c.fill = Font(bold=True, color='FFFFFF'), PatternFill('solid', fgColor=colour[1:])
            ws.column_dimensions[c.column_letter].width = width
        for i, r in enumerate(t.itertuples(index=False), 2):
            for j, v in enumerate(r, 1):
                write(ws, i, j, v)
        if asks and len(t):
            spray, no_spray = C.DECISION_VI[C.SPRAY], C.DECISION_VI[C.NO_SPRAY]
            answer = DataValidation(type='list', formula1=f'"{spray},{no_spray}"', allow_blank=True, showErrorMessage=True,
                                    errorTitle='Chưa ghi được', error=f'Chọn {spray} hoặc {no_spray} trong danh sách.')
            ws.add_data_validation(answer)
            column = ws.cell(1, len(t.columns)).column_letter
            answer.add(f'{column}2:{column}{len(t) + 1}')
        ws.freeze_panes = 'A2'
        ws.print_title_rows = '1:1'
        page_setup(ws)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def workbook(cells, rows):
    """The list of cells to take to the field: the summary (rows: label, text), then one sheet per decision, the cells to
    check first with an empty column for the inspector's answer."""
    sheets = []
    for d in (C.DEFER, C.SPRAY, C.NO_SPRAY):
        t = cell_list(cells, d)
        if d == C.DEFER:
            t[ANSWER] = None
        sheets.append((C.DECISION_VI[d], C.DECISION_COLOR[d], (20, 8, 13, 15, 13, 78, 22), t, d == C.DEFER))
    return _excel(rows, sheets)


# ---------------------------------------------------------------- the final spray map, from the database

def final_cells(cells):
    """The cells of a job (store.job_cells) with the decision in force as 'decision' and the system's as 'system'. Refused
    while a cell is still DEFER: the map would leave the operator without an answer there."""
    still = int((cells['final'] == C.DEFER).sum())
    if still:
        raise ValueError(f'Còn {still} ô {C.DECISION_VI[C.DEFER]} chưa có người quyết định, nên chưa lập được bản đồ phun cuối '
                         'cùng.')
    return cells.assign(system=cells['decision'], decision=cells['final'])


def own_thresholds(cells):
    """The technician's thresholds behind the cells of a job, None when they are the project's."""
    t = cells.iloc[0]
    return None if is_project(t) else t


def job_kinds(cells, ids):
    """kind() of every tile of a job. ids: the tiles of each split of the dataset."""
    split = {t: s for s, tiles in ids.items() for t in tiles}
    first = cells.drop_duplicates('tile')
    return [kind(t, split.get(t) if f.startswith(f'{ST.DATASET}:') else None)
            for t, f in zip(first['tile'], first['bands_file'])]


def stored_bands(bands_file):
    """The uint16 bands of a tile of the database (store.save_tile)."""
    source, _, tile = bands_file.partition(':')
    if source == ST.DATASET:
        return C.read_bands(tile)[0]
    return PL.read_band_files([(bands_file, (ST.FOLDER / bands_file).read_bytes())])[0]


def _who(cells):
    return [f'{r["by"]} ({ST.ROLE_VI[r["role"]].lower()})' if isinstance(r['by'], str) else 'Hệ thống'
            for _, r in cells.iterrows()]


def log_list(log):
    """The log of a job (store.job_log) for people."""
    return pd.DataFrame({
        'Lúc': [when(t) for t in log['checked_at']], 'Ô ảnh': log['tile'].to_numpy(), 'Ô số': log['cell'].to_numpy() + 1,
        'Hệ thống': [C.DECISION_VI[d] for d in log['decision']], 'Người ghi': [C.DECISION_VI[d] for d in log['result']],
        'Ai ghi': _who(log), 'Ghi chú': log['note'].to_numpy()})


def final_workbook(cells, log, name, started, kinds, own=None):
    """The final spray map as an Excel file: a summary, the cells to spray, the cells not to spray, and the log of what
    people decided. cells: final_cells."""
    head, foot = settings_rows(name, started, cells['tile'].unique(), kinds, own)
    d, system, people = cells['decision'], cells['system'], cells['by'].notna()
    asked, changed = system == C.DEFER, people & (system != C.DEFER) & (d != system)
    rows = head + [
        (C.DECISION_VI[C.SPRAY], cells_and_area(d, C.SPRAY)),
        (C.DECISION_VI[C.NO_SPRAY], cells_and_area(d, C.NO_SPRAY)),
        ('Người quyết định', f'{int(asked.sum())} ô hệ thống để CHƯA CHẮC; {int(changed.sum())} ô khác được người vận hành đổi '
                             'quyết định (xem sheet "Nhật ký")'),
    ] + foot
    sheets = []
    for k in (C.SPRAY, C.NO_SPRAY):
        t = cells[d == k]
        sheets.append((C.DECISION_VI[k], C.DECISION_COLOR[k], (28, 8, 16, 40, 13), pd.DataFrame({
            'Ô ảnh': t['tile'].to_numpy(), 'Ô số': t['cell'].to_numpy() + 1,
            'Hệ thống': [C.DECISION_VI[v] for v in t['system']], 'Ai quyết định': _who(t),
            'Cỏ dự đoán (cm²)': t['weed_cm2'].to_numpy().round(4)}), False))
    sheets.append(('Nhật ký', F.INK2, (20, 28, 8, 16, 16, 40, 40), log_list(log), False))
    return _excel(rows, sheets)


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
