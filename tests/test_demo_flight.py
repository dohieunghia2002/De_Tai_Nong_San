"""The flight page of the demo (demo/flight.py): reading the files of a flight, the decisions and explanations of its
tiles, the two files for the operator, and the page itself. Upload tests use synthetic images (they test the reader, not
results); the rest uses the saved probability maps in place of the model, so it is quick. The page is driven with the
real model on CPU (about two minutes) only with WEEDS_SLOW_TESTS=1."""
import importlib.util
import io
import os
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('streamlit')
pytest.importorskip('torch')
openpyxl = pytest.importorskip('openpyxl')
from PIL import Image  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / 'demo'))
import core as C  # noqa: E402
import figures as F  # noqa: E402
import flight as FL  # noqa: E402
import pipeline as PL  # noqa: E402
import store as ST  # noqa: E402

HAVE_RESULTS = C.ZIP.exists() and C.MAIN_MODEL in C.available_models()
needs_results = pytest.mark.skipif(not HAVE_RESULTS, reason='dataset zip or saved probability maps not found')
needs_model = pytest.mark.skipif(not (HAVE_RESULTS and PL.CKPT.exists()), reason=f'checkpoint not found: {PL.CKPT}')


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    """No test writes into the real database."""
    monkeypatch.setattr(ST, 'FOLDER', tmp_path / 'he_thong')


# ---------------------------------------------------------------- reading a flight

def png(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format='PNG')
    return buf.getvalue()


def band_files(tile, shape=(600, 600), dtype=np.uint16, bands=C.BANDS, seed=0):
    rng = np.random.default_rng(seed)
    return [(f'{tile}_{b}.png', png(rng.integers(0, 60000, shape).astype(dtype))) for b in bands]


def zipped(files, folder=''):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        for name, data in files:
            zf.writestr(folder + name, data)
    return buf.getvalue()


def test_read_flight_groups_loose_files_and_zips_by_tile():
    a, b = band_files('ruong_0002', seed=1), band_files('ruong_0001', seed=2)
    extra = [('ruong_0001.png', png(np.zeros((600, 600), np.uint8))), ('__MACOSX/._ruong_0001_R.png', b'x')]
    files = a[::-1] + [('bay.zip', zipped(b + extra, 'anh/')), ('xem_truoc.png', png(np.zeros((5, 5), np.uint8)))]
    groups, left_out = FL.read_flight(files)
    assert list(groups) == ['ruong_0001', 'ruong_0002']  # in the order of the ids, not of the upload
    for tile, want in (('ruong_0001', b), ('ruong_0002', a)):
        x, got = PL.read_band_files(groups[tile])
        assert got == tile and np.array_equal(x, PL.read_band_files(want)[0])
    # nothing is dropped silently: files not named like a band are reported (macOS metadata aside)
    assert sorted(left_out) == ['anh/ruong_0001.png', 'xem_truoc.png']


def test_read_flight_refuses_the_flight_and_names_every_problem():
    files = (band_files('tot') + band_files('thieu', bands=C.BANDS[:4]) + band_files('tam_bit', dtype=np.uint8)
             + band_files('to', shape=(700, 650)) + [('hong.zip', b'not a zip')])
    with pytest.raises(ValueError) as e:
        FL.read_flight(files)
    lines = str(e.value).split('\n')
    assert len(lines) == 4
    for tile, message in (('thieu', 'thiếu dải: RE'), ('tam_bit', '16 bit'), ('to', '650 × 700'), ('hong.zip', 'zip')):
        assert any(tile in line and message in line for line in lines), (tile, lines)
    assert not any('Ô ảnh tot' in line for line in lines)
    # the same file name in two folders of a zip is two images of one tile: refused, not mixed
    twice = io.BytesIO()
    with zipfile.ZipFile(twice, 'w') as zf:
        for folder, seed in (('25_5', 1), ('30_5', 2)):
            for name, data in band_files('0001', seed=seed):
                zf.writestr(f'{folder}/{name}', data)
    with pytest.raises(ValueError, match='Ô ảnh 0001.*hai lần'):
        FL.read_flight([('bay.zip', twice.getvalue())])
    for nothing in ([('anh.png', png(np.zeros((5, 5), np.uint8)))], [('_R.png', b'x')]):
        with pytest.raises(ValueError, match='Không có file nào'):
            FL.read_flight(nothing)
    # a band in another format: the message names the file that was left out, not only the band that is missing
    with pytest.raises(ValueError) as e:
        FL.read_flight([('bay.zip', zipped(band_files('o')[:4] + [('o_RE.tif', b'x')]))])
    assert str(e.value) == 'Bỏ qua 1 file vì tên không theo mẫu: `o_RE.tif`.\nÔ ảnh o: Còn thiếu dải: RE.'


# ---------------------------------------------------------------- decisions, with the saved maps as the model

@pytest.fixture(scope='module')
def saved_maps():
    ids = C.dataset_ids()
    tiles, p_crop, p_weed = C.load_probs(C.MAIN_MODEL, 'test')
    test_cells = C.cell_table(tiles, C.to_3class(C.read_masks(tiles)), p_crop, p_weed, PL.CELL)
    reported = pd.read_csv(C.RESULTS / 'weeds_xai/decisions.csv')
    return {'ids': ids, 'row': {t: i for i, t in enumerate(tiles)}, 'p_crop': p_crop, 'p_weed': p_weed,
            'test_cells': test_cells, 'fold_of': C.locations(ids['test'])[1], 'reported': reported}


def run_saved(m, tiles, monkeypatch, check=False):
    """run_tile on tiles of the test split, with the Colab map of the tile standing in for the model's output."""
    def segment(model, tile):  # run_tile passes its x on: here the tile id
        c, w = (m[k][m['row'][tile]].astype(np.float32) for k in ('p_crop', 'p_weed'))
        return np.stack([1 - c - w, c, w]), 0.0

    monkeypatch.setattr(PL, 'segment', segment)
    return pd.concat([FL.run_tile(None, t, t, PL.thresholds(t, 'test', m['test_cells'], m['fold_of']), check)
                      for t in tiles], ignore_index=True)


@needs_results
def test_the_three_flights_give_the_reported_decisions(saved_maps, monkeypatch):
    rep = saved_maps['reported']
    cells = run_saved(saved_maps, rep['tile'].unique(), monkeypatch)
    m = cells.merge(rep, on=['tile', 'cell'], suffixes=('', '_rep'))
    assert len(cells) == len(m) == len(rep) == 216
    assert (m['decision'] == m['decision_rep']).all() and np.allclose(m['s'], m['s_rep'])
    assert np.allclose(m['lam_lo'], m['lam_lo_rep']) and np.allclose(m['lam_hi'], m['lam_hi_rep'])
    r = FL.against_saved(cells)
    metrics = C.saved_metrics(C.MAIN_MODEL)
    metrics = metrics[(metrics['cell_size'] == PL.CELL) & np.isclose(metrics['tau'], PL.TAU)
                      & (metrics['scope'] == C.PRIMARY['scope']) & (metrics['policy'] == 'conformal_3way')
                      & (metrics['calibration'] == C.PRIMARY['calibration'])].iloc[0]
    assert r['same'] == r['cells'] == 216
    assert np.isclose(r['missed'] / r['need'], metrics['missed_need_rate'])
    assert np.isclose(r['false_spray'] / r['no_need'], metrics['false_spray_rate'])
    changed = cells.copy()
    changed.loc[changed.index[:3], 'decision'] = (changed['decision'][:3] + 1) % 3
    assert FL.against_saved(changed)['same'] == 213
    assert FL.against_saved(cells.assign(tile='ruong_khac'))['cells'] == 0


@needs_results
def test_the_model_check_replaces_the_estimate_near_the_thresholds(saved_maps, monkeypatch):
    """DEFER cells, and SPRAY cells that the estimate ends with one or two patches."""
    rep = saved_maps['reported']
    tiles = rep.loc[rep['decision'] == C.DEFER, 'tile'].unique()[:2]
    plain = run_saved(saved_maps, tiles, monkeypatch)
    asked = []

    def model_check(model, x, probs, row):
        """The first DEFER cell changes after 3 patches, the others never do; SPRAY cells end after 2."""
        k = 3.0 if row['decision'] == C.DEFER and C.DEFER not in [d for _, _, d in asked] else np.nan
        asked.append((x, int(row['cell']), int(row['decision'])))
        steps = pd.DataFrame({'k': range(5), 's_estimate': np.linspace(0.0016, 0, 5)})
        return steps, {'k_no_spray_model': k, 'k_not_spray_model': 2.0, 'patches': '7 8 9 10 11'}, 5, 0.0

    monkeypatch.setattr(PL, 'model_check', model_check)
    cells = run_saved(saved_maps, tiles, monkeypatch, check=True)
    defer = cells[cells['decision'] == C.DEFER]
    near = (plain['decision'] == C.SPRAY) & (plain['k_not_spray'] <= 2)
    chosen = cells[(plain['decision'] == C.DEFER) | near]
    assert asked == list(zip(chosen['tile'], chosen['cell'], chosen['decision'])) and len(defer) >= 2 and near.any()
    assert (cells['checked'] == cells.index.isin(chosen.index)).all() and not plain['checked'].any()
    first, second = defer.iloc[0], defer.iloc[1]
    assert first['k_no_spray'] == 3 and first['patches'] == '7 8 9'
    assert np.isclose(first['removed_cm2_no_spray'], 0.0012 * FL.CELL_CM2)
    assert np.isnan(second['k_no_spray']) and np.isnan(second['removed_cm2_no_spray'])
    assert second['patches'] == plain.loc[second.name, 'patches'] != ''  # the places to look at stay
    assert 'Bỏ 3 vùng số 1–3 trên bản đồ (3,0 cm²) thì KHÔNG PHUN (mô hình đã chấm lại); thêm' in FL.change(first)
    assert 'Bỏ hết các vùng của ô vẫn chưa KHÔNG PHUN (mô hình đã chấm lại); thêm' in FL.change(second)
    spray = cells[near].iloc[0]
    assert spray['k_not_spray'] == 2 and spray['patches'] == '7 8'
    assert FL.change(spray) == 'Bỏ 2 vùng 5 cm nhiều cỏ nhất (2,0 cm²) thì hết PHUN (mô hình đã chấm lại).'
    same = ~cells.index.isin(chosen.index)
    pd.testing.assert_frame_equal(cells[same], plain[same])  # the other cells are untouched
    # with lam_lo <= 0 no cell can become NO_SPRAY and the check would remove every patch: none is run
    for lam_lo in (0.0, -np.inf):
        assert not len(FL.cells_to_check(plain.assign(lam_lo=lam_lo)))


def test_change_says_what_the_row_holds():
    row = {'checked': False, 'add_to_spray_cm2': 0.25, 'k_not_spray': 12.0, 'removed_cm2_not_spray': 1045.25,
           'k_no_spray': 1.0, 'removed_cm2_no_spray': 0.8125}
    assert FL.change({**row, 'decision': C.NO_SPRAY}) == ('Thêm khoảng 0,3 cm² cỏ (một hình vuông cạnh 0,5 cm) thì '
                                                          'PHUN.')
    assert FL.change({**row, 'decision': C.SPRAY}) == ('Bỏ khoảng 12 vùng 5 cm nhiều cỏ nhất (1 045,3 cm²) thì hết PHUN '
                                                       '(ước lượng nhanh).')
    assert FL.change({**row, 'decision': C.DEFER}) == ('Bỏ vùng số 1 trên bản đồ (0,8 cm²) thì KHÔNG PHUN (ước lượng '
                                                       'nhanh); thêm khoảng 0,3 cm² cỏ (một hình vuông cạnh 0,5 cm) '
                                                       'thì PHUN.')
    checked = {**row, 'checked': True, 'k_not_spray': 2.0, 'removed_cm2_not_spray': 3.0}
    assert FL.change({**checked, 'decision': C.SPRAY}) == ('Bỏ 2 vùng 5 cm nhiều cỏ nhất (3,0 cm²) thì hết PHUN (mô hình đã '
                                                           'chấm lại).')
    # thresholds calibrated on too few cells: no weed at all makes the cell SPRAY
    for none in (np.inf, np.nan):
        assert FL.change({**row, 'decision': C.NO_SPRAY, 'add_to_spray_cm2': none}) == (
            'Thêm bao nhiêu cỏ cũng không thành PHUN, vì chưa có ngưỡng phun.')


# ---------------------------------------------------------------- the files for the operator

def test_the_scope_note_says_what_the_results_are_worth():
    for tile, split, want in (('2023-05-25_0001', 'test', 'evaluated'), ('2023-06-15_0001', 'test', 'outside'),
                              ('2023-05-25_0001', 'train', 'learned'), ('2023-06-15_0001', 'val', 'learned'),
                              ('2023-05-25_0001', None, 'outside'), ('ruong_A_01', None, 'outside')):
        assert FL.kind(tile, split) == want, (tile, split)
    inside, new, learned = 'Mọi ô ảnh thuộc phạm vi', 'nằm ngoài phạm vi', 'đã thấy các ô ảnh này'
    for kinds, notes in ((['evaluated'] * 8, {inside}), (['outside'], {new}), (['evaluated', 'learned'], {learned}),
                         (['learned', 'evaluated', 'outside', 'learned'], {new, learned})):
        note = FL.scope_note(kinds)
        assert {s for s in (inside, new, learned) if s in note} == notes, (kinds, note)
        assert ('không được bảo đảm' in note) == ('outside' in kinds)
    assert note.startswith('1/4 ô ảnh nằm ngoài') and '2/4 ô ảnh thuộc tập huấn luyện' in note
    assert 'tính chung cho cả ba đợt' in FL.scope_note(['evaluated'])


def sheet(wb, name):
    rows = list(wb[name].iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])


@needs_results
def test_the_excel_file_lists_every_cell_once(saved_maps, monkeypatch):
    tiles = [t for t in saved_maps['reported']['tile'].unique() if t.startswith('2023-05-25')]
    cells = run_saved(saved_maps, tiles, monkeypatch)
    cells.loc[cells['tile'] == tiles[0], 'tile'] = '=1+1'  # a file name is never read as a formula
    rows = FL.summary(cells, 'đợt thử', datetime(2026, 12, 13, 9, 5), ['evaluated'] * 8)
    wb = openpyxl.load_workbook(io.BytesIO(FL.workbook(cells, rows)))
    assert wb.sheetnames == ['Tóm tắt', 'CHƯA CHẮC', 'PHUN', 'KHÔNG PHUN']
    seen = []
    for d in (C.DEFER, C.SPRAY, C.NO_SPRAY):
        t, want = sheet(wb, C.DECISION_VI[d]), cells[cells['decision'] == d].reset_index(drop=True)
        assert len(t) == len(want) > 0
        assert t['Ô ảnh'].tolist() == want['tile'].tolist() and (t['Ô số'] == want['cell'] + 1).all()
        assert np.allclose(t['Cỏ dự đoán (cm²)'].astype(float), want['s'] * 2500, atol=1e-9)
        lo, hi = np.minimum(want['lam_lo'], want['lam_hi']), np.maximum(want['lam_lo'], want['lam_hi'])
        assert np.allclose(t['Ngưỡng không phun (cm²)'], lo * 2500) and np.allclose(t['Ngưỡng phun (cm²)'], hi * 2500)
        # the decision can be read off the numbers of the row
        weed = t['Cỏ dự đoán (cm²)']
        read = np.where(weed >= t['Ngưỡng phun (cm²)'], C.SPRAY,
                        np.where(weed <= t['Ngưỡng không phun (cm²)'], C.NO_SPRAY, C.DEFER))
        assert (read == d).all()
        assert (FL.ANSWER in t) == (d == C.DEFER)
        seen += list(zip(t['Ô ảnh'], t['Ô số']))
    assert len(seen) == len(set(seen)) == len(cells) == 72
    ws = wb['CHƯA CHẮC']
    assert all(c.data_type != 'f' for s in wb for r in s.iter_rows() for c in r)
    assert sheet(wb, 'CHƯA CHẮC')[FL.ANSWER].isna().all()
    answer = ws.data_validations.dataValidation[0]
    assert answer.formula1 == '"PHUN,KHÔNG PHUN"' and str(answer.sqref) == f'G2:G{ws.max_row}'
    assert answer.showErrorMessage and 'PHUN hoặc KHÔNG PHUN' in answer.error  # other text is refused
    assert ws.cell(1, 7).value == FL.ANSWER
    for s in wb:  # printed on lying A4 sheets, one page wide, with the header on every page
        assert s.page_setup.orientation == 'landscape' and int(s.page_setup.paperSize) == 9
        assert s.sheet_properties.pageSetUpPr.fitToPage and s.page_setup.fitToHeight == 0
        assert s.print_title_rows == (None if s.title == 'Tóm tắt' else '$1:$1')
    text = dict(wb['Tóm tắt'].iter_rows(values_only=True))
    n = cells['decision'].value_counts()
    for d in (C.DEFER, C.SPRAY, C.NO_SPRAY):
        assert text[C.DECISION_VI[d]].startswith(f'{n[d]} ô ({FL.num(n[d] * 0.25, 2)} m²)')
    assert text['Đợt bay'] == 'đợt thử' and text['Bắt đầu xử lý lúc'] == '09:05 ngày 13/12/2026'
    assert text['Ảnh đã xử lý'] == f'8 ô ảnh 1,5 m × 1,5 m (18,00 m²), từ ô ảnh =1+1 đến ô ảnh {tiles[-1]}'
    assert '2,5 cm²' in text['Khi nào cần phun'] and text['Phạm vi'] == FL.scope_note(['evaluated'] * 8)
    # how rough the sentences of the SPRAY sheet are: the fast estimate against the model check on Colab
    checked = pd.read_csv(C.RESULTS / PL.CHECK_RUN / 'cfcheck_cells.csv').query(f'decision == {C.SPRAY}')
    off = (checked['k_not_spray_model'] - checked['k_not_spray_estimate']).abs()
    assert (f'ở {len(checked)} ô PHUN của tập kiểm tra, số vùng ước lượng trùng với mô hình ở {(off == 0).sum()} ô, lệch nhiều '
            f'nhất {off.max():.0f} vùng') in text['Đổi gì thì quyết định đổi']


def test_the_excel_file_of_a_flight_without_cells_to_check():
    cells = pd.DataFrame([{'tile': 'a', 'cell': k, 'decision': C.SPRAY, 'weed_cm2': 10.0, 'lam_lo': 0.00175,
                           'lam_hi': 0.00145, 'checked': False, 'add_to_spray_cm2': 0.0, 'k_not_spray': 1.0,
                           'removed_cm2_not_spray': 9.0} for k in range(9)])
    rows = FL.summary(cells, 'a', datetime(2026, 12, 13), ['outside'])
    wb = openpyxl.load_workbook(io.BytesIO(FL.workbook(cells, rows)))
    assert len(sheet(wb, 'PHUN')) == 9 and len(sheet(wb, 'CHƯA CHẮC')) == len(sheet(wb, 'KHÔNG PHUN')) == 0
    text = dict(wb['Tóm tắt'].iter_rows(values_only=True))
    assert text['CHƯA CHẮC'].startswith('0 ô') and 'không được bảo đảm' in text['Phạm vi']
    assert text['Ảnh đã xử lý'].endswith(', ô ảnh a')


def tinted(rgb, decisions, alpha):
    """A tile whose cells are tinted by their decisions, written down cell by cell."""
    want, side = rgb / 255, rgb.shape[0] // 3
    for k, d in enumerate(decisions):
        here = slice(k // 3 * side, (k // 3 + 1) * side), slice(k % 3 * side, (k % 3 + 1) * side)
        colour = [int(C.DECISION_COLOR[d][i:i + 2], 16) / 255 for i in (1, 3, 5)]
        want[here] = (1 - alpha) * want[here] + alpha * np.array(colour)
    return want


def noise(side):
    """A picture without any symmetry: turned or mirrored, it is another one."""
    return np.random.default_rng(0).integers(0, 256, (side, side, 3), np.uint8)


@needs_results
def test_tile_maps_have_everything_at_its_place(saved_maps, monkeypatch):
    """The picture, the tint and the label of every cell, and the numbered patches of the cells to check."""
    from matplotlib.patches import Rectangle
    rep, rgb = saved_maps['reported'], noise(C.TILE)
    tiles = rep.loc[rep['decision'] == C.DEFER, 'tile'].unique()
    per_row = C.TILE // C.PATCH  # 'patches' are indices in the tile's patch grid, row by row
    for tile in tiles:
        cells = run_saved(saved_maps, [tile], monkeypatch)
        if tile == tiles[0]:  # three patches out of order, so that their numbers can be told apart
            i = cells.index[cells['decision'] == C.DEFER][0]
            row, col = divmod(int(cells.at[i, 'cell']), 3)
            cells.at[i, 'patches'] = ' '.join(str((10 * row + y) * per_row + 10 * col + x)
                                              for y, x in ((7, 1), (2, 8), (5, 4)))
        fig = F.flight_tile(rgb, cells)
        ax = fig.axes[0]
        assert np.allclose(ax.images[0].get_array(), tinted(rgb, cells['decision'], 0.15), atol=1e-6)
        assert tuple(ax.images[0].get_extent()) == (-0.5, 599.5, 599.5, -0.5)  # the first row of the image on top
        assert ax.get_xlim() == (-0.5, 599.5) and ax.get_ylim() == (599.5, -0.5)
        texts = [(t.get_text(), *t.get_position()) for t in ax.texts]
        for _, r in cells.iterrows():
            label = f'ô {r["cell"] + 1}: {C.DECISION_VI[r["decision"]]}\n{FL.num(r["weed_cm2"])} cm² cỏ dự đoán'
            at = [(x, y) for s, x, y in texts if s == label]
            assert len(at) == 1 and at[0][1] // 200 * 3 + at[0][0] // 200 == r['cell'], label
        want = {(str(n), int(p) % per_row * C.PATCH, int(p) // per_row * C.PATCH)
                for patches in cells.loc[cells['decision'] == C.DEFER, 'patches'] for n, p in enumerate(patches.split(), 1)}
        assert {(s, x + 0.5 - C.PATCH / 2, y + 0.5 - C.PATCH / 2) for s, x, y in texts if s.isdigit()} == want and want
        frames = {(r.get_x() + 0.5, r.get_y() + 0.5) for r in ax.patches
                  if isinstance(r, Rectangle) and r.get_width() == C.PATCH}
        assert frames == {(x, y) for _, x, y in want}
        F.plt.close(fig)
    data = FL.tile_map(rgb, cells)
    with zipfile.ZipFile(io.BytesIO(FL.maps_zip({tile: data, 'khac': data}))) as zf:
        assert zf.namelist() == [f'{tile}.jpg', 'khac.jpg'] and zf.read('khac.jpg') == data
    assert Image.open(io.BytesIO(data)).format == 'JPEG'


def test_the_enlarged_cell_shows_its_own_pixels_and_patches():
    from matplotlib.patches import Rectangle
    rgb, per_row = noise(C.TILE), C.TILE // C.PATCH
    row = pd.Series({'cell': 5, 'decision': C.SPRAY, 'k_not_spray': 2.0, 'k_no_spray': 3.0,  # cell 5: middle row, right
                     'patches': ' '.join(str((10 + y) * per_row + 20 + x) for y, x in ((7, 1), (2, 8), (5, 4)))})
    for decision, k_no_spray, want in ((C.SPRAY, 3.0, [(20, 140), (160, 40)]), (C.NO_SPRAY, 3.0, []),
                                       (C.DEFER, 3.0, [(20, 140), (160, 40), (80, 100)]),
                                       (C.DEFER, np.nan, [(20, 140), (160, 40), (80, 100)])):
        ax = F.cell_zoom(rgb, pd.Series({**row, 'decision': decision, 'k_no_spray': k_no_spray})).axes[0]
        assert np.array_equal(ax.images[0].get_array(), rgb[200:400, 400:600])
        assert [(r.get_x() + 0.5, r.get_y() + 0.5) for r in ax.patches if isinstance(r, Rectangle)] == want
        assert [t.get_text() for t in ax.texts] == [str(n + 1) for n in range(len(want))]
        F.plt.close(ax.figure)


def test_labels_avoid_the_patches():
    cell = 200
    assert F._label_spot([], cell)[1] == 'top'
    assert F._label_spot([(80, 0)], cell)[1] == 'bottom'
    assert F._label_spot([(0, 0), (180, 20)], cell)[1] == 'top'  # at the sides: not under the label
    assert F._label_spot([(80, 0), (100, 180)], cell)[1] == 'center'


def test_flight_overview_shows_every_tile():
    rgb = noise(300)
    for n in (1, 8, 9, 48):
        decisions = [[(i + k * k) % 3 for k in range(9)] for i in range(n)]
        fig = F.flight_overview([(f'o_{i}', rgb, decisions[i]) for i in range(n)])
        shown = [ax for ax in fig.axes if ax.get_visible()]
        assert [ax.get_title() for ax in shown] == [f'o_{i}' for i in range(n)]
        for ax, d in zip(shown, decisions):
            assert np.allclose(ax.images[0].get_array(), tinted(rgb, d, 0.32), atol=1e-6)
        F.plt.close(fig)


# ---------------------------------------------------------------- time and procedure

def test_expected_time_is_the_measured_one():
    """One hectare on the laptop as results/weeds_timing has it: the tiles, and the model check of the DEFER cells."""
    t = C.read_json(C.RESULTS / 'weeds_timing/cpu.json')
    per_tile, per_defer = FL.measured_seconds()
    assert np.isclose(per_tile * t['tiles_per_ha'] / 60, t['minutes_per_ha']['total'])
    cells = t['tiles_per_ha'] * FL.CELLS_PER_TILE * t['check']['defer_share']
    assert np.isclose(per_defer * cells / 60, t['check']['minutes_per_ha'])


def test_the_procedure_states_the_real_settings_and_results():
    """Every number of docs/QUY_TRINH_VAN_HANH.md that comes from the code or from the result tables."""
    text = FL.PROCEDURE.read_text(encoding='utf-8')
    cpu = C.read_json(C.RESULTS / 'weeds_timing/cpu.json')
    from src.weeds.decision import lower_threshold, upper_threshold
    enough = next(n for n in range(1, 100) if np.isfinite(lower_threshold(np.arange(n), C.ALPHA))
                  and np.isfinite(upper_threshold(np.arange(n), C.BETA)))
    d = pd.read_csv(C.RESULTS / 'weeds_xai/decisions.csv')
    no_spray = d[d['decision'] == C.NO_SPRAY].groupby('date').size()
    early = d[d['date'] == '2023-05-25']
    need = C.needs_spray(early['w'], PL.TAU)
    missed = int((need & (early['decision'] == C.NO_SPRAY)).sum())
    side, tile = np.sqrt(PL.TAU * FL.CELL_CM2), FL.num(C.TILE * C.GSD_CM / 100)
    for part in (f'{C.TILE} × {C.TILE} điểm ảnh', f'mỗi điểm ảnh là {FL.num(C.GSD_CM * 10)} mm', f'{tile} m × {tile} m',
                 f'tâm hai ảnh kề nhau phải cách nhau khoảng {tile} m', f'ô ảnh chỉ rộng {tile} m',
                 f'giới hạn sai {F.pct(C.ALPHA, 0)}', f'ít nhất {enough} ô cần phun và {enough} ô không cần phun',
                 f'từ {FL.num(PL.TAU * FL.CELL_CM2)} cm² trở lên (cỡ {FL.num(side)} cm × {FL.num(side)} cm)',
                 f'mỗi zip tối đa {PL.MAX_ZIP_BYTES // 2 ** 20} MB',
                 f'mỗi ô ảnh mất khoảng {FL.num(cpu["median_s_per_tile"]["total"], 0)} giây',
                 f'các ô CHƯA CHẮC (thêm khoảng {FL.num(cpu["check"]["mean_s_per_defer_cell"], 0)} giây mỗi ô)',
                 f'bỏ 1–{FL.CHECK_SPRAY_K} vùng cỏ 5 cm là hết PHUN (thêm khoảng {FL.num(FL.seconds_per_spray_check("cpu"), 0)} '
                 'giây mỗi ô)',
                 f'giảm từ {no_spray["2023-05-25"]} xuống {no_spray["2023-05-30"]} (trong {len(early)} ô)',
                 f'bỏ sót {missed} trong {int(need.sum())} ô cần phun',
                 f'khoảng {FL.num(cpu["tiles_per_ha"], 0).replace(" ", ".")} ô ảnh'):
        assert part in text, part
    # what the operator opens and clicks has the same name on the page and in the Excel file
    app, page, review, settings = ((ROOT_DIR / 'demo' / f).read_text(encoding='utf-8') for f in (
        'app.py', 'views/flight.py', 'views/review.py', 'views/settings.py'))
    for title, button, source in (('Kiểm tra và lập bản đồ phun', 'Ghi vào nhật ký', review),
                                  ('Mô hình và hai ngưỡng', 'Hiệu chỉnh và lưu', settings)):
        assert f'trang "{title}"' in text and f"title='{title}'" in app and f"st.title('{title}')" in source
        assert f'bấm "{button}"' in text and f"'{button}'" in source
    assert '2–5 là cỏ' in text and len(C.SEMANTIC_CLASSES) == 6 and '`data/he_thong/`' in text
    assert 'Mở trang "Xử lý cả đợt bay", chọn "Upload ảnh của đợt bay"' in text and 'bấm nút "Chạy … ô ảnh"' in text
    assert "title='Xử lý cả đợt bay'" in app and "'Upload ảnh của đợt bay'" in page and "f'Chạy {len(tiles)} ô ảnh'" in page
    rows = dict(FL.summary(pd.DataFrame({'tile': ['a'], 'decision': [C.SPRAY]}), 'a', datetime(2026, 12, 14), ['outside']))
    assert 'xem dòng "Ảnh đã xử lý"' in text and 'Ảnh đã xử lý' in rows


@needs_results
def test_the_procedure_gives_the_time_of_a_hectare_for_new_images(saved_maps):
    """New images get the thresholds calibrated on all test cells, which leave more cells DEFER than the cross-fitted
    ones of the report: the share of DEFER cells and of SPRAY cells the model checks too, on the test and the val tiles,
    and the hours and minutes that follow from them."""
    text = FL.PROCEDURE.read_text(encoding='utf-8')
    cpu, gpu = (C.read_json(C.RESULTS / f'weeds_timing/{f}.json') for f in ('cpu', 'colab'))
    cells, share, near, hours, minutes = cpu['tiles_per_ha'] * FL.CELLS_PER_TILE, [], [], [], []
    spray_check = {name: FL.seconds_per_spray_check(name) for name in ('cpu', 'colab')}
    for split in ('test', 'val'):
        tiles, p_crop, p_weed = C.load_probs(C.MAIN_MODEL, split)
        done = []
        for t, c, w in zip(tiles, p_crop, p_weed):
            if C.tile_date(t) in FL.SCOPE:
                c, w = c.astype(np.float32), w.astype(np.float32)
                done.append(PL.explain_estimate(c, w, PL.decide_tile(
                    c, w, None, t, PL.thresholds(t, None, saved_maps['test_cells'], None))))
        done = pd.concat(done, ignore_index=True)
        s = (done['decision'] == C.DEFER).mean()
        n = len(FL.cells_to_check(done)) / len(done) - s
        share.append(FL.num(100 * s, 0))
        near.append(FL.num(100 * n, 0))
        hours.append(FL.num((cpu['minutes_per_ha']['total'] + cells * (
            s * cpu['check']['mean_s_per_defer_cell'] + n * spray_check['cpu']) / 60) / 60, 0))
        minutes.append(FL.num(gpu['batched']['pipeline_minutes_per_ha'] + cells * (
            s * gpu['check']['mean_s_per_defer_cell'] + n * spray_check['colab']) / 60, 0))
    assert (f'laptop cần khoảng {" đến ".join(hours)} giờ nếu {"–".join(share)}% số ô là CHƯA CHẮC và {"–".join(near)}% là '
            'PHUN sát ngưỡng') in text
    assert f'khoảng {FL.num(cpu["minutes_per_ha"]["total"] / 60, 0)} giờ nếu tắt phần chấm lại' in text
    assert f'khoảng {" đến ".join(minutes)} phút cho 1 ha, kể cả chấm lại' in text
    size = {}  # of the five band images of every tile, as the dataset stores them
    with zipfile.ZipFile(C.ZIP) as zf:
        for i in zf.infolist():
            m = PL.BAND_FILE.match(Path(i.filename).name)
            if m:
                size[m['tile']] = size.get(m['tile'], 0) + i.file_size
    per_zip = PL.MAX_ZIP_BYTES // max(size.values()) // 10 * 10
    assert len(size) == 156 and text.count(f'khoảng {per_zip} ô ảnh') == 2
    assert f'tức khoảng {round(cpu["tiles_per_ha"] / per_zip / 10) * 10} lần chạy' in text


# ---------------------------------------------------------------- the page, with the saved maps as the model

def said(elements, text):
    return any(text in e.value for e in elements)


def run_button(at):
    return next((b for b in at.button if b.label.startswith('Chạy')), None)


@pytest.fixture
def page(saved_maps, monkeypatch):
    """The flight page driven like a user (Streamlit AppTest). In place of the model: the saved map of the test tile whose
    bands it is given, the first saved map for any other image. Returns the app and what the page last drew or offered
    for download."""
    import streamlit as st
    import ui
    from streamlit.delta_generator import DeltaGenerator
    from streamlit.testing.v1 import AppTest
    m, seen, offer = saved_maps, {}, DeltaGenerator.download_button
    row_of = {hash(C.read_bands(t)[0].tobytes()): m['row'][t] for t in m['reported']['tile'].unique()}

    def segment(model, x):
        c, w = (m[k][row_of.get(hash(x.tobytes()), 0)].astype(np.float32) for k in ('p_crop', 'p_weed'))
        return np.stack([1 - c - w, c, w]), 0.0

    def model_check(model, x, probs, row):
        steps = pd.DataFrame({'k': [0, 1], 's_estimate': [row['s'], 0.0]})
        return steps, {'k_no_spray_model': 1.0, 'k_not_spray_model': 1.0, 'patches': row['patches']}, 1, 0.0

    def download_button(self, label, data, file_name, *args, **kwargs):
        seen[label] = data, file_name
        return offer(self, label, data, file_name, *args, **kwargs)

    monkeypatch.setattr(PL, 'segment', segment)
    monkeypatch.setattr(PL, 'model_check', model_check)
    monkeypatch.setattr(ui, 'model', lambda *args: None)
    monkeypatch.setattr(ui, 'project_model_id', lambda: ST.add_model(PL.MODEL_NAME, 'thu', PL.CKPT.name, 82.9))
    monkeypatch.setattr(ui, 'need_model', lambda: None)
    monkeypatch.setattr(ui, 'band_limits', lambda: ([0.0] * 5, [20000.0] * 5))  # the real ones take 15 s to compute
    monkeypatch.setattr(ui, 'figure', lambda name, *args, **kwargs: seen.update({name: args[0]}))
    monkeypatch.setattr(st, 'image', lambda data: seen.update(map=data))
    monkeypatch.setattr(DeltaGenerator, 'download_button', download_button)
    # the page's own file: demo/app.py would first open the single-tile page and leave these maps in its cache
    return AppTest.from_file(str(ROOT_DIR / 'demo/views/flight.py'), default_timeout=300).run(), seen


def excel(seen):
    """(file name, workbook, first sheet as {label: text}) of the Excel file the page offers."""
    data, name = seen['Tải danh sách ô (Excel)']
    wb = openpyxl.load_workbook(io.BytesIO(data()))
    return name, wb, dict(wb['Tóm tắt'].iter_rows(values_only=True))


@needs_results
def test_page_shows_and_exports_what_was_decided(page, saved_maps):
    """Everything the operator sees and takes away is of the flight that was run: the counts, the comparison with the
    labels, the overview, the map of the chosen tile, the Excel list and the maps."""
    import ui
    at, seen = page
    assert not at.exception and not said(at.header, 'Kết quả')  # nothing runs before the button is pressed
    date, rep = '2023-05-30', saved_maps['reported']
    rep = rep[rep['date'] == date]
    tiles, count, need = sorted(rep['tile'].unique()), rep['decision'].value_counts(), C.needs_spray(rep['w'], PL.TAU)
    at.selectbox[0].set_value(date).run()
    run_button(at).click().run()
    assert not at.exception and not at.error and not at.warning
    assert [h.value for h in at.header][1:] == ['Kết quả: WeedsGalore, bay ngày 30/05/2023']
    for d, n in count.items():
        assert said(at.markdown, f'{C.DECISION_VI[d]}</span> {n} ô ({FL.num(n / 4, 2)} m²)')
    missed, false_spray = (rep['decision'] == C.NO_SPRAY) & need, (rep['decision'] == C.SPRAY) & ~need
    assert said(at.caption, f'ở 8 ô ảnh thuộc tập kiểm tra: bỏ sót {missed.sum()}/{need.sum()} ô cần phun, phun nhầm '
                            f'{false_spray.sum()}/{(~need).sum()} ô không cần phun. Trùng quyết định đã báo cáo ở 72/72 ô')
    assert said(at.caption, FL.scope_note(['evaluated'] * 8)) and len(at.table[0].value) == count[C.DEFER]

    lo, hi = map(np.asarray, ui.band_limits())
    photo = {t: np.asarray(C.composite(C.read_bands(t)[0], (C.R, C.G, C.B), lo, hi)) for t in tiles}
    decisions = {t: g.sort_values('cell')['decision'].tolist() for t, g in rep.groupby('tile')}
    assert [p[0] for p in seen['flight_overview']] == tiles
    for tile, thumbnail, shown in seen['flight_overview']:
        assert np.array_equal(thumbnail, photo[tile][::2, ::2]) and shown == decisions[tile]
    done = at.session_state['flight_run']['done']
    maps = {t: FL.tile_map(photo[t], done[t]['cells']) for t in tiles}
    assert len(set(maps.values())) == len(tiles)
    for tile in (tiles[0], tiles[-1]):
        at.selectbox[1].set_value(tile).run()
        assert seen['map'] == maps[tile]
    data, name = seen['Tải bản đồ các ô ảnh (zip)']
    with zipfile.ZipFile(io.BytesIO(data())) as zf:
        assert {n: zf.read(n) for n in zf.namelist()} == {f'{t}.jpg': maps[t] for t in tiles}
    assert name == f'ban_do_{date}.zip'

    name, wb, text = excel(seen)
    listed = pd.concat([sheet(wb, C.DECISION_VI[d]).assign(decision=d) for d in (C.DEFER, C.SPRAY, C.NO_SPRAY)])
    want = rep.assign(number=rep['cell'] + 1).sort_values(['tile', 'number'])[['tile', 'number', 'decision']]
    assert listed.sort_values(['Ô ảnh', 'Ô số'])[['Ô ảnh', 'Ô số', 'decision']].values.tolist() == want.values.tolist()
    assert name == f'danh_sach_o_{date}.xlsx' and text['Phạm vi'] == FL.scope_note(['evaluated'] * 8)
    assert text['Đợt bay'] == 'WeedsGalore, bay ngày 30/05/2023' and tiles[0] in text['Ảnh đã xử lý']

    # with another flight chosen, the results left on the page are marked as those of the earlier run
    at.selectbox[0].set_value('2023-06-06').run()
    assert run_button(at).label == 'Chạy 8 ô ảnh'
    assert [h.value for h in at.header][1:] == ['Kết quả của lần chạy trước: WeedsGalore, bay ngày 30/05/2023']
    assert len(at.warning) == 1 and f'từ ô ảnh `{tiles[0]}` đến ô ảnh `{tiles[-1]}`' in at.warning[0].value
    assert excel(seen)[0] == f'danh_sach_o_{date}.xlsx'
    at.selectbox[0].set_value(date).run()
    assert run_button(at) is None and not at.warning and said(at.header, 'Kết quả: WeedsGalore')


@needs_results
def test_page_goes_on_after_an_error(page, saved_maps, monkeypatch):
    """A run that fails at its third tile is not shown as finished, keeps the two tiles and goes on with the others."""
    at, _ = page
    date, rep, works, calls = '2023-06-06', saved_maps['reported'], PL.segment, []
    tiles = sorted(rep.loc[rep['date'] == date, 'tile'].unique())

    def fails(model, x):
        calls.append(1)
        if len(calls) == 3:
            raise MemoryError('hết bộ nhớ')
        return works(model, x)

    at.selectbox[0].set_value(date).run()
    monkeypatch.setattr(PL, 'segment', fails)
    run_button(at).click().run()
    assert not at.exception and len(at.error) == 1 and f'Dừng ở ô ảnh `{tiles[2]}` (MemoryError' in at.error[0].value
    assert not said(at.header, 'Kết quả') and at.session_state['flight_run']['finished'] is None
    at.run()
    assert not at.exception and run_button(at).label == 'Chạy tiếp 6 ô ảnh còn lại' and not said(at.header, 'Kết quả')
    run_button(at).click().run()
    assert not at.exception and not at.error and said(at.header, 'Kết quả: WeedsGalore, bay ngày 06/06/2023')
    assert len(calls) == 9 and said(at.caption, 'Trùng quyết định đã báo cáo ở 72/72 ô')
    # this flight has no cell to check, and no cell that needs no spraying
    assert said(at.markdown, 'Đợt bay này không có ô CHƯA CHẮC.') and not at.table
    assert said(at.caption, '; không có ô nào không cần phun')


@needs_results
def test_page_never_mixes_up_two_uploads(page, saved_maps):
    at, seen = page
    at.button_group[0].set_value('upload').run()

    def upload(files):
        kinds = {'zip': 'application/zip', 'png': 'image/png'}
        at.file_uploader[0].set_value([(n, d, kinds[n[-3:]]) for n, d in files]).run()
        assert not at.exception

    def run(files):
        upload(files)
        run_button(at).click().run()
        assert not at.exception and not at.error

    a, b = band_files('ruong_A_01', seed=1), band_files('ruong_B_01', seed=2)
    run(a)
    assert said(at.header, 'Kết quả: Ảnh upload') and not said(at.warning, 'lần chạy trước')
    name, _, text = excel(seen)
    assert text['Ảnh đã xử lý'].endswith(', ô ảnh ruong_A_01')
    assert name == f'danh_sach_o_upload_{at.session_state["flight_run"]["finished"]:%Y-%m-%d_%Hh%M}.xlsx'
    for files, label in ((b, 'Chạy 1 ô ảnh'), (b[:4], None),  # field B, then field B with a band missing
                         (band_files('ruong_A_01', seed=3), 'Chạy 1 ô ảnh')):  # other images under the names of field A
        upload(files)
        assert (run_button(at).label if run_button(at) else None) == label and bool(at.error) == (label is None)
        assert said(at.header, 'Kết quả của lần chạy trước: Ảnh upload')
        assert said(at.warning, 'Đây là kết quả của **lần chạy trước** (ô ảnh `ruong_A_01`, xong lúc')
        assert excel(seen)[2]['Ảnh đã xử lý'].endswith(', ô ảnh ruong_A_01')
    upload([('bay.zip', zipped(a[::-1]))])  # the images of field A again, zipped and in another order
    assert run_button(at) is None and said(at.success, 'đã xử lý xong') and not said(at.warning, 'lần chạy trước')

    # a training tile, a test tile, and an image from outside the dataset under the name of another test tile
    ids, names = C.dataset_ids(), saved_maps['reported']['tile'].unique()
    train = next(t for t in ids['train'] if t.startswith('2023-05-25'))
    test, taken = [t for t in names if t.startswith('2023-05-25')][:2]
    files = band_files(taken, seed=4)
    for tile in (train, test):
        files += [(f'{tile}_{n}.png', png(np.ascontiguousarray(x))) for n, x in zip(C.BANDS, C.read_bands(tile)[0])]
    run(files)
    splits = {t: r['split'] for t, r in at.session_state['flight_run']['done'].items()}
    assert splits == {train: 'train', test: 'test', taken: None}
    note = FL.scope_note(['learned', 'evaluated', 'outside'])
    assert said(at.warning, note) and excel(seen)[2]['Phạm vi'] == note
    assert said(at.caption, 'ở 1 ô ảnh thuộc tập kiểm tra') and said(at.caption, 'Trùng quyết định đã báo cáo ở 9/9 ô')
    assert said(at.header, 'Kết quả: Ảnh upload, bay ngày 25/05/2023')
    for tile, split in splits.items():  # the single-tile page lists the tiles of the dataset only
        at.selectbox[0].set_value(tile).run()
        assert said(at.caption, 'và chọn ô ảnh này.' if split else 'và upload 5 file của ô ảnh này ở đó.')


@needs_results
def test_page_names_the_missing_excel_library_before_the_run(page, monkeypatch):
    at, _ = page
    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name, *args: None if name == 'openpyxl' else find(name, *args))
    at.run()
    assert not at.exception and said(at.error, 'openpyxl') and run_button(at) is None


# ---------------------------------------------------------------- the page, with the real model

@needs_model
def test_page_processes_flights():
    """The page driven like a user (Streamlit AppTest): a dataset flight with the model check of its DEFER cells; the
    rest of an interrupted run; a visit to another page; an uploaded flight with one image from outside the dataset and
    one training tile; and an upload that must be refused."""
    if os.environ.get('WEEDS_SLOW_TESTS') != '1':
        pytest.skip('drives the Streamlit app: set WEEDS_SLOW_TESTS=1')
    from streamlit.testing.v1 import AppTest

    def ok(at):
        problems = [e.message for e in at.exception] + [e.value for e in at.error]
        assert not problems, problems

    at = AppTest.from_file(str(ROOT_DIR / 'demo/app.py'), default_timeout=900)
    at.run()
    at.switch_page('views/flight.py').run()
    ok(at)
    assert not any(h.value.startswith('Kết quả') for h in at.header)  # nothing runs before the button is pressed
    date = '2023-05-30'
    at.selectbox[0].set_value(date).run()
    assert run_button(at).label == 'Chạy 8 ô ảnh'
    run_button(at).click().run()
    ok(at)
    run = at.session_state['flight_run']
    cells = pd.concat([run['done'][t]['cells'] for t in run['tiles']], ignore_index=True)
    rep = pd.read_csv(C.RESULTS / 'weeds_xai/decisions.csv')
    rep = rep[rep['date'] == date]
    m = cells.merge(rep, on=['tile', 'cell'], suffixes=('', '_rep'))
    assert len(m) == len(cells) == len(rep) == 72 and (m['decision'] == m['decision_rep']).all()
    assert any(h.value == 'Kết quả: WeedsGalore, bay ngày 30/05/2023' for h in at.header)
    assert said(at.caption, 'Trùng quyết định đã báo cáo ở 72/72 ô')
    assert not any(b.label.startswith('Chạy') for b in at.button)
    # the cells to check: the patches the Colab check found, now from this machine
    colab = pd.read_csv(C.RESULTS / PL.CHECK_RUN / 'cfcheck_cells.csv').merge(
        cells[cells['decision'] == C.DEFER], on=['tile', 'cell'], suffixes=('_colab', ''))
    assert len(colab) == (rep['decision'] == C.DEFER).sum() and colab['checked'].all()
    assert (colab['k_no_spray'] == colab['k_no_spray_model']).all()
    assert len(at.table[0].value) == len(colab)

    # an interrupted run goes on with the tiles that are missing
    gone = run['done'].pop(run['tiles'][-1])
    run['finished'] = None
    at.run()
    ok(at)
    assert run_button(at).label == 'Chạy tiếp 1 ô ảnh còn lại'
    assert not any(h.value.startswith('Kết quả') for h in at.header)
    run_button(at).click().run()
    ok(at)
    again = at.session_state['flight_run']['done'][run['tiles'][-1]]
    pd.testing.assert_frame_equal(again['cells'], gone['cells'])
    assert again['map'] == gone['map']

    # the results are still there after a visit to another page, where the first flight is chosen again
    at.switch_page('views/overview.py').run()
    at.switch_page('views/flight.py').run()
    ok(at)
    assert any(h.value == 'Kết quả của lần chạy trước: WeedsGalore, bay ngày 30/05/2023' for h in at.header)

    # an upload: one image from outside the dataset (a val tile under another name), one training tile, a stray file
    ids = C.dataset_ids()
    train = next(t for t in ids['train'] if C.tile_date(t) in C.SCOPES[C.PRIMARY['scope']])
    files = []
    for tile, as_ in ((ids['val'][0], 'ruong_thu_01'), (train, train)):
        x = C.read_bands(tile)[0]
        files += [(f'{as_}_{b}.png', png(np.ascontiguousarray(x[i]))) for i, b in enumerate(C.BANDS)]
    at.button_group[0].set_value('upload').run()
    at.file_uploader[0].set_value([('bay.zip', zipped(files + [('ghi_chu.txt', b'x')]), 'application/zip')]).run()
    ok(at)
    assert said(at.warning, 'Bỏ qua 1 file')
    at.toggle[0].set_value(False).run()
    assert run_button(at).label == 'Chạy 2 ô ảnh'
    run_button(at).click().run()
    ok(at)
    run = at.session_state['flight_run']
    assert {t: r['split'] for t, r in run['done'].items()} == {'ruong_thu_01': None, train: 'train'}
    assert not any(r['cells']['checked'].any() for r in run['done'].values())
    assert said(at.warning, '1/2 ô ảnh nằm ngoài phạm vi') and said(at.warning, '1/2 ô ảnh thuộc tập huấn luyện')
    assert not said(at.caption, 'So với nhãn')
    assert any(h.value == 'Kết quả: Ảnh upload' for h in at.header)

    # the same images again, loose this time, after a visit to another page: already processed
    at.switch_page('views/overview.py').run()
    at.switch_page('views/flight.py').run()
    at.button_group[0].set_value('upload').run()
    at.file_uploader[0].set_value([(n, d, 'image/png') for n, d in files]).run()
    at.toggle[0].set_value(False).run()
    ok(at)
    assert said(at.success, 'đã xử lý xong') and not any(b.label.startswith('Chạy') for b in at.button)

    at.file_uploader[0].set_value([(n, d, 'image/png') for n, d in files[:4]]).run()  # one band is missing
    assert not at.exception and len(at.error) == 1 and 'Ô ảnh ruong_thu_01: Còn thiếu dải' in at.error[0].value
    assert not any(b.label.startswith('Chạy') for b in at.button)
