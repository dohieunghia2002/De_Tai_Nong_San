"""The system as designed in the thesis (Section 3.7): one test at least per use case and per exception.

  use case                                    test
  load the images of a flight                 test_a_flight_is_stored_with_the_reported_decisions, test_an_upload_keeps_its_images
  see the decisions and explanations          test_review_page_..., test_an_upload_keeps_its_images
  decide the DEFER cells (inspector)          test_review_page_from_the_open_cells_to_the_final_map
  change the decision of any cell (operator)  test_review_page_from_the_open_cells_to_the_final_map, test_who_may_decide_what
  take away the final spray map (operator)    test_review_page_from_the_open_cells_to_the_final_map
  update the model and the thresholds         test_settings_page_..., test_new_thresholds_decide_the_next_flight, test_models_...
  exception: faulty images                    test_faulty_images_are_named_and_nothing_is_stored
  exception: DEFER cells left                 test_no_final_map_while_a_cell_is_open

The saved probability maps stand in for the model, as in test_demo_flight.py, whose helpers are used here."""
import io
import sqlite3
import zipfile

import numpy as np
import pandas as pd
import pytest

from test_demo_flight import (FL, PL, ROOT_DIR, ST, C, band_files, folder, needs_results, openpyxl, page,  # noqa: F401
                              png, run_button, run_saved, said, saved_maps, sheet)

import calibration as CAL  # noqa: E402  (demo/ is on sys.path since the import above)

EARLY = '2023-05-25'


def stored_flight(m, monkeypatch, date=EARLY):
    """A job in the database: the cells of a test flight, decided with the project's thresholds."""
    tiles = sorted(t for t in m['reported']['tile'].unique() if t.startswith(date))
    model = ST.add_model(PL.MODEL_NAME, 'thu', PL.CKPT.name, 82.9)
    job = ST.open_job(ST.DATASET, date, same_images=True)
    for t in tiles:
        thr = FL.with_source(PL.thresholds(t, 'test', m['test_cells'], m['fold_of']), t, m['fold_of'])
        ST.save_tile(job, ST.add_thresholds(model, thr), t, run_saved(m, [t], monkeypatch))
    return job


def open_page(name):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT_DIR / f'demo/views/{name}.py'), default_timeout=300).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def box(at, label):
    return next(s for s in at.selectbox if s.label.startswith(label))


# ---------------------------------------------------------------- the database

@needs_results
def test_a_flight_is_stored_with_the_reported_decisions(saved_maps, monkeypatch):
    m, job = saved_maps, stored_flight(saved_maps, monkeypatch)
    assert ST.jobs().empty  # not before it is finished
    ST.finish(job)
    rep = m['reported'][m['reported']['date'] == EARLY].sort_values(['tile', 'cell']).reset_index(drop=True)
    listed, cells = ST.jobs().iloc[0], ST.job_cells(job)
    assert (listed['flight'], listed['started_at']) == job and listed['tiles'] == 8 and listed['cells'] == 72
    assert listed['open'] == (rep['decision'] == C.DEFER).sum() == 4
    assert cells[['tile', 'cell', 'decision']].equals(rep[['tile', 'cell', 'decision']])
    assert np.allclose(cells['s'], rep['s'], rtol=0, atol=1e-12)
    assert np.allclose(cells[['lam_lo', 'lam_hi']], rep[['lam_lo', 'lam_hi']], rtol=0, atol=1e-12)
    # nothing of the explanations is lost on the way through the database
    fresh = run_saved(m, sorted(rep['tile'].unique()), monkeypatch)
    pd.testing.assert_frame_equal(cells[list(ST.EXPLANATION)], fresh[list(ST.EXPLANATION)], check_exact=True)
    assert [FL.change(r) for _, r in cells.iterrows()] == [FL.change(r) for _, r in fresh.iterrows()]
    # one run per location part, each with its thresholds and the model; processed again, the flight stays one flight
    parts = cells.groupby('threshold_set_id')[['calibration', 'model', 'version']].first()
    assert sorted(parts['calibration']) == [f'12 {FL.TEST_CELLS} ở phần vị trí {k}' for k in (1, 2)]
    assert set(parts['model']) == {PL.MODEL_NAME} and cells.apply(FL.is_project, axis=1).all()
    again = ST.open_job(ST.DATASET, EARLY, same_images=True)
    assert again[0] == job[0] and ST.open_job('Ảnh upload', EARLY, False)[0] != ST.open_job('Ảnh upload', EARLY, False)[0]
    assert len(ST.threshold_sets()) == 2


def one_tile(decisions=(C.SPRAY, C.DEFER, C.NO_SPRAY) * 3, files=None, name='a'):
    """A finished job of one tile with these system decisions, without a model."""
    cells = pd.DataFrame([{'cell': k, 's': 0.001 * k, 'decision': d, 'weed_cm2': 2.5 * k, 'add_to_spray_cm2': 1.0,
                           'k_not_spray': 1.0, 'removed_cm2_not_spray': 1.0, 'k_no_spray': np.nan,
                           'removed_cm2_no_spray': np.nan, 'patches': '1', 'checked': False}
                          for k, d in enumerate(decisions)])
    sets = ST.add_thresholds(ST.add_model('m', 'v', 'm.pth', 80.0), {
        'tau': 0.001, 'alpha': 0.1, 'beta': 0.1, 'lam_lo': 0.002, 'lam_hi': 0.001, 'calibration': 'ruộng thử', 'n_need': 20,
        'n_no_need': 20})
    job = ST.open_job('ruộng thử', None, same_images=False)
    ST.save_tile(job, sets, name, cells, files or [('a_R.png', b'x')])
    ST.finish(job)
    return job


def test_who_may_decide_what():
    job = one_tile()
    who = {role: ST.add_user('An', role) for role in ST.ROLE_VI}
    assert ST.add_user('  An ', ST.OPERATOR) == who[ST.OPERATOR] and len(ST.users()) == 3  # the same person once
    ids = ST.job_cells(job).groupby('decision')['decision_id'].first()
    allowed = {(ST.INSPECTOR, C.DEFER)} | {(ST.OPERATOR, d) for d in ids.index}
    for role, user in who.items():
        for d, i in ids.items():
            assert ST.may_decide(role, d) == ((role, d) in allowed)
            if (role, d) in allowed:
                ST.record(i, user, C.SPRAY)
            else:
                with pytest.raises(PermissionError):
                    ST.record(i, user, C.SPRAY)
    with pytest.raises(ValueError):
        ST.record(ids[C.DEFER], who[ST.OPERATOR], C.DEFER)  # a person decides; DEFER is no answer
    with pytest.raises(ValueError):
        ST.add_user('   ', ST.OPERATOR)
    assert len(ST.job_log(job)) == len(allowed)


def test_the_log_keeps_every_entry_and_the_last_one_counts():
    job = one_tile()
    an, binh = ST.add_user('An', ST.INSPECTOR), ST.add_user('Bình', ST.OPERATOR)
    i = ST.job_cells(job).query(f'decision == {C.DEFER}')['decision_id'].iloc[0]
    ST.record(i, an, C.SPRAY, ' thấy cỏ ')
    ST.record(i, binh, C.NO_SPRAY)
    r, log = ST.job_cells(job).set_index('decision_id').loc[i], ST.job_log(job)
    assert (r['decision'], r['final'], r['by'], r['role']) == (C.DEFER, C.NO_SPRAY, 'Bình', ST.OPERATOR)
    assert log[['by', 'result', 'note']].values.tolist() == [['An', C.SPRAY, 'thấy cỏ'], ['Bình', C.NO_SPRAY, '']]
    assert (log['cell'] == r['cell']).all() and (pd.to_datetime(log['checked_at']).diff().dropna() >= pd.Timedelta(0)).all()
    assert ST.jobs().iloc[0]['open'] == 2


def test_no_final_map_while_a_cell_is_open():
    job, user = one_tile(), ST.add_user('An', ST.INSPECTOR)
    waiting = ST.job_cells(job).query(f'decision == {C.DEFER}')['decision_id'].tolist()
    for n, i in zip((3, 2, 1), waiting):
        with pytest.raises(ValueError, match=f'Còn {n} ô CHƯA CHẮC'):
            FL.final_cells(ST.job_cells(job))
        ST.record(i, user, C.NO_SPRAY)
    final = FL.final_cells(ST.job_cells(job))
    assert C.DEFER not in set(final['decision']) and (final['system'] == C.DEFER).sum() == 3


def test_a_tile_done_again_is_kept_once():
    """A job that stopped after keeping a tile, before the page showed it, processes that tile again."""
    job = one_tile()
    before = ST.job_cells(job)
    ST.save_tile(job, int(before['threshold_set_id'].iloc[0]), 'a', before, [('a_R.png', b'x')])
    pd.testing.assert_frame_equal(ST.job_cells(job), before)


def test_a_tile_that_fails_leaves_nothing_behind():
    job = one_tile()
    cells = ST.job_cells(job).assign(decision=7)  # refused by the table
    with pytest.raises(sqlite3.IntegrityError):
        ST.save_tile(job, 1, 'b', cells, [('b_R.png', b'x')])
    assert ST.jobs().iloc[0]['tiles'] == 1


# ---------------------------------------------------------------- the pages

@needs_results
def test_review_page_from_the_open_cells_to_the_final_map(page, saved_maps, monkeypatch):  # noqa: F811
    """The activity diagram: the flight page stores the flight; the inspector decides every open cell; only then does the
    operator, who changes one more cell, get the final map, which holds exactly what was decided."""
    at, seen = page
    at.selectbox[0].set_value(EARLY).run()
    run_button(at).click().run()
    assert not at.exception and not at.error and len(ST.jobs()) == 1
    ST.finish(stored_flight(saved_maps, monkeypatch, '2023-05-30'))  # a newer job: every entry must stay with the older one
    rep = saved_maps['reported']
    rep = rep[rep['date'] == EARLY].sort_values(['tile', 'cell']).reset_index(drop=True)
    want = {(t, k): d for t, k, d in zip(rep['tile'], rep['cell'], rep['decision'])}
    waiting = [key for key, d in want.items() if d == C.DEFER]

    at = open_page('review')
    assert said(at.info, 'Thêm người dùng đầu tiên') and not at.header  # nobody yet: nothing to decide with
    at.text_input[0].input('An')
    box(at, 'Vai trò').select(ST.INSPECTOR)
    at.button[0].click().run()
    assert box(at, 'Người đang dùng').value == 1 and box(at, 'Đợt bay').options[0].startswith('WeedsGalore, bay ngày 30/05')
    job = tuple(ST.jobs().loc[1, ['flight', 'started_at']])
    box(at, 'Đợt bay').select(job).run()
    assert not at.exception and said(at.warning, f'Còn **{len(waiting)} ô CHƯA CHẮC**')
    assert set(seen) >= {'Tải danh sách ô (Excel)', 'cell_zoom', 'map'}  # the list for the field; the cell; its tile
    assert 'Tải bản đồ phun (Excel)' not in seen
    answers = {}
    for n in range(len(waiting)):  # the next open cell comes up by itself
        key = box(at, 'Ô ảnh').value, box(at, 'Ô số').value
        shown = ST.job_cells(job).set_index(['tile', 'cell']).loc[key]
        assert key in waiting and key not in answers and said(at.markdown, FL.change({**shown, 'decision': C.DEFER}))
        assert [o.split(' · ')[1] for o in box(at, 'Ô số').options if '→' not in o] == ['CHƯA CHẮC'] * sum(
            k not in answers for k in waiting if k[0] == key[0])  # the inspector is offered the DEFER cells only
        if n == 0:  # pressing the button without an answer records nothing
            next(b for b in at.button if b.label == 'Ghi vào nhật ký').click().run()
            assert said(at.error, 'Chọn PHUN hoặc KHÔNG PHUN') and ST.jobs()['open'][1] == len(waiting)
        answers[key] = C.SPRAY if n % 2 == 0 else C.NO_SPRAY
        at.radio[0].set_value(answers[key])
        next(b for b in at.button if b.label == 'Ghi vào nhật ký').click().run()
        assert not at.exception and not at.error and said(at.success, f'ô {key[1] + 1} của ô ảnh {key[0]}')
    assert set(answers) == set(waiting) and not at.warning
    assert 'Tải bản đồ phun (Excel)' not in seen and said(at.markdown, 'Người vận hành xem lại rồi tải')

    ST.add_user('Bình', ST.OPERATOR)
    at = open_page('review')
    box(at, 'Người đang dùng').select(2).run()
    box(at, 'Đợt bay').select(job).run()
    assert not at.exception and box(at, 'Người đang dùng').value == 2
    key = next(k for k, d in want.items() if d == C.SPRAY)
    box(at, 'Ô ảnh').select(key[0]).run()
    box(at, 'Ô số').select(key[1]).run()
    at.radio[0].set_value(C.NO_SPRAY)
    next(t for t in at.text_input if t.label.startswith('Ghi chú')).input('đã nhổ tay')
    next(b for b in at.button if b.label == 'Ghi vào nhật ký').click().run()
    assert not at.exception and not at.error and box(at, 'Đợt bay').value == job
    final = want | answers | {key: C.NO_SPRAY}

    data, name = seen['Tải bản đồ phun (Excel)']
    assert name.startswith(f'ban_do_phun_{EARLY}_') and name.endswith('.xlsx')
    wb = openpyxl.load_workbook(io.BytesIO(data()))
    assert wb.sheetnames == ['Tóm tắt', 'PHUN', 'KHÔNG PHUN', 'Nhật ký']
    got = {}
    for d in (C.SPRAY, C.NO_SPRAY):
        t = sheet(wb, C.DECISION_VI[d])
        got |= {(a, n - 1): (d, s, w) for a, n, s, w in zip(t['Ô ảnh'], t['Ô số'], t['Hệ thống'], t['Ai quyết định'])}
    assert {k: v[0] for k, v in got.items()} == final and len(got) == 72
    for k, (_, system, who) in got.items():
        assert system == C.DECISION_VI[want[k]]
        assert who == ('An (người kiểm tra)' if k in answers else 'Bình (người vận hành)' if k == key else 'Hệ thống')
    log = sheet(wb, 'Nhật ký')
    assert len(log) == len(waiting) + 1 and log.iloc[-1]['Ghi chú'] == 'đã nhổ tay'
    text = dict(wb['Tóm tắt'].iter_rows(values_only=True))
    n_spray = sum(d == C.SPRAY for d in final.values())
    assert text['PHUN'] == f'{n_spray} ô ({FL.num(n_spray / 4, 2)} m²)' and 'CHƯA CHẮC' not in text
    assert text['Người quyết định'].startswith(f'{len(waiting)} ô hệ thống để CHƯA CHẮC; 1 ô khác')
    assert text['Phạm vi'] == FL.scope_note(['evaluated'] * 8)
    assert {(t, k): d for t, _, ds in seen['flight_overview'] for k, d in enumerate(ds)} == final
    data, _ = seen['Tải ảnh bản đồ phun (zip)']
    with zipfile.ZipFile(io.BytesIO(data())) as zf:
        assert zf.namelist() == [f'{t}.jpg' for t in sorted(rep['tile'].unique())]


@needs_results
def test_an_upload_keeps_its_images(page):  # noqa: F811
    """After a restart, the review page still has the pictures, the decisions and what they are worth."""
    at, seen = page
    at.button_group[0].set_value('upload').run()
    files = band_files('2026-12-20_ruongA', seed=5)
    at.file_uploader[0].set_value([(n, d, 'image/png') for n, d in files]).run()
    at.text_input[0].set_value('Ruộng A').run()
    run_button(at).click().run()
    assert not at.exception and not at.error and said(at.header, 'Kết quả: Ruộng A, bay ngày 20/12/2026')
    j = ST.jobs().iloc[0]
    assert (j['field'], j['flown_on'], j['tiles']) == ('Ruộng A', '2026-12-20', 1)
    cells = ST.job_cells((int(j['flight']), j['started_at']))
    assert np.array_equal(FL.stored_bands(cells['bands_file'][0]), PL.read_band_files(files)[0])
    assert FL.job_kinds(cells, C.dataset_ids()) == ['outside']
    ST.add_user('An', ST.OPERATOR)
    at = open_page('review')
    assert box(at, 'Đợt bay').options[0].startswith('Ruộng A, bay ngày 20/12/2026 · chạy lúc ')
    assert box(at, 'Ô ảnh').value == '2026-12-20_ruongA' and len(box(at, 'Ô số').options) == 9


@needs_results
def test_faulty_images_are_named_and_nothing_is_stored(page):  # noqa: F811
    at, _ = page
    at.button_group[0].set_value('upload').run()
    files = band_files('thieu')[:4] + band_files('tam_bit', dtype=np.uint8) + band_files('to', shape=(600, 700))
    at.file_uploader[0].set_value([(n, d, 'image/png') for n, d in files]).run()
    assert not at.exception and run_button(at) is None and len(at.error) == 1
    for tile, why in (('thieu', 'thiếu dải: RE'), ('tam_bit', '16 bit'), ('to', '700 × 600')):
        assert f'Ô ảnh {tile}: ' in at.error[0].value and why in at.error[0].value
    assert ST.jobs().empty


# ---------------------------------------------------------------- models and thresholds

@needs_results
def test_settings_page_calibrates_as_the_report_does(page, saved_maps):  # noqa: F811
    tech, other = ST.add_user('An', ST.TECHNICIAN), ST.add_user('Bình', ST.OPERATOR)
    at = open_page('settings')
    box(at, 'Người đang dùng').select(other).run()
    assert said(at.info, 'Chỉ kỹ thuật viên') and not any(b.label.startswith('Hiệu chỉnh') for b in at.button)
    box(at, 'Người đang dùng').select(tech).run()

    def save(alpha):
        box(at, 'Bỏ sót').select(alpha).run()
        next(b for b in at.button if b.label == 'Hiệu chỉnh và lưu').click().run()
        assert not at.exception and not at.error
        return ST.threshold_sets().iloc[0]

    pool = saved_maps['test_cells']
    pool = pool[pool['date'].isin(FL.SCOPE)]
    s, need = pool['s'].to_numpy(), C.needs_spray(pool['w'], PL.TAU)
    t = save(0.10)
    project = PL.thresholds('ruong_khac', None, saved_maps['test_cells'], None)  # what the project uses for new images
    assert (t['lam_lo'], t['lam_hi']) == (project['lam_lo'], project['lam_hi']) and FL.is_project(t)
    assert (t['n_need'], t['n_no_need']) == (need.sum(), (~need).sum()) == (194, 22) and round(t['miou'], 2) == 82.90
    t = save(0.05)
    assert t['alpha'] == 0.05 and t['beta'] == 0.10 and not FL.is_project(t)
    assert t['lam_lo'] == np.sort(s[need])[int(0.05 * 195) - 1] and t['lam_hi'] == project['lam_hi']
    save(0.05)
    assert said(at.success, 'Bộ ngưỡng này đã có sẵn') and len(ST.threshold_sets()) == 2


@needs_results
def test_new_thresholds_decide_the_next_flight(page, saved_maps):  # noqa: F811
    """The operator chooses the technician's thresholds, or keeps the project's; every decision follows them."""
    _, seen = page
    t = CAL.calibrate(saved_maps['test_cells'], 0.01, 0.15, 0.05, 'dữ liệu thử')
    i = ST.add_thresholds(ST.add_model(PL.MODEL_NAME, 'thu', PL.CKPT.name, 82.9), t)
    at = open_page('flight')
    at.selectbox[0].set_value(EARLY).run()
    choice = box(at, 'Mô hình và hai ngưỡng')
    assert choice.value is None and len(choice.options) == 2  # a flight of the dataset: the project's, as reported
    choice.select(i).run()
    run_button(at).click().run()
    assert not at.exception and not at.error
    j = ST.jobs().iloc[0]
    cells = ST.job_cells((int(j['flight']), j['started_at']))
    assert set(cells['threshold_set_id']) == {i} and len(cells) == 72
    assert (cells['decision'] == PL.decide_conformal(cells['s'], t['lam_lo'], t['lam_hi'])).all()
    note = FL.own_note(cells.iloc[0])
    assert said(at.warning, note) and not said(at.caption, 'So với nhãn')  # its labels may be among those of i
    rows = dict(openpyxl.load_workbook(io.BytesIO(seen['Tải danh sách ô (Excel)'][0]()))['Tóm tắt'].iter_rows(values_only=True))
    assert rows['Phạm vi'] == note and rows['Khi nào cần phun'] == 'cỏ che từ 25,0 cm² trở lên trong ô (1% diện tích ô)'
    assert 'bỏ sót không quá 15%' in rows['Hai ngưỡng'] and 'phun nhầm không quá 5%' in rows['Hai ngưỡng']


@needs_results
def test_score_tiles_gives_the_reported_scores_and_miou(saved_maps, monkeypatch):
    """The technician's run over the 26 test tiles, with the saved maps of the authors' model as its output."""
    m = saved_maps

    def segment(model, x):
        c, w = (m[k][x].astype(np.float32) for k in ('p_crop', 'p_weed'))
        return np.stack([1 - c - w, c, w]), 0.0

    monkeypatch.setattr(PL, 'segment', segment)
    names = list(m['row'])
    cells, miou = CAL.score_tiles(None, ((t, m['row'][t], y) for t, y in zip(names, C.read_masks(names))))
    pd.testing.assert_frame_equal(cells, m['test_cells'])
    reported = C.read_json(C.model_dir(C.MAIN_MODEL) / 'segmentation_metrics.json')['test']['miou']
    assert abs(miou - reported) < 0.01  # the maps are saved in float16


def test_models_of_another_kind_are_refused(tmp_path):
    import torch
    from src.weeds.model import DeepLabV3Plus
    for bands, ok in ((5, True), (3, False)):
        path = tmp_path / f'{bands}.pth'
        torch.save(DeepLabV3Plus(bands, 3, pretrained_backbone=False).state_dict(), path)  # as src.weeds.train saves it
        if ok:
            assert not PL.load_model(path).training
        else:
            with pytest.raises(ValueError, match='không phải trọng số DeepLabv3'):
                PL.load_model(path)
    (tmp_path / 'chu.pth').write_bytes(b'x')
    with pytest.raises(ValueError, match='`chu.pth` không phải'):
        PL.load_model(tmp_path / 'chu.pth')
    assert CAL.version(tmp_path / '5.pth') != CAL.version(tmp_path / '3.pth')


def test_labelled_uploads_are_checked():
    label = np.zeros((600, 600), np.uint8)
    label[:300] = 5
    good = band_files('a') + [('a.png', png(label))]
    out = CAL.read_labelled(good)
    assert list(out) == ['a'] and np.array_equal(out['a'][1], label) and len(out['a'][0]) == 5
    zipped = io.BytesIO()
    with zipfile.ZipFile(zipped, 'w') as zf:
        for n, d in good:
            zf.writestr(f'ruong/{n}', d)
    assert list(CAL.read_labelled([('ruong.zip', zipped.getvalue())])) == ['a']
    bad = (band_files('khong_nhan') + band_files('lop_la') + [('lop_la.png', png(label + 1))]
           + band_files('hong') + [('hong.png', b'x')])
    with pytest.raises(ValueError) as e:
        CAL.read_labelled(good + bad)
    lines = str(e.value).split('\n')
    assert len(lines) == 3 and all(any(t in line for line in lines) for t in ('khong_nhan', 'lop_la', 'hong'))


def test_thresholds_from_too_few_cells_come_with_a_warning():
    assert (CAL.cells_needed(0.10), CAL.cells_needed(0.05), CAL.cells_needed(0.15)) == (9, 19, 6)
    cells = pd.DataFrame({'w': [0.5] * 8 + [0.0] * 30, 's': [0.4] * 8 + [0.0] * 30})
    t = CAL.calibrate(cells, 0.001, 0.1, 0.1, 'thử')
    assert t['lam_lo'] == -np.inf and t['lam_hi'] == 0 and len(CAL.warnings(t)) == 1
    assert 'Chỉ có 8 ô cần phun' in CAL.warnings(t)[0] and 'ít nhất 9 ô' in CAL.warnings(t)[0]
    t = CAL.calibrate(cells.assign(w=0.5, s=[0.0] * 38), 0.001, 0.1, 0.1, 'thử')  # weed the model never sees
    assert t['lam_lo'] == 0 and t['lam_hi'] == np.inf and len(CAL.warnings(t)) == 2
    for i in (ST.add_thresholds(ST.add_model('m', 'v', 'm.pth', None), t),):  # infinite thresholds survive the database
        assert ST.threshold_sets().set_index('id').loc[i, 'lam_hi'] == np.inf
