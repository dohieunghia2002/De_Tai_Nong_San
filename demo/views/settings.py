"""The technician's page: the models and thresholds in the database, and the calibration of new ones on labelled tiles
(demo/calibration.py), for example for a new field."""
import time

import numpy as np
import pandas as pd
import streamlit as st

import calibration as CAL
import core as C
import flight as FL
import pipeline as PL
import store as ST
import ui


def cm2(share):
    """A threshold as the weed area of a cell; words when the data were too few for one."""
    return f'{ui.num(share * FL.CELL_CM2, 2)} cm²' if np.isfinite(share) else 'chưa có'


@st.cache_resource(max_entries=1, show_spinner='Đang đọc và kiểm tra các file…')
def read_upload(file_ids, _files):
    return CAL.read_labelled([(f.name, f.getvalue()) for f in _files])


def with_progress(tiles, n):
    bar, start = st.progress(0.0, 'Đang chạy mô hình trên các ô ảnh có nhãn…'), time.perf_counter()
    for i, t in enumerate(tiles):
        per_tile = (time.perf_counter() - start) / i if i else FL.measured_seconds()[0]
        bar.progress(i / n, f'Ô ảnh {i + 1}/{n} ({t[0]}), còn khoảng {ui.num(per_tile * (n - i), 0)} giây')
        yield t
    bar.empty()


ui.need_data()
st.title('Mô hình và hai ngưỡng')
st.markdown('**Kỹ thuật viên** dùng trang này khi có mô hình mới hoặc ruộng mới: chọn trọng số, đưa vào các ô ảnh **đã gán '
            'nhãn**, hệ thống tính lại hai ngưỡng. Mỗi bộ ngưỡng được lưu cùng mô hình, dữ liệu hiệu chỉnh và ngày tính.')
ui.need_model()
user = ui.current_user()

st.header('Hiệu chỉnh hai ngưỡng')
if user['role'] != ST.TECHNICIAN:
    st.info('Chỉ kỹ thuật viên cập nhật mô hình và hai ngưỡng.', icon=':material/lock:')
else:
    files = CAL.weight_files()
    path = st.selectbox('Mô hình', files, index=files.index(PL.CKPT) if PL.CKPT in files else 0, format_func=lambda p: p.name,
                        help='Các file trọng số trong `data/weedsgalore/ckpts/`: DeepLabv3+, ảnh 5 dải, 3 lớp.')
    source = st.segmented_control('Ô ảnh có nhãn', ['dataset', 'upload'], default='dataset', required=True, format_func={
        'dataset': 'Tập kiểm tra của WeedsGalore', 'upload': 'Upload ô ảnh có nhãn'}.get)
    a, b, c = st.columns(3)
    tau = a.selectbox('Cần phun khi cỏ chiếm từ (τ)', C.TAUS, index=C.TAUS.index(PL.TAU), format_func=ui.tau_text)
    levels = [0.05, 0.10, 0.15]
    alpha = b.selectbox('Bỏ sót không quá (α)', levels, index=1, format_func=lambda v: ui.pct(v, 0))
    beta = c.selectbox('Phun nhầm không quá (β)', levels, index=1, format_func=lambda v: ui.pct(v, 0))
    labelled, where = None, None
    if source == 'dataset':
        ids = ui.dataset_ids()['test']
        n = sum(C.tile_date(t) in FL.SCOPE for t in ids)
        where = f'{n} {FL.TEST_CELLS}'
        saved = path == PL.CKPT  # its maps are in results/: the thresholds are those of the report, without a run
        st.caption(f'Hai ngưỡng tính trên {n} ô ảnh ({n * FL.CELLS_PER_TILE} ô) của ba đợt bay trước ngày phun, mIoU tính trên cả '
                   f'{len(ids)} ô ảnh kiểm tra. ' + ('Mô hình này đã có sẵn kết quả, không phải chạy lại.' if saved else
                                                     f'Mất khoảng {ui.num(len(ids) * FL.measured_seconds()[0] / 60, 1)} phút.'))
    else:
        saved = False
        uploads = st.file_uploader('Năm dải của mỗi ô ảnh như ở trang "Xử lý cả đợt bay", thêm ảnh nhãn `<mã ô ảnh>.png` (8 bit, '
                                   f'0 đất, 1 cây trồng, 2–{1 + CAL.WEED_CLASSES} cỏ); để rời hoặc trong file zip',
                                   type=['png', 'zip'], accept_multiple_files=True)
        name = st.text_input('Tên dữ liệu có nhãn', placeholder='ví dụ: ruộng A, bay ngày 12/01/2027').strip()
        if uploads:
            try:
                labelled = read_upload(tuple(f.file_id for f in uploads), uploads)
            except ValueError as e:
                st.error('Chưa dùng được, hãy sửa rồi upload lại:\n\n' + '\n'.join(f'- {p}' for p in str(e).split('\n')[:10]))
            else:
                where = f'{len(labelled)} ô ảnh có nhãn' + (f' ({name})' if name else '')
                st.caption(f'{len(labelled)} ô ảnh có nhãn, mất khoảng {ui.num(len(labelled) * FL.measured_seconds()[0], 0)} giây.')
    if where and st.button('Hiệu chỉnh và lưu', type='primary', icon=':material/tune:'):
        try:
            version = ui.weights_version(path)
            if saved:
                cells, miou = ui.cells(C.MAIN_MODEL, 'test', PL.CELL), C.test_iou(C.MAIN_MODEL)['miou']
            else:
                model = ui.model(path.name, version)
                tiles = (((t, *C.read_bands(t)) for t in ids) if source == 'dataset' else
                         ((t, PL.read_band_files(m)[0], y) for t, (m, y) in labelled.items()))
                cells, miou = CAL.score_tiles(model, with_progress(tiles, len(ids) if source == 'dataset' else len(labelled)))
        except ValueError as e:  # weights of another network
            st.error(str(e))
            st.stop()
        if source == 'dataset':
            cells = cells[cells['date'].isin(FL.SCOPE)]
        t = CAL.calibrate(cells, tau, alpha, beta, where)
        known = set(ST.threshold_sets()['id'])
        i = ST.add_thresholds(ST.add_model(path.stem, version, path.name, miou), t)
        deferred = (PL.decide_conformal(cells['s'].to_numpy(), t['lam_lo'], t['lam_hi']) == C.DEFER).sum()
        st.success(('Bộ ngưỡng này đã có sẵn.' if i in known else 'Đã lưu bộ ngưỡng mới.')
                   + f' λ1 = {cm2(t["lam_lo"])}, λ0 = {cm2(t["lam_hi"])} cỏ dự đoán trong ô, tính từ {t["n_need"]} ô cần phun và '
                   f'{t["n_no_need"]} ô không cần phun; mIoU {ui.num(miou, 2)}%. Trên chính các ô này có {deferred}/{len(cells)} ô '
                   'CHƯA CHẮC.', icon=':material/check_circle:')
        for w in CAL.warnings(t):
            st.warning(w, icon=':material/warning:')
        st.markdown('Đây chính là thiết lập của đề tài cho ảnh mới.' if FL.is_project(t | {'model': path.stem}) else
                    'Người vận hành chọn bộ ngưỡng ở trang "Xử lý cả đợt bay"; với ảnh upload, bộ mới nhất được chọn sẵn.')

st.header('Các bộ ngưỡng đã lưu')
sets = ST.threshold_sets()
if sets.empty:
    st.markdown('Chưa có bộ nào. Thiết lập của đề tài được lưu khi xử lý đợt bay đầu tiên.')
else:
    st.dataframe(pd.DataFrame({
        'Ngày tính': sets['computed_at'].map(FL.when), 'Mô hình': sets['model'] + ' · ' + sets['version'],
        'mIoU (%)': sets['miou'].map(lambda v: ui.num(v, 2)), 'τ': sets['tau'].map(ui.tau_text),
        'α': sets['alpha'].map(lambda v: ui.pct(v, 0)), 'β': sets['beta'].map(lambda v: ui.pct(v, 0)),
        'λ1': sets['lam_lo'].map(cm2), 'λ0': sets['lam_hi'].map(cm2), 'Ô cần phun': sets['n_need'],
        'Ô không cần phun': sets['n_no_need'], 'Dữ liệu hiệu chỉnh': sets['calibration']}), hide_index=True, width='stretch')
ui.footer()
