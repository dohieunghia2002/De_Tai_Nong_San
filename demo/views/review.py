"""People decide, the system keeps the log: the cells of a processed flight, read from the database (demo/store.py). The
inspector decides the DEFER cells, the operator any cell; the final spray map can be taken away once no cell is open."""
import numpy as np
import streamlit as st

import core as C
import flight as FL
import store as ST
import ui

RESULTS = (C.SPRAY, C.NO_SPRAY)


@st.cache_data(show_spinner=False, max_entries=128)
def photo(job, bands_file):
    """The picture of a tile. job: only part of the cache key, since a new database counts its files from 1 again."""
    lo, hi = map(np.asarray, ui.band_limits())
    return np.asarray(C.composite(FL.stored_bands(bands_file), (C.R, C.G, C.B), lo, hi))


@st.cache_data(show_spinner=False, max_entries=256)
def tile_map(job, bands_file, cells):
    return FL.tile_map(photo(job, bands_file), cells)


def maps(cells):
    """The zip of the decision maps of every tile."""
    return FL.maps_zip({t: tile_map(job, c['bands_file'].iloc[0], c) for t, c in cells.groupby('tile', sort=False)})


ui.need_data()
st.title('Kiểm tra và lập bản đồ phun')
st.markdown('**Người kiểm tra** ghi PHUN hoặc KHÔNG PHUN cho các ô CHƯA CHẮC. **Người vận hành** xem lại, đổi quyết định của ô '
            'bất kỳ khi cần, rồi lấy **bản đồ phun cuối cùng**. Mỗi lần ghi đều vào nhật ký.')
jobs = ST.jobs()
if jobs.empty:
    st.info('Chưa có đợt bay nào được xử lý. Mở trang "Xử lý cả đợt bay" để chạy.', icon=':material/flight:')
    st.stop()
jobs['name'] = [FL.flight_name(f, d) for f, d in zip(jobs['field'], jobs['flown_on'])]
text = {(int(j['flight']), j['started_at']): f'{j["name"]} · chạy lúc {FL.when(j["started_at"])} · {j["tiles"]} ô ảnh · '
        + (f'còn {j["open"]} ô CHƯA CHẮC' if j['open'] else 'không còn ô CHƯA CHẮC') for _, j in jobs.iterrows()}
job = ui.lasting_selectbox('Đợt bay đã xử lý', list(text), 'job', text.get)
j = jobs.iloc[list(text).index(job)]
user = ui.current_user()
cells = ST.job_cells(job)
kinds, own = FL.job_kinds(cells, ui.dataset_ids()), FL.own_thresholds(cells)
still_open = cells['final'] == C.DEFER
stem = f'{j["flown_on"] or "dot_bay"}_{job[1][:16].replace("T", "_").replace(":", "h")}'

# ---------------------------------------------------------------- one cell

st.header('Quyết định từng ô')
if done := st.session_state.pop('recorded', None):
    st.success(done, icon=':material/check_circle:')
if user['role'] == ST.TECHNICIAN:
    st.info('Kỹ thuật viên xem được mọi ô, nhưng không ghi quyết định.', icon=':material/visibility:')
only = user['role'] == ST.INSPECTOR
pool = cells[cells['decision'] == C.DEFER] if only else cells
if pool.empty:
    st.markdown('Đợt bay này không có ô CHƯA CHẮC, nên người kiểm tra không phải ghi gì.')
else:
    waiting = cells[still_open].groupby('tile').size()
    left, right = st.columns([1, 2])
    tile = left.selectbox('Ô ảnh', sorted(pool['tile'].unique(), key=lambda t: (-waiting.get(t, 0), t)),
                          format_func=lambda t: f'{t} · ' + (f'còn {waiting[t]} ô CHƯA CHẮC' if t in waiting else 'xong'))
    here = pool[pool['tile'] == tile].set_index('cell')

    def state(k):
        r = here.loc[k]
        now = '' if r['final'] == r['decision'] else f' → {C.DECISION_VI[r["final"]]}'
        return f'ô {k + 1} · {C.DECISION_VI[r["decision"]]}{now}'

    number = right.selectbox('Ô số (hệ thống → người quyết định)',
                             sorted(here.index, key=lambda k: (here.loc[k, 'final'] != C.DEFER, k)), format_func=state)
    r = here.loc[number].copy()
    r['cell'] = number
    of_tile = cells[cells['tile'] == tile].drop(columns='by')  # the system's decisions, as the inspector must judge them
    a, b = st.columns([1.55, 1])
    a.image(tile_map(job, r['bands_file'], of_tile))
    with b:
        ui.figure('cell_zoom', photo(job, r['bands_file']), r)
        lo, hi = FL.CF.thresholds_cm2(r)
        st.markdown(f'Hệ thống: {ui.decision_badge(r["decision"])}', unsafe_allow_html=True)
        st.markdown(f'Mô hình thấy khoảng **{ui.num(r["weed_cm2"], 1)} cm²** cỏ trong ô. Ngưỡng không phun: '
                    f'{ui.num(lo, 1)} cm²; ngưỡng phun: {ui.num(hi, 1)} cm².\n\n{FL.change(r)}\n\n'
                    f'Ô cần phun khi {FL.spray_from(r["tau"])}.')
        if isinstance(r['by'], str):
            st.markdown(f'Đã ghi: {ui.decision_badge(r["final"])} bởi {r["by"]} ({ST.ROLE_VI[r["role"]].lower()}), '
                        f'{FL.when(r["checked_at"])}' + (f'. Ghi chú: {r["note"]}' if r['note'] else ''),
                        unsafe_allow_html=True)
        if ST.may_decide(user['role'], r['decision']):
            with st.form(f'decide_{r["decision_id"]}_{r["checked_at"]}'):  # a fresh form after every entry
                result = st.radio('Quyết định', RESULTS, index=None, format_func=C.DECISION_VI.get, horizontal=True)
                note = st.text_input('Ghi chú (không bắt buộc)')
                if st.form_submit_button('Ghi vào nhật ký', type='primary', icon=':material/edit:'):
                    if result is None:
                        st.error('Chọn PHUN hoặc KHÔNG PHUN trước khi ghi.')
                    else:
                        ST.record(r['decision_id'], user['id'], result, note)
                        st.session_state['recorded'] = f'Đã ghi {C.DECISION_VI[result]} cho ô {number + 1} của ô ảnh {tile}.'
                        st.rerun()

# ---------------------------------------------------------------- the files

st.header('Bản đồ phun cuối cùng')
note = FL.scope_note(kinds) if own is None else FL.own_note(own)
if still_open.any():
    st.warning(f'Còn **{int(still_open.sum())} ô CHƯA CHẮC** chưa có người quyết định, nên chưa lập bản đồ phun cuối cùng.',
               icon=':material/hourglass_top:')
    st.markdown('Hai file để mang ra ruộng khi đi kiểm tra:')
    a, b, _ = st.columns([1.3, 1.5, 2])
    a.download_button('Tải danh sách ô (Excel)', lambda: FL.workbook(cells, FL.summary(cells, j['name'], job[1], kinds, own)),
                      f'danh_sach_o_{stem}.xlsx', icon=':material/table_view:', on_click='ignore', width='stretch',
                      mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    b.download_button('Tải bản đồ các ô ảnh (zip)', lambda: maps(cells.drop(columns='by')), f'ban_do_{stem}.zip', 'application/zip',
                      icon=':material/map:', on_click='ignore', width='stretch')
else:
    final = FL.final_cells(cells)
    st.markdown(' &nbsp; '.join(f'{ui.decision_badge(d)} {FL.cells_and_area(final["decision"], d)}' for d in RESULTS),
                unsafe_allow_html=True)
    ui.figure('flight_overview', [(t, photo(job, c['bands_file'].iloc[0])[::2, ::2], c['decision'].tolist())
                                  for t, c in final.groupby('tile', sort=False)], width='content')
    st.caption(':material/info: ' + note)
    if user['role'] == ST.OPERATOR:
        a, b, _ = st.columns([1.5, 1.5, 1.6])
        a.download_button('Tải bản đồ phun (Excel)', lambda: FL.final_workbook(final, ST.job_log(job), j['name'], job[1],
                                                                               kinds, own),
                          f'ban_do_phun_{stem}.xlsx', icon=':material/table_view:', type='primary', on_click='ignore',
                          mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', width='stretch')
        b.download_button('Tải ảnh bản đồ phun (zip)', lambda: maps(final), f'ban_do_phun_{stem}.zip', 'application/zip',
                          icon=':material/map:', on_click='ignore', width='stretch')
    else:
        st.markdown('Người vận hành xem lại rồi tải bản đồ phun: chọn người vận hành ở ô "Người đang dùng".')

st.header('Nhật ký kiểm tra')
log = ST.job_log(job)
if log.empty:
    st.markdown('Chưa có lần ghi nào.')
else:
    st.dataframe(FL.log_list(log), hide_index=True, width='stretch')
ui.footer()
