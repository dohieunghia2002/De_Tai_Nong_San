"""Process a whole flight: its tiles (a dataset flight, or uploaded band PNGs) -> a decision for every cell -> an Excel
list of the cells to check, to spray and not to spray, and a decision map of every tile. The model runs only when the
button is pressed. Finished tiles are kept, so an interrupted run goes on where it stopped; the results of the last run
stay on the page, also after a visit to another page, and are marked as such when other images are chosen above. Every
finished run is also in the database (demo/store.py), where the review page takes over."""
import importlib.util
import re
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

import core as C
import flight as FL
import pipeline as PL
import store as ST
import ui

PAGE_OF_ONE_TILE = 'Từ ảnh đến quyết định'
REVIEW_PAGE = 'Kiểm tra và lập bản đồ phun'


def duration(seconds):
    return f'{ui.num(seconds, 0)} giây' if seconds < 90 else f'{ui.num(seconds / 60, 1)} phút'


def area(n_tiles):
    return f'{ui.num(n_tiles * FL.TILE_M2, 2)} m²'


@st.cache_resource(max_entries=1, show_spinner='Đang đọc và kiểm tra các file…')
def read_upload(file_ids, _files):
    """The uploaded files by tile, checked once per upload (file_ids); a ValueError is not cached and is raised again."""
    return FL.read_flight([(f.name, f.getvalue()) for f in _files])


ui.need_data()
st.title('Xử lý cả đợt bay')
st.markdown('Đưa vào **các ô ảnh của một đợt bay**. Hệ thống quyết định từng ô 50 cm × 50 cm, rồi xuất hai file để mang ra '
            'ruộng: **danh sách ô CHƯA CHẮC, PHUN, KHÔNG PHUN** (Excel) và **bản đồ quyết định của từng ô ảnh**.')
with st.expander('Quy trình sử dụng cho người vận hành', icon=':material/menu_book:'):
    # the document without its title, its headings at the size of the page's text
    st.markdown(FL.PROCEDURE.read_text(encoding='utf-8').split('\n', 1)[1].replace('\n## ', '\n#### '))
ui.need_model()
if importlib.util.find_spec('openpyxl') is None:  # newer than the rest of requirements.txt: say so before a long run
    st.error('Chưa có thư viện `openpyxl` để ghi file Excel. Chạy `.venv\\Scripts\\python -m pip install -r requirements.txt` '
             'rồi mở lại trang.')
    st.stop()


# ---------------------------------------------------------------- input

st.header('Đầu vào: ảnh của một đợt bay')
ids = ui.dataset_ids()
source = st.segmented_control('Nguồn ảnh', ['dataset', 'upload'], default='dataset', required=True,
                              format_func={'dataset': 'Đợt bay có sẵn trong WeedsGalore',
                                           'upload': 'Upload ảnh của đợt bay'}.get)
tiles, groups, key = [], {}, None  # key: what is chosen, None when there is nothing to run
if source == 'dataset':
    flights = {d: sorted(t for t in ids['test'] if C.tile_date(t) == d) for d in FL.SCOPE}
    key = st.selectbox('Đợt bay', FL.SCOPE, format_func=lambda d: f'{C.date_vi(d)} · {len(flights[d])} ô ảnh')
    tiles, field, day, stem = flights[key], ST.DATASET, key, key
    st.caption('Chỉ dùng các ô ảnh của tập kiểm tra: mô hình đã học hoặc được chọn trên các ô ảnh còn lại của đợt bay.')
else:
    uploads = st.file_uploader('Các file PNG 16 bit của mọi ô ảnh, tên dạng `<mã ô ảnh>_R.png`, `_G.png`, `_B.png`, '
                               '`_NIR.png`, `_RE.png` (chọn hết file trong thư mục bằng Ctrl+A), hoặc file zip chứa '
                               'chúng', type=['png', 'zip'], accept_multiple_files=True)
    if not uploads:
        st.info('Chưa có file. Muốn thử: giải nén `weedsgalore-dataset.zip`, mở thư mục `images` của một ngày bay rồi '
                'chọn các file trong đó.', icon=':material/upload:')
    else:
        try:
            groups, left_out = read_upload(tuple(f.file_id for f in uploads), uploads)
        except ValueError as e:
            problems = str(e).split('\n')
            st.error('Chưa chạy được, hãy sửa rồi upload lại:\n\n' + '\n'.join(f'- {p}' for p in problems[:10])
                     + (f'\n- … và {len(problems) - 10} lỗi khác' if len(problems) > 10 else ''))
        else:
            tiles = list(groups)
            # by content: the same images uploaded again (loose or zipped, in any order) find what is already processed
            key = tuple(sorted((n, hash(data)) for members in groups.values() for n, data in members))
            dates = {m.group() if (m := re.match(r'\d{4}-\d{2}-\d{2}', t)) else None for t in tiles}
            day = dates.pop() if len(dates) == 1 else None
            stem = None
            field = st.text_input('Tên ruộng', 'Ảnh upload', help='Để tìm lại đợt bay này ở trang '
                                                                  f'"{REVIEW_PAGE}".').strip() or 'Ảnh upload'
            if left_out:
                st.warning(FL.left_out_note(left_out) + '.', icon=':material/warning:')


def read_tile(tile):
    """Bands of a tile of the chosen flight, and its dataset split (None: an image that is not in the dataset)."""
    if source == 'dataset':
        return ui.tile(tile)[0], 'test'
    x, _ = PL.read_band_files(groups[tile])
    return x, PL.match_dataset(x, tile, ids)[0]  # not through ui.tile, which would keep every tile in memory


# ---------------------------------------------------------------- run

def process(run, todo, check):
    """Segment, decide and explain the tiles still to do, one by one, with the time left on a progress bar."""
    st.session_state['flight_run'] = run  # from the first tile on, so what is finished survives an interruption
    n, start = len(run['tiles']), time.perf_counter()
    bar = st.progress((n - len(todo)) / n, 'Đang nạp mô hình…')
    tile = todo[0]
    try:
        own = run['own']  # thresholds of a technician, with their model; None: the project's, for each tile its own
        model = ui.model() if own is None else ui.model(own['weights_file'], own['version'])
        test_cells, fold_of = ui.cells(C.MAIN_MODEL, 'test', FL.CELL), ui.locations()[1]
        if run['job'] is None:
            run['job'] = ST.open_job(run['field'], run['day'], same_images=run['stem'] is not None)
        lo, hi = map(np.asarray, ui.band_limits())
        for i, tile in enumerate(todo):
            per_tile = (time.perf_counter() - start) / i if i else FL.measured_seconds()[0]
            k = n - len(todo) + i
            bar.progress(k / n, f'Ô ảnh {k + 1}/{n} ({tile}), còn khoảng {duration(per_tile * (len(todo) - i))}')
            t0 = time.perf_counter()
            x, split = read_tile(tile)
            thr = own or FL.with_source(PL.thresholds(tile, split, test_cells, fold_of), tile, fold_of)
            cells = FL.run_tile(model, x, tile, thr, check)
            ST.save_tile(run['job'], own['id'] if own else ST.add_thresholds(ui.project_model_id(), thr), tile, cells,
                         None if split else groups[tile])  # a tile of the dataset is read from the dataset
            rgb = np.asarray(C.composite(x, (C.R, C.G, C.B), lo, hi))
            run['done'][tile] = {'cells': cells, 'split': split, 'map': FL.tile_map(rgb, cells),
                                 'thumb': rgb[::2, ::2].copy()}  # a view would keep the full image in memory
            run['seconds'] += time.perf_counter() - t0
        ST.finish(run['job'])
    except Exception as err:  # a damaged checkpoint, or too little memory
        st.error(f'Dừng ở ô ảnh `{tile}` ({type(err).__name__}: {err}). Các ô ảnh đã xong được giữ lại. Nếu file '
                 f'`{PL.CKPT.name}` bị hỏng, xóa nó đi: trang sẽ lấy lại từ `ckpts.zip`.')
        st.stop()
    run['finished'] = datetime.now()


if tiles:
    sets = {int(t['id']): t.to_dict() for _, t in ST.threshold_sets().iterrows() if not FL.is_project(t)}
    own = None
    if sets:  # a technician calibrated others: the newest are for new images, the flights of the dataset stay as reported
        chosen = st.selectbox('Mô hình và hai ngưỡng', [None, *sets], index=0 if source == 'dataset' else 1,
                              format_func=lambda i: 'Thiết lập của đề tài' if i is None else ui.thresholds_label(sets[i]))
        own = sets.get(chosen)
    check = st.toggle('Cho mô hình chấm lại các ô CHƯA CHẮC và các ô PHUN sát ngưỡng', value=True,
                      help='Xóa thật các vùng nghi có cỏ khỏi ảnh rồi chạy lại mô hình, để chỉ cho người kiểm tra đúng vùng '
                           f'làm quyết định đổi. Ô PHUN sát ngưỡng là ô mà theo ước lượng, bỏ 1–{FL.CHECK_SPRAY_K} vùng là '
                           'hết PHUN. Tắt đi thì dùng ước lượng nhanh: chạy nhanh hơn nhưng có thể lệch vài vùng. Quyết '
                           'định của các ô không đổi.')
    run = st.session_state.get('flight_run')
    this = key, check, own and own['id']
    if run is None or run['key'] != this:
        run = {'key': this, 'name': FL.flight_name(field, day), 'field': field, 'day': day, 'stem': stem, 'own': own,
               'tiles': tiles, 'job': None, 'done': {}, 'seconds': 0.0, 'finished': None}
    todo = [t for t in tiles if t not in run['done']]
    if todo:
        per_tile, per_defer = FL.measured_seconds()
        st.markdown(f'**{len(tiles)} ô ảnh** ({area(len(tiles))}, {len(tiles) * FL.CELLS_PER_TILE} ô). Dự kiến khoảng '
                    f'{duration(len(todo) * per_tile)}'
                    + (f', cộng khoảng {ui.num(per_defer, 0)} giây cho mỗi ô CHƯA CHẮC và '
                       f'{ui.num(FL.seconds_per_spray_check("cpu"), 0)} giây cho mỗi ô PHUN sát ngưỡng (chạy xong mới biết có '
                       'bao nhiêu ô)' if check else '') + ', theo tốc độ đo trên laptop của đề tài khi cắm điện (chạy pin thì lâu hơn). '
                    'Đang chạy mà bấm nút khác hoặc chuyển trang thì việc chạy dừng lại; phần đã xong vẫn được giữ để chạy '
                    'tiếp.')
        label = f'Chạy {len(tiles)} ô ảnh' if not run['done'] else f'Chạy tiếp {len(todo)} ô ảnh còn lại'
        if st.button(label, type='primary', icon=':material/play_arrow:'):
            process(run, todo, check)
            st.rerun()  # without the button and the progress bar
    else:
        st.success('Đợt bay này đã xử lý xong, kết quả ở dưới.', icon=':material/check_circle:')


# ---------------------------------------------------------------- results of the last finished run

run = st.session_state.get('flight_run')
if run is None or run['finished'] is None:
    ui.footer()
    st.stop()
current = key is not None and run['key'][0] == key  # else these are the results of images chosen earlier
done, tiles = run['done'], run['tiles']
cells = pd.concat([done[t]['cells'] for t in tiles], ignore_index=True)
kinds = [FL.kind(t, done[t]['split']) for t in tiles]
which, when = FL.span([f'`{t}`' for t in tiles]), FL.when(run['finished'])
own, started = run['own'], run['job'][1]

st.header(f'{"Kết quả" if current else "Kết quả của lần chạy trước"}: {run["name"]}')
if not current:
    st.warning(f'Đây là kết quả của **lần chạy trước** ({which}, xong lúc {when}), không phải của ảnh đang chọn ở trên. Khi '
               f'bấm nút chạy, kết quả này nhường chỗ cho kết quả mới; xem lại nó ở trang "{REVIEW_PAGE}".',
               icon=':material/history:')
count = {d: int((cells['decision'] == d).sum()) for d in (C.DEFER, C.SPRAY, C.NO_SPRAY)}
st.markdown(' &nbsp; '.join(f'{ui.decision_badge(d)} {n} ô ({ui.num(n * FL.CELL_CM2 / 1e4, 2)} m²)'
                            for d, n in count.items()), unsafe_allow_html=True)
st.caption(f'{len(tiles)} ô ảnh ({area(len(tiles))}), {which}, xử lý trong {duration(run["seconds"])} trên máy này, xong '
           f'lúc {when}.')
a, b, _ = st.columns([1.3, 1.5, 2])
stem = run['stem'] or f'upload_{run["finished"]:%Y-%m-%d_%Hh%M}'  # two uploads never share their file names
a.download_button('Tải danh sách ô (Excel)',  # both files are made when their button is pressed
                  lambda: FL.workbook(cells, FL.summary(cells, run['name'], started, kinds, own)),
                  f'danh_sach_o_{stem}.xlsx', icon=':material/table_view:', type='primary', on_click='ignore',
                  mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', width='stretch')
b.download_button('Tải bản đồ các ô ảnh (zip)', lambda: FL.maps_zip({t: done[t]['map'] for t in tiles}),
                  f'ban_do_{stem}.zip', 'application/zip', icon=':material/map:', on_click='ignore', width='stretch')
st.caption(f'Kết quả đã được lưu. Khi có người ra xem các ô CHƯA CHẮC, mở trang "{REVIEW_PAGE}" để ghi kết quả và lấy bản đồ '
           'phun cuối cùng.')

if own is not None:
    st.warning(FL.own_note(own), icon=':material/warning:')
elif set(kinds) == {'evaluated'}:
    st.caption(':material/info: ' + FL.scope_note(kinds))
else:
    st.warning(FL.scope_note(kinds), icon=':material/warning:')
evaluated = [t for t, k in zip(tiles, kinds) if k == 'evaluated' and own is None]  # their labels may be in own
r = FL.against_saved(cells[cells['tile'].isin(evaluated)])
if r['cells']:
    st.caption(f':material/fact_check: So với nhãn của bộ dữ liệu ở {len(evaluated)} ô ảnh thuộc tập kiểm tra: bỏ sót '
               f'{r["missed"]}/{r["need"]} ô cần phun'
               + (f', phun nhầm {r["false_spray"]}/{r["no_need"]} ô không cần phun' if r['no_need'] else
                  '; không có ô nào không cần phun')
               + f'. Trùng quyết định đã báo cáo ở {r["same"]}/{r["cells"]} ô (`results/weeds_xai/decisions.csv`). Nhãn của '
               'một ô ảnh không ảnh hưởng đến quyết định của chính ô ảnh đó: hai ngưỡng được hiệu chỉnh bằng nhãn của nửa '
               'vị trí còn lại.')

ui.figure('flight_overview', [(t, done[t]['thumb'], done[t]['cells']['decision'].tolist()) for t in tiles],
          width='content')

st.subheader('Các ô cần người kiểm tra')
if count[C.DEFER]:
    table = FL.cell_list(cells, C.DEFER)
    for c in table.columns[table.columns.str.endswith('(cm²)')]:
        table[c] = table[c].map(lambda v: ui.num(v, 1))
    st.table(table, hide_index=True, height='content' if len(table) <= 10 else 480)  # wraps the sentences
else:
    st.markdown('Đợt bay này không có ô CHƯA CHẮC.')

st.subheader('Bản đồ của một ô ảnh')
to_check = cells[cells['decision'] == C.DEFER].groupby('tile').size()
tile = st.selectbox('Ô ảnh', sorted(tiles, key=lambda t: -to_check.get(t, 0)),  # the tiles with cells to check first
                    format_func=lambda t: f'{t} · {to_check.get(t, 0)} ô CHƯA CHẮC')
st.image(done[tile]['map'])
st.caption(f'Muốn xem đầy đủ lời giải thích của một ô, mở trang "{PAGE_OF_ONE_TILE}" '
           + ('và chọn ô ảnh này.' if done[tile]['split'] else 'và upload 5 file của ô ảnh này ở đó.'))
ui.footer()
