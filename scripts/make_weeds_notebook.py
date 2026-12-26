"""Generate the Colab notebooks with the src/weeds modules embedded, so that they run on Colab without pushing code
to GitHub. Rerun after any change in src/weeds:  python scripts/make_weeds_notebook.py
  notebooks/colab_weeds_pilot.ipynb    train DeepLabv3+, evaluate, decision layer (pilot runs)
  notebooks/colab_weeds_authors.ipynb  evaluate the authors' released checkpoints, decision layer on their model
  notebooks/colab_weeds_mcdropout.ipynb  the authors' MC dropout checkpoints (probabilities and uncertainty maps)
  notebooks/colab_weeds_runs.ipynb     further training runs (seeds, schedules) of src/weeds/runs.py
  notebooks/colab_weeds_runs_rescore.ipynb  their decisions again with the current cell score (CPU, no model run)
  notebooks/colab_weeds_xai.ipynb      explanations of the spraying decisions and their faithfulness (src/weeds/explain.py)
  notebooks/colab_weeds_cfcheck.ipynb  model check of the counterfactual explanations (src/weeds/counterfactual_check.py)
  notebooks/colab_weeds_fill.ipynb     the deletion test and the counterfactual check with the nearest-soil-patch removal
  notebooks/colab_weedmap_data.ipynb   WeedMap, the second dataset: download and prepare the RedEdge tiles (CPU)
  notebooks/colab_weedmap_train.ipynb  WeedMap: data checks, training on 000-002 and 004, test probabilities of 003
  notebooks/colab_weedmap_val.ipynb    WeedMap with 004 as validation set to select the epoch (src/weeds/weedmap_val.py)
  notebooks/colab_weeds_timing.ipynb   time of each step of the system on a T4 GPU (src/weeds/timing.py)
  notebooks/colab_weeds_edges.ipynb    does removing patches without weed raise the cell score? (src/weeds/fake_edges.py)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.weeds.analyze import PRIMARY  # noqa: E402  (names the Drive folders of the runs that depend on it)
from src.weeds.decision import DEFER, NO_SPRAY  # noqa: E402

# e.g. tau0.001_argmax: runs of another primary setting (tau, cell score) go to another Drive folder
TAU_TAG = f"tau{PRIMARY['tau']:g}_{PRIMARY['score']}"
TAU_VI = f"{100 * PRIMARY['tau']:g}".replace('.', ',') + '%'
# decisions and thresholds reported for the authors' 5-band model, so that the XAI notebook checks it explains those.
# Checked before any notebook is written: a stale file must not leave some notebooks with new sources and some with old.
EXPECTED_FILE = ROOT / 'results' / 'weeds_authors' / 'dlv3p_msi_3' / 'go_no_go.json'
EXPECTED = EXPECTED_FILE.read_text(encoding='utf-8') if EXPECTED_FILE.exists() else None
if EXPECTED and json.loads(EXPECTED)['info']['primary_setting'] != PRIMARY:
    sys.exit(f'{EXPECTED_FILE} was computed for another primary setting than {PRIMARY}: rerun src.weeds.analyze for '
             'this model first (see docs/BAN_GIAO_SESSION.md); no notebook was written')
MODULES = ['src/__init__.py'] +[f'src/weeds/{m}.py' for m in ('__init__', 'data', 'model', 'train', 'decision',
                                                                 'analyze', 'authors', 'runs', 'explain',
                                                                 'counterfactual', 'counterfactual_check')]
ZIP_URL = 'https://doidata.gfz.de/weedsgalore_e_celikkan_2024/weedsgalore-dataset.zip'
ZIP_BYTES = 336989804  # size served by GFZ on 2026-10-29

cells = []


def md(text):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)})


def code(text):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': text.strip('\n').splitlines(keepends=True)})


def write_notebook(name, gpu=True, modules=None):
    """Write the cells collected so far as notebooks/<name> and start a new notebook. gpu: Colab opens it on a T4
    runtime; a CPU-only notebook must not ask for one (it would spend the free GPU quota). modules: the sources the
    notebook embeds, for the printed line only (default: MODULES)."""
    nb = {'cells': list(cells), 'metadata': {**({'accelerator': 'GPU'} if gpu else {}),
                                             'colab': {'provenance': [], **({'gpuType': 'T4'} if gpu else {})},
                                             'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                             'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 5}
    for i, c in enumerate(nb['cells']):
        c['id'] = f'cell-{i:02d}'
    out = ROOT / 'notebooks' / name
    out.write_bytes((json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode('utf-8'))  # LF on every OS
    print('wrote', out, '| embedded modules:', ', '.join(modules or MODULES))
    cells.clear()


files = {m: (ROOT / m).read_text(encoding='utf-8') for m in MODULES}


def setup_code(run_lines, run_print, embedded=None):
    """Section 1 of every notebook: mount Drive, write the embedded sources (default: every module of MODULES),
    define run()."""
    return f'''
import os, sys, json
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive')
BASE = Path('/content/drive/MyDrive/De_Tai_Nong_San/weeds_pilot')
DATA_DRIVE = BASE / 'data'
{run_lines.strip()}
for p in (DATA_DRIVE, RUN):
    p.mkdir(parents=True, exist_ok=True)

WORK = Path('/content/weeds_pilot')
FILES = {json.dumps(embedded or files, ensure_ascii=False)}
for rel, text in FILES.items():
    path = WORK / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
os.chdir(WORK)
sys.path.insert(0, str(WORK))
print('Đã ghi', len(FILES), 'file mã nguồn vào', WORK)
{run_print.strip()}

import subprocess
def run(*args):
    """Run a module of the pilot, stream its output, and stop 'Run all' if it fails."""
    p = subprocess.Popen([sys.executable, '-u', '-m', *map(str, args)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='')
    if p.wait() != 0:
        raise RuntimeError(f'Lệnh lỗi (mã {{p.returncode}}). Dừng lại và gửi thông báo lỗi ở trên cho Claude.')
'''


DATA_CODE = f'''
import subprocess
from src.weeds.data import build_npz

ZIP = DATA_DRIVE / 'weedsgalore-dataset.zip'
if not ZIP.exists() or ZIP.stat().st_size != {ZIP_BYTES}:
    subprocess.run(['curl', '-L', '--retry', '3', '-o', str(ZIP), '{ZIP_URL}'], check=True)
assert ZIP.stat().st_size == {ZIP_BYTES}, f'Kích thước file zip không đúng: {{ZIP.stat().st_size}}'

if all((DATA_DRIVE / f'weedsgalore_{{s}}.npz').exists() for s in ('train', 'val', 'test')):
    print('Dữ liệu gọn đã có trên Drive, bỏ qua.')
else:
    build_npz(ZIP, DATA_DRIVE)
'''

def gpu_code(splits):
    """Check the GPU and copy the compact data of `splits` from Drive to the Colab disk."""
    return '''
import shutil, torch
!nvidia-smi -L
print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Chưa có GPU: đổi runtime sang T4 rồi chạy lại mục 1.'
DATA = Path('/content/data')
DATA.mkdir(exist_ok=True)
for s in ''' + repr(tuple(splits)) + ''':
    src = DATA_DRIVE / f'weedsgalore_{s}.npz'
    assert src.exists(), f'Chưa có {src}: chạy Phần A (mục 2) trước.'
    if not (DATA / src.name).exists():
        shutil.copy(src, DATA)
print(sorted(p.name for p in DATA.iterdir()))
'''

md(f'''
# Thí nghiệm thử: WeedsGalore, phân vùng cỏ dại và quyết định phun thuốc

Mục đích: kiểm tra đề tài có khả thi không trước khi đầu tư tiếp. Thí nghiệm gồm ba phần:
1. Huấn luyện DeepLabv3+ dùng ảnh 5 dải phổ, bài toán 3 lớp (nền, ngô, cỏ), theo thiết lập của Celikkan và cộng sự (WACV 2025).
2. Đánh giá trên tập test và so với kết quả trong bài báo (mIoU 82,90%).
3. Tầng quyết định: chia mỗi ô ảnh thành các ô lưới, quyết định **phun / không phun / chưa quyết** bằng conformal. Phương án chính hiệu chỉnh chéo 2 phần theo vị trí trên tập test (4 vị trí hiệu chỉnh cho 4 vị trí còn lại và ngược lại), vì tập val đã dùng để chọn mô hình; hiệu chỉnh trên val là phương án phụ.

**Lần chạy 2:** batch 8 như bài báo (lần 1 dùng batch 2, là mặc định trong code của tác giả), mọi thiết lập khác giữ nguyên lần 1. Kết quả lưu vào thư mục mới `run_dlv3p_msi_seed0_b8`, không ghi đè lần 1 (`run_dlv3p_msi_seed0`). Dữ liệu gọn của lần 1 trên Drive được dùng lại, nên mục 2 sẽ tự bỏ qua.

**Tiêu chí đạt/không đạt** (đề xuất, sửa được trong `src/weeds/analyze.py`): mIoU test ≥ 77,90; lượng thuốc giảm (so với phun toàn ruộng) đạt ít nhất 60% mức giảm tối đa có thể, tức mức giảm khi biết trước ô nào cần phun (ở ngưỡng 1%, mức tối đa là 50% nên tiêu chí này đúng bằng ≥ 30% như ban đầu); tỉ lệ ô "chưa quyết" ≤ 30%. Các tiêu chí này tính ở thiết lập chính: ô lưới 0,5 m, ngưỡng cỏ {TAU_VI}, α = β = 0,1, gộp 3 đợt bay trước khi phun thuốc.

**Cách chạy nhanh nhất:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Ở mục 1, Colab hỏi quyền truy cập Google Drive: bấm đồng ý. Phần tải và chuẩn bị dữ liệu (mục 2) tốn thêm khoảng 5–10 phút GPU. Nếu muốn tiết kiệm hạn mức GPU, chạy mục 1–2 trên runtime CPU trước, rồi đổi sang T4 và Run all; mục 2 sẽ tự bỏ qua vì dữ liệu đã có trên Drive.

- Nếu một bước bị lỗi, "Run all" sẽ dừng ở bước đó. Hãy gửi thông báo lỗi cho Claude.
- Huấn luyện tự dừng an toàn trước khoảng 3,5 giờ và lưu checkpoint lên Drive. Nếu chưa xong, ở phiên sau chạy lại mục 1, 3 rồi 5 để chạy tiếp.
- Giữ tab Colab mở trong lúc chạy, thỉnh thoảng xem qua, vì Colab có thể ngắt kết nối khi trình duyệt không hoạt động lâu.

Kết quả nằm trong `MyDrive/De_Tai_Nong_San/weeds_pilot/run_dlv3p_msi_seed0_b8/`. Mục cuối tạo file `ket_qua_weeds_pilot_b8.zip` để tải về.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên, cả CPU lẫn GPU)')
code(setup_code('''
BATCH = 8  # run 2: the paper's batch size; run 1 used 2 (authors' code default) and lives in run_dlv3p_msi_seed0
RUN = BASE / f'run_dlv3p_msi_seed0_b{BATCH}'  # a new folder, so run 1's train_done.json cannot skip training
RESULTS = Path(f'results/weeds_pilot_b{BATCH}')  # folder inside the downloaded zip; run 1 is in results/weeds_pilot
''', "print('Batch', BATCH, '| thư mục kết quả:', RUN)"))

md('## 2. Phần A: tải và chuẩn bị dữ liệu (runtime CPU)')
code(DATA_CODE)

md('''
## 3. Phần B: kiểm tra GPU và chép dữ liệu về máy Colab

Trước mục này: *Runtime → Change runtime type → T4 GPU*, rồi chạy lại mục 1.
''')
code(gpu_code(('train', 'val', 'test')))

md('''
## 4. Chạy thử (khoảng vài phút)

Chạy 1 epoch chỉ 2 vòng lặp, rồi đánh giá trên 2 ô ảnh. Mục đích là bắt lỗi và kiểm tra bộ nhớ GPU (dòng `peak GPU`) ở **cùng batch 8** với lần huấn luyện thật. Bộ nhớ ước tính khoảng 9–10 GB, T4 có khoảng 15 GB. Kết quả chạy thử để ở `/content/smoke`, không dùng để báo cáo. Nếu báo lỗi hết bộ nhớ (out of memory), dừng lại và báo cho Claude.
''')
code('''
shutil.rmtree('/content/smoke', ignore_errors=True)
run('src.weeds.train', '--data', DATA, '--out', '/content/smoke', '--smoke', '--batch', BATCH)
''')

md('''
## 5. Huấn luyện đầy đủ

Tối đa 200 epoch, dừng sớm nếu mIoU trên val không tăng sau 30 epoch, tự dừng trước 3,5 giờ. Mỗi epoch in ra một dòng gồm loss, mIoU val, thời gian và bộ nhớ GPU. Nếu thấy dòng `time budget ... reached`, ở phiên sau chạy lại mục 1, 3 rồi mục này.
''')
code('''
run('src.weeds.train', '--stage', 'train', '--data', DATA, '--out', RUN, '--batch', BATCH)
''')

md('## 6. Đánh giá trên tập test và lưu xác suất dự đoán (chỉ chạy khi huấn luyện đã xong)')
code('''
done = RUN / 'train_done.json'
if done.exists():
    print(done.read_text())
    run('src.weeds.train', '--stage', 'test', '--data', DATA, '--out', RUN)
else:
    print('Huấn luyện chưa xong: ở phiên sau chạy lại mục 1, 3 rồi 5.')
''')

md('## 7. Tầng quyết định và kết luận đạt/không đạt')
code('''
if (RUN / 'probs_test.npz').exists():
    run('src.weeds.analyze', '--data', DATA, '--out', RUN)
else:
    print('Chưa có xác suất dự đoán: chạy mục 6 trước.')
''')

md('## 8. Đóng gói kết quả (không kèm checkpoint mô hình)')
code('''
import zipfile
ZIP_OUT = BASE / f'ket_qua_weeds_pilot_b{BATCH}.zip'
with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(RUN.iterdir()):
        if f.suffix in ('.json', '.csv', '.npz'):
            z.write(f, RESULTS / f.name)
print('Đã tạo', ZIP_OUT, f'({ZIP_OUT.stat().st_size / 1e6:.1f} MB)')
''')

md('''
**Bước tiếp theo:** tải `ket_qua_weeds_pilot_b8.zip` về, giải nén vào thư mục gốc của repo (sẽ tạo thư mục `results/weeds_pilot_b8/`, không đụng tới kết quả lần 1 trong `results/weeds_pilot/`), rồi nhờ Claude phân tích.
''')

write_notebook('colab_weeds_pilot.ipynb')

# ---------------------------------------------------------------------------------------------------------------------
# Comparison with the paper: the authors' released checkpoints evaluated with our code
# ---------------------------------------------------------------------------------------------------------------------
md('''
# Đối sánh với bài báo gốc: đánh giá mô hình của tác giả bằng code của đề tài

Tác giả WeedsGalore (Celikkan và cộng sự, WACV 2025) công bố sẵn các mô hình DeepLabv3+ đã huấn luyện (`ckpts.zip`, 887 MB, trên trang dữ liệu). Notebook này nạp 4 mô hình (ảnh 5 dải và RGB; bài toán 3 lớp và 6 lớp) vào **đúng hàm đánh giá đã cho ra kết quả lần chạy 2** (`src.weeds.train.evaluate`), rồi so với Bảng 3 và Bảng 4 của bài báo. Mỗi mô hình được đánh giá hai lần:
- **fp32**, như code của tác giả: nếu ra đúng số của bài báo (ví dụ mIoU 82,90 cho ảnh 5 dải, 3 lớp), hàm đánh giá của đề tài được kiểm chứng;
- **fp16**, như lần chạy 2 của đề tài: cho biết riêng phép tính fp16 làm lệch bao nhiêu. Khi đó phần còn lại của chênh lệch 3,65 điểm nằm ở khâu huấn luyện.

Sau đó chạy tầng quyết định (phun / không phun / chưa quyết) trên xác suất fp16 của mô hình tác giả, cùng cách làm với mô hình đề tài tự huấn luyện, để so sánh hai mô hình.

Không huấn luyện gì. Thời gian: tải 887 MB (vài phút, chỉ lần đầu, lưu trên Drive) và đánh giá vài phút trên GPU T4.

**Cách chạy:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Muốn tiết kiệm GPU thì chạy mục 1–3 trên runtime CPU trước (tải dữ liệu và mô hình lên Drive), rồi đổi sang T4 và Run all; các mục đã xong sẽ tự bỏ qua. Nếu một bước bị lỗi, gửi thông báo lỗi cho Claude.

Kết quả nằm trong `MyDrive/De_Tai_Nong_San/weeds_pilot/authors_ckpts/eval/`. Mục cuối tạo file `ket_qua_weeds_authors.zip` để tải về.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên, cả CPU lẫn GPU)')
code(setup_code('''
RUN = BASE / 'authors_ckpts'  # the authors' ckpts.zip and its evaluation, apart from our own training runs
RESULTS = Path('results/weeds_authors')  # folder inside the downloaded zip
''', "print('Thư mục kết quả:', RUN)"))

md('## 2. Phần A: tải và chuẩn bị dữ liệu (runtime CPU; bỏ qua nếu đã có từ notebook thí nghiệm thử)')
code(DATA_CODE)

md('## 3. Phần A: tải mô hình của tác giả lên Drive (runtime CPU, 887 MB, chỉ lần đầu)')
code('''
from src.weeds.authors import CKPT_URL, CKPT_ZIP_BYTES, CKPTS

CKPT_ZIP = RUN / 'ckpts.zip'
if not CKPT_ZIP.exists() or CKPT_ZIP.stat().st_size != CKPT_ZIP_BYTES:
    subprocess.run(['curl', '-L', '--retry', '3', '-o', str(CKPT_ZIP), CKPT_URL], check=True)
assert CKPT_ZIP.stat().st_size == CKPT_ZIP_BYTES, f'Kích thước ckpts.zip không đúng: {CKPT_ZIP.stat().st_size}'
print('ckpts.zip đã có trên Drive:', CKPT_ZIP)
''')

md('''
## 4. Phần B: kiểm tra GPU, chép dữ liệu và mô hình về máy Colab

Trước mục này: *Runtime → Change runtime type → T4 GPU*, rồi chạy lại mục 1.
''')
code(gpu_code(('val', 'test')))
code('''
import zipfile
CKPT_DIR = Path('/content/ckpts')
CKPT_DIR.mkdir(exist_ok=True)
with zipfile.ZipFile(CKPT_ZIP) as z:
    for name in CKPTS:
        member, target = f'ckpts/{name}.pth', CKPT_DIR / f'{name}.pth'
        # a file left half-written by an interrupted extraction has the wrong size and is extracted again
        if not target.exists() or target.stat().st_size != z.getinfo(member).file_size:
            tmp = target.with_suffix('.tmp')
            tmp.write_bytes(z.read(member))
            tmp.replace(target)
print(sorted(p.name for p in CKPT_DIR.iterdir()))
''')

md('''
## 5. Đánh giá 4 mô hình của tác giả và so với bài báo

Mỗi mô hình in một dòng: mIoU test tính bằng fp32 và fp16, mIoU trong bài báo, chênh lệch fp32 so với bài báo, rồi IoU từng lớp (fp32 / bài báo). Chênh lệch cỡ vài phần trăm điểm là bình thường (khác GPU, khác phiên bản PyTorch).
''')
code('''
EVAL = RUN / 'eval'
run('src.weeds.authors', '--data', DATA, '--ckpts', CKPT_DIR, '--out', EVAL)
''')

md('## 6. Tầng quyết định trên mô hình của tác giả (bài toán 3 lớp)')
code('''
for name in ('dlv3p_msi_3', 'dlv3p_rgb_3'):
    print(f'\\n========== {name} ==========')
    run('src.weeds.analyze', '--data', DATA, '--out', EVAL / name)
''')

md('## 7. Đóng gói kết quả (không kèm mô hình; khoảng 100 MB vì có xác suất dự đoán của 2 mô hình 3 lớp)')
code('''
ZIP_OUT = BASE / 'ket_qua_weeds_authors.zip'
with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(EVAL.rglob('*')):
        if f.suffix in ('.json', '.csv', '.npz'):
            z.write(f, RESULTS / f.relative_to(EVAL))
print('Đã tạo', ZIP_OUT, f'({ZIP_OUT.stat().st_size / 1e6:.1f} MB)')
''')

md('''
**Bước tiếp theo:** tải `ket_qua_weeds_authors.zip` về, giải nén vào thư mục gốc của repo (sẽ tạo thư mục `results/weeds_authors/`), rồi nhờ Claude phân tích.
''')

write_notebook('colab_weeds_authors.ipynb')

# ---------------------------------------------------------------------------------------------------------------------
# The authors' probabilistic (MC dropout) checkpoints: an uncertainty baseline for the decision layer
# ---------------------------------------------------------------------------------------------------------------------
md('''
# Mô hình MC dropout của tác giả: bản đồ xác suất và độ bất định

Phản biện của thầy (28/11/2026) đề nghị so tầng quyết định với cách ước lượng độ bất định của chính tác giả WeedsGalore: DeepLabv3+ **MC dropout** (Celikkan và cộng sự, WACV 2025, mục 4.2 và Bảng 6). `ckpts.zip` của tác giả có sẵn hai mô hình này (`dlv3p_do_msi_3`, `dlv3p_do_rgb_3`). Notebook chạy chúng **đúng như tác giả**: dropout p = 0,5 sau 3 khối đầu của ResNet-50, giữ dropout khi suy luận, lấy trung bình softmax của K = 5 lần chạy, dùng entropy của xác suất trung bình làm độ bất định. Kết quả gồm:
- mIoU test, so với Bảng 6 của bài báo (5 dải: 82,94; RGB: 79,81). Vì mỗi lần chạy lấy dropout ngẫu nhiên nên lệch vài phần trăm điểm là bình thường;
- bản đồ xác suất trung bình (cùng dạng với các mô hình khác, để chạy tầng quyết định) và bản đồ entropy, thông tin tương hỗ trên tập test (để Claude so sánh trên máy).

Không huấn luyện gì. Thời gian: vài phút trên GPU T4. `ckpts.zip` (887 MB) dùng lại bản đã tải lên Drive ở notebook `colab_weeds_authors.ipynb`; nếu chưa có thì mục 3 tự tải.

**Cách chạy:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Nếu một bước bị lỗi, gửi thông báo lỗi cho Claude.

Kết quả nằm trong `MyDrive/De_Tai_Nong_San/weeds_pilot/authors_mcdropout/eval/`. Mục 7 tạo file `ket_qua_weeds_mcdropout.zip` để tải về.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên)')
code(setup_code('''
RUN = BASE / 'authors_mcdropout'  # MC dropout evaluation of the authors' probabilistic checkpoints
RESULTS = Path('results/weeds_mcdropout')  # folder inside the downloaded zip
CKPT_ZIP = BASE / 'authors_ckpts' / 'ckpts.zip'  # shared with colab_weeds_authors.ipynb
''', "print('Thư mục kết quả:', RUN)"))

md('## 2. Phần A: tải và chuẩn bị dữ liệu (bỏ qua nếu đã có)')
code(DATA_CODE)

md('## 3. Phần A: mô hình của tác giả trên Drive (887 MB, bỏ qua nếu đã có)')
code('''
from src.weeds.authors import CKPT_URL, CKPT_ZIP_BYTES, MC_CKPTS

CKPT_ZIP.parent.mkdir(parents=True, exist_ok=True)
if not CKPT_ZIP.exists() or CKPT_ZIP.stat().st_size != CKPT_ZIP_BYTES:
    subprocess.run(['curl', '-L', '--retry', '3', '-o', str(CKPT_ZIP), CKPT_URL], check=True)
assert CKPT_ZIP.stat().st_size == CKPT_ZIP_BYTES, f'Kích thước ckpts.zip không đúng: {CKPT_ZIP.stat().st_size}'
print('ckpts.zip đã có trên Drive:', CKPT_ZIP)
''')

md('''
## 4. Phần B: kiểm tra GPU, chép dữ liệu và hai mô hình MC dropout về máy Colab

Trước mục này: *Runtime → Change runtime type → T4 GPU*, rồi chạy lại mục 1.
''')
code(gpu_code(('val', 'test')))
code('''
import zipfile
from src.weeds.authors import MC_CKPTS  # again here: a GPU session may start at this section after mục 1
CKPT_DIR = Path('/content/ckpts')
CKPT_DIR.mkdir(exist_ok=True)
with zipfile.ZipFile(CKPT_ZIP) as z:
    for name in MC_CKPTS:
        member, target = f'ckpts/{name}.pth', CKPT_DIR / f'{name}.pth'
        if not target.exists() or target.stat().st_size != z.getinfo(member).file_size:
            tmp = target.with_suffix('.tmp')
            tmp.write_bytes(z.read(member))
            tmp.replace(target)
print(sorted(p.name for p in CKPT_DIR.iterdir()))
''')

md('''
## 5. Chạy MC dropout (K = 5) trên tập val và test, so với Bảng 6 của bài báo

Mỗi mô hình in một dòng: mIoU test, mIoU trong bài báo và chênh lệch, rồi IoU ngô và cỏ (đề tài / bài báo).
''')
code('''
EVAL = RUN / 'eval'
run('src.weeds.authors', '--data', DATA, '--ckpts', CKPT_DIR, '--out', EVAL, '--mc')
''')

md('## 6. Tầng quyết định trên xác suất trung bình của MC dropout')
code('''
for name in MC_CKPTS:
    print(f'\\n========== {name} ==========')
    run('src.weeds.analyze', '--data', DATA, '--out', EVAL / name)
''')

md('## 7. Đóng gói kết quả (không kèm mô hình; khoảng 150 MB vì có bản đồ xác suất và độ bất định)')
code('''
ZIP_OUT = BASE / 'ket_qua_weeds_mcdropout.zip'
with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(EVAL.rglob('*')):
        if f.suffix in ('.json', '.csv', '.npz'):
            z.write(f, RESULTS / f.relative_to(EVAL))
print('Đã tạo', ZIP_OUT, f'({ZIP_OUT.stat().st_size / 1e6:.1f} MB)')
''')

md('## 8. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md('''
**Bước tiếp theo:** tải `ket_qua_weeds_mcdropout.zip` về thư mục gốc của repo rồi nhờ Claude giải nén (vào `results/weeds_mcdropout/`) và so sánh với tầng quyết định.
''')

write_notebook('colab_weeds_mcdropout.ipynb')

# ---------------------------------------------------------------------------------------------------------------------
# Further training runs: seeds and schedules (src/weeds/runs.py), to explain the gap to the paper
# ---------------------------------------------------------------------------------------------------------------------
sys.path.insert(0, str(ROOT))
from src.weeds.runs import RUNS, fixed  # noqa: E402

SECONDS_PER_EPOCH = 17.5  # run 2 on a Colab T4, batch 8


def label(r):
    """Vietnamese description of a run's schedule, built from its own fields."""
    s = (f"{r['epochs']} epoch cố định" if fixed(r)
         else f"dừng sớm sau {r['patience']} epoch không cải thiện (tối đa {r['epochs']} epoch)")
    return s + (', learning rate giảm dần (cosine)' if r['lr_schedule'] == 'cosine' else ', learning rate không đổi')


def duration(r):
    minutes = round(r['epochs'] * SECONDS_PER_EPOCH / 60)
    return f'khoảng {minutes} phút' if fixed(r) else f'tối đa khoảng {minutes} phút'


run_table = '\n'.join(f"| {i + 1} | `{r['name']}` | {label(r)} | {r['seed']} | {duration(r)} |"
                      for i, r in enumerate(RUNS))
md(f'''
# Huấn luyện thêm: nhiều seed và biến thể, để thu hẹp khoảng cách với bài báo

Lần chạy 2 của đề tài đạt mIoU test 79,25 (1 seed), thấp hơn bài báo 3,65 điểm. Mô hình công bố của tác giả, chạy qua cùng code đánh giá, ra đúng 82,90, nên chênh lệch nằm ở khâu huấn luyện. Code huấn luyện của tác giả chỉ khác code đề tài ở lịch huấn luyện: 100 epoch cố định, không dừng sớm. Notebook này chạy các lần sau theo thứ tự ưu tiên, đều với batch 8 và ảnh 5 dải:

| Thứ tự | Tên | Lịch huấn luyện | Seed | Thời gian ước tính |
| --- | --- | --- | --- | --- |
{run_table}

Mỗi lần chạy: huấn luyện, rồi đánh giá trên tập test và chạy tầng quyết định cho **hai mô hình**: mô hình có mIoU val cao nhất (như lần chạy 2) và mô hình ở epoch cuối. Lý do: lần chạy 2 có val 83,94 nhưng test chỉ 79,25, còn mô hình của tác giả có val 79,53 và test 82,90; chọn epoch có val cao nhất trong nhiều epoch dao động có thể chọn trúng một epoch "may mắn" trên val.

**Thêm ngày 01/12/2026: `es_seed0`.** Thư mục `run_dlv3p_msi_seed0_b8` của lần chạy 2 không còn trên Drive, nên mô hình epoch cuối của nó không đánh giá được. `es_seed0` huấn luyện lại đúng lịch của lần chạy 2 (seed 0). GPU không cho kết quả lặp lại hoàn toàn, nên đây là một mô hình mới; trong bài, `es_seed0` thay hẳn lần chạy 2 (quyết định trước khi huấn luyện). Sáu lần chạy khác đã xong trên Drive và được bỏ qua, nên phiên này chỉ huấn luyện `es_seed0`: **tối đa khoảng 1 giờ GPU, 1 phiên Colab**. (Ban đầu 6 lần chạy cần khoảng 4–4,5 giờ GPU, tức 2 phiên.)

**Cách chạy:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Mỗi phiên tự dừng huấn luyện sau khoảng 3,5 giờ tính từ lúc máy Colab khởi động (chạy lại notebook trên cùng máy không làm đồng hồ đếm lại). Khi thấy dòng "Hết thời gian của phiên này", hôm sau mở lại notebook và **Run all lại**: lần đã xong tự bỏ qua, lần đang dở chạy tiếp từ checkpoint. Cuối notebook có lệnh ghi hết dữ liệu lên Drive; chờ nó xong rồi mới đóng phiên.

- Mỗi lần chạy chiếm khoảng 0,25 GB trên Drive sau khi xong (mô hình tốt nhất và xác suất dự đoán của hai mô hình); trong lúc chạy cần thêm khoảng 0,5 GB cho checkpoint, được xóa khi lần chạy xong. File xóa trên Drive nằm trong Thùng rác 30 ngày: nếu Drive gần đầy, hãy dọn Thùng rác.
- Giữ tab Colab mở trong lúc chạy. Nếu một bước bị lỗi, gửi thông báo lỗi cho Claude.

Kết quả nằm trong `MyDrive/De_Tai_Nong_San/weeds_pilot/runs/`. Mục cuối tạo file `ket_qua_weeds_runs.zip` để tải về.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên)')
code(setup_code('''
RUN = BASE / 'runs'  # one folder per run of src/weeds/runs.py; es_seed0 retrains run 2, whose folder is gone
RESULTS = Path('results/weeds_runs')  # folder inside the downloaded zip
''', "print('Thư mục kết quả:', RUN)"))

md('## 2. Phần A: tải và chuẩn bị dữ liệu (bỏ qua nếu đã có từ các notebook trước)')
code(DATA_CODE)

md('''
## 3. Phần B: kiểm tra GPU và chép dữ liệu về máy Colab

Trước mục này: *Runtime → Change runtime type → T4 GPU*, rồi chạy lại mục 1.
''')
code(gpu_code(('train', 'val', 'test')))
code('''
import time
from src.weeds.runs import RUNS, by_schedule, summarize, train_args

# the session clock counts from the start of this Colab VM, so running the notebook again on it does not reset it
T0 = time.time() - float(Path('/proc/uptime').read_text().split()[0])
SESSION_HOURS = 3.5  # training stops in time to test, analyse, package and sync to Drive before the Colab limit
print(f'Máy Colab này đã chạy {(time.time() - T0) / 3600:.2f} giờ; huấn luyện dừng khi đủ {SESSION_HOURS} giờ.')
''')

md('''
## 4. Chạy thử (chỉ ở phiên đầu, vài phút)

Chạy 1 epoch chỉ 2 vòng lặp với learning rate giảm dần, rồi đánh giá cả mô hình tốt nhất lẫn mô hình epoch cuối, để bắt lỗi trước khi huấn luyện thật. Từ phiên thứ hai trở đi, mục này tự bỏ qua.
''')
code('''
if not any((RUN / r['name'] / 'history.json').exists() for r in RUNS):
    shutil.rmtree('/content/smoke', ignore_errors=True)
    run('src.weeds.train', '--data', DATA, '--out', '/content/smoke', '--smoke', '--batch', 8, '--lr-schedule', 'cosine')
    run('src.weeds.train', '--stage', 'test', '--weights', 'last', '--smoke', '--data', DATA, '--out', '/content/smoke')
else:
    print('Đã có lần chạy bắt đầu từ phiên trước: bỏ qua chạy thử.')
''')

md('''
## 5. Huấn luyện, đánh giá và tầng quyết định cho từng lần chạy

Mỗi epoch in một dòng như notebook thí nghiệm thử. Lần đã xong được bỏ qua. Khi một lần huấn luyện xong: đánh giá mô hình tốt nhất (`best.pt`, giữ lại) và mô hình epoch cuối (kết quả trong thư mục con `last/`), rồi xóa checkpoint `last.pt` (khoảng 0,5 GB).
''')
code('''
def evaluate_models(out):
    """Test and decision layer for the model chosen on validation and for the final-epoch model (each step once)."""
    if not (out / 'go_no_go.json').exists():
        run('src.weeds.train', '--stage', 'test', '--data', DATA, '--out', out)
        run('src.weeds.analyze', '--data', DATA, '--out', out)
    if (out / 'last.pt').exists() and not (out / 'last' / 'go_no_go.json').exists():
        run('src.weeds.train', '--stage', 'test', '--weights', 'last', '--data', DATA, '--out', out)
        run('src.weeds.analyze', '--data', DATA, '--out', out / 'last')

for r in RUNS:
    out = RUN / r['name']
    if not (out / 'train_done.json').exists():
        left = SESSION_HOURS - (time.time() - T0) / 3600
        if left < 0.3:
            print(f'Hết thời gian của phiên này (còn {left:.2f} giờ). Phiên sau: Run all lại, các lần đã xong tự bỏ qua.')
            break
        print()
        print(f"========== {r['name']} | phiên còn {left:.2f} giờ ==========")
        run('src.weeds.train', '--stage', 'train', '--data', DATA, '--out', out, *train_args(r),
            '--budget-hours', f'{left - 0.15:.2f}')  # 0.15 h kept for the two evaluations and packaging
        if not (out / 'train_done.json').exists():
            print(f"{r['name']}: chưa huấn luyện xong, sẽ chạy tiếp từ checkpoint ở phiên sau.")
            break
    evaluate_models(out)  # also completes a run whose evaluation an earlier session left unfinished
    for f in ('last.pt', 'last.tmp'):
        (out / f).unlink(missing_ok=True)
    print(f"{r['name']}: xong.")
''')

md('## 6. Tổng hợp các lần chạy đã xong')
code('''
import pandas as pd
pd.set_option('display.width', 220)
df = summarize({r['name']: RUN / r['name'] for r in RUNS})
if df.empty:
    print('Chưa có lần chạy nào xong.')
else:
    print(df.round(3).to_string(index=False))
    print()
    print('mIoU test theo lịch huấn luyện và cách chọn mô hình (bài báo và mô hình công bố của tác giả: 82,90):')
    print(by_schedule(df).round(2).to_string(index=False))
    df.to_csv(RUN / 'runs_summary.csv', index=False)
if df.attrs['skipped']:
    print('Chưa có kết quả:', ', '.join(df.attrs['skipped']))
''')

md('## 7. Đóng gói kết quả (chỉ file json và csv; mô hình và xác suất dự đoán ở lại trên Drive)')
code('''
import zipfile
ZIP_OUT = BASE / 'ket_qua_weeds_runs.zip'
with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(RUN.rglob('*')):
        if f.suffix in ('.json', '.csv'):
            z.write(f, RESULTS / f.relative_to(RUN))
print('Đã tạo', ZIP_OUT, f'({ZIP_OUT.stat().st_size / 1e6:.1f} MB)')
''')

md('## 8. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()  # checkpoints of 0.5 GB may still be syncing; the next session resumes from them
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md('''
**Bước tiếp theo:** khi mọi lần đã xong (hoặc muốn xem kết quả giữa chừng), tải `ket_qua_weeds_runs.zip` về, giải nén vào thư mục gốc của repo (sẽ tạo thư mục `results/weeds_runs/`), rồi nhờ Claude phân tích.
''')

write_notebook('colab_weeds_runs.ipynb')

# ---------------------------------------------------------------------------------------------------------------------
# Decisions of the further training runs again, with the current cell score (CPU only, no model is run)
# ---------------------------------------------------------------------------------------------------------------------
md(f'''
# Tính lại quyết định phun của các lần tự huấn luyện (chỉ cần CPU)

Từ ngày 15/11/2026, điểm của một ô lưới là **tỉ lệ điểm ảnh mà mô hình xếp vào lớp cỏ** (trước đó là trung bình xác suất cỏ của ô), và ô "cần phun" khi cỏ chiếm từ {TAU_VI} diện tích ô. Notebook này tính lại `decision_metrics.csv` và `go_no_go.json` của các lần tự huấn luyện (`colab_weeds_runs.ipynb`; mỗi lần có mô hình chọn theo val và mô hình epoch cuối) từ bản đồ xác suất đã lưu trên Drive (`probs_val.npz`, `probs_test.npz`), rồi tổng hợp lại `runs_summary.csv`. Không huấn luyện, không chạy mô hình: chỉ cần **CPU**, vài phút. Chạy lại ngày 16/11/2026 vì đã sửa chính sách plug-in ở mức "có cỏ là phun": trước đó nó phun mọi ô.

**Cách chạy:** mở notebook bằng **đúng tài khoản Google đã chạy `colab_weeds_runs.ipynb`**, vì bản đồ xác suất nằm trên Drive của tài khoản đó (mục 2 dừng lại nếu Drive thiếu kết quả). Để runtime mặc định (CPU), *Runtime → Run all*. Mục 5 tạo `ket_qua_weeds_runs_argmax.zip` (chỉ có csv và json).
''')

md('## 1. Kết nối Drive và ghi mã nguồn')
code(setup_code('''
RUN = BASE / 'runs'  # one folder per run of src/weeds/runs.py, written by colab_weeds_runs.ipynb
RESULTS = Path('results/weeds_runs')  # folder inside the downloaded zip
''', "print('Thư mục các lần chạy:', RUN)"))

md('## 2. Kiểm tra Drive có đủ kết quả của các lần chạy')
code('''
from src.weeds.runs import RUNS

# every model of results/weeds_runs: each run's model chosen on validation and its final-epoch model (last/). All are
# recomputed or none: the downloaded results must not mix the two cell scores.
MODEL_DIRS = [d for r in RUNS for d in (RUN / r['name'], RUN / r['name'] / 'last')]
need = ('segmentation_metrics.json', 'probs_val.npz', 'probs_test.npz')
missing = [str(d.relative_to(BASE)) for d in MODEL_DIRS if not all((d / f).exists() for f in need)]
assert not missing, ('Drive này thiếu kết quả hoặc bản đồ xác suất của: ' + ', '.join(missing) + '. Hãy mở notebook '
                     'bằng đúng tài khoản Google đã chạy colab_weeds_runs.ipynb.')
print(f'Drive có đủ {len(MODEL_DIRS)} mô hình của {len(RUNS)} lần chạy.')
''')

md('## 3. Dữ liệu (bỏ qua nếu đã có từ các notebook trước)')
code(DATA_CODE)

md('## 4. Tính lại quyết định của từng mô hình, rồi tổng hợp')
code('''
import shutil
import pandas as pd
from src.weeds.analyze import write_results
from src.weeds.runs import summarize

(BASE / 'ket_qua_weeds_runs_argmax.zip').unlink(missing_ok=True)  # an earlier run's zip must not outlive a failed run
DATA = Path('/content/data')
DATA.mkdir(exist_ok=True)
for s in ('val', 'test'):
    f = DATA_DRIVE / f'weedsgalore_{s}.npz'
    assert f.exists(), f'Chưa có {f}: chạy mục 3 trước.'
    if not (DATA / f.name).exists():
        shutil.copy(f, DATA)
for d in MODEL_DIRS:
    _, verdict = write_results(DATA, d)
    c, i = verdict['checks'], verdict['info']
    print(f"{d.relative_to(RUN)}: {verdict['verdict']}, giảm {c['C2_spray_reduction']['value']:.3f}, chưa chắc "
          f"{c['C3_deferred']['value']:.3f}, bỏ sót {i['missed_need_rate']:.3f}, phun nhầm {i['false_spray_rate']:.3f}")
df = summarize({r['name']: RUN / r['name'] for r in RUNS})
assert len(df) == len(MODEL_DIRS), f'Bảng tổng hợp có {len(df)} dòng thay vì {len(MODEL_DIRS)}: {df.attrs["skipped"]}'
pd.set_option('display.width', 220)
print(df.round(3).to_string(index=False))
df.to_csv(RUN / 'runs_summary.csv', index=False, lineterminator='\\n')  # LF as in the repo, on every OS
''')

md('## 5. Đóng gói kết quả (chỉ file json và csv)')
code('''
import zipfile
ZIP_OUT = BASE / 'ket_qua_weeds_runs_argmax.zip'
with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(RUN.rglob('*')):
        if f.suffix in ('.json', '.csv'):
            z.write(f, RESULTS / f.relative_to(RUN))
print('Đã tạo', ZIP_OUT, f'({ZIP_OUT.stat().st_size / 1e6:.1f} MB)')
''')

md('## 6. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md('''
**Bước tiếp theo:** tải `ket_qua_weeds_runs_argmax.zip` về thư mục gốc của repo rồi nhờ Claude giải nén (vào `results/weeds_runs/`) và kiểm tra.
''')

write_notebook('colab_weeds_runs_rescore.ipynb', gpu=False)

# ---------------------------------------------------------------------------------------------------------------------
# Explanations (XAI) of the spraying decisions and their faithfulness (src/weeds/explain.py)
# ---------------------------------------------------------------------------------------------------------------------
# decisions and thresholds reported for the authors' 5-band model, so that the notebook checks it explains those
# EXPECTED (the go_no_go.json the decisions are checked against) is read and checked at the top of this script

md(f'''
# Giải thích quyết định phun thuốc (XAI) và kiểm chứng độ trung thực của lời giải thích

Mô hình được giải thích: mô hình công bố của tác giả (DeepLabv3+, ảnh 5 dải, 3 lớp; mIoU test 82,90 như bài báo), là mô hình phân vùng chính của đề tài. Các ô được giải thích: 216 ô lưới 0,5 m của 24 ô ảnh test thuộc 3 đợt bay trước khi phun thuốc, với quyết định phun / không phun / chưa chắc ở thiết lập chính: **điểm của ô là tỉ lệ điểm ảnh mà mô hình xếp vào lớp cỏ; ô "cần phun" khi cỏ chiếm từ {TAU_VI} diện tích ô**. Kết quả ghi vào thư mục mới trên Drive `De_Tai_Nong_San/weeds_pilot/xai_authors_msi3_{TAU_TAG}`; kết quả các lần chạy trước giữ nguyên (ngưỡng 1%: `xai_authors_msi3`; ngưỡng 0,1% với điểm cũ là trung bình xác suất cỏ: `xai_authors_msi3_tau0.001`).

Quyết định của một ô chỉ phụ thuộc vào điểm số s = tỉ lệ điểm ảnh của ô được xếp vào lớp cỏ, nên giải thích quyết định là chỉ ra **điểm ảnh nào và dải phổ nào** làm s cao lên. s là phép đếm nên không có đạo hàm: IG và Grad-CAM giải thích **xác suất cỏ trung bình của ô** (đại lượng trơn mà lớp dự đoán lấy từ đó); mọi thứ gắn với quyết định (phép xóa vùng, ô PHUN có đổi không, mức quan trọng từng dải) đo bằng chính s.
- **Integrated Gradients**, so với ảnh "đất trống" (mỗi dải lấy giá trị trung vị của các điểm ảnh nền đất trong tập train): cho mức đóng góp của từng điểm ảnh và từng dải; tổng đóng góp phải bằng xác suất cỏ trung bình của ô ở ảnh thật trừ ở ảnh đất trống.
- **Grad-CAM** trên đặc trưng của bộ giải mã.
- **Các điểm ảnh cỏ** của chính mô hình (bằng nhau thì xét xác suất cỏ), làm mốc so sánh.
- **Mức quan trọng của từng dải phổ:** thay một dải bằng giá trị đất trên cả ô ảnh, xem s giảm bao nhiêu.

**Kiểm chứng độ trung thực** (với các ô PHUN và CHƯA CHẮC): thay các vùng 5 cm × 5 cm mà lời giải thích xếp cao nhất bằng đất (0,5% đến 10% số vùng của ô ảnh), đo s giảm bao nhiêu và quyết định PHUN có đổi không. Đối chứng: thay cùng số vùng **chọn ngẫu nhiên** trên cả ô ảnh, và ngẫu nhiên **ngay trong ô lưới** (10 lần mỗi loại). Lời giải thích trung thực phải làm s giảm mạnh hơn đối chứng ngẫu nhiên.

Quyết định của các ô được tính một lần ở phiên đầu và đối chiếu với kết quả đã báo cáo cho mô hình này (`results/weeds_authors`); nếu lệch, notebook in dòng `WARNING`.

Thời gian: ở ngưỡng 1% (113 ô PHUN và CHƯA CHẮC), thời gian ước tính là khoảng 30–45 phút GPU; phép kiểm chứng chạy trên các ô PHUN và CHƯA CHẮC nên thời gian tăng theo số ô này. Mục 5 in dòng `estimated full run` sau khi chạy thử 1 ô ảnh. Kết quả lưu theo từng ô ảnh, nên nếu bị ngắt thì Run all lại sẽ chạy tiếp.

**Cách chạy:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Mục 8 tạo `ket_qua_weeds_xai_{TAU_TAG}.zip` (khoảng 30–40 MB, có bản đồ giải thích thu nhỏ) khi đã chạy xong. File `ket_qua_weeds_xai.zip` còn trên Drive là của lần chạy trước: đừng tải nhầm.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên)')
code(setup_code(f'''
RUN = BASE / 'xai_authors_msi3_{TAU_TAG}'  # explanations of the authors' 5-band, 3-class model, primary {TAU_TAG}
RESULTS = Path('results/weeds_xai')  # folder inside the downloaded zip
CKPT_ZIP = BASE / 'authors_ckpts' / 'ckpts.zip'  # shared with colab_weeds_authors.ipynb
''', "print('Thư mục kết quả:', RUN)"))

md('## 2. Phần A: tải và chuẩn bị dữ liệu (bỏ qua nếu đã có)')
code(DATA_CODE)

md('## 3. Phần A: tải mô hình của tác giả lên Drive (887 MB, bỏ qua nếu đã có)')
code('''
from src.weeds.authors import CKPT_URL, CKPT_ZIP_BYTES

CKPT_ZIP.parent.mkdir(parents=True, exist_ok=True)
if not CKPT_ZIP.exists() or CKPT_ZIP.stat().st_size != CKPT_ZIP_BYTES:
    subprocess.run(['curl', '-L', '--retry', '3', '-o', str(CKPT_ZIP), CKPT_URL], check=True)
assert CKPT_ZIP.stat().st_size == CKPT_ZIP_BYTES, f'Kích thước ckpts.zip không đúng: {CKPT_ZIP.stat().st_size}'
print('ckpts.zip đã có trên Drive:', CKPT_ZIP)
''')

md('''
## 4. Phần B: kiểm tra GPU, chép dữ liệu và mô hình về máy Colab

Trước mục này: *Runtime → Change runtime type → T4 GPU*, rồi chạy lại mục 1.
''')
code(gpu_code(('train', 'test')))
code('''
import time, zipfile
CKPT = Path('/content/ckpts/dlv3p_msi_3.pth')
CKPT.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(CKPT_ZIP) as z:
    member = 'ckpts/dlv3p_msi_3.pth'
    if not CKPT.exists() or CKPT.stat().st_size != z.getinfo(member).file_size:
        tmp = CKPT.with_suffix('.tmp')
        tmp.write_bytes(z.read(member))
        tmp.replace(CKPT)
# the session clock counts from the start of this Colab VM, so running the notebook again on it does not reset it
T0 = time.time() - float(Path('/proc/uptime').read_text().split()[0])
SESSION_HOURS = 3.5
print(CKPT, f'{CKPT.stat().st_size / 1e6:.0f} MB | máy Colab đã chạy {(time.time() - T0) / 3600:.2f} giờ')
''' + (f'''
EXPECT = Path('/content/expected_go_no_go.json')  # what results/weeds_authors reported for this model
EXPECT.write_text({EXPECTED!r})
EXPECT_ARGS = ['--expect', EXPECT]
''' if EXPECTED else '''
EXPECT_ARGS = []  # no reported results were available when this notebook was generated
'''))

md('''
## 5. Chạy thử trên 1 ô ảnh (vài phút, chỉ ở phiên đầu)

Bắt lỗi và đo thời gian cho 1 ô ảnh với thiết lập đầy đủ. Dòng `estimated full run` cho biết thời gian ước tính của mục 6; dòng `completeness` phải có sai số nhỏ (cỡ 1e-4 trở xuống). Nếu báo lỗi hết bộ nhớ (out of memory) hoặc có dòng `WARNING`, dừng lại và báo cho Claude.
''')
code('''
if (RUN / 'parts').exists() and any((RUN / 'parts').iterdir()):
    print('Đã có kết quả từ phiên trước: bỏ qua chạy thử.')
else:
    shutil.rmtree('/content/xai_smoke', ignore_errors=True)
    run('src.weeds.explain', '--data', DATA, '--ckpt', CKPT, '--out', '/content/xai_smoke', '--limit-tiles', 1,
        *EXPECT_ARGS)
''')

md('## 6. Giải thích toàn bộ 216 ô lưới và kiểm chứng độ trung thực (chạy tiếp được nếu bị ngắt)')
code('''
left = SESSION_HOURS - (time.time() - T0) / 3600
if left < 0.3:
    print(f'Phiên này gần hết giờ (còn {left:.2f} giờ): mở phiên mới rồi Run all lại.')
else:
    run('src.weeds.explain', '--data', DATA, '--ckpt', CKPT, '--out', RUN, '--budget-hours', f'{left - 0.2:.2f}',
        *EXPECT_ARGS)
if not (RUN / 'xai_summary.json').exists():
    print('Chưa xong: ở phiên sau Run all lại, các ô ảnh đã xong được giữ lại.')
''')

md('''
## 7. Kết quả kiểm chứng độ trung thực

`mean_rel_drop`: s giảm trung bình bao nhiêu phần (so với s ban đầu) khi xóa các vùng được xếp cao nhất. `beats_random_*`: tỉ lệ ô mà lời giải thích làm s giảm nhiều hơn đối chứng ngẫu nhiên. `spray_flip_rate`: tỉ lệ ô PHUN không còn là PHUN sau khi xóa.
''')
code('''
import pandas as pd
summary = json.loads((RUN / 'xai_summary.json').read_text()) if (RUN / 'xai_summary.json').exists() else None
if summary:
    check = summary['decision_check'] or {}
    print('Quyết định:', summary['decisions'], '| lệch so với kết quả đã báo cáo:', check.get('max_abs_diff'),
          '| ô đổi quyết định khi chấm lại:', summary['rescored_decision_differs'])
    print('Sai số tổng Integrated Gradients:', summary['ig_completeness_abs_error'])
    rows = [{'method': m, 'fraction': float(f), **v} for m, by_f in summary['faithfulness'].items() for f, v in by_f.items()]
    print(pd.DataFrame(rows).round(3).to_string(index=False))
''')

md('## 8. Đóng gói kết quả (chỉ khi đã chạy xong)')
code(f'''
ZIP_OUT = BASE / 'ket_qua_weeds_xai_{TAU_TAG}.zip'  # named after the run: the zips of earlier runs stay on Drive
if (RUN / 'xai_summary.json').exists():
    with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(RUN.glob('*')):
            if f.suffix in ('.json', '.csv', '.npz'):
                z.write(f, RESULTS / f.name)
    print('Đã tạo', ZIP_OUT, f'({{ZIP_OUT.stat().st_size / 1e6:.1f}} MB)')
else:
    print('Chưa chạy xong nên chưa đóng gói: ở phiên sau Run all lại.')
''')

md('## 9. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md(f'''
**Bước tiếp theo:** tải `ket_qua_weeds_xai_{TAU_TAG}.zip` về, giải nén vào thư mục gốc của repo (sẽ tạo thư mục `results/weeds_xai/`), rồi nhờ Claude phân tích.
''')

write_notebook('colab_weeds_xai.ipynb')

# ---------------------------------------------------------------------------------------------------------------------
# Model check of the counterfactual explanations (src/weeds/counterfactual_check.py)
# ---------------------------------------------------------------------------------------------------------------------
# the decisions, thresholds and bare-soil values of the XAI run, so that the check is on exactly those decisions; only
# when that run used the current primary setting (its xai_config.json says so): checking other decisions is meaningless
XAI_DIR = ROOT / 'results' / 'weeds_xai'
XAI_CONFIG = XAI_DIR / 'xai_config.json'
CF_READY = XAI_CONFIG.exists() and json.loads(XAI_CONFIG.read_text(encoding='utf-8')).get('primary') == PRIMARY
CF_INPUTS = {name: (XAI_DIR / name).read_text(encoding='utf-8') if CF_READY and (XAI_DIR / name).exists() else None
             for name in ('decisions.csv', 'soil_baseline.json')}
if CF_INPUTS['decisions.csv']:
    _dec = [line.split(',') for line in CF_INPUTS['decisions.csv'].splitlines()]
    _col = _dec[0].index('decision')
    N_CHECKED = f"{sum(int(r[_col]) != NO_SPRAY for r in _dec[1:])} ô"
else:
    N_CHECKED = 'các ô'
    print(f'colab_weeds_cfcheck.ipynb: results/weeds_xai holds no XAI run of the primary setting {PRIMARY}; the '
          'notebook stops at section 4 until it is generated again after that run')

md(f'''
# Kiểm chứng giải thích phản thực bằng mô hình

Giải thích phản thực (`src/weeds/counterfactual.py`, chạy trên máy) trả lời câu hỏi: *bỏ ít nhất bao nhiêu vùng cỏ 5 cm × 5 cm thì ô lưới hết PHUN, hoặc thành KHÔNG PHUN?* Câu trả lời đó là **ước lượng**: lấy điểm số của ô trừ đi số điểm ảnh cỏ của các vùng bị bỏ, không chạy lại mô hình. Với điểm cũ (trung bình xác suất cỏ), ước lượng khớp mô hình khoảng 95% ở ngưỡng 1% nhưng chỉ khoảng 85% ở ngưỡng 0,1%, vì xác suất cỏ rất nhỏ của mọi điểm ảnh đất cộng lại đã gần bằng ngưỡng phun.

Thiết lập chính: **điểm của ô là tỉ lệ điểm ảnh mà mô hình xếp vào lớp cỏ; ô "cần phun" khi cỏ chiếm từ {TAU_VI} diện tích ô**. Kết quả ghi vào thư mục mới trên Drive `De_Tai_Nong_San/weeds_pilot/cfcheck_authors_msi3_{TAU_TAG}`.

Notebook này cho **mô hình chấm lại thật**: với mỗi ô PHUN và CHƯA CHẮC ({N_CHECKED}, mô hình công bố của tác giả, đúng các quyết định đã phân tích trong `results/weeds_xai`), lần lượt thay 1, 2, 3, ... vùng nhiều cỏ nhất bằng đất rồi cho mô hình chấm lại ô ảnh, cho đến khi mô hình ra KHÔNG PHUN và đã vượt cả hai số ước lượng thêm 2 vùng (hoặc đã bỏ hết các vùng của ô). Kết quả cho biết, ở từng ô, bỏ đúng các vùng mà lời giải thích chỉ ra thì mô hình đổi quyết định ở vùng thứ mấy, và ước lượng lệch bao nhiêu vùng. Đây là kiểm chứng câu giải thích "bỏ k vùng này thì ô hết phun"; nó không chứng minh k là ít nhất với mô hình, vì một tập vùng khác có thể làm đổi quyết định với ít vùng hơn.

Khối lượng: với điểm cũ, lần kiểm chứng ở ngưỡng 1% (113 ô) cần 2.273 lần chạy mô hình (khoảng 1 giây mỗi ô trên T4), ở ngưỡng 0,1% (182 ô) 5.251 lần (4,9 phút); thời gian tăng theo số ô được kiểm chứng và số vùng phải bỏ ở mỗi ô. Mục 5 in thời gian ước tính sau khi chạy thử 1 ô ảnh. Kết quả lưu theo từng ô ảnh, nên nếu bị ngắt thì Run all lại sẽ chạy tiếp. Chỉ cần tập test (không cần tập train).

**Cách chạy:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Mục 8 tạo `ket_qua_weeds_cfcheck_{TAU_TAG}.zip` (chỉ có csv và json) khi đã chạy xong. File `ket_qua_weeds_cfcheck.zip` còn trên Drive là của lần chạy trước: đừng tải nhầm.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên)')
code(setup_code(f'''
RUN = BASE / 'cfcheck_authors_msi3_{TAU_TAG}'  # model check of the counterfactuals of the authors' 5-band model
RESULTS = Path('results/weeds_cfcheck')  # folder inside the downloaded zip
CKPT_ZIP = BASE / 'authors_ckpts' / 'ckpts.zip'  # shared with colab_weeds_authors.ipynb and colab_weeds_xai.ipynb
''', "print('Thư mục kết quả:', RUN)"))

md('## 2. Phần A: tải và chuẩn bị dữ liệu (bỏ qua nếu đã có)')
code(DATA_CODE)

md('## 3. Phần A: tải mô hình của tác giả lên Drive (887 MB, bỏ qua nếu đã có)')
code('''
from src.weeds.authors import CKPT_URL, CKPT_ZIP_BYTES

CKPT_ZIP.parent.mkdir(parents=True, exist_ok=True)
if not CKPT_ZIP.exists() or CKPT_ZIP.stat().st_size != CKPT_ZIP_BYTES:
    subprocess.run(['curl', '-L', '--retry', '3', '-o', str(CKPT_ZIP), CKPT_URL], check=True)
assert CKPT_ZIP.stat().st_size == CKPT_ZIP_BYTES, f'Kích thước ckpts.zip không đúng: {CKPT_ZIP.stat().st_size}'
print('ckpts.zip đã có trên Drive:', CKPT_ZIP)
''')

md('''
## 4. Phần B: kiểm tra GPU, chép dữ liệu và mô hình về máy Colab

Trước mục này: *Runtime → Change runtime type → T4 GPU*, rồi chạy lại mục 1.
''')
code(gpu_code(('test',)))
code(f'''
import time, zipfile
CKPT = Path('/content/ckpts/dlv3p_msi_3.pth')
CKPT.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(CKPT_ZIP) as z:
    member = 'ckpts/dlv3p_msi_3.pth'
    if not CKPT.exists() or CKPT.stat().st_size != z.getinfo(member).file_size:
        tmp = CKPT.with_suffix('.tmp')
        tmp.write_bytes(z.read(member))
        tmp.replace(CKPT)
# the decisions, thresholds and bare-soil values of results/weeds_xai, embedded when this notebook was generated
CF_INPUTS = {CF_INPUTS!r}
assert all(CF_INPUTS.values()), ('Notebook được sinh khi results/weeds_xai chưa có kết quả XAI của thiết lập chính '
                                 'hiện tại: chạy colab_weeds_xai.ipynb, giải nén kết quả, rồi nhờ Claude sinh lại notebook này.')
INPUTS = Path('/content/cf_inputs')
INPUTS.mkdir(exist_ok=True)
for name, text in CF_INPUTS.items():
    (INPUTS / name).write_text(text)
CF_ARGS = ['--ckpt', CKPT, '--decisions', INPUTS / 'decisions.csv', '--soil', INPUTS / 'soil_baseline.json']
# the session clock counts from the start of this Colab VM, so running the notebook again on it does not reset it
T0 = time.time() - float(Path('/proc/uptime').read_text().split()[0])
SESSION_HOURS = 3.5
print(CKPT, f'{{CKPT.stat().st_size / 1e6:.0f}} MB | máy Colab đã chạy {{(time.time() - T0) / 3600:.2f}} giờ')
''')

md('''
## 5. Chạy thử trên 1 ô ảnh (vài phút, chỉ ở phiên đầu)

Bắt lỗi và đo thời gian. Dòng `estimated full run` cho biết thời gian ước tính của mục 6 (là cận dưới: lâu hơn nếu mô hình cần bỏ nhiều vùng hơn ước lượng). Nếu báo lỗi hết bộ nhớ (out of memory), dừng lại và báo cho Claude.
''')
code('''
if (RUN / 'parts').exists() and any((RUN / 'parts').iterdir()):
    print('Đã có kết quả từ phiên trước: bỏ qua chạy thử.')
else:
    shutil.rmtree('/content/cfcheck_smoke', ignore_errors=True)
    run('src.weeds.counterfactual_check', '--data', DATA, *CF_ARGS, '--out', '/content/cfcheck_smoke',
        '--limit-tiles', 1)
''')

md(f'## 6. Kiểm chứng toàn bộ {N_CHECKED} PHUN và CHƯA CHẮC (chạy tiếp được nếu bị ngắt)')
code('''
left = SESSION_HOURS - (time.time() - T0) / 3600
if left < 0.3:
    print(f'Phiên này gần hết giờ (còn {left:.2f} giờ): mở phiên mới rồi Run all lại.')
else:
    run('src.weeds.counterfactual_check', '--data', DATA, *CF_ARGS, '--out', RUN, '--budget-hours', f'{left - 0.2:.2f}')
if not (RUN / 'cfcheck_summary.json').exists():
    print('Chưa xong: ở phiên sau Run all lại, các ô ảnh đã xong được giữ lại.')
''')

md('''
## 7. Kết quả

`k_not_spray`: bỏ lần lượt các vùng theo lời giải thích thì đến vùng thứ mấy ô hết PHUN; `k_no_spray`: đến vùng thứ mấy ô thành KHÔNG PHUN. `exact`: số ô mà ước lượng đúng bằng mô hình; `estimate_too_small`: số ô mà ước lượng ít vùng hơn mô hình cần (ước lượng lạc quan). `reverts_*`: số ô mà quyết định đổi ngược lại khi bỏ thêm vùng.
''')
code('''
summary = json.loads((RUN / 'cfcheck_summary.json').read_text()) if (RUN / 'cfcheck_summary.json').exists() else None
if summary:
    for key in ('rescored_decision_differs', 'k_not_spray', 'k_not_spray_fragile', 'k_no_spray', 'reverts_to_spray',
                'reverts_from_no_spray', 'curve', 'forward_passes', 'seconds_per_cell'):
        print(key, json.dumps(summary[key], ensure_ascii=False))
''')

md('## 8. Đóng gói kết quả (chỉ khi đã chạy xong)')
code(f'''
ZIP_OUT = BASE / 'ket_qua_weeds_cfcheck_{TAU_TAG}.zip'  # named after the run: the zips of earlier runs stay on Drive
if (RUN / 'cfcheck_summary.json').exists():
    with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(RUN.glob('*')):
            if f.suffix in ('.json', '.csv'):
                z.write(f, RESULTS / f.name)
    print('Đã tạo', ZIP_OUT, f'({{ZIP_OUT.stat().st_size / 1e6:.1f}} MB)')
else:
    print('Chưa chạy xong nên chưa đóng gói: ở phiên sau Run all lại.')
''')

md('## 9. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md(f'''
**Bước tiếp theo:** tải `ket_qua_weeds_cfcheck_{TAU_TAG}.zip` về thư mục gốc của repo rồi nhờ Claude giải nén (vào `results/weeds_cfcheck/`) và phân tích.
''')

write_notebook('colab_weeds_cfcheck.ipynb')

# ---------------------------------------------------------------------------------------------------------------------
# The deletion test and the counterfactual check again with a gentler removal (--fill nearest_soil_patch), asked by
# reviewer 4 of FTNCT-09; protocol frozen on 22/12/2026 (docs/BAN_GIAO_SESSION.md, section 0, item 12). Same model,
# decisions, thresholds and bare-soil values as results/weeds_xai (CF_INPUTS), new Drive folders.
FILL = 'nearest_soil_patch'
md(f'''
# Phép xóa vùng ít làm hỏng ảnh hơn: chạy lại phép thử độ trung thực và kiểm chứng phản thực (theo phản biện #4 của FTNCT-09)

Phản biện #4 lo rằng thay vùng bị xóa bằng **một phổ đất không đổi** tạo ra hình ảnh không có ngoài thực tế, và hỏi các kết luận có còn đúng với cách thay nhẹ hơn không. Notebook này chạy phân tích thêm khi sửa bài. Thiết lập đã khóa ngày 22/12/2026, trước khi viết code và trước mọi kết quả (`docs/BAN_GIAO_SESSION.md`, mục 0, ý 12). Kết quả đã báo cáo giữ nguyên.

**Cách thay mới (`--fill {FILL}`):** mỗi vùng 5 cm × 5 cm bị xóa nhận nguyên nội dung 5 dải của **vùng gần nhất trong cùng ô ảnh mà mô hình không thấy ngô hay cỏ** (đất thật: có vân, bóng, nhiễu như ảnh thật). Vùng vốn toàn đất thì giữ nguyên. Ảnh "đất trống" làm đường cơ sở của IG và phép bỏ từng dải vẫn giữ như cũ.

Mọi thứ khác giống các lần chạy đã báo cáo: mô hình công bố của tác giả (`dlv3p_msi_3`), đúng {N_CHECKED} PHUN và CHƯA CHẮC, quyết định, ngưỡng và phổ đất của `results/weeds_xai` (nhúng sẵn trong notebook), cùng seed và số lần ngẫu nhiên. Notebook chạy hai phần:
1. **Phép thử độ trung thực** (`src.weeds.explain`, mục 6): xóa các vùng mà IG, Grad-CAM, điểm ảnh cỏ của mô hình xếp cao nhất, so với xóa ngẫu nhiên. Ước tính khoảng 30 phút.
2. **Kiểm chứng phản thực** (`src.weeds.counterfactual_check`, mục 7): bỏ lần lượt 1, 2, 3, ... vùng nhiều cỏ nhất của ô rồi cho mô hình chấm lại. Ước tính khoảng 4 phút.

Kết quả ghi vào hai thư mục mới trên Drive: `De_Tai_Nong_San/weeds_pilot/xai_authors_msi3_{TAU_TAG}_soilpatch` và `.../cfcheck_authors_msi3_{TAU_TAG}_soilpatch`. Kết quả lưu theo từng ô ảnh, nên nếu bị ngắt thì Run all lại sẽ chạy tiếp.

**Cách chạy:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Ở mục 1, Colab hỏi quyền truy cập Google Drive: bấm đồng ý. Notebook dùng lại dữ liệu gọn, file zip của bộ dữ liệu và `ckpts.zip` đã có trên Drive từ các notebook trước; nếu chưa có thì tự tải. Mục 9 tạo `ket_qua_weeds_fill_{TAU_TAG}.zip` khi cả hai phần đã chạy xong. Nếu một bước bị lỗi, "Run all" sẽ dừng ở bước đó: gửi thông báo lỗi cho Claude.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên)')
code(setup_code(f'''
RUN = BASE / 'xai_authors_msi3_{TAU_TAG}_soilpatch'  # deletion test with the nearest all-soil patch
RUN_CF = BASE / 'cfcheck_authors_msi3_{TAU_TAG}_soilpatch'  # counterfactual check with the same removal
RUN_CF.mkdir(parents=True, exist_ok=True)
RESULTS = Path('results/weeds_xai_soilpatch')  # folders inside the downloaded zip
RESULTS_CF = Path('results/weeds_cfcheck_soilpatch')
CKPT_ZIP = BASE / 'authors_ckpts' / 'ckpts.zip'  # shared with colab_weeds_authors.ipynb, _xai and _cfcheck
FILL = {FILL!r}
''', "print('Thư mục kết quả:', RUN, '|', RUN_CF)"))

md('## 2. Phần A: tải và chuẩn bị dữ liệu (bỏ qua nếu đã có)')
code(DATA_CODE)

md('## 3. Phần A: tải mô hình của tác giả lên Drive (887 MB, bỏ qua nếu đã có)')
code('''
from src.weeds.authors import CKPT_URL, CKPT_ZIP_BYTES

CKPT_ZIP.parent.mkdir(parents=True, exist_ok=True)
if not CKPT_ZIP.exists() or CKPT_ZIP.stat().st_size != CKPT_ZIP_BYTES:
    subprocess.run(['curl', '-L', '--retry', '3', '-o', str(CKPT_ZIP), CKPT_URL], check=True)
assert CKPT_ZIP.stat().st_size == CKPT_ZIP_BYTES, f'Kích thước ckpts.zip không đúng: {CKPT_ZIP.stat().st_size}'
print('ckpts.zip đã có trên Drive:', CKPT_ZIP)
''')

md('''
## 4. Phần B: kiểm tra GPU, chép dữ liệu, mô hình và các quyết định đã phân tích về máy Colab

Trước mục này: *Runtime → Change runtime type → T4 GPU*, rồi chạy lại mục 1. Quyết định, ngưỡng và phổ đất của `results/weeds_xai` được chép vào thư mục kết quả, để phép thử độ trung thực giải thích đúng các quyết định đó (không tính lại).
''')
code(gpu_code(('test',)))
code(f'''
import time, zipfile
CKPT = Path('/content/ckpts/dlv3p_msi_3.pth')
CKPT.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(CKPT_ZIP) as z:
    member = 'ckpts/dlv3p_msi_3.pth'
    if not CKPT.exists() or CKPT.stat().st_size != z.getinfo(member).file_size:
        tmp = CKPT.with_suffix('.tmp')
        tmp.write_bytes(z.read(member))
        tmp.replace(CKPT)
# the decisions, thresholds and bare-soil values of results/weeds_xai, embedded when this notebook was generated
CF_INPUTS = {CF_INPUTS!r}
assert all(CF_INPUTS.values()), ('Notebook được sinh khi results/weeds_xai chưa có kết quả XAI của thiết lập chính '
                                 'hiện tại: nhờ Claude sinh lại notebook này.')
INPUTS = Path('/content/fill_inputs')
INPUTS.mkdir(exist_ok=True)
for name, text in CF_INPUTS.items():
    (INPUTS / name).write_text(text)

def seed_folder(folder):
    """The XAI run explains the decisions of results/weeds_xai: give the folder its decisions and soil values."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in CF_INPUTS.items():
        if not (folder / name).exists():
            (folder / name).write_text(text)
        assert (folder / name).read_text() == text, f'{{folder / name}} khác bản đã phân tích: dùng thư mục mới.'

seed_folder(RUN)
CF_ARGS = ['--ckpt', CKPT, '--decisions', INPUTS / 'decisions.csv', '--soil', INPUTS / 'soil_baseline.json',
           '--fill', FILL]
# the session clock counts from the start of this Colab VM, so running the notebook again on it does not reset it
T0 = time.time() - float(Path('/proc/uptime').read_text().split()[0])
SESSION_HOURS = 3.5
print(CKPT, f'{{CKPT.stat().st_size / 1e6:.0f}} MB | máy Colab đã chạy {{(time.time() - T0) / 3600:.2f}} giờ')
''')

md('''
## 5. Chạy thử cả hai phần trên 1 ô ảnh (vài phút, chỉ ở phiên đầu)

Bắt lỗi và đo thời gian. Hai dòng `estimated full run` cho thời gian ước tính của mục 6 và mục 7. Nếu báo lỗi hết bộ nhớ (out of memory), dừng lại và báo cho Claude.
''')
code('''
if (RUN / 'parts').exists() and any((RUN / 'parts').iterdir()):
    print('Đã có kết quả từ phiên trước: bỏ qua chạy thử.')
else:
    for d in ('/content/xai_fill_smoke', '/content/cf_fill_smoke'):
        shutil.rmtree(d, ignore_errors=True)
    seed_folder(Path('/content/xai_fill_smoke'))
    run('src.weeds.explain', '--data', DATA, '--ckpt', CKPT, '--out', '/content/xai_fill_smoke', '--fill', FILL,
        '--limit-tiles', 1)
    run('src.weeds.counterfactual_check', '--data', DATA, *CF_ARGS, '--out', '/content/cf_fill_smoke',
        '--limit-tiles', 1)
''')

md('## 6. Phép thử độ trung thực với cách thay mới (khoảng 30 phút, chạy tiếp được nếu bị ngắt)')
code('''
left = SESSION_HOURS - (time.time() - T0) / 3600
if (RUN / 'xai_summary.json').exists():
    print('Đã xong từ phiên trước.')
elif left < 0.3:
    print(f'Phiên này gần hết giờ (còn {left:.2f} giờ): mở phiên mới rồi Run all lại.')
else:
    run('src.weeds.explain', '--data', DATA, '--ckpt', CKPT, '--out', RUN, '--fill', FILL, '--budget-hours',
        f'{left - 0.25:.2f}')
if not (RUN / 'xai_summary.json').exists():
    print('Chưa xong: ở phiên sau Run all lại, các ô ảnh đã xong được giữ lại.')
''')

md(f'## 7. Kiểm chứng phản thực với cách thay mới ({N_CHECKED} PHUN và CHƯA CHẮC, khoảng 4 phút)')
code('''
left = SESSION_HOURS - (time.time() - T0) / 3600
if (RUN_CF / 'cfcheck_summary.json').exists():
    print('Đã xong từ phiên trước.')
elif left < 0.2:
    print(f'Phiên này gần hết giờ (còn {left:.2f} giờ): mở phiên mới rồi Run all lại.')
else:
    run('src.weeds.counterfactual_check', '--data', DATA, *CF_ARGS, '--out', RUN_CF, '--budget-hours',
        f'{left - 0.15:.2f}')
if not (RUN_CF / 'cfcheck_summary.json').exists():
    print('Chưa xong: ở phiên sau Run all lại, các ô ảnh đã xong được giữ lại.')
''')

md('''
## 8. Kết quả

Phép thử độ trung thực: `mean_rel_drop` là s giảm trung bình bao nhiêu phần khi xóa các vùng được xếp cao nhất; `beats_random_*` là tỉ lệ ô mà lời giải thích làm s giảm nhiều hơn đối chứng ngẫu nhiên. Kiểm chứng phản thực: `k_not_spray` là bỏ đến vùng thứ mấy thì ô hết PHUN. Dòng `tiles_filled_with_bare_soil_instead` liệt kê các ô ảnh không có vùng toàn đất nào (khi đó dùng phổ đất cũ); nên là danh sách rỗng. Claude so các số này với kết quả đã báo cáo khi nhận gói kết quả.
''')
code('''
import pandas as pd
if (RUN / 'xai_summary.json').exists():
    s = json.loads((RUN / 'xai_summary.json').read_text())
    print('Quyết định:', s['decisions'], '| ô đổi quyết định khi chấm lại:', s['rescored_decision_differs'],
          '| tiles_filled_with_bare_soil_instead:', s['tiles_filled_with_bare_soil_instead'])
    rows = [{'method': m, 'fraction': float(f), **v} for m, by_f in s['faithfulness'].items() for f, v in by_f.items()]
    print(pd.DataFrame(rows).round(3).to_string(index=False))
if (RUN_CF / 'cfcheck_summary.json').exists():
    s = json.loads((RUN_CF / 'cfcheck_summary.json').read_text())
    print('tiles_filled_with_bare_soil_instead:', s['tiles_filled_with_bare_soil_instead'])
    for key in ('rescored_decision_differs', 'k_not_spray', 'k_not_spray_fragile', 'k_no_spray', 'reverts_to_spray',
                'curve', 'forward_passes', 'seconds_per_cell'):
        print(key, json.dumps(s[key], ensure_ascii=False))
''')

md('## 9. Đóng gói kết quả (chỉ khi cả hai phần đã chạy xong)')
code(f'''
ZIP_OUT = BASE / 'ket_qua_weeds_fill_{TAU_TAG}.zip'
if (RUN / 'xai_summary.json').exists() and (RUN_CF / 'cfcheck_summary.json').exists():
    with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
        for folder, rel, kinds in ((RUN, RESULTS, ('.json', '.csv', '.npz')), (RUN_CF, RESULTS_CF, ('.json', '.csv'))):
            for f in sorted(folder.glob('*')):
                if f.suffix in kinds:
                    z.write(f, rel / f.name)
    print('Đã tạo', ZIP_OUT, f'({{ZIP_OUT.stat().st_size / 1e6:.1f}} MB)')
else:
    print('Chưa chạy xong cả hai phần nên chưa đóng gói: ở phiên sau Run all lại.')
''')

md('## 10. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md(f'''
**Bước tiếp theo:** tải `ket_qua_weeds_fill_{TAU_TAG}.zip` (trong `MyDrive/De_Tai_Nong_San/weeds_pilot/`) về thư mục gốc của repo rồi nhờ Claude giải nén (vào `results/weeds_xai_soilpatch/` và `results/weeds_cfcheck_soilpatch/`) và so với kết quả đã báo cáo.
''')

write_notebook('colab_weeds_fill.ipynb')

# ---------------------------------------------------------------------------------------------------------------------
# WeedMap, the second dataset (src/weeds/weedmap.py): download and prepare the RedEdge tiles on a CPU runtime. Only the
# modules it needs are embedded, so the other notebooks do not change.
WEEDMAP_MODULES = ['src/__init__.py', 'src/weeds/__init__.py', 'src/weeds/weedmap.py']
weedmap_files = {m: (ROOT / m).read_text(encoding='utf-8') for m in WEEDMAP_MODULES}

md('''
# WeedMap (bộ dữ liệu thứ hai): tải và chuẩn bị dữ liệu (runtime CPU)

Mục đích: chuẩn bị dữ liệu của bộ dữ liệu thứ hai, để chạy tầng quyết định theo đúng thiết lập đã khóa trên WeedsGalore (`docs/BAN_GIAO_SESSION.md`, mục 0, ý 9). Dữ liệu là 5 ảnh ghép RedEdge-M (000–004, Rheinbach, Đức, bay ngày 18/9/2017), 5 dải B, G, R, RE, NIR, nhãn nền / cây / cỏ. Giữ cách chia của tác giả: huấn luyện 000, 001, 002, 004; kiểm tra 003.

**Cách chạy:** notebook này chỉ cần CPU. Chọn *Runtime → Change runtime type → CPU*, rồi *Runtime → Run all*. Ở mục 1, Colab hỏi quyền truy cập Google Drive: bấm đồng ý.

- Mục 2 tải `Tiles.zip` (2,3 GB) từ kho ETH Research Collection về ổ đĩa của Colab (không lưu lên Drive), rồi kiểm kích thước và mã MD5. Thời gian tải tùy máy chủ ETH, thường vài phút. Nếu bị ngắt giữa chừng, chạy lại mục 2: phần đã tải được giữ lại và tải tiếp; nếu file tải về bị hỏng, nó tự bị xóa và lần chạy lại sẽ tải từ đầu.
- Mục 3 chỉ giải nén phần RedEdge, kiểm dữ liệu (số ô ảnh hiệu dụng so với README, nhãn dạng chỉ số so với ảnh nhãn màu, kiểu dữ liệu từng dải), rồi ghi 5 file `weedmap_<ảnh ghép>.npz` và `prep_summary.json` lên Drive, thư mục `MyDrive/De_Tai_Nong_San/weedmap/data/`.
- Nếu một bước bị lỗi, "Run all" sẽ dừng ở bước đó. Hãy gửi thông báo lỗi cho Claude.

Mục cuối tạo `ket_qua_weedmap_data.zip` (chỉ có `prep_summary.json`, vài KB). Tải về và gửi cho Claude kiểm trước khi huấn luyện.
''')

md('## 1. Kết nối Drive và ghi mã nguồn')
code(f'''
import os, sys, json, subprocess, zipfile
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive')
WM = Path('/content/drive/MyDrive/De_Tai_Nong_San/weedmap')
DATA_WM = WM / 'data'
DATA_WM.mkdir(parents=True, exist_ok=True)
WORK = Path('/content/weedmap_src')
FILES = {json.dumps(weedmap_files, ensure_ascii=False)}
for rel, text in FILES.items():
    path = WORK / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
os.chdir(WORK)
sys.path.insert(0, str(WORK))
print('Đã ghi', len(FILES), 'file mã nguồn vào', WORK, '| dữ liệu gọn sẽ ở', DATA_WM)

def run(*args):
    """Run a module, stream its output, and stop 'Run all' if it fails."""
    p = subprocess.Popen([sys.executable, '-u', '-m', *map(str, args)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='')
    if p.wait() != 0:
        raise RuntimeError(f'Lệnh lỗi (mã {{p.returncode}}). Dừng lại và gửi thông báo lỗi ở trên cho Claude.')
''')

md('## 2. Tải `Tiles.zip` và kiểm kích thước, mã MD5')
code('''
from src.weeds.weedmap import MAPS, fetch

ZIP = Path('/content/Tiles.zip')
# curl resumes a partial file, retries a busy server, never saves an error page (--fail); a file that fails the size
# or MD5 check is deleted, so that running this cell again starts the download again
fetch(ZIP)
print('Đã tải và kiểm MD5:', ZIP, f'({ZIP.stat().st_size / 1e9:.2f} GB)')
''')

md('## 3. Giải nén phần RedEdge, kiểm dữ liệu và ghi dữ liệu gọn lên Drive (vài phút)')
code('''
from src.weeds.weedmap import PREP_VERSION

SUMMARY = DATA_WM / 'prep_summary.json'
done = SUMMARY.exists() and json.loads(SUMMARY.read_text()).get('prep_version') == PREP_VERSION
if done and all((DATA_WM / f'weedmap_{m}.npz').exists() for m in MAPS):
    print('Dữ liệu gọn (phiên bản', PREP_VERSION, ') đã có trên Drive, bỏ qua.')
else:
    if SUMMARY.exists():
        print('Dữ liệu trên Drive thuộc phiên bản cũ: chuẩn bị lại và ghi đè.')
    run('src.weeds.weedmap', '--zip', ZIP, '--work', '/content/weedmap', '--out', DATA_WM)
''')

md('## 4. Xem kết quả kiểm và đóng gói `prep_summary.json`')
code('''
s = json.loads((DATA_WM / 'prep_summary.json').read_text())
print('Phiên bản', s['prep_version'], '| nhãn:', json.dumps(s['labels'], ensure_ascii=False))
for m, v in s['maps'].items():
    print(m, v['role'], '| phía hợp lệ của mặt nạ:', v['mask']['valid_value'], v['mask']['black_share'],
          '| ô ảnh hiệu dụng', v['effective_tiles'], '(README', v['effective_tiles_readme'], ')',
          '| tỉ lệ cây', round(v['shares_of_labelled']['crop'], 4), '| tỉ lệ cỏ', round(v['shares_of_labelled']['weed'], 4))
ZIP_OUT = WM / 'ket_qua_weedmap_data.zip'
with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    z.write(DATA_WM / 'prep_summary.json', 'results/weedmap/prep_summary.json')
print('Đã tạo', ZIP_OUT)
''')

md('## 5. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md('''
**Bước tiếp theo:** tải `ket_qua_weedmap_data.zip` (trong `MyDrive/De_Tai_Nong_San/weedmap/`) về thư mục gốc của repo rồi nhờ Claude kiểm. Chỉ khi các phép kiểm ổn mới chuyển sang notebook huấn luyện.
''')

write_notebook('colab_weedmap_data.ipynb', gpu=False, modules=WEEDMAP_MODULES)

# ---------------------------------------------------------------------------------------------------------------------
# WeedMap, step (b): checks before training, training on 000, 001, 002, 004 and the test probabilities of 003
# (src/weeds/weedmap_train.py). It embeds only the modules it needs, so the other notebooks do not change.
WEEDMAP_TRAIN_MODULES = ['src/__init__.py'] + [f'src/weeds/{m}.py' for m in ('__init__', 'data', 'model', 'train',
                                                                              'weedmap', 'weedmap_train')]
weedmap_train_files = {m: (ROOT / m).read_text(encoding='utf-8') for m in WEEDMAP_TRAIN_MODULES}

md('''
# WeedMap (bộ dữ liệu thứ hai): huấn luyện DeepLabv3+ và lưu bản đồ xác suất của ảnh ghép kiểm tra

Bước (b) của phương án B1 (`docs/BAN_GIAO_SESSION.md`, mục 0, ý 9). Thiết lập đã khóa trước khi có bất kỳ kết quả nào trên WeedMap và không chỉnh theo kết quả:
- **Dữ liệu:** 5 ảnh ghép RedEdge-M mà `colab_weedmap_data.ipynb` đã ghi lên Drive (`MyDrive/De_Tai_Nong_San/weedmap/data/`). Cách chia của tác giả: huấn luyện trên 000, 001, 002, 004 (455 ô ảnh), kiểm tra trên 003 (102 ô ảnh).
- **Mô hình và cách huấn luyện như các lần tự huấn luyện trên WeedsGalore:** DeepLabv3+ ResNet-50 nhận 5 dải (B, G, R, RE, NIR), batch 8, Adam lr 0,001 không đổi, seed 0, fp16, nhiễu Gauss độ lệch chuẩn 1/25 trên ảnh đã đưa về [0, 1].
- **Khác WeedsGalore vì dữ liệu khác:** dải phổ 8 bit nên chia 255; ô ảnh 360 × 480 không vuông nên chỉ lật và xoay 180° (không xoay 90°); điểm ảnh ngoài vùng có dữ liệu không tính vào hàm mất mát và độ đo.
- **Không có tập val, không chọn epoch:** huấn luyện đúng 100 epoch, đánh giá mô hình ở epoch cuối. Mô hình chỉ chạy trên ảnh ghép kiểm tra 003 một lần, sau khi huấn luyện xong (phần chạy thử dùng ô ảnh huấn luyện).

Các bước:
1. **Kiểm dữ liệu trước khi huấn luyện** (mục 2, vài phút, không cần GPU): kiểu và kích thước mảng, số ô ảnh và số điểm ảnh từng lớp so với `prep_summary.json` (sai thì dừng). Thêm hai phép kiểm chỉ ghi lại, không dừng notebook và không đổi thiết lập: số ô ảnh có nhãn cây hoặc cỏ của từng ảnh ghép, so với số ô ảnh hiệu dụng trong README (107/90/145/94/61); mép các ô ảnh nằm cạnh nhau trong lưới có liền nhau không (xác nhận cách đánh số ô ảnh mà bước (c) dùng để chia bàn cờ).
2. **Chạy thử 2 vòng lặp, rồi huấn luyện 100 epoch** (mục 4–5). Ước tính khoảng 1 giờ GPU T4 (suy từ thời gian một epoch trên WeedsGalore, chưa đo trên WeedMap); dòng in ra sau epoch đầu cho thời gian thật.
3. **Đánh giá mô hình epoch cuối trên 003** (mục 6): mIoU chỉ tính trên điểm ảnh hợp lệ; lưu bản đồ xác suất và nhãn của 003 cho tầng quyết định chạy trên máy (bước c).

**Cách chạy:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Ở mục 1, Colab hỏi quyền truy cập Google Drive: bấm đồng ý. Muốn xem kết quả kiểm dữ liệu mà chưa tốn GPU thì chạy trên runtime CPU trước (Run all sẽ dừng ở mục 3 vì chưa có GPU), rồi đổi sang T4 và Run all.

- Huấn luyện tự dừng an toàn khi máy Colab đã chạy khoảng 3,5 giờ và lưu checkpoint lên Drive (10 epoch một lần và khi dừng). Nếu chưa xong, ở phiên sau Run all lại: huấn luyện chạy tiếp từ checkpoint, phần chạy thử tự bỏ qua.
- Drive cần trống ít nhất khoảng 1,1 GB: checkpoint `last.pt` khoảng 0,5 GB (giữ lại sau khi xong, vì đó là mô hình được đánh giá), lúc lưu có thêm một bản tạm cùng cỡ, bản đồ xác suất vài chục MB. Checkpoint được lưu đè khoảng 10 lần; bản bị thay có thể nằm trong Thùng rác của Drive 30 ngày và vẫn tính vào dung lượng (tới khoảng 5 GB). Nếu Drive gần đầy, dọn Thùng rác trước khi chạy.
- Giữ tab Colab mở trong lúc chạy. Nếu một bước bị lỗi, "Run all" sẽ dừng ở bước đó: gửi thông báo lỗi cho Claude.

Kết quả nằm trong `MyDrive/De_Tai_Nong_San/weedmap/run_dlv3p_msi_e100_seed0/`. Mục 7 tạo `ket_qua_weedmap_train.zip` để tải về.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên, cả CPU lẫn GPU)')
code(f'''
import os, sys, json, shutil, subprocess, time, zipfile
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive')
WM = Path('/content/drive/MyDrive/De_Tai_Nong_San/weedmap')
DATA_WM = WM / 'data'  # weedmap_<map>.npz and prep_summary.json, written by colab_weedmap_data.ipynb
RUN = WM / 'run_dlv3p_msi_e100_seed0'  # this training run: checkpoint, history, test results
RESULTS = Path('results/weedmap/dlv3p_msi_e100_seed0')  # folder inside the downloaded zip
assert (DATA_WM / 'prep_summary.json').exists(), f'Chưa có dữ liệu gọn trong {{DATA_WM}}: chạy colab_weedmap_data.ipynb trước.'
RUN.mkdir(parents=True, exist_ok=True)
WORK = Path('/content/weedmap_train_src')
FILES = {json.dumps(weedmap_train_files, ensure_ascii=False)}
for rel, text in FILES.items():
    path = WORK / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
os.chdir(WORK)
sys.path.insert(0, str(WORK))
print('Đã ghi', len(FILES), 'file mã nguồn vào', WORK, '| kết quả ở', RUN)

def run(*args):
    """Run a module, stream its output, and stop 'Run all' if it fails."""
    p = subprocess.Popen([sys.executable, '-u', '-m', *map(str, args)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='')
    if p.wait() != 0:
        raise RuntimeError(f'Lệnh lỗi (mã {{p.returncode}}). Dừng lại và gửi thông báo lỗi ở trên cho Claude.')
''')

md('''
## 2. Chép dữ liệu về máy Colab và kiểm dữ liệu trước khi huấn luyện (CPU hoặc GPU, vài phút)

Nếu mảng dữ liệu sai kiểu, sai kích thước hoặc không khớp `prep_summary.json`, mục này báo lỗi và dừng. Nếu không, mỗi ảnh ghép in:
- một dòng: số ô ảnh, số ô ảnh có nhãn cây hoặc cỏ (so với số ô ảnh hiệu dụng trong README), số ô ảnh có cỏ;
- hai dòng về mép ô ảnh (ngang, dọc): độ lệch trung bình, theo giá trị điểm ảnh 0–255, giữa hai hàng điểm ảnh gặp nhau ở mép hai ô kề nhau (`seam`), giữa hai hàng điểm ảnh sát nhau bên trong một ô (`inside a tile`), và giữa mép một ô với mép ô cách nó một ô (`two tiles apart`). Dòng ghi `joined` khi `seam` gần `inside a tile` hơn gần `two tiles apart` (điều mong đợi nếu cách đánh số ô ảnh đúng), `NOT joined` khi ngược lại, `not measured` khi không có cặp ô kề nhau nào có điểm ảnh hợp lệ ở mép.

Ba dòng cuối: số ô ảnh có nhãn cây hoặc cỏ có trùng số trong README ở cả 5 ảnh ghép không (`True`/`False`); cả 10 dòng mép có ghi `joined` không; nơi ghi `data_checks.json`. Kết quả nào cũng không dừng notebook và không đổi thiết lập; `data_checks.json` nằm trong gói kết quả để Claude đọc.
''')
code('''
from src.weeds.weedmap import MAPS

DATA = Path('/content/data_wm')  # local copy of the compact data: faster to read than Drive
DATA.mkdir(exist_ok=True)
for name in [f'weedmap_{m}.npz' for m in MAPS] + ['prep_summary.json']:
    src, dst = DATA_WM / name, DATA / name
    assert src.exists(), f'Chưa có {src}: chạy colab_weedmap_data.ipynb trước.'
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:  # a copy cut short is made again
        shutil.copy(src, dst)
print('Dữ liệu trên máy Colab:', sorted(p.name for p in DATA.iterdir()))
run('src.weeds.weedmap_train', '--stage', 'check', '--data', DATA, '--out', RUN)
''')

md('## 3. Kiểm tra GPU (từ mục này cần runtime T4)')
code('''
import torch
!nvidia-smi -L
print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Chưa có GPU: đổi runtime sang T4 rồi Run all lại.'
# the session clock counts from the start of this Colab VM, so running the notebook again on it does not reset it
T0 = time.time() - float(Path('/proc/uptime').read_text().split()[0])
SESSION_HOURS = 3.5  # training stops in time to evaluate, package and sync to Drive before the Colab limit
print(f'Máy Colab này đã chạy {(time.time() - T0) / 3600:.2f} giờ; huấn luyện dừng khi đủ {SESSION_HOURS} giờ.')
''')

md('''
## 4. Chạy thử (chỉ ở phiên đầu, vài phút)

Huấn luyện 1 epoch chỉ 2 vòng lặp với **cùng batch 8**, rồi chạy phần đánh giá trên 2 ô ảnh **huấn luyện** (không phải 003), để bắt lỗi và xem bộ nhớ GPU (dòng `peak GPU`; T4 có khoảng 15 GB). Chưa đo trên WeedMap; ô ảnh 360 × 480 chỉ có khoảng một nửa số điểm ảnh của ô 600 × 600 của WeedsGalore, vốn đã huấn luyện được với cùng batch 8 trên T4. Kết quả chạy thử để ở `/content/wm_smoke`, không dùng để báo cáo. Nếu báo lỗi hết bộ nhớ (out of memory), dừng lại và báo cho Claude.
''')
code('''
if (RUN / 'history.json').exists():
    print('Đã huấn luyện từ phiên trước: bỏ qua chạy thử.')
else:
    shutil.rmtree('/content/wm_smoke', ignore_errors=True)
    run('src.weeds.weedmap_train', '--stage', 'train', '--smoke', '--data', DATA, '--out', '/content/wm_smoke')
    run('src.weeds.weedmap_train', '--stage', 'test', '--smoke', '--data', DATA, '--out', '/content/wm_smoke')
''')

md('''
## 5. Huấn luyện 100 epoch (chạy tiếp được nếu bị ngắt)

Mỗi epoch in một dòng: loss, mIoU tính dồn trên các lô huấn luyện đã tăng cường dữ liệu (`running train mIoU`: chỉ để xem mô hình có học không, không dùng để chọn gì), thời gian và bộ nhớ GPU. Sau epoch đầu có một dòng ước tính thời gian cho các epoch còn lại. Nếu thấy dòng `time budget ... reached`, ở phiên sau Run all lại.
''')
code('''
left = SESSION_HOURS - (time.time() - T0) / 3600
if (RUN / 'train_done.json').exists():
    print('Đã huấn luyện xong từ trước:', (RUN / 'train_done.json').read_text())
elif left < 0.3:
    print(f'Phiên này gần hết giờ (còn {left:.2f} giờ): mở phiên mới rồi Run all lại.')
else:
    # 0.15 h kept for the evaluation, the packaging and syncing the checkpoint to Drive
    run('src.weeds.weedmap_train', '--stage', 'train', '--data', DATA, '--out', RUN, '--budget-hours',
        f'{left - 0.15:.2f}')
''')

md('''
## 6. Đánh giá mô hình epoch cuối trên ảnh ghép 003 (chỉ chạy khi huấn luyện đã xong)

In mIoU và IoU từng lớp (nền, cây, cỏ) trên các điểm ảnh hợp lệ của 003, rồi lưu bản đồ xác suất `probs_test.npz` và nhãn của 003. Không có số của bài gốc để so: Sa và cộng sự (2018) dùng mạng SegNet và báo diện tích dưới đường precision–recall (AUC) của từng lớp chứ không báo mIoU (mục 4.2 của bài), và Bảng 5 của bài không có mô hình nào dùng đúng 5 dải gốc B, G, R, RE, NIR. Nếu cần, AUC này tính được trên máy từ bản đồ xác suất.
''')
code('''
if not (RUN / 'train_done.json').exists():
    print('Huấn luyện chưa xong: ở phiên sau Run all lại, huấn luyện chạy tiếp từ checkpoint.')
else:
    if not (RUN / 'segmentation_metrics.json').exists():
        run('src.weeds.weedmap_train', '--stage', 'test', '--data', DATA, '--out', RUN)
    seg = json.loads((RUN / 'segmentation_metrics.json').read_text())
    t = seg['test']
    print(f"Ảnh ghép {', '.join(seg['test_maps'])}, {seg['test_tiles']} ô ảnh, mô hình epoch {seg['model']['epoch']}: "
          f"mIoU {t['miou']:.2f} | nền {t['background']:.2f}, cây {t['crop']:.2f}, cỏ {t['weed']:.2f}")
''')

md('''
## 7. Đóng gói kết quả (không kèm checkpoint)

`ket_qua_weedmap_train.zip` gồm các file json (kiểm dữ liệu, lịch sử huấn luyện, thiết lập, độ đo), bản đồ xác suất `probs_test.npz` của 003 và nhãn của 003 (đặt ở `data/weedmap/weedmap_003_labels.npz` trong gói, vì là dữ liệu: thư mục `data/` không lên GitHub). Chạy được cả khi huấn luyện chưa xong; khi đó gói chỉ có các file json.
''')
code('''
from src.weeds.weedmap_train import TEST_LABELS

ZIP_OUT = WM / 'ket_qua_weedmap_train.zip'
with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(RUN.iterdir()):
        if f.suffix == '.json' or f.name == 'probs_test.npz':
            z.write(f, RESULTS / f.name)
    if (RUN / TEST_LABELS).exists():
        z.write(RUN / TEST_LABELS, Path('data/weedmap') / TEST_LABELS)  # dataset labels: data/ stays out of git
    names = z.namelist()
print('Đã tạo', ZIP_OUT, f'({ZIP_OUT.stat().st_size / 1e6:.1f} MB), gồm:')
print('\\n'.join(names))
''')

md('## 8. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()  # the 0.5 GB checkpoint may still be syncing; the next session resumes from it
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md('''
**Bước tiếp theo:** tải `ket_qua_weedmap_train.zip` (trong `MyDrive/De_Tai_Nong_San/weedmap/`) về thư mục gốc của repo rồi nhờ Claude giải nén (vào `results/weedmap/dlv3p_msi_e100_seed0/` và `data/weedmap/`), kiểm kết quả, rồi chạy tầng quyết định cho WeedMap trên máy (bước c).
''')

write_notebook('colab_weedmap_train.ipynb', modules=WEEDMAP_TRAIN_MODULES)

# ---------------------------------------------------------------------------------------------------------------------
# WeedMap with a validation orthomosaic (src/weeds/weedmap_val.py), asked by reviewer 4 of FTNCT-09: 004 held out to
# select the epoch, protocol frozen on 22/12/2026 (docs/BAN_GIAO_SESSION.md, section 0, item 12). It embeds only the
# modules it needs, so the other notebooks do not change.
WEEDMAP_VAL_MODULES = WEEDMAP_TRAIN_MODULES + ['src/weeds/weedmap_val.py']
weedmap_val_files = {m: (ROOT / m).read_text(encoding='utf-8') for m in WEEDMAP_VAL_MODULES}

md('''
# WeedMap: huấn luyện có tập val để chọn epoch (theo phản biện #4 của FTNCT-09)

Phản biện #4 hỏi vì sao mô hình WeedMap huấn luyện cố định 100 epoch mà không có tập val. Notebook này chạy phân tích thêm khi sửa bài. Thiết lập đã khóa ngày 22/12/2026, trước khi viết code và trước mọi kết quả (`docs/BAN_GIAO_SESSION.md`, mục 0, ý 12). Lần chạy 100 epoch đã báo cáo giữ nguyên.
- **Giống lần chạy 100 epoch:** DeepLabv3+ ResNet-50 nhận 5 dải, batch 8, Adam lr 0,001 không đổi, seed 0, fp16, cùng cách tăng cường dữ liệu, 100 epoch.
- **Khác:** chỉ huấn luyện trên 000, 001, 002 (373 ô ảnh). Ảnh ghép 004 (82 ô ảnh, ảnh ghép huấn luyện nhỏ nhất) làm tập val. Sau mỗi epoch tính mIoU trên 004; mô hình được chọn là epoch có mIoU val cao nhất (bằng nhau thì lấy epoch sớm nhất).
- **Đánh giá trên 003 một lần, sau khi huấn luyện xong**, với hai mô hình: mô hình được chọn (kết quả chính) và mô hình epoch cuối của lần chạy này.

**Thời gian:** khoảng 1 giờ GPU T4 (lần chạy 100 epoch trước mất 48 phút; lần này ít ô ảnh huấn luyện hơn nhưng thêm bước tính mIoU trên val sau mỗi epoch). Dòng in ra sau epoch đầu cho thời gian thật.

**Cách chạy:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Ở mục 1, Colab hỏi quyền truy cập Google Drive: bấm đồng ý. Notebook dùng dữ liệu gọn mà `colab_weedmap_data.ipynb` đã ghi lên Drive (`MyDrive/De_Tai_Nong_San/weedmap/data/`), không tải lại.
- Huấn luyện tự dừng an toàn khi máy Colab đã chạy khoảng 3,5 giờ, và lưu checkpoint lên Drive (25 epoch một lần và khi dừng). Nếu chưa xong, ở phiên sau Run all lại: huấn luyện chạy tiếp từ checkpoint, phần chạy thử tự bỏ qua.
- Drive cần trống ít nhất khoảng 1,5 GB: checkpoint `last.pt` khoảng 0,7 GB (chứa cả trọng số của mô hình được chọn), lúc lưu có thêm một bản tạm cùng cỡ. Bản bị thay có thể nằm trong Thùng rác của Drive 30 ngày (tới khoảng 2 GB). Nếu Drive gần đầy, dọn Thùng rác trước khi chạy.
- Giữ tab Colab mở trong lúc chạy. Nếu một bước bị lỗi, "Run all" sẽ dừng ở bước đó: gửi thông báo lỗi cho Claude.

Kết quả nằm trong `MyDrive/De_Tai_Nong_San/weedmap/run_dlv3p_msi_val004_seed0/`. Mục 7 tạo `ket_qua_weedmap_val.zip` để tải về.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên)')
code(f'''
import os, sys, json, shutil, subprocess, time, zipfile
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive')
WM = Path('/content/drive/MyDrive/De_Tai_Nong_San/weedmap')
DATA_WM = WM / 'data'  # weedmap_<map>.npz and prep_summary.json, written by colab_weedmap_data.ipynb
RUN = WM / 'run_dlv3p_msi_val004_seed0'  # this training run: checkpoint, history, test results
RESULTS = Path('results/weedmap/dlv3p_msi_val004_seed0')  # folder inside the downloaded zip
assert (DATA_WM / 'prep_summary.json').exists(), f'Chưa có dữ liệu gọn trong {{DATA_WM}}: chạy colab_weedmap_data.ipynb trước.'
RUN.mkdir(parents=True, exist_ok=True)
WORK = Path('/content/weedmap_val_src')
FILES = {json.dumps(weedmap_val_files, ensure_ascii=False)}
for rel, text in FILES.items():
    path = WORK / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
os.chdir(WORK)
sys.path.insert(0, str(WORK))
print('Đã ghi', len(FILES), 'file mã nguồn vào', WORK, '| kết quả ở', RUN)

def run(*args):
    """Run a module, stream its output, and stop 'Run all' if it fails."""
    p = subprocess.Popen([sys.executable, '-u', '-m', *map(str, args)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='')
    if p.wait() != 0:
        raise RuntimeError(f'Lệnh lỗi (mã {{p.returncode}}). Dừng lại và gửi thông báo lỗi ở trên cho Claude.')
''')

md('''
## 2. Chép dữ liệu về máy Colab (vài phút)

Mảng dữ liệu được kiểm lại mỗi lần đọc (kiểu, kích thước, khớp `prep_summary.json`); sai thì bước huấn luyện báo lỗi và dừng.
''')
code('''
from src.weeds.weedmap import MAPS

DATA = Path('/content/data_wm')  # local copy of the compact data: faster to read than Drive
DATA.mkdir(exist_ok=True)
for name in [f'weedmap_{m}.npz' for m in MAPS] + ['prep_summary.json']:
    src, dst = DATA_WM / name, DATA / name
    assert src.exists(), f'Chưa có {src}: chạy colab_weedmap_data.ipynb trước.'
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:  # a copy cut short is made again
        shutil.copy(src, dst)
print('Dữ liệu trên máy Colab:', sorted(p.name for p in DATA.iterdir()))
''')

md('## 3. Kiểm tra GPU')
code('''
import torch
!nvidia-smi -L
print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Chưa có GPU: đổi runtime sang T4 rồi Run all lại.'
# the session clock counts from the start of this Colab VM, so running the notebook again on it does not reset it
T0 = time.time() - float(Path('/proc/uptime').read_text().split()[0])
SESSION_HOURS = 3.5  # training stops in time to evaluate, package and sync to Drive before the Colab limit
print(f'Máy Colab này đã chạy {(time.time() - T0) / 3600:.2f} giờ; huấn luyện dừng khi đủ {SESSION_HOURS} giờ.')
''')

md('''
## 4. Chạy thử (chỉ ở phiên đầu, vài phút)

Huấn luyện 1 epoch chỉ 2 vòng lặp với cùng batch 8, tính mIoU trên 2 ô ảnh val, rồi chạy phần đánh giá trên 2 ô ảnh **huấn luyện** (không phải 003), để bắt lỗi. Kết quả chạy thử để ở `/content/wm_val_smoke`, không dùng để báo cáo.
''')
code('''
if (RUN / 'history.json').exists():
    print('Đã huấn luyện từ phiên trước: bỏ qua chạy thử.')
else:
    shutil.rmtree('/content/wm_val_smoke', ignore_errors=True)
    run('src.weeds.weedmap_val', '--stage', 'train', '--smoke', '--data', DATA, '--out', '/content/wm_val_smoke')
    run('src.weeds.weedmap_val', '--stage', 'test', '--smoke', '--data', DATA, '--out', '/content/wm_val_smoke')
''')

md('''
## 5. Huấn luyện 100 epoch, tính mIoU trên val sau mỗi epoch (chạy tiếp được nếu bị ngắt)

Mỗi epoch in một dòng: loss, mIoU tính dồn trên các lô huấn luyện (`running train mIoU`, chỉ để xem mô hình có học không), mIoU trên tập val 004 (`val mIoU`), epoch tốt nhất tới lúc đó, thời gian và bộ nhớ GPU. Nếu thấy dòng `time budget ... reached`, ở phiên sau Run all lại.
''')
code('''
left = SESSION_HOURS - (time.time() - T0) / 3600
if (RUN / 'train_done.json').exists():
    print('Đã huấn luyện xong từ trước:', (RUN / 'train_done.json').read_text())
elif left < 0.3:
    print(f'Phiên này gần hết giờ (còn {left:.2f} giờ): mở phiên mới rồi Run all lại.')
else:
    # 0.15 h kept for the evaluation, the packaging and syncing the checkpoint to Drive
    run('src.weeds.weedmap_val', '--stage', 'train', '--data', DATA, '--out', RUN, '--budget-hours',
        f'{left - 0.15:.2f}')
''')

md('''
## 6. Đánh giá trên ảnh ghép 003 (chỉ chạy khi huấn luyện đã xong)

In mIoU và IoU từng lớp trên các điểm ảnh hợp lệ của 003 cho hai mô hình: mô hình được chọn theo val, và mô hình epoch cuối. Mỗi mô hình có bản đồ xác suất riêng cho tầng quyết định chạy trên máy.
''')
code('''
if not (RUN / 'train_done.json').exists():
    print('Huấn luyện chưa xong: ở phiên sau Run all lại, huấn luyện chạy tiếp từ checkpoint.')
else:
    if not (RUN / 'last' / 'segmentation_metrics.json').exists():
        run('src.weeds.weedmap_val', '--stage', 'test', '--data', DATA, '--out', RUN)
    for folder in (RUN, RUN / 'last'):
        seg = json.loads((folder / 'segmentation_metrics.json').read_text())
        m, t = seg['model'], seg['test']
        print(f"Mô hình {m['weights']} (epoch {m['epoch']}, mIoU val {m['val_miou']:.2f}) trên "
              f"{', '.join(seg['test_maps'])}, {seg['test_tiles']} ô ảnh: mIoU {t['miou']:.2f} | nền "
              f"{t['background']:.2f}, cây {t['crop']:.2f}, cỏ {t['weed']:.2f}")
''')

md('''
## 7. Đóng gói kết quả (không kèm checkpoint)

`ket_qua_weedmap_val.zip` gồm các file json (lịch sử huấn luyện có mIoU val từng epoch, thiết lập, độ đo) và bản đồ xác suất của 003 cho hai mô hình. Nhãn của 003 không đóng gói vì máy đã có (`data/weedmap/weedmap_003_labels.npz`). Chạy được cả khi huấn luyện chưa xong; khi đó gói chỉ có các file json.
''')
code('''
ZIP_OUT = WM / 'ket_qua_weedmap_val.zip'
with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for folder, rel in ((RUN, RESULTS), (RUN / 'last', RESULTS / 'last')):
        if folder.is_dir():
            for f in sorted(folder.iterdir()):
                if f.suffix == '.json' or f.name == 'probs_test.npz':
                    z.write(f, rel / f.name)
    names = z.namelist()
print('Đã tạo', ZIP_OUT, f'({ZIP_OUT.stat().st_size / 1e6:.1f} MB), gồm:')
print('\\n'.join(names))
''')

md('## 8. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()  # the checkpoint may still be syncing; the next session resumes from it
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md('''
**Bước tiếp theo:** tải `ket_qua_weedmap_val.zip` (trong `MyDrive/De_Tai_Nong_San/weedmap/`) về thư mục gốc của repo rồi nhờ Claude giải nén (vào `results/weedmap/dlv3p_msi_val004_seed0/`), kiểm kết quả, rồi chạy tầng quyết định trên máy cho cả hai mô hình.
''')

write_notebook('colab_weedmap_val.ipynb', modules=WEEDMAP_VAL_MODULES)

# ---------------------------------------------------------------------------------------------------------------------
# Time of each step of the system on a Colab GPU (src/weeds/timing.py), for the "real time" part of the applied
# master's project; scripts/time_pipeline.py measures the laptop's CPU. Same tiles, thresholds and DEFER cells as the
# XAI run (results/weeds_xai). It embeds only the modules it needs, so the other notebooks do not change.
TIMING_MODULES = ['src/__init__.py'] + [f'src/weeds/{m}.py' for m in ('__init__', 'data', 'model', 'train', 'decision',
                                                                      'analyze', 'authors', 'explain', 'counterfactual',
                                                                      'counterfactual_check', 'timing')]
timing_files = {m: (ROOT / m).read_text(encoding='utf-8') for m in TIMING_MODULES}
if CF_INPUTS['decisions.csv']:
    _rows = [line.split(',') for line in CF_INPUTS['decisions.csv'].splitlines()]
    _tile, _decision = _rows[0].index('tile'), _rows[0].index('decision')
    N_TILES = f"{len({r[_tile] for r in _rows[1:]})} ô ảnh"
    N_DEFER = f"{sum(int(r[_decision]) == DEFER for r in _rows[1:])} ô"
else:
    N_TILES, N_DEFER = 'các ô ảnh', 'các ô'

md(f'''
# Đo thời gian xử lý từng khâu của hệ thống trên GPU T4

Mục đích: đo thời gian từng khâu của hệ thống trên GPU T4 của Colab, cho phần "thời gian thực" của đề án. Số đo dùng để so với số đo trên CPU laptop (`results/weeds_timing/cpu.json`, do `scripts/time_pipeline.py` đo) và quy ra thời gian xử lý 1 ha. Notebook chỉ chạy suy luận bằng mô hình công bố của tác giả (`dlv3p_msi_3`, 5 dải), không huấn luyện gì. Thời gian: vài phút GPU.

Đo trên {N_TILES} test của 3 đợt bay trước ngày phun, với đúng ngưỡng đã báo cáo (`results/weeds_xai/decisions.csv`, nhúng sẵn trong notebook):
- **đọc ảnh:** 5 dải PNG 16 bit của một ô ảnh (kèm file nhãn, như phép đo trên laptop), đọc từ file zip của bộ dữ liệu trên ổ đĩa máy Colab;
- **phân vùng:** mô hình chạy từng ô ảnh một, ra bản đồ xác suất; đo cả float32 (như trên laptop) và float16 (như lúc tính các quyết định đã báo cáo);
- **quyết định:** điểm và quyết định ba mức của 9 ô lưới;
- **giải thích nhanh:** ước lượng phản thực từ bản đồ xác suất, không chạy lại mô hình;
- **phân vùng theo lô:** mô hình chạy 8 ô ảnh một lần, là cách xử lý cả ruộng trên GPU;
- **kiểm chứng phản thực:** chỉ cho {N_DEFER} CHƯA CHẮC. Quét dừng khi mô hình ra KHÔNG PHUN và đã qua cả hai số ước lượng, như nút "cho mô hình chấm lại" trong demo; mỗi lần mô hình cũng chấm 2 ảnh như demo.

Số phút cho 1 ha tính với các ô ảnh phủ mặt ruộng đúng một lần. Nó **không gồm** thời gian bay, chép ảnh từ máy bay, căn khớp 5 dải phổ, xử lý phần ảnh chồng nhau và gắn tọa độ; notebook không đo các việc này. Tổng của bốn khâu đầu (`total`) cũng **chưa gồm** kiểm chứng phản thực: khâu này có dòng riêng, và chỉ tính cho các ô CHƯA CHẮC, không tính các ô PHUN.

Hai ô ảnh đầu của mỗi kiểu số thực chỉ để GPU "khởi động", không tính vào thống kê. Notebook cũng đếm số ô có quyết định khác `decisions.csv`, để chắc thứ được đo đúng là hệ thống đã báo cáo.

**Cách chạy:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Ở mục 1, Colab hỏi quyền truy cập Google Drive: bấm đồng ý.
- Mục 2–3 dùng lại file zip của bộ dữ liệu và `ckpts.zip` đã có trên Drive từ các notebook trước; nếu chưa có thì tự tải.
- Muốn đo lại, hoặc phiên bị ngắt giữa chừng: bấm *Run all* lần nữa, mục 2–3 tự bỏ qua phần đã có.
- Thời gian đo phụ thuộc máy Colab được cấp, nên notebook ghi lại tên GPU và CPU. Nếu Colab cấp GPU khác T4, kết quả vẫn đúng cho GPU đó.
- Nếu một bước bị lỗi, "Run all" sẽ dừng ở bước đó: gửi thông báo lỗi cho Claude.

Kết quả nằm ở `MyDrive/De_Tai_Nong_San/weeds_pilot/timing_authors_msi3/colab.json`. Mục 6 tạo `ket_qua_weeds_timing.zip` để tải về.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên)')
code(setup_code('''
RUN = BASE / 'timing_authors_msi3'  # time of each step of the system with the authors' 5-band model
OUT = RUN / 'colab.json'
RESULTS = Path('results/weeds_timing')  # folder inside the downloaded zip
ZIP = DATA_DRIVE / 'weedsgalore-dataset.zip'
CKPT_ZIP = BASE / 'authors_ckpts' / 'ckpts.zip'  # shared with colab_weeds_authors.ipynb, _xai and _cfcheck
''', "print('Thư mục kết quả:', RUN)", embedded=timing_files))

md('## 2. Phần A: file zip của bộ dữ liệu trên Drive (337 MB, bỏ qua nếu đã có)')
code(f'''
if not ZIP.exists() or ZIP.stat().st_size != {ZIP_BYTES}:
    subprocess.run(['curl', '-L', '--retry', '3', '-o', str(ZIP), '{ZIP_URL}'], check=True)
assert ZIP.stat().st_size == {ZIP_BYTES}, f'Kích thước file zip không đúng: {{ZIP.stat().st_size}}'
print('File zip của bộ dữ liệu đã có trên Drive:', ZIP)
''')

md('## 3. Phần A: tải mô hình của tác giả lên Drive (887 MB, bỏ qua nếu đã có)')
code('''
from src.weeds.authors import CKPT_URL, CKPT_ZIP_BYTES

CKPT_ZIP.parent.mkdir(parents=True, exist_ok=True)
if not CKPT_ZIP.exists() or CKPT_ZIP.stat().st_size != CKPT_ZIP_BYTES:
    subprocess.run(['curl', '-L', '--retry', '3', '-o', str(CKPT_ZIP), CKPT_URL], check=True)
assert CKPT_ZIP.stat().st_size == CKPT_ZIP_BYTES, f'Kích thước ckpts.zip không đúng: {CKPT_ZIP.stat().st_size}'
print('ckpts.zip đã có trên Drive:', CKPT_ZIP)
''')

md('''
## 4. Phần B: kiểm tra GPU, chép dữ liệu và mô hình về máy Colab

Trước mục này: *Runtime → Change runtime type → T4 GPU*, rồi chạy lại mục 1. File zip của bộ dữ liệu được chép về ổ đĩa của máy Colab, để khâu đọc ảnh đọc từ ổ đĩa của máy như trên laptop, không đọc qua Drive.
''')
code(f'''
import shutil, zipfile, torch
!nvidia-smi -L
print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Chưa có GPU: đổi runtime sang T4 rồi chạy lại mục 1.'
LOCAL_ZIP = Path('/content/weedsgalore-dataset.zip')
if not LOCAL_ZIP.exists() or LOCAL_ZIP.stat().st_size != ZIP.stat().st_size:
    shutil.copy(ZIP, LOCAL_ZIP)
CKPT = Path('/content/ckpts/dlv3p_msi_3.pth')
CKPT.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(CKPT_ZIP) as z:
    member = 'ckpts/dlv3p_msi_3.pth'
    if not CKPT.exists() or CKPT.stat().st_size != z.getinfo(member).file_size:
        tmp = CKPT.with_suffix('.tmp')
        tmp.write_bytes(z.read(member))
        tmp.replace(CKPT)
# the decisions, thresholds and bare-soil values of results/weeds_xai, embedded when this notebook was generated
CF_INPUTS = {CF_INPUTS!r}
assert all(CF_INPUTS.values()), ('Notebook được sinh khi results/weeds_xai chưa có kết quả XAI của thiết lập chính '
                                 'hiện tại: chạy colab_weeds_xai.ipynb, giải nén kết quả, rồi nhờ Claude sinh lại notebook này.')
INPUTS = Path('/content/timing_inputs')
INPUTS.mkdir(exist_ok=True)
for name, text in CF_INPUTS.items():
    (INPUTS / name).write_text(text)
print(LOCAL_ZIP, f'{{LOCAL_ZIP.stat().st_size / 1e6:.0f}} MB |', CKPT, f'{{CKPT.stat().st_size / 1e6:.0f}} MB')
''')

md('''
## 5. Đo thời gian (vài phút)

Mỗi ô ảnh in một dòng với thời gian từng khâu (giây). Các dòng tóm tắt ở cuối:
- `float32, one tile per pass` và `float16, one tile per pass`: trung vị số giây mỗi ô ảnh của từng khâu, không tính 2 ô ảnh khởi động. Dòng `per hectare, without the check` quy ra số phút cho 1 ha, chưa gồm kiểm chứng phản thực.
- `decisions differing from the saved ones`: số ô có quyết định khác `decisions.csv`. Chạy lại mô hình trên GPU có thể làm điểm của một ô lệch 1–2 điểm ảnh cỏ so với bản đồ đã lưu (độ lệch lớn nhất in ở cuối dòng), nhưng ở lần kiểm chứng trước (181 ô PHUN và CHƯA CHẮC) không có ô nào đổi quyết định. Vì vậy con số này nên bằng 0 hoặc rất nhỏ (có một ô chỉ cách ngưỡng đúng 1 điểm ảnh); nếu lệch nhiều thì dừng lại và báo cho Claude.
- `batches of 8`: phân vùng theo lô, và tổng thời gian cho 1 ha khi cộng thêm đọc ảnh, quyết định và giải thích nhanh.
- `check of ... DEFER cells`: kiểm chứng phản thực, tính trung bình cho mỗi ô CHƯA CHẮC vì số ảnh phải chấm khác nhau giữa các ô. `still DEFER when rescored` là số ô vẫn CHƯA CHẮC khi mô hình chấm lại; nên bằng số ô được kiểm chứng. Số giây mỗi ô sẽ nhỏ hơn số trong bài báo (khoảng 0,4 giây, tức 9 phút cho 1 ha): lần đó mỗi ô chấm 8 ảnh, còn ở đây dừng như demo nên phần lớn chỉ chấm 3 ảnh.
''')
code('''
assert RUN.is_dir(), 'Drive đã ngắt kết nối (mục 7), kết quả sẽ không lên được Drive: bấm Run all để đo lại.'
run('src.weeds.timing', '--zip', LOCAL_ZIP, '--ckpt', CKPT, '--decisions', INPUTS / 'decisions.csv',
    '--soil', INPUTS / 'soil_baseline.json', '--out', OUT)
''')

md('## 6. Đóng gói kết quả')
code('''
import zipfile
ZIP_OUT = BASE / 'ket_qua_weeds_timing.zip'
with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    z.write(OUT, RESULTS / OUT.name)
print('Đã tạo', ZIP_OUT)
''')

md('## 7. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md('''
**Bước tiếp theo:** tải `ket_qua_weeds_timing.zip` (trong `MyDrive/De_Tai_Nong_San/weeds_pilot/`) về thư mục gốc của repo rồi nhờ Claude giải nén (vào `results/weeds_timing/`) và so với số đo trên laptop.
''')

write_notebook('colab_weeds_timing.ipynb', modules=TIMING_MODULES)

# ---------------------------------------------------------------------------------------------------------------------
# False edges: removing patches without predicted weed must not raise a cell's score (src/weeds/fake_edges.py), promised
# in the thesis proposal; protocol locked on 26/12/2026 (docs/BAN_GIAO_SESSION.md, section 0, item 13). It embeds only
# the modules it needs, so the other notebooks do not change.
EDGE_MODULES = [m for m in TIMING_MODULES if not m.endswith(('timing.py', 'counterfactual_check.py'))] + ['src/weeds/fake_edges.py']
edge_files = {m: (ROOT / m).read_text(encoding='utf-8') for m in EDGE_MODULES}

md('''
# Kiểm tra biên giả: xóa mảnh không có cỏ thì điểm s có tăng không?

Đề cương hứa phép kiểm tra này. Khi giải thích, hệ thống xóa các mảnh 5 cm × 5 cm rồi cho mô hình chấm lại. Nếu chỗ vừa xóa làm mô hình "thấy" cỏ không có thật (biên giả), số mảnh phải xóa sẽ sai. Notebook xóa những mảnh **không có điểm ảnh cỏ dự đoán**, rồi đo điểm s của ô có tăng không. Thiết lập đã khóa ngày 26/12/2026, trước khi viết code (`docs/BAN_GIAO_SESSION.md`, mục 0, ý 13).

- Mô hình công bố của tác giả (`dlv3p_msi_3`), chỉ suy luận, không huấn luyện.
- Mọi ô 0,5 m của ba đợt bay trước ngày phun, ở tập kiểm định và tập kiểm tra.
- Mỗi ô xóa ngẫu nhiên 1, 4, 9 và 22 mảnh (mỗi cỡ 5 lần), và xóa mọi mảnh không có cỏ cùng lúc (1 lần).
- Hai cách xóa, dùng cùng các mảnh: phổ đất trống (`bare_soil`) và mảnh toàn đất gần nhất (`nearest_soil_patch`). Khoảng 9 trong 10 mảnh không có cỏ là toàn đất; những mảnh này lấy mảnh đất gần nhất **khác chính nó**, để lần xóa nào cũng làm ảnh thay đổi.
- Hệ thống sẽ dùng cách xóa làm s tăng ít hơn **trên tập kiểm định**; kết quả trên tập kiểm tra chỉ để báo cáo.

**Cách chạy:** *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Ở mục 1, Colab hỏi quyền truy cập Google Drive: bấm đồng ý. Ước tính khoảng 15–20 phút; mục 5 in thời gian đo được. Nếu bị ngắt thì Run all lại, các ô ảnh đã xong được giữ. Nếu một bước bị lỗi, "Run all" sẽ dừng ở bước đó: gửi thông báo lỗi cho Claude.
''')

md('## 1. Kết nối Drive và ghi mã nguồn (chạy ở **mọi** phiên)')
code(setup_code(f'''
RUN = BASE / 'fake_edges_authors_msi3_{TAU_TAG}'
RESULTS = Path('results/weeds_fake_edges')  # folder inside the downloaded zip
CKPT_ZIP = BASE / 'authors_ckpts' / 'ckpts.zip'  # shared with colab_weeds_authors.ipynb, _xai and _cfcheck
''', "print('Thư mục kết quả:', RUN)", embedded=edge_files))

md('## 2. Phần A: tải và chuẩn bị dữ liệu (bỏ qua nếu đã có)')
code(DATA_CODE)

md('## 3. Phần A: tải mô hình của tác giả lên Drive (887 MB, bỏ qua nếu đã có)')
code('''
from src.weeds.authors import CKPT_URL, CKPT_ZIP_BYTES

CKPT_ZIP.parent.mkdir(parents=True, exist_ok=True)
if not CKPT_ZIP.exists() or CKPT_ZIP.stat().st_size != CKPT_ZIP_BYTES:
    subprocess.run(['curl', '-L', '--retry', '3', '-o', str(CKPT_ZIP), CKPT_URL], check=True)
assert CKPT_ZIP.stat().st_size == CKPT_ZIP_BYTES, f'Kích thước ckpts.zip không đúng: {CKPT_ZIP.stat().st_size}'
print('ckpts.zip đã có trên Drive:', CKPT_ZIP)
''')

md('''
## 4. Phần B: kiểm tra GPU, chép dữ liệu và mô hình về máy Colab

Trước mục này: *Runtime → Change runtime type → T4 GPU*, rồi chạy lại mục 1.
''')
code(gpu_code(('val', 'test')))
code(f'''
import time, zipfile
CKPT = Path('/content/ckpts/dlv3p_msi_3.pth')
CKPT.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(CKPT_ZIP) as z:
    member = 'ckpts/dlv3p_msi_3.pth'
    if not CKPT.exists() or CKPT.stat().st_size != z.getinfo(member).file_size:
        tmp = CKPT.with_suffix('.tmp')
        tmp.write_bytes(z.read(member))
        tmp.replace(CKPT)
SOIL = Path('/content/soil_baseline.json')  # the bare-soil values of results/weeds_xai
SOIL.write_text({CF_INPUTS['soil_baseline.json']!r})
ARGS = ['--data', DATA, '--ckpt', CKPT, '--soil', SOIL]
# the session clock counts from the start of this Colab VM, so running the notebook again on it does not reset it
T0 = time.time() - float(Path('/proc/uptime').read_text().split()[0])
SESSION_HOURS = 3.5
print(CKPT, f'{{CKPT.stat().st_size / 1e6:.0f}} MB | máy Colab đã chạy {{(time.time() - T0) / 3600:.2f}} giờ')
''')

md('''
## 5. Chạy thử trên 1 ô ảnh mỗi tập (khoảng 1 phút, chỉ ở phiên đầu)

Chạy đủ mọi bước, kể cả bước tổng hợp, rồi in thời gian ước tính của mục 6 và dòng `smoke test passed`.
''')
code('''
if (RUN / 'parts').exists() and any((RUN / 'parts').iterdir()):
    print('Đã có kết quả từ phiên trước: bỏ qua chạy thử.')
else:
    shutil.rmtree('/content/edges_smoke', ignore_errors=True)
    run('src.weeds.fake_edges', *ARGS, '--out', '/content/edges_smoke', '--limit-tiles', 1)
''')

md('## 6. Chạy đủ 48 ô ảnh (chạy tiếp được nếu bị ngắt)')
code('''
left = SESSION_HOURS - (time.time() - T0) / 3600
if (RUN / 'summary.json').exists():
    print('Đã xong từ phiên trước.')
    print((RUN / 'summary.json').read_text())
elif left < 0.2:
    print(f'Phiên này gần hết giờ (còn {left:.2f} giờ): mở phiên mới rồi Run all lại.')
else:
    run('src.weeds.fake_edges', *ARGS, '--out', RUN, '--budget-hours', f'{left - 0.1:.2f}')
if not (RUN / 'summary.json').exists():
    print('Chưa xong: ở phiên sau Run all lại, các ô ảnh đã xong được giữ lại.')
''')

md('''
## 7. Đóng gói kết quả

Trong bản tóm tắt ở mục 6: `mean_rise_cm2` là mức tăng trung bình của s, tính bằng cm² cỏ (chỉ số chính); `share_rising` là tỉ lệ lần xóa làm s tăng; `max_copy_spread_cm2` là độ lệch của s giữa các bản giống nhau trong một lô (mức tăng nhỏ hơn số này là nhiễu); `chosen_on_val` là cách xóa hệ thống sẽ dùng.
''')
code('''
ZIP_OUT = BASE / 'ket_qua_weeds_edges.zip'
if (RUN / 'summary.json').exists():
    with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in ('config.json', 'summary.json', 'removals.csv'):
            z.write(RUN / name, RESULTS / name)
    print('Đã tạo', ZIP_OUT, f'({ZIP_OUT.stat().st_size / 1e6:.1f} MB)')
else:
    print('Chưa chạy xong nên chưa đóng gói: ở phiên sau Run all lại.')
''')

md('## 8. Ghi hết dữ liệu lên Drive (chờ dòng "Đã ghi hết" rồi mới đóng phiên)')
code('''
drive.flush_and_unmount()
print('Đã ghi hết dữ liệu lên Drive. Có thể đóng phiên Colab.')
''')

md('''
**Bước tiếp theo:** tải `ket_qua_weeds_edges.zip` (trong `MyDrive/De_Tai_Nong_San/weeds_pilot/`) về thư mục gốc của repo rồi nhờ Claude giải nén (vào `results/weeds_fake_edges/`) và phân tích.
''')

write_notebook('colab_weeds_edges.ipynb', modules=EDGE_MODULES)
