# Hệ thống hỗ trợ ra quyết định phun thuốc trừ cỏ theo ô từ ảnh UAV đa phổ (XAI-driven DSS)

**Tên đề tài do giáo sư giao:** *"Nghiên cứu mô hình hỗ trợ ra quyết định điều hành sản xuất theo thời gian thực tích hợp AI giải thích được (XAI-driven DSS) trong chuỗi chế biến nông sản."*

## Bài toán

Phun thuốc trừ cỏ đều khắp ruộng thì tốn thuốc và ảnh hưởng môi trường, trong khi cỏ thường chỉ mọc thành từng đám. Ảnh UAV đa phổ cho biết chỗ nào có cỏ, nhưng mô hình AI vẫn có lúc nhận nhầm cỏ với cây trồng. Vì vậy phun hoàn toàn theo kết quả AI có thể bỏ sót cỏ hoặc phun thừa.

Hệ thống gồm ba phần:
1. Mô hình học sâu DeepLabv3+ phân vùng ảnh UAV 5 dải phổ thành nền đất / ngô / cỏ dại. Mô hình chính là mô hình đã công bố của tác giả bộ dữ liệu.
2. Mô-đun quyết định chia ruộng thành ô 0,5 m × 0,5 m. Với mỗi ô, nó đưa ra một trong ba quyết định: **phun**, **không phun** hoặc **chưa chắc** (chuyển cho người ra kiểm tra). Hai ngưỡng conformal theo lớp giới hạn tỉ lệ bỏ sót và tỉ lệ phun nhầm.
3. Giải thích từng quyết định: giải thích phản thực (bỏ những vùng cỏ 5 cm nào thì quyết định đổi; số vùng được mô hình kiểm chứng), Integrated Gradients và Grad-CAM. Độ trung thực của lời giải thích được kiểm tra bằng phép xóa vùng có đối chứng ngẫu nhiên.

## Dữ liệu

- **WeedsGalore** (Celikkan và cộng sự, IEEE/CVF WACV 2025). Tải tại https://doidata.gfz.de/weedsgalore_e_celikkan_2024/, giấy phép CC BY 4.0.
- Dùng file `weedsgalore-dataset.zip` (337 MB), đặt vào `data/weedsgalore/` (không commit).
- **Bối cảnh thu thập:** một ruộng ngô ở Potsdam (Đức), năm 2023. Drone DJI P4 Multispectral bay ở độ cao 5 m, mỗi điểm ảnh 2,5 mm.
- **Các đợt bay:** 25/5, 30/5, 6/6 (mỗi đợt 48 ô ảnh) và 15/6 (12 ô ảnh). Ruộng được phun thuốc trừ cỏ ngày 12/6.
- **Input:** ô ảnh 600 × 600 điểm ảnh (1,5 m × 1,5 m ngoài ruộng), 5 dải phổ R, G, B, NIR, RE, ảnh 16 bit.
- **Output (nhãn):** mặt nạ phân vùng ngữ nghĩa 6 lớp: nền đất, ngô, dền, cỏ lồng vực, cúc dại, cỏ khác. Bài toán 3 lớp gộp các loài cỏ thành một lớp.
- **Chia tập:** 104 / 26 / 26 ô ảnh train / val / test, chia theo vị trí trên ruộng. Giữ nguyên, không chia lại.
- **Nhãn phun / không phun** không có sẵn trong dữ liệu. Nhãn này được suy ra từ mặt nạ: một ô cần phun nếu cỏ dại chiếm từ τ diện tích ô trở lên. Thiết lập chính dùng τ = 0,1%, nằm trong khoảng ngưỡng kinh tế 0,06–0,31% của Longchamps và cộng sự (2014; ngưỡng của họ tính trên phần đất giữa hai hàng ngô). Kết quả có cho 7 mức τ (`analyze.TAUS`).

## Kết quả chính (cập nhật 23/11/2026)

Thiết lập chính: ô 0,5 m, τ = 0,1%, α = β = 0,1, gộp 3 đợt bay trước ngày phun, hiệu chỉnh chéo 2 phần theo vị trí trên tập test (216 ô, trong đó 194 ô cần phun).

**Phân vùng** (`results/weeds_authors/authors_vs_paper.json`): chạy trọng số của tác giả bằng mã của đề tài cho đúng số của bài báo gốc, mIoU 82,90% với ảnh 5 dải và 79,33% với ảnh RGB. Bảy lần tự huấn luyện (batch 8, chọn theo val) đạt mIoU 79,25–83,57% (`results/weeds_runs/`).

**Tầng quyết định** (`results/weeds_authors/*/decision_metrics.csv`):

| Mô hình | Cách quyết định | Bỏ sót | Phun nhầm | Chưa chắc |
|---|---|---|---|---|
| 5 dải | Ba mức (conformal) | 7,2% | 4,5% (1/22 ô) | 3,2% |
| 5 dải | Ngưỡng cố định | 6,2% | 4,5% (1/22 ô) | 0% |
| RGB | Ba mức (conformal) | 0% | 4,5% (1/22 ô) | 36,1% |
| RGB | Ngưỡng cố định | 28,9% | 4,5% (1/22 ô) | 0% |

- Ở thiết lập chính, với mô hình 5 dải, quy tắc ba mức **không tốt hơn** ngưỡng cố định. Giá trị của nó thể hiện khi mô hình yếu hơn: với mô hình RGB, nó không bỏ sót ô nào, đổi lại 36,1% số ô phải kiểm tra.
- Ruộng rất nhiều cỏ (194/216 ô cần phun), nên phun theo ô chỉ giảm được tối đa 10,2% diện tích phun.

**Lời giải thích** (`results/weeds_xai/`, `results/weeds_cfcheck/`, mô hình 5 dải): khi xóa 9 vùng 5 cm, Integrated Gradients hơn đối chứng ngẫu nhiên trong ô ở 180/181 ô phun và chưa chắc, còn Grad-CAM chỉ ở 84/181 ô. Với các ô phun, số vùng 5 cm phải bỏ để ô không còn được quyết định phun, đã kiểm chứng bằng mô hình, có trung vị 10.

Chi tiết: báo cáo tiến độ [`docs/BAO_CAO_TIEN_DO_16_11.md`](docs/BAO_CAO_TIEN_DO_16_11.md) và file bàn giao [`docs/BAN_GIAO_SESSION.md`](docs/BAN_GIAO_SESSION.md).

## Cách chạy

Tạo môi trường ảo một lần (Windows, Python 3.10), từ thư mục gốc repo:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Chạy test. Test cần đến dữ liệu sẽ bị bỏ qua nếu không có file zip:

```
set WEEDSGALORE_ZIP=data/weedsgalore/weedsgalore-dataset.zip
.venv\Scripts\python -m pytest
```

**Huấn luyện chạy trên Google Colab** (GPU T4), không chạy trên laptop:

1. Nếu đã sửa `src/weeds/`, sinh lại notebook: `.venv\Scripts\python scripts/make_weeds_notebook.py`.
2. Mở `notebooks/colab_weeds_pilot.ipynb` trên Colab (*File → Upload notebook*), chọn *Runtime → Change runtime type → T4 GPU*, rồi *Runtime → Run all*. Notebook tự tải dữ liệu về Drive.
3. Tải file `ket_qua_weeds_pilot_*.zip` trên Drive về và giải nén vào thư mục gốc repo. File sẽ tạo thư mục `results/weeds_pilot_*/`; giải nén xong thì xóa file zip.

Chạy lại tầng quyết định trên máy, từ xác suất dự đoán đã tải về (dữ liệu cần ở dạng npz, do notebook tạo):

```
.venv\Scripts\python -m src.weeds.analyze --data <thư mục chứa weedsgalore_*.npz> --out results/weeds_pilot_b8
```

Xuất ảnh JPG xem được của toàn bộ 156 ô ảnh: `.venv\Scripts\python scripts/export_weeds_images.py`. Mỗi ô ảnh gồm ảnh màu thật, ảnh màu giả NIR và nhãn.

**Bản demo tiến độ** (Streamlit, chạy trên máy, không cần GPU), từ thư mục gốc repo:

```
.venv\Scripts\streamlit run demo/app.py
```

Trình duyệt tự mở http://localhost:8501 (nếu không, mở địa chỉ này bằng tay); dừng bằng Ctrl+C. Demo cần file zip dữ liệu và thư mục `results/` đầy đủ, kể cả các file `probs_*.npz` và `xai_maps.npz` (không có trên GitHub).

- **Trang đầu "Chạy thử hệ thống"** chạy pipeline trên một ô ảnh 5 dải, chọn từ bộ dữ liệu hoặc upload 5 file PNG 16 bit `<tên>_R.png` … `<tên>_RE.png` (để rời, hoặc gói trong một file zip). Trang hiện kết quả của từng module: tìm cỏ, quyết định từng ô, giải thích. Mô hình phân vùng của tác giả chạy trên CPU của máy, mất vài giây cho mỗi ô ảnh. Phần kiểm chứng giải thích bằng mô hình và phần IG nặng hơn nên chỉ chạy khi bấm nút. Trang này cần `ckpts.zip` của tác giả (887 MB, https://doidata.gfz.de/weedsgalore_e_celikkan_2024/ckpts.zip) đặt trong `data/weedsgalore/ckpts/`. Lần chạy đầu, demo tự lấy file `dlv3p_msi_3.pth` ra khỏi `ckpts.zip`.
- **Trang "Xử lý cả đợt bay"** nhận mọi ô ảnh của một đợt bay: chọn đợt bay có sẵn trong WeedsGalore, hoặc upload các file PNG (để rời hay gói zip). Trang quyết định từng ô bằng đúng các bước của trang đầu, rồi xuất hai file cho người vận hành: danh sách ô CHƯA CHẮC, PHUN, KHÔNG PHUN (Excel) và bản đồ từng ô ảnh (zip). Trên laptop của đề tài, mỗi ô ảnh mất khoảng 3 giây; mô hình chấm lại mỗi ô CHƯA CHẮC mất thêm khoảng 10 giây, mỗi ô PHUN sát ngưỡng khoảng 12 giây. Kết quả được lưu vào cơ sở dữ liệu SQLite trên máy (`data/he_thong/`, không commit). Quy trình sử dụng: [`docs/QUY_TRINH_VAN_HANH.md`](docs/QUY_TRINH_VAN_HANH.md). Trang này cần thêm thư viện `openpyxl`: máy đã cài từ trước ngày 13/12/2026 thì chạy lại lệnh `pip install -r requirements.txt` ở mục "Cách chạy".
- **Trang "Kiểm tra và lập bản đồ phun"**: người kiểm tra ghi PHUN hoặc KHÔNG PHUN cho các ô CHƯA CHẮC, người vận hành đổi quyết định của ô bất kỳ khi cần; mỗi lần ghi vào nhật ký (ai, ô nào, lúc nào). Khi không còn ô CHƯA CHẮC, người vận hành tải bản đồ phun cuối cùng (Excel và ảnh).
- **Trang "Mô hình và hai ngưỡng"**: kỹ thuật viên chọn file trọng số và các ô ảnh có nhãn, hệ thống tính lại hai ngưỡng rồi lưu kèm phiên bản mô hình. Cách làm ở mục 1 của quy trình sử dụng.
- **Các trang "Kết quả đánh giá"**: tổng quan, dữ liệu, tìm cỏ, quyết định phun (đổi được ngưỡng, giới hạn sai, mô hình), giải thích từng ô, kiểm chứng lời giải thích. Mọi con số được đọc từ `results/` hoặc tính lại từ bản đồ xác suất đã lưu. Thiết lập nào có trong `decision_metrics.csv` thì trang tự đối chiếu với file đó; thiết lập không có trong file thì trang ghi là "đang khám phá". Lần mở đầu tiên mất khoảng 20 giây để tính độ sáng ảnh, kết quả được lưu đệm cho các lần sau. `.streamlit/config.toml` tắt việc gửi thống kê sử dụng cho Streamlit.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `nop_bai/` | Bộ file đem nộp hội thảo và gửi thầy (bản sao, **không commit**) |
| `data/` | Mọi thứ chỉ có trên máy (**không commit**); mục lục tra cứu ở `data/MUC_LUC.md` |
| `data/weedsgalore/` | File zip dữ liệu, trọng số mô hình của tác giả (`ckpts/`), ảnh xem trước, ảnh quay demo (`anh_quay_demo/`), hình và bản báo cáo có hình |
| `data/bai_bao_procedia/` | Bài báo bản Procedia (LaTeX, hình, lệnh biên dịch `bien_dich.sh`, gói Overleaf), nguồn đã tải của các tài liệu trích (`nguon/`), script tính lại số liệu trong bài (`so_lieu_lncs.py`, `so_lieu_muc4.py`) |
| `data/de_cuong/`, `data/luan_van/` | Đề cương đề án và file Word luận văn |
| `data/gop_y_cua_thay/` | Các file góp ý của thầy, đặt tên theo ngày |
| `data/tai_lieu/` | PDF các bài báo tham khảo; quy định trình bày của trường và đề cương mẫu (`quy_dinh_va_mau/`) |
| `data/weedmap/` | Nhãn của ảnh ghép kiểm tra WeedMap |
| `data/luu_tru/` | File nhận về không còn dùng, giữ vì không tải lại được |
| `data/ket_qua_cu/` | Kết quả cũ để đối chiếu: điểm s cũ ở τ = 0,1% và kết quả ở τ = 1% |
| `src/weeds/data.py` | Đọc file zip, kiểm tra kích thước và nhãn, tạo file npz gọn, ghép vị trí qua các ngày |
| `src/weeds/model.py` | DeepLabv3+ ResNet-50, output stride 8, lớp tích chập đầu 5 kênh (theo code của tác giả) |
| `src/weeds/train.py` | Huấn luyện, chọn mô hình theo mIoU val, dừng sớm, chạy tiếp từ checkpoint, lưu xác suất dự đoán |
| `src/weeds/decision.py` | Chia ô lưới, ngưỡng conformal theo lớp, các chính sách quyết định, chỉ số ở mức quyết định |
| `src/weeds/analyze.py` | Chạy tầng quyết định cho mọi thiết lập và kết luận đạt/không đạt |
| `src/weeds/authors.py` | Đánh giá các mô hình công bố sẵn của tác giả bằng code của đề tài, so với Bảng 3–4 của bài báo |
| `src/weeds/runs.py` | Các lần huấn luyện thêm (nhiều seed, lịch huấn luyện của tác giả, learning rate giảm dần) và bảng tổng hợp |
| `src/weeds/explain.py` | XAI: giải thích quyết định từng ô (Integrated Gradients, Grad-CAM, mức quan trọng từng dải phổ) và kiểm chứng độ trung thực bằng phép che vùng có đối chứng ngẫu nhiên |
| `src/weeds/counterfactual.py` | Giải thích phản thực ở mức quyết định: bỏ những vùng cỏ nào thì ô hết phun, thêm bao nhiêu cỏ thì ô phải phun; tính từ bản đồ xác suất, không cần GPU |
| `src/weeds/counterfactual_check.py` | Cho mô hình chấm lại để kiểm chứng giải thích phản thực: bỏ đúng các vùng cỏ mà lời giải thích chỉ ra thì đến vùng thứ mấy quyết định đổi (chạy trên Colab) |
| `scripts/make_weeds_notebook.py` | Sinh các notebook Colab có nhúng sẵn mã nguồn `src/weeds/` |
| `scripts/export_weeds_images.py` | Xuất ảnh xem trước của toàn bộ dữ liệu |
| `scripts/make_pipeline_figure.py` | Vẽ sơ đồ xử lý của hệ thống trên một ô ảnh test thật |
| `scripts/make_counterfactual_figure.py` | Vẽ hình giải thích phản thực (đã kiểm chứng bằng mô hình) cho 3 ô tiêu biểu, chọn theo quy tắc cố định; `--simple` vẽ bản gọn cho khổ A4 |
| `scripts/make_paper_figures.py` | Vẽ ba hình thêm cho bài báo (ngưỡng conformal, độ nhạy theo τ, IG và Grad-CAM); `--lang en` vẽ bản tiếng Anh |
| `scripts/embed_report_images.py` | Sinh bản báo cáo có hình nhúng sẵn (để xuất PDF) vào `data/weedsgalore/`, từ `docs/BAO_CAO_TIEN_DO_16_11.md` |
| `docs/BAO_CAO_TIEN_DO_16_11.md` | Báo cáo tiến độ hiện hành (16/11, τ = 0,1%); chỉ có chữ, hình nằm trong `data/weedsgalore/` |
| `docs/BAO_CAO_TIEN_DO.md` | Báo cáo tiến độ đã gửi thầy ngày 11/11, giữ nguyên để đối chiếu |
| `docs/QUY_TRINH_VAN_HANH.md` | Quy trình sử dụng hệ thống cho người vận hành: chuẩn bị ảnh, chạy, kiểm tra ô CHƯA CHẮC, phun |
| `demo/` | Bản demo tiến độ bằng Streamlit: `app.py` (điều hướng), `core.py` (đọc kết quả, tính lại quyết định), `pipeline.py` (chạy hệ thống trên một ô ảnh), `flight.py` (chạy cả đợt bay, xuất file cho người vận hành), `store.py` (cơ sở dữ liệu SQLite tám bảng, nhật ký kiểm tra), `calibration.py` (hiệu chỉnh lại hai ngưỡng), năm file này không dùng Streamlit; `figures.py` (hình), `ui.py` (lưu đệm, định dạng số), `views/` (10 trang) |
| `notebooks/colab_weeds_pilot.ipynb` | Notebook Colab huấn luyện và chạy tầng quyết định (sinh tự động, không sửa tay) |
| `notebooks/colab_weeds_authors.ipynb` | Notebook Colab đối sánh với bài báo bằng mô hình của tác giả (sinh tự động) |
| `notebooks/colab_weeds_runs.ipynb` | Notebook Colab chạy các lần huấn luyện thêm, tự chạy tiếp qua nhiều phiên (sinh tự động) |
| `notebooks/colab_weeds_runs_rescore.ipynb` | Notebook Colab tính lại quyết định của các lần huấn luyện thêm theo điểm s hiện hành (CPU, sinh tự động) |
| `notebooks/colab_weeds_xai.ipynb` | Notebook Colab giải thích quyết định và kiểm chứng độ trung thực (sinh tự động) |
| `notebooks/colab_weeds_cfcheck.ipynb` | Notebook Colab kiểm chứng giải thích phản thực bằng mô hình (sinh tự động) |
| `tests/` | Test đọc dữ liệu, huấn luyện trên ảnh nhỏ (CPU), tầng quyết định, bản demo |
| `results/weeds_pilot/`, `results/weeds_pilot_b8/` | Kết quả lần 1 (batch 2) và lần 2 (batch 8); file `probs_*.npz` không commit |
| `results/weeds_authors/` | Kết quả đánh giá các mô hình công bố của tác giả (mô hình phân vùng chính của đề tài) |
| `results/weeds_runs/` | Kết quả các lần huấn luyện thêm và bảng tổng hợp |
| `results/weeds_xai/` | Kết quả giải thích quyết định và kiểm chứng độ trung thực; file `xai_maps.npz` không commit |
| `results/weeds_counterfactual/` | Giải thích phản thực cho 216 ô (chạy trên máy bằng `python -m src.weeds.counterfactual`) |
| `results/weeds_cfcheck/` | Kiểm chứng giải thích phản thực bằng mô hình cho các ô PHUN và CHƯA CHẮC (Colab) |
| `docs/BAN_GIAO_SESSION.md` | Bàn giao giữa các phiên làm việc: tình trạng, kết quả, việc tiếp theo |

Các hướng đã bỏ vẫn còn trong lịch sử git: lên men penicillin (commit `14a3857` trở về trước) và thu hoạch xoài từ phổ NIR (tag `xoai-nir`).

## Tài liệu tham khảo

- Celikkan E., Kunzmann T., Yeskaliyev Y., Itzerott S., Klein N., Herold M. (2025). WeedsGalore: A Multispectral and Multitemporal UAV-based Dataset for Crop and Weed Segmentation in Agricultural Maize Fields. *IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) 2025*, tr. 4767–4777. Bản công khai: [CVF Open Access](https://openaccess.thecvf.com/content/WACV2025/html/Celikkan_WeedsGalore_A_Multispectral_and_Multitemporal_UAV-Based_Dataset_for_Crop_and_WACV_2025_paper.html). Bài gốc của bộ dữ liệu; kết quả phân vùng dùng để so sánh nằm ở Bảng 3.
- Celikkan E., Saberioon M., Herold M., Klein N. (2023). Semantic Segmentation of Crops and Weeds with Probabilistic Modeling and Uncertainty Quantification. *ICCV 2023 Workshops.*
- Longchamps L., Panneton B., Simard M.-J., Leroux G. D. (2014). An Imagery-Based Weed Cover Threshold Established Using Expert Knowledge. *Weed Science* 62(1), tr. 177–185. Nguồn của khoảng ngưỡng kinh tế 0,06–0,31%.
- Melki P., Bombrun L., Diallo B., Dias J., Da Costa J.-P. (2025). Uncertainty Guarantees on Automated Precision Weeding using Conformal Prediction. Bản thảo arXiv:2501.07185. Nguồn của các chỉ số "sprayed ratio", "spray reduction", "spray surplus".

## Yêu cầu và quy ước

- **Giáo sư chỉ chấp nhận bộ dữ liệu công khai đã được các bài báo uy tín công bố hoặc sử dụng.** Không tự thu thập hay tự sinh dữ liệu. Luận văn cần dữ liệu ảnh hoặc video, tốt nhất là UAV.
- Huấn luyện mạng nơ-ron chạy trên **Google Colab (GPU T4)**, không chạy trên laptop. Test và phân tích tầng quyết định chạy cục bộ được.
- Mọi số liệu trong báo cáo lấy từ file kết quả trong `results/`. Chưa chạy thì ghi "chưa có kết quả".
- Văn bản gửi giáo sư viết bằng tiếng Việt, dùng **"Hệ thống hỗ trợ ra quyết định"** (viết đầy đủ, không rút gọn thành "Hệ hỗ trợ").
