# CLAUDE.md

Hướng dẫn cho Claude Code khi làm việc với repo này. Người dùng có thể sửa file này.

## Tình trạng hiện tại (16/11/2026): đọc mục 0 của `docs/BAN_GIAO_SESSION.md` trước tiên (trạng thái, việc cần làm tiếp)

- Đề tài: **WeedsGalore**. Phân vùng cỏ dại từ ảnh UAV đa phổ, rồi quyết định **phun / không phun / chưa quyết** cho từng ô lưới bằng conformal. Code trong `src/weeds/`, notebook Colab là `notebooks/colab_weeds_pilot.ipynb`.
- Thí nghiệm thử:
  - lần 1 (batch 2, `results/weeds_pilot/`) không đạt vì mIoU thấp;
  - lần 2 (batch 8, `results/weeds_pilot_b8/`) đạt cả 3 tiêu chí (GO), cả ở τ = 1% lẫn τ = 0,1%.
  - Từ 14/11/2026, tiêu chí C2 là "giảm diện tích phun ít nhất 60% mức giảm tối đa có thể" (`analyze.CRITERIA`). Ở τ = 1% tiêu chí này đúng bằng mức cũ "giảm ≥ 30%"; ở τ = 0,1% mức cũ không mô hình nào đạt được. Kết luận GO/NO-GO của cả 16 thư mục kết quả không đổi so với trước. Với điểm s mới (15/11/2026, xem "Tầng quyết định"), mô hình RGB của tác giả thành NO-GO (36% ô CHƯA CHẮC, vượt C3); 12 mô hình tự huấn luyện đã tính lại trên Drive bằng `notebooks/colab_weeds_runs_rescore.ipynb` (15/11/2026), kết luận không đổi: 11 GO, 1 NO-GO vì C1.
- Ngày 05/11/2026, phần xoài NIR đã được xóa khỏi nhánh main để tập trung vào đề tài mới. Nếu cần viết bài báo NIR, lấy lại từ tag git `xoai-nir`.

## Bối cảnh

- Đề tài do giáo sư giao: *"Nghiên cứu mô hình hỗ trợ ra quyết định điều hành sản xuất theo thời gian thực tích hợp AI giải thích được (XAI-driven DSS) trong chuỗi chế biến nông sản."*
- Ngày 12/10/2026, người làm ban đầu bàn giao dự án cho một đồng nghiệp. Người đang làm việc với Claude là **người nhận bàn giao**, có thể chưa nắm hết chi tiết, nên giải thích rõ khi cần.
- Các hướng đã bỏ vẫn còn trong lịch sử git:
  - lên men penicillin (IndPenSim): commit `14a3857` trở về trước;
  - thu hoạch xoài từ phổ NIR (Anderson 2020): tag `xoai-nir`, gồm Bước 1–2 đã chạy và Bước 3 (ANN, CNN) chưa chạy. Thầy nhận xét dữ liệu chỉ có CSV thì "đề tài yếu", nhưng phần này có thể dùng để viết bài báo.
- Hướng hiện tại theo gợi ý của thầy về dữ liệu UAV (18/10/2026). Ba điểm còn chờ thầy xác nhận nằm ở mục 1 của `docs/BAN_GIAO_SESSION.md`.

## Quy tắc bắt buộc

- **Dữ liệu:** giáo sư chỉ chấp nhận bộ dữ liệu công khai đã được bài báo uy tín công bố hoặc sử dụng.
  - Không tự thu thập, không tự sinh dữ liệu.
  - Không dùng dữ liệu chỉ có trên Kaggle, dữ liệu tổng hợp, hay preprint không có bài báo gốc.
  - Khi đề xuất dữ liệu, ghi bài báo gốc và nơi công bố, và nêu rõ nếu dữ liệu thuộc loại không được chấp nhận.
  - WeedsGalore có bài báo gốc ở hội nghị WACV 2025 (IEEE/CVF). Thầy chưa xác nhận có chấp nhận dữ liệu công bố ở hội nghị không.
- **Dữ liệu đa phương tiện (thầy nhận xét ngày 18/10/2026):** luận văn cần dữ liệu **ảnh hoặc video**, tốt nhất là **UAV**. Dữ liệu chỉ có bảng số thì "đề tài yếu".
- **Không bịa số liệu:** mọi con số trong báo cáo phải lấy từ file kết quả thật trong `results/`, ví dụ `results/weeds_pilot_b8/segmentation_metrics.json`, `go_no_go.json`, `decision_metrics.csv`. Chưa chạy thì ghi "chưa có kết quả".
- **Tính toán nặng:**
  - Không huấn luyện mạng nơ-ron trên máy người dùng; viết notebook Google Colab (GPU T4).
  - Chỉ chạy cục bộ các kiểm tra nhanh (vài giây đến khoảng một phút), và mô tả trước khi chạy.
  - Làm từng bước nhỏ, in kết quả kiểm tra sau mỗi bước. Không tự làm chuỗi bước lớn ngoài yêu cầu.
  - Lý do: người làm trước từng phản đối khi Claude chạy mô phỏng dài trên laptop mà không hỏi.
- **Giới hạn Colab miễn phí:** mỗi phiên GPU T4 dùng được tối đa khoảng **5 tiếng**. Notebook phải:
  - chạy phần tải và tiền xử lý dữ liệu được trên runtime CPU;
  - lưu dữ liệu gọn và checkpoint lên Drive, chạy tiếp được sau khi bị ngắt;
  - dừng an toàn trước giới hạn (hiện đặt 3,5 giờ);
  - đo thời gian một epoch trước khi lên kế hoạch số thí nghiệm.
- **Ngôn ngữ:**
  - Mọi tin nhắn hiển thị cho người dùng viết bằng tiếng Việt, kể cả cập nhật ngắn giữa các bước.
  - Code, tên biến, comment viết bằng tiếng Anh.
  - Văn bản gửi giáo sư viết bằng tiếng Việt, dùng **"Hệ thống hỗ trợ ra quyết định"** (viết đầy đủ, không rút gọn thành "Hệ hỗ trợ").
- **Repo công khai:** không commit file PDF, dữ liệu (`data/`), file xác suất `probs_*.npz`, file zip kết quả, thông tin cá nhân hay khóa API; `.gitignore` đã chặn các file này. Không gửi email hay thông tin cá nhân của người dùng tới dịch vụ bên ngoài.

## Dữ liệu và mã nguồn

- **Dữ liệu:** `data/weedsgalore/weedsgalore-dataset.zip`, 337 MB, CC BY 4.0, tải từ https://doidata.gfz.de/weedsgalore_e_celikkan_2024/.
  - 156 ô ảnh 600×600, 5 dải phổ R, G, B, NIR, RE (uint16), mặt nạ phân vùng 6 lớp.
  - Bài toán 3 lớp gộp mọi loài cỏ thành một lớp, giống bài báo gốc.
  - Giữ nguyên cách chia train/val/test 104/26/26 của tác giả, **không chia lại**.
  - Ghép vị trí qua các ngày bằng `location_blocks`: trong file chia tập val và test, mỗi khối id có ngày giảm dần là một vị trí.
- **Chạy test:** từ thư mục gốc repo, bằng Python của venv:
  `WEEDSGALORE_ZIP=data/weedsgalore/weedsgalore-dataset.zip .venv/Scripts/python -m pytest`
  - **Chỉ cài thư viện vào `.venv/`** (tạo từ `requirements.txt`, phiên bản cố định), không cài vào Python chung của máy.
  - Thư viện mới phải thêm vào `requirements.txt` đúng phiên bản đã dùng.
  - Khi console Windows báo lỗi mã hóa tiếng Việt, đặt `PYTHONIOENCODING=utf-8`.
- **Huấn luyện trên Colab** bằng `notebooks/colab_weeds_pilot.ipynb`.
  - Notebook nhúng sẵn mã nguồn `src/weeds/`. **Sửa `src/weeds/` thì phải chạy lại `scripts/make_weeds_notebook.py`.**
  - Mỗi lần chạy mới dùng thư mục kết quả mới trên Drive, vì `train_done.json` làm notebook bỏ qua huấn luyện. Giải nén kết quả vào `results/weeds_pilot_<tên lần chạy>/`.
  - Thiết lập của mỗi lần chạy (batch, lr, seed) được ghi vào `train_done.json`. Cố định random seed.
- **Tầng quyết định** (`src/weeds/analyze.py`) chỉ dùng numpy và pandas, chạy cục bộ được.
  - Thiết lập chính (từ 14/11/2026): ô lưới 200 điểm ảnh (0,5 m), **τ = 0,1%**, α = β = 0,1, gộp 3 ngày trước khi phun. τ = 0,1% nằm trong khoảng ngưỡng kinh tế 0,06–0,31% của Longchamps và cộng sự (2014). Ngưỡng của họ là độ phủ cỏ trên phần đất giữa hai hàng ngô (đoạn khoảng 0,35 m × 1,6 m), còn τ tính trên cả ô. Cỏ phân bố đều thì hai tỉ lệ bằng nhau; cỏ chỉ mọc giữa hai hàng thì 0,1% của cả ô ứng với khoảng 0,21% của phần giữa hàng (dải rộng khoảng 0,35 m, hàng cách 75 cm như nghiên cứu của họ), hoặc 0,20% với hàng cách 70 cm của WeedsGalore. Cả hai trường hợp đều trong khoảng, tính trung bình trên ruộng (đọc toàn văn ngày 21/11/2026; mục 2.2 và 3.3 của bài báo). Kết quả báo cáo cho 7 mức τ (`analyze.TAUS`, phân tích độ nhạy); τ = 0 nghĩa là "có cỏ là phun" (`decision.needs_spray`). Ở mức này plug-in phun khi mô hình thấy ít nhất một điểm ảnh cỏ (sửa 16/11/2026, trước đó phun mọi ô); mọi kết quả trong `results/` đã tính theo cách này, kể cả 12 lần tự huấn luyện (chạy lại `colab_weeds_runs_rescore.ipynb` ngày 16/11/2026).
  - **Điểm s của ô (từ 15/11/2026): tỉ lệ điểm ảnh mà mô hình xếp vào lớp cỏ** (`decision.predicted_weed`, `analyze.SCORE = "argmax"`), tính từ P(ngô), P(cỏ) làm tròn float16 như lúc lưu, nên máy, Colab và demo cho cùng số. Trước đó s là trung bình P(cỏ), có "mức nền" khoảng 3 cm² sát ngưỡng ở τ = 0,1% (mục 3.5–3.6 file bàn giao). `decision_metrics.csv` có cột `score`; file không có cột này là điểm cũ, `go_no_go` và `runs.decision_row` từ chối. IG và Grad-CAM cần đạo hàm nên giải thích P(cỏ) trung bình của ô (đại diện trơn của s); phép xóa vùng, đổi quyết định và mức quan trọng từng dải đo bằng s.
  - Điểm và ngưỡng đều là tỉ lệ điểm ảnh nên có thể bằng nhau đúng (hòa). Một tỉ lệ có thể tới phép so với sai số làm tròn khác nhau, ví dụ khi trừ dần điểm ảnh của vùng bị bỏ hay khi đọc lại từ csv. Vì vậy `decide_conformal`, `decide_threshold` và phép so "thắng đối chứng" trong `explain.faithfulness` coi hai số cách nhau dưới `decision.TIE` = 1e-9 là bằng nhau; hai tỉ lệ khác nhau thật cách nhau ít nhất 2,5e-5. Hòa không tính là thắng đối chứng.
  - Hiệu chỉnh chéo 2 phần theo vị trí trên tập test, vì tập val đã dùng để chọn mô hình.
- **Đối sánh với bài báo:** `notebooks/colab_weeds_authors.ipynb` (sinh bởi cùng script) đánh giá các mô hình công bố sẵn của tác giả (`ckpts.zip`) bằng `src/weeds/authors.py`. Nạp checkpoint của bên thứ ba luôn dùng `weights_only=True`. Kết quả khớp bài báo; mô hình phân vùng chính của đề tài là mô hình công bố của tác giả.
- **Đối sánh với độ bất định của mô hình (28/11/2026, theo góp ý của thầy):** `src/weeds/uncertainty.py` (chạy cục bộ) so quy tắc ba mức với "ngưỡng cố định + chuyển cho người kiểm tra" **cùng số ô CHƯA CHẮC**, chọn ô theo entropy trung bình của ô (`entropy_defer`) hoặc theo s gần τ nhất (`margin_defer`). Kết quả ở `results/weeds_uncertainty/<mô hình>/`. `--aggregators` (02/12/2026) xếp ô thêm theo 13 cách gộp độ bất định của Guarino và cộng sự (CVPR 2026), ghi `uncertainty_aggregators.csv`; cách lấy trung bình gần như không bớt lỗi, các cách chỉ nhìn điểm ảnh cây bớt nhiều hơn nhưng vẫn kém "gần τ". Mô hình MC dropout của tác giả (`dlv3p_do_*`: p = 0,5 sau layer1–3 của ResNet-50, K = 5, như bài gốc mục 4.2 và mã `deeplabv3plus_do`) chạy bằng `python -m src.weeds.authors --mc`, notebook `notebooks/colab_weeds_mcdropout.ipynb`; kết quả giải nén vào `results/weeds_mcdropout/`.
- **Tách bạch phát triển và đánh giá cho điểm s (02/12/2026, thầy yêu cầu "chia sao để đảm bảo không bị rò rỉ dữ liệu"):** `src/weeds/score_check.py` (chạy cục bộ, vài giây) tính cả điểm hiện tại (tỉ lệ điểm ảnh cỏ) lẫn điểm cũ (trung bình P(cỏ)) cho 5 mô hình có bản đồ xác suất trên máy, trên tập val (dữ liệu phát triển, hiệu chỉnh chéo theo vị trí val) và tập test (đánh giá); kết quả ở `results/weeds_score_check/`. Phân tích chọn điểm chỉ báo trên val; trên test báo cả hai điểm. `tests/test_score_check.py` đối chiếu điểm hiện tại với `decision_metrics.csv` của 5 mô hình, điểm cũ với kết quả commit a18280d.
- **Quy tắc của các bài khác (02/12/2026, thầy yêu cầu "đối sánh được nhiều bài báo"):** `src/weeds/baselines.py` (chạy cục bộ, khoảng 50 giây) áp vào thiết lập chính, cùng cách hiệu chỉnh chéo theo vị trí: hai quy tắc còn lại của Melki 2025 (Weed top-1, Weed singleton), SGR của Geifman & El-Yaniv 2017 (r* = 0,1; κ = softmax response hoặc |s − τ|; δ = 0,001 như bài gốc hoặc 0,1) và CRC của Angelopoulos 2024 (FNR theo ô ảnh, α = 0,1). Tham số ghi trong docstring, đặt trước khi chạy. Kết quả ở `results/weeds_baselines/baselines.csv`; test `tests/test_baselines.py`.
- **Bộ dữ liệu thứ hai, WeedMap (02/12/2026, người dùng chọn phương án B1):** Sa và cộng sự, Remote Sensing 2018. Chỉ dùng 5 ảnh ghép RedEdge-M 000–004 (Rheinbach, 18/9/2017) với cách chia của tác giả (huấn luyện 000, 001, 002, 004; kiểm tra 003). Thiết lập khóa trước ở mục 0, ý 9 của file bàn giao; không chỉnh theo kết quả trên WeedMap. `notebooks/colab_weedmap_data.ipynb` (CPU, sinh bởi cùng script, chỉ nhúng `weedmap.py`) tải `Tiles.zip` (2,3 GB, kiểm MD5) từ ETH Research Collection, rồi chạy `src/weeds/weedmap.py` để giải nén phần RedEdge, kiểm (số ô ảnh hiệu dụng, nhãn chỉ số so với ảnh nhãn màu, nhãn 10000) và ghi `weedmap_<ảnh ghép>.npz` lên `MyDrive/De_Tai_Nong_San/weedmap/data/`; tóm tắt kiểm tra giải nén vào `results/weedmap/prep_summary.json`. Test `tests/test_weedmap.py`.
  - **Bước (b), huấn luyện (viết và review 03/12/2026, chạy 04/12/2026: mIoU 003 là 76,81, mép ô ảnh liền nên cách đánh số ô ảnh đúng):** `src/weeds/weedmap_train.py`, notebook `notebooks/colab_weedmap_train.ipynb` (T4, sinh bởi cùng script, nhúng `data`, `model`, `train`, `weedmap`, `weedmap_train`; không sửa `train.py` nên các notebook WeedsGalore không đổi). Ba bước: `check` (kiểm mảng và `prep_summary.json`, sai thì dừng; ghi `data_checks.json` về số ô ảnh có nhãn cây hoặc cỏ so với README và độ liền mép các ô ảnh kề nhau, hai phép này không dừng notebook), `train` (100 epoch, mô hình epoch cuối, không tập val; chạy tiếp từ `last.pt`, lưu 10 epoch một lần vì mỗi lần ghi 0,5 GB lên Drive), `test` (chỉ chạy khi đã huấn luyện xong; chạy thử `--smoke` dùng ô ảnh huấn luyện, không chạm 003). Kết quả giải nén vào `results/weedmap/dlv3p_msi_e100_seed0/` (`probs_test.npz` không commit) và nhãn 003 vào `data/weedmap/weedmap_003_labels.npz`. Test `tests/test_weedmap_train.py`. Không sửa `weedmap_train.py` nữa: file trong repo là đúng bản đã chạy.
  - **Bước (c), tầng quyết định (04/12/2026):** `src/weeds/weedmap_decision.py` (chạy cục bộ khoảng 50 giây) cắt ô 50 × 50 điểm ảnh từ góc trên trái mỗi ô ảnh (7 × 9 ô), chỉ giữ ô toàn điểm ảnh hợp lệ, hiệu chỉnh chéo 2 phần theo bàn cờ (hàng + cột) mod 2 của lưới ô ảnh, rồi áp nguyên các hàm của `decision`, `baselines`, `uncertainty` (chỉ avg và qfr). Kết quả csv nằm cạnh kết quả huấn luyện trong `results/weedmap/dlv3p_msi_e100_seed0/`. Test `tests/test_weedmap_decision.py`. Kết quả chính ở mục "Lưu ý" cuối file này.
- **Huấn luyện thêm (seed, lịch huấn luyện):** `notebooks/colab_weeds_runs.ipynb` chạy các lần trong `src/weeds/runs.py`, tự chạy tiếp qua nhiều phiên Colab; kết quả giải nén vào `results/weeds_runs/`.
- **XAI:** `src/weeds/explain.py` giải thích quyết định của từng ô (Integrated Gradients từ ảnh "đất trống", Grad-CAM, mức quan trọng từng dải phổ) và kiểm chứng độ trung thực bằng phép che vùng có đối chứng ngẫu nhiên. Notebook: `notebooks/colab_weeds_xai.ipynb`; kết quả giải nén vào `results/weeds_xai/`.
  - Test chạy cả quy trình mất khoảng 2 phút, chỉ chạy khi đặt `WEEDS_SLOW_TESTS=1`. Phải chạy test này trước khi đưa code XAI đã sửa lên Colab.
  - **`results/weeds_xai/`, `results/weeds_counterfactual/` (15/11/2026) và `results/weeds_cfcheck/` (16/11/2026) là kết quả với điểm s mới** (mục 3.7 file bàn giao).
    - Hình và demo đã cập nhật theo các kết quả này (16/11/2026). Báo cáo tiến độ: bản mới `docs/BAO_CAO_TIEN_DO_16_11.md`, bản 11/11 giữ nguyên.
    - `check_example` cho lệch tới 2 điểm ảnh giữa bản đồ đã lưu và lần chạy trên Colab (16/216 ô lệch 1–2 điểm ảnh).
    - Bản điểm cũ ở τ = 0,1% lưu ở `data/ket_qua_cu/tau0.001_diem_cu/`, bản τ = 1% ở `data/ket_qua_cu/tau1/` (đều không commit).
  - Đã chạy ngày 09/11/2026 (ở τ = 1%). Kết quả phân tích nằm cuối mục 5 của file bàn giao: IG trung thực, Grad-CAM không trung thực ở mức ô lưới, IG không hơn bản đồ xác suất cỏ của chính mô hình.
  - **Giải thích phản thực** (hướng chính từ ngày 10/11): `src/weeds/counterfactual.py` tính "bỏ những vùng cỏ nào thì ô hết phun, thêm bao nhiêu cỏ thì ô phải phun" từ bản đồ xác suất, chạy cục bộ. Kết quả ở `results/weeds_counterfactual/`. Ở τ = 1%, ước lượng trùng với mô hình chấm lại ở 96,5% trường hợp (95,1% nếu bỏ các trường hợp trùng hiển nhiên) và hơi lạc quan ở ô sát ngưỡng; ở τ = 0,1% chỉ còn 84,9% (78,2%), vì ngưỡng phun nhỏ (khoảng 4–6 cm² cỏ dự đoán) so với sai số của ước lượng. Với điểm s mới (15/11/2026), ở τ = 0,1% con số này là 92,3% (89,2%). Phần kiểm chứng bằng mô hình nằm ở `src/weeds/counterfactual_check.py` và `notebooks/colab_weeds_cfcheck.ipynb`; kết quả giải nén vào `results/weeds_cfcheck/`. Đã chạy ngày 10/11/2026 ở τ = 1% (khoảng 1 giây mỗi ô trên T4): ước lượng đúng chính xác k ở 46/104 ô PHUN, lệch không quá 1 vùng ở 78% ô và thường lạc quan. Ở τ = 0,1% (15/11/2026): 59/180 và 54%, vì ngưỡng phun (4,2–5,9 cm²) sát mức mô hình chấm cho ô toàn đất trống (khoảng 3 cm²); ô PHUN mong manh vẫn ổn (20/22 lệch ≤ 1 vùng). Với điểm s mới (16/11/2026): 68/174 và 65,5%; ô mong manh đúng 20/25, lệch ≤ 1 vùng 23/25. **Lời giải thích đưa vào báo cáo dùng k đã được mô hình kiểm chứng.** Chi tiết ở cuối mục 5 và mục 6, 2b của file bàn giao.
- **Ảnh xem trước cho thầy:** `scripts/export_weeds_images.py` xuất ảnh JPG của cả 156 ô ảnh vào `data/weedsgalore/anh_xem_truoc/`. `scripts/make_pipeline_figure.py` vẽ sơ đồ xử lý trên một ô ảnh test thật. `scripts/make_counterfactual_figure.py` vẽ hình giải thích phản thực cho 3 ô tiêu biểu (`data/weedsgalore/hinh_giai_thich_phan_thuc.png`, matplotlib); ví dụ được chọn theo quy tắc cố định, không chọn bằng mắt; `--simple` vẽ bản gọn cho khổ A4 (`hinh_giai_thich_don_gian.png`). `--lang en` (cả hai script; với hình phản thực chỉ bản chi tiết) vẽ bản tiếng Anh cho bài báo; mặc định vẫn là tiếng Việt và demo dùng tiếng Việt. Mọi số hiển thị trong hình và demo làm tròn nửa lên bằng `fixed_half_up` (`scripts/export_weeds_images.py`); không dùng `f'{v:.2f}'`, vì cách này làm tròn xuống các tỉ lệ điểm ảnh có đuôi 5 (0,145% thành 0,14%).
- **Hình thêm cho bài báo (21/11/2026):** `scripts/make_paper_figures.py` vẽ từ `results/` vào `data/bai_bao/hinh/` ba hình: `nguong_conformal` (hai ngưỡng hiệu chỉnh trên phần vị trí thứ nhất, mô hình 5 dải và RGB của tác giả), `do_nhay_tau` (mức sai và tỉ lệ chưa chắc của 14 mô hình ở 7 mức τ) và `ig_gradcam` (Grad-CAM và IG của 9 ô; ô ảnh trung vị dưới theo tương quan Grad-CAM, trùng ô ảnh của Hình 1). `--lang en` vẽ bản tiếng Anh. Test: `tests/test_paper_figures.py`. Sửa hình hay chú thích thì chạy lại `data/bai_bao/kiem_tra.py` (ledger có mục cho từng câu chú thích) và `kiem_tra.py --en`.
  - **Hình 1 và Hình 5 của bài vẽ bằng `--paper` (29/11/2026):** `make_pipeline_figure.py --run results/weeds_authors/dlv3p_msi_3 --paper [--lang en]` và `make_counterfactual_figure.py --paper [--lang en]` vẽ đúng khổ in (6,5 inch, chữ khoảng 7 pt), không có tiêu đề và ghi chú (chú thích của bài nói thay). Chế độ mặc định giữ nguyên từng byte cho báo cáo và demo; demo dùng `STYLE` mặc định của `make_counterfactual_figure.py`. Hình 5 đặt `\begin{figure}[p]` vì cao hơn giới hạn hình đầu trang.
  - **Bài LNCS (thầy yêu cầu 30/11/2026):** `data/bai_bao_lncs/main.tex` theo khuôn mẫu của thầy (`template_conf_sp_huy.zip`), chỉ bản tiếng Anh, tối đa 15 trang kể cả tài liệu tham khảo; bản tiếng Việt `data/bai_bao/bai_bao.tex` dừng. Hình ở khổ 12,2 cm: `make_pipeline_figure.py --run results/weeds_authors/dlv3p_msi_3 --paper --width-in 4.8` (có khối giải thích lấy từ `results/weeds_cfcheck`, nên chỉ vẽ được với mô hình này), `make_paper_figures.py --fig sensitivity --lncs --format pdf`, `make_counterfactual_figure.py --lncs` (chỉ ví dụ ô CHƯA CHẮC). Bộ mô hình: `es_seed0` thay lần chạy 2 (`weeds_pilot_b8`), 15 mô hình, 105 trường hợp. Bảng đối chiếu `kiem_tra.py` còn neo vào bản tiếng Việt, phải chuyển sang bản LNCS khi viết.
- **Báo cáo tiến độ gửi thầy:** hai bản, đều chỉ có chữ và được commit.
  - `docs/BAO_CAO_TIEN_DO.md` (11/11/2026, τ = 1%, điểm s cũ) là bản đã gửi thầy, **giữ nguyên để đối chiếu**. Bản có hình cũ là `data/weedsgalore/BAO_CAO_TIEN_DO_co_hinh.md` và `BAO_CAO_TIEN_DO.pdf`; hình cũ ở `data/weedsgalore/hinh_bao_cao_11_11/`. Không sinh lại bản có hình này, vì các file hình mà nó trỏ tới đã được vẽ lại.
  - `docs/BAO_CAO_TIEN_DO_16_11.md` (τ = 0,1%, điểm s mới) là bản hiện hành, có mục "thay đổi so với bản 11/11". `scripts/embed_report_images.py` mặc định sinh bản có hình của nó vào `data/weedsgalore/BAO_CAO_TIEN_DO_16_11_co_hinh.md` (không commit vì chứa ảnh của bộ dữ liệu). Sửa chữ ở bản trong `docs/` rồi chạy lại script.
- **Bản demo tiến độ cho thầy:** `demo/app.py` (Streamlit 1.65), chạy bằng `.venv/Scripts/streamlit run demo/app.py` rồi mở http://localhost:8501.
  - **Trang đầu "Chạy thử hệ thống"** (`demo/views/pipeline.py`, phần tính toán ở `demo/pipeline.py`, người dùng chọn ngày 12/11/2026): nhận một ô ảnh 5 dải (chọn từ bộ dữ liệu hoặc upload 5 file PNG 16 bit), chạy mô hình tác giả `dlv3p_msi_3` **trên CPU của laptop** (chỉ suy luận, không huấn luyện), rồi hiện kết quả từng module. Kiểm chứng phản thực bằng mô hình và IG chỉ chạy khi bấm nút, có báo trước thời gian. Trọng số nằm ở `data/weedsgalore/ckpts/` (không commit).
  - Ngưỡng: ô test của 3 đợt bay trước ngày phun dùng ngưỡng của phần vị trí còn lại (đúng như báo cáo); ô khác dùng ngưỡng hiệu chỉnh trên cả 216 ô test.
  - Các trang "Kết quả đánh giá" chỉ đọc `results/` và tính lại quyết định từ bản đồ xác suất bằng `src/weeds`. Phần tính toán nằm ở `demo/core.py` (không dùng Streamlit). Phần vẽ dùng lại hàm của `scripts/make_counterfactual_figure.py`.
  - Thiết lập nào có trong `decision_metrics.csv` thì trang tự đối chiếu với file (`core.saved_difference`); thiết lập khác thì ghi "đang khám phá". Chữ hiển thị không được gõ số cứng: số phải đọc từ file kết quả.
  - Test: `tests/test_demo.py`, `tests/test_demo_pipeline.py`. Test chạy mọi trang chỉ chạy khi đặt `WEEDS_SLOW_TESTS=1`; phải chạy test này sau khi sửa demo.
- **Đo thời gian xử lý (11/12/2026, cho phần "thời gian thực" của đề án định hướng ứng dụng):** `scripts/time_pipeline.py` (chạy cục bộ khoảng 2 phút, chỉ suy luận trên CPU) đo từng khâu bằng chính các hàm của trang "Chạy thử hệ thống" (`demo/pipeline.py`): đọc ảnh, phân vùng (`dlv3p_msi_3`, float32), quyết định, giải thích phản thực nhanh, kiểm chứng phản thực cho ô CHƯA CHẮC; quy ra 1 ha (4.444 ô ảnh 1,5 m). Kết quả ở `results/weeds_timing/cpu.json` (laptop, PyTorch 4 luồng): phân vùng 4,1 giây mỗi ô ảnh, khoảng 5,1 giờ cho 1 ha; quyết định và giải thích nhanh cộng lại 0,06 giây; kiểm chứng 13,4 giây mỗi ô CHƯA CHẮC (chỉ đo 2 ô, đều cần 3 ảnh).
- **Khi ghi file bằng Python trên Windows, dùng `write_bytes` hoặc `newline='\n'`.** Repo dùng ký tự xuống dòng LF, còn `Path.write_text` mặc định đổi sang CRLF.
- `.gitattributes` đặt `* -text` để giữ nguyên từng byte của file dữ liệu và mô hình.

## Đóng góp của đề tài

Đóng góp không nằm ở việc phân vùng chính xác hơn bài báo gốc, mà ở **tầng quyết định**:
- quyết định phun / không phun / chưa quyết cho từng ô lưới, có bảo đảm conformal theo lớp về tỉ lệ bỏ sót và tỉ lệ phun nhầm;
- hiệu chỉnh lại khi sang đợt bay mới;
- giải thích từng quyết định và **kiểm chứng độ trung thực của lời giải thích** (che vùng, có đối chứng ngẫu nhiên);
- đánh giá bằng chỉ số ở mức quyết định: giảm thuốc, tỉ lệ chưa quyết, bỏ sót, phun nhầm (theo Melki 2025).

Các bài gần nhất (Celikkan 2023, 2025; Melki 2025) được so sánh ở mục 3 của file bàn giao.

Lưu ý (cập nhật 16/11/2026, báo cáo 16/11 mục 4.2):
- Ở thiết lập chính (τ = 0,1%), với mô hình 5 dải của tác giả, conformal **không hơn** plug-in: bỏ sót 7,2% so với 6,2%, phun nhầm bằng nhau (1/22 ô), thêm 7 ô CHƯA CHẮC.
- Giá trị của conformal thể hiện khi mô hình yếu hơn: với mô hình RGB, plug-in bỏ sót 28,9%, conformal bỏ sót 0% nhưng 36,1% số ô CHƯA CHẮC. Ở τ = 1%, conformal bỏ sót 2,8% so với 6,5% của plug-in.
- WeedMap (04/12/2026, τ = 0,1%, 4.533 ô): ngưỡng cố định bỏ sót 20,0%; ba mức bỏ sót 0%, phun nhầm 6,2% nhưng 62,8% số ô CHƯA CHẮC. Lý do: hai ngưỡng bằng 0, vì hơn 10% số ô cần phun có s = 0. Ở cả 7 mức τ, ba mức giữ hai tỉ lệ ≤ 10%, ngưỡng cố định bỏ sót > 10%.
- Phải trình bày đúng như vậy. Không đổi τ chính theo kết quả.
