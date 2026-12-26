# Bàn giao giữa các phiên làm việc với Claude (cập nhật 16/11/2026)

Đọc file này cùng `CLAUDE.md` trước khi làm tiếp. Mọi số liệu dưới đây lấy từ file kết quả thật, có ghi nguồn.

## 0. Bắt đầu phiên mới: trạng thái và việc cần làm (16/11/2026)

**Đề án thạc sĩ và đề cương (26/12/2026): đọc `data/luan_van/BAN_GIAO_DE_AN.md` trước** (không commit). File này ghi bản mới nhất của đề án (82 trang) và đề cương, các quyết định của người dùng, việc còn lại, và cách sửa file Word. **Nhóm B đã làm (tối 26/12): ý 13 ở cuối mục này.** Phần mềm đủ chức năng theo thiết kế; cả năm phân tích đã hứa có kết quả và đã viết vào đề án. Phân tích cuối (biên giả) làm phần mềm đổi cách xóa mảnh sang mảnh toàn đất gần nhất.

**Bài báo (25/12/2026): ý 12 ở cuối mục này**: bài Procedia được FTNCT-09 nhận, yêu cầu sửa nhỏ, hạn nộp 30/12/2026. Bản LaTeX 10 trang đã sửa xong theo phản biện (25/12 thêm hai chi tiết theo ý #4.6, #4.4, vẫn 10 trang); file trả lời phản biện đã xong; phần đăng ký hội nghị đã xong. Bản Word trên template của hội nghị và PDF xuất từ bản Word đã xong, 10 trang (`data/bai_bao_procedia/ban_word/`). Số trang trong thư đã khớp bản này. Chỉ còn nộp: đoạn đầu mục 7.7 của `data/bai_bao_procedia/phan_bien_ftnct09.md`.

**Tổ chức lại thư mục (25/12/2026):** thư mục gốc không còn file rời; tìm tài liệu bằng `data/MUC_LUC.md`. Bộ file đem nộp và gửi thầy (bản sao) ở `nop_bai/`. Đã đưa vào Thùng rác 7 zip kết quả Colab (`ket_qua_*.zip`; mọi file bên trong có bản giống từng byte trong `results/` hoặc `data/weedmap/`) và một PDF trùng. Các chỗ cũ trong file này ghi "thư mục gốc" cho những file đó là theo thời điểm viết.

**Trước đó (15/12/2026): ý 11** (bản Procedia của trợ lý lấy từ chữ ngày 08/12; góp ý "rò rỉ dữ liệu" của thầy; 29/29 tài liệu tham khảo có thật; hiệu chỉnh một chiều trên val cho 48/105 trường hợp vượt 10%; đã chép chữ 09/12 vào file Procedia ở `data/bai_bao_procedia/`, thầy yêu cầu tối đa 10 trang: đạt 10 trang với định dạng của trợ lý thu nhỏ, theo định dạng của template thì 11 trang, chờ người dùng chọn; 16/12 đã thêm các ý quan trọng của góp ý rò rỉ vào bản Procedia, vẫn 10 trang; 18/12 sửa câu về SEDC sau khi đối chiếu bản Vermeire 2022, vẫn 10 trang). Ý 10: phần ứng dụng cho đề án (đo thời gian xử lý, trang demo "Xử lý cả đợt bay", quy trình cho người vận hành).

**Về bài báo (09/12/2026): đọc ý 9** (trả lời của thầy ngày 02/12, các việc A, C đã làm, bộ dữ liệu thứ hai WeedMap: thiết lập đã khóa, bước (a) chuẩn bị dữ liệu và (b) huấn luyện đã chạy trên Colab, (c) tầng quyết định đã chạy trên máy; bài LNCS: mục 4 viết ngày 04/12, ngày 05/12 cắt còn 15 trang kể cả tài liệu tham khảo, có nháp tóm tắt và kết luận, rồi sửa theo góp ý của thầy ngày 28/11, điền tác giả (chỉ người dùng) và thêm đoạn cấu trúc bài báo, vẫn 15 trang; ngày 06/12 sửa 6 chỗ sau lượt rà soát và xóa comment nội bộ của `main.tex`, vẫn 15 trang; ngày 07/12 đọc lần cuối rồi sửa 6 chỗ và câu Tóm tắt; ngày 08/12 rà mục 3 (sửa 8 chỗ, vẽ lại Hình 1), mục 4 (sửa 7 chỗ) và mục 2 (sửa 8 chỗ); ngày 09/12 rà Tóm tắt, Giới thiệu, Kết luận (sửa 7 chỗ), vẫn 15 trang, bài sẵn sàng gửi thầy; kết quả và việc tiếp theo ở cuối ý 9, mục "Bài LNCS, cập nhật 05/12/2026").

**Trạng thái:**
- **Thiết lập chính:** ô 0,5 m, τ = 0,1%, điểm s là tỉ lệ điểm ảnh mà mô hình xếp vào lớp cỏ, α = β = 0,1, gộp 3 đợt bay trước ngày phun, hiệu chỉnh chéo 2 phần theo vị trí. Xem CLAUDE.md, mục "Tầng quyết định".
- **Kết quả trong `results/` đã theo điểm s mới (mục 3.7):** 4 thư mục có bản đồ xác suất (2 mô hình tác giả, 2 lần chạy thử), 12 mô hình tự huấn luyện, XAI, phản thực và kiểm chứng phản thực. Các dòng plug-in ở τ = 0 của 12 mô hình tự huấn luyện đã tính lại ngày 16/11 bằng `colab_weeds_runs_rescore.ipynb` (kiểm tra ở mục 3.7).
- **Demo, 3 hình và báo cáo tiến độ đã cập nhật.** Báo cáo mới là `docs/BAO_CAO_TIEN_DO_16_11.md` (đã review: mọi số đếm lại từ bảng từng ô); bản 11/11 giữ nguyên để đối chiếu.
- **Phát hiện chính phải trình bày đúng** (CLAUDE.md, mục "Lưu ý"): ở τ = 0,1% với mô hình 5 dải, conformal không hơn plug-in. Ưu điểm của conformal thể hiện ở mô hình RGB và ở τ = 1%.
- **Git:** mọi thay đổi đã commit và push lên `main`. Ảnh dùng để quay demo nay ở `data/weedsgalore/anh_quay_demo/` (trước là `test_demo/` ở thư mục gốc; dọn thư mục ngày 22/11: PDF tham khảo ở `data/tai_lieu/`, kết quả cũ ở `data/ket_qua_cu/`, gói Overleaf ở `data/bai_bao/`; đã xóa các zip kết quả Colab ở thư mục gốc sau khi kiểm mọi file bên trong đã có bản giống hệt trong `results/`, `data/ket_qua_cu/` hoặc git).
- **Test:** 111 test đạt, kể cả test chậm (`WEEDS_SLOW_TESTS=1`), chạy ngày 17/11 sau mọi thay đổi của phiên.
- **Review lại báo cáo 16/11 và demo (16/11, người dùng yêu cầu):**
  - Mọi số của báo cáo được tính lại từ `results/` bằng một script độc lập; các câu về dữ liệu và bài báo được đối chiếu lại với PDF (Celikkan 2025 tr. 3–4, Celikkan 2023 tr. 1, Melki 2025 tr. 7–10).
  - Sửa báo cáo: tương quan Grad-CAM 0,983 thành 0,965. Số 0,983 là trung vị trên 864 cặp ô; demo, bản 11/11 và mục 5 dùng trung vị trên 24 ô ảnh. Ghi rõ "7 lần với batch 8, không kể lần chạy thử đầu dùng batch 2".
  - Sửa demo: ở τ = "có cỏ là phun", số ô đếm sai (216 ô cần phun thay vì 209, bỏ sót "28 ô" thay vì 21, phun nhầm "0/0 ô"), vì `demo/core.decide` dùng `w >= tau`; tỉ lệ vẫn đúng vì lấy từ `src.weeds`. Nay dùng `decision.needs_spray`, có test cho mức này.
  - Sửa chữ demo: IG chia xác suất cỏ, không phải lượng cỏ dự đoán (trang đầu, trang 5, tiêu đề hình IG); câu "ngưỡng cố định gần đạt mức tốt nhất" thành "cách của đề tài chưa tốt hơn ngưỡng cố định"; danh sách đường huấn luyện bị lặp hai lần chạy thử; vài câu diễn đạt.
  - **Rà lần 2 (17/11):** đọc chữ và số trên 2 hình của báo cáo; chạy demo ở các trạng thái chưa thử (mô hình khác, từng đợt bay, ô 25 và 37,5 cm, hiệu chỉnh trên val, τ và α khác, ví dụ CHƯA CHẮC và KHÔNG PHUN, ô ngoài tập kiểm tra); kiểm bằng số liệu các câu về ngưỡng (cả 3 bộ ngưỡng ở thiết lập chính đều có λ_hi < λ_lo; không ô nào có điểm bằng đúng ngưỡng).
    - Báo cáo: không có lỗi mới.
    - Demo, đã sửa: phần trăm cỏ dự đoán trong lời giải thích ghi 2 chữ số (trước ghi "0,1%" cho 0,095%, trùng ngưỡng τ); chú thích và tooltip của biểu đồ ở τ = 0 (ô phun nhầm nằm ngay trên đường ngang, không ở dưới); "tách 4 loài cỏ" thành "4 lớp cỏ". Hình chi tiết `hinh_giai_thich_phan_thuc.png` vẽ lại vì cùng câu chữ; hình trong báo cáo không đổi.
    - Giữ nguyên "sát ngưỡng": 11 ô mong manh có lượng cỏ 1,05–2,06 lần ngưỡng phun, trong khi ô PHUN điển hình gấp 11 lần (trung vị); báo cáo định nghĩa "sát ngưỡng" là "mong manh".
  - **Rà lần 3 (17/11, theo cách ở mục 7):**
    - Kiểm tự động mọi trạng thái bằng chính các hàm mà trang gọi:
      - trang 3: 1 809 thiết lập (4 mô hình × 4 cỡ ô × 11 mức τ × 5 phạm vi × 2 cách hiệu chỉnh, cộng 49 cặp α, β), trong đó 505 thiết lập có trong file kết quả và đều khớp;
      - trang 4: đủ 216 ô;
      - trang đầu: 468 ô của 52 ô ảnh tập kiểm tra và tập val.
    - Chạy thêm các nhánh chưa từng chạy: ô ảnh tập huấn luyện; nút cho mô hình chấm lại trên máy.
    - Kết quả: không còn lỗi.
    - Thêm 2 test: `test_every_tau_of_the_slider_counts_and_decides_as_shown` và `test_explanation_sentences_agree_with_the_data`. Đưa lại lỗi đếm ở τ = 0 thì test đầu báo lỗi.

- **Bản thảo bài báo (17/11/2026, tiếng Việt):** nằm ở `data/bai_bao/`, không commit vì repo công khai.
  - Gồm `bai_bao.tex`, `tai_lieu.bib` và `hinh/` (pdfLaTeX + BibTeX, 15 trang), bản PDF `bai_bao.pdf`, và gói để tải lên Overleaf `data/bai_bao/bai_bao_overleaf.zip`.
  - **Bảng đối chiếu từng khẳng định (18–19/11/2026, người dùng yêu cầu vì lần rà nào cũng thấy lỗi mới):** `.venv/Scripts/python data/bai_bao/kiem_tra.py` (chạy từ thư mục gốc repo, khoảng 15 giây) sinh `data/bai_bao/doi_chieu.md`.
    - Mỗi câu và mỗi dòng bảng (319 đơn vị sau lần sửa thứ ba ngày 19/11) có mục đối chiếu, kèm bằng chứng:
      - số ghép từ giá trị tính lại từ `results/`, nên số trong bài lệch là báo lỗi;
      - dòng mã đặt thiết lập;
      - câu trích nguyên văn của bài được trích, có kiểm số trong câu trích;
      - điều kiện tính từ kết quả;
      - phép tìm từ khóa cho câu "bài X không có ...";
      - lập luận (68 mục, chủ yếu là câu dẫn ý, cấu trúc bài, tiêu đề cột).
    - Script báo những câu chưa có mục đối chiếu, những số và trích dẫn chưa có bằng chứng.
    - Script tính lại các bảng quyết định từ bản đồ xác suất bằng `src/weeds/decision.py`; 145/145 dòng khớp `decision_metrics.csv`.
    - Script đối chiếu từng trường của 38 mục tài liệu (tên bài, tác giả, nơi đăng, năm, tập, số, trang) với Crossref, OpenAlex, arXiv, PMLR, Semantic Scholar, mục lục kỷ yếu NeurIPS 2017–2019, bản PDF trên trang BMVC 2018 và trang tạp chí Harvard JOLT. Cả 38 mục đều khớp; các sai khác chỉ do phiên bản khác (arXiv, SSRN, bản tạp chí) được ghi lý do trong `BIB_NOTE`.
    - Đã thử bằng cách cố ý cài 4 lỗi số vào một bản sao của bài: cả 4 bị bắt.
    - `--en ban_en.tex` so số (theo giá trị), khóa trích dẫn và nhãn của bản tiếng Anh với bản tiếng Việt; dùng khi người dùng dịch.
    - Nguồn để đối chiếu tải bằng `data/bai_bao/tai_nguon.py` vào `data/bai_bao/nguon/` (toàn văn arXiv và Europe PMC, PDF bài gốc, bản ghi xuất bản). Đọc nguồn bằng `nguon_van_ban.py`, tách câu bằng `cau_trong_bai.py`. Script cũ `so_lieu.py` chỉ in số, không còn là phép kiểm chính.
  - Người dùng muốn bài viết bằng tiếng Việt; người dùng tự dịch sang tiếng Anh, thầy viết lại khi nộp, nơi nộp chưa chọn.
  - Các quyết định khi viết (người dùng để Claude tự quyết):
    - hiệu chỉnh lại theo đợt bay không nhận là đóng góp mà báo cáo là hạn chế;
    - thêm đối sánh với quy tắc "Weed in set" của Melki 2025, chính là chính sách `conformal_miss_only` có sẵn trong `decision_metrics.csv`. Ở τ = 0,1%: mô hình 5 dải bỏ sót 10,8%, mô hình RGB phun toàn ruộng;
  - Sửa ngày 18/11 theo yêu cầu người dùng:
    - đã điền tên tác giả và đơn vị (chỉ có trong file `.tex`);
    - bài **không có mục Hạn chế**, chỉ có mục 5.5 Hướng phát triển. Hai ý cần minh bạch vẫn giữ trong phần phương pháp: điểm s được chọn sau khi thấy mức nền trên tập kiểm tra (mục 3.3), C2 được viết lại khi đổi τ (chú thích ở mục 3.5);
    - có bản hình tiếng Anh `hinh/so_do_xu_ly_en.png` và `hinh/giai_thich_phan_thuc_en.png`, vẽ bằng tùy chọn `--lang en` mới của `scripts/make_pipeline_figure.py` (`--run results/weeds_authors/dlv3p_msi_3`) và `scripts/make_counterfactual_figure.py` (chỉ bản chi tiết, không có `--simple`). Bản tiếng Việt của cả ba hình vẽ lại vẫn giống từng byte; 25 test của hai script và demo đạt.
  - Rà toàn bộ bài và hình ngày 18/11 (người dùng yêu cầu), đã sửa:
    - **Số làm tròn sai trong hình và demo:** tỉ lệ điểm ảnh có đuôi đúng 5 (0,145%, 0,405%, 0,075%, 0,195%) bị Python làm tròn xuống, vì số thực nhị phân nằm ngay dưới nửa. Đã sửa ngày 18/11:
      - mọi số hiển thị (hai script vẽ hình, `demo/ui.py`, `demo/figures.py`, nhãn cm² trên đường cong của demo) nay làm tròn nửa lên bằng một hàm chung `fixed_half_up` (`scripts/export_weeds_images.py`); có test cho cả script lẫn demo (đưa lại cách cũ thì test báo lỗi);
      - đã vẽ lại hình của bài và của báo cáo 16/11 (`so_do_pipeline_tac_gia.png`, `hinh_giai_thich_phan_thuc.png`, `hinh_giai_thich_don_gian.png`), rồi tạo lại `BAO_CAO_TIEN_DO_16_11_co_hinh.md`. Hình sơ đồ và hình chi tiết của báo cáo nay giống từng byte hình trong bài. Bản cũ lưu ở `data/weedsgalore/hinh_bao_cao_16_11_truoc_sua_lam_tron/`;
      - kiểm tra: 111 test mặc định đạt; 30 test của demo đạt, kể cả hai test chậm mở từng trang (`WEEDS_SLOW_TESTS=1`).
    - **Câu về bài khác, đối chiếu lại toàn văn:**
      - Peña 2013 dùng ảnh đa phổ và có đánh giá độ chính xác mức cỏ (86%, 28 khung mẫu);
      - Huang 2018 dùng ô 0,5 m và có đánh giá độ chính xác bản đồ phun (trên 0,94), nên câu "không đánh giá tỉ lệ sai ở mức quyết định" đã sửa thành "không có cơ chế giới hạn trước tỉ lệ sai";
      - Allmendinger 2024: vùng phun nhỏ nhất là 1 m × 1 m theo cả hai chiều (béc chồng tia, phun 0,5 m trước và sau cây cỏ), không phải 0,5 m × 1 m;
      - Celikkan 2023 dùng Sugarbeets2016 và PhenoBench;
      - bài chỉ dùng lại chỉ số mức giảm phun của Melki, không dùng lượng phun dư.
    - **Câu chưa chính xác về số liệu hoặc phương pháp:** phần giảm vượt mức tối đa bằng số ô bỏ sót trừ số ô phun nhầm; 22/194 ô cần phun mà mô hình RGB không thấy điểm ảnh cỏ nào (đã thêm vào `so_lieu.py`); điều kiện dừng của phép quét phản thực; đánh giá phân vùng chạy ở cả fp32 lẫn fp16; ở τ ≤ 0,06% là "nhiều ô" (45,4%) chứ không phải "hầu hết" ô CHƯA CHẮC.
    - Bỏ ý "thử nghiệm ngoài đồng" trong Hướng phát triển (người dùng yêu cầu). Bài 15 trang.
  - Sửa ngày 18–19/11 khi dựng bảng đối chiếu (mọi câu dưới đây đã có câu trích nguyên văn trong `doi_chieu.md`):
    - Celikkan 2025: cỏ cạnh tranh "dinh dưỡng, nước và không gian", không phải "ánh sáng".
    - Câu "nông dân thường phun toàn ruộng, tốn kém, ảnh hưởng môi trường" nay trích Celikkan 2023 (nguồn nói đúng ý này). Christensen 2009 chỉ định nghĩa công nghệ phòng trừ cỏ theo vị trí; câu "chỉ xử lý những chỗ có cỏ" nay trích Peña 2013 và Celikkan 2025.
    - Câu "WeedsGalore là bộ dữ liệu đầu tiên" viết lại theo đúng câu của tác giả: bộ dữ liệu UAV đa phổ công khai đầu tiên cho theo dõi cỏ dại trên ruộng ngô.
    - Câu "các nghiên cứu phân vùng dừng ở độ đo điểm ảnh" nay chỉ nêu hai bài đã đọc toàn văn (Celikkan 2023, 2025).
    - Sa 2018: lập bản đồ trên ảnh ghép (orthomosaic) ruộng củ cải đường; bỏ "trên toàn ruộng".
    - Longchamps 2014: "tùy mức chấp nhận cỏ của từng chuyên gia" (nguồn: "level of tolerance of the expert adviser"), không phải "mức chấp nhận rủi ro".
    - Câu "ngưỡng phun quyết định phần lớn lượng thuốc tiết kiệm" thành "là một yếu tố then chốt" (tên bài San Martín 2016), có trích dẫn.
    - Melki 2025: dữ liệu "không công khai" (nguồn: "proprietary"), không phải "của doanh nghiệp".
    - Melki 2025: bỏ cặp số 0,45/0,50 của thí nghiệm 2. Dòng "Marginal" của Bảng 5 bài đó tự mâu thuẫn: tỉ lệ phun 0,50 trừ mức nhiễm 0,45 không bằng lượng dư 0,20 in cùng dòng. Chỉ giữ số thí nghiệm 1 (giảm phun 0,60 ở mức nhiễm 0,29; nhất quán: 0,40 − 0,29 = 0,11).
    - Câu về thí nghiệm trang trại mới của Melki ghi rõ: mô hình và ngưỡng hiệu chỉnh trên dữ liệu cũ, không huấn luyện hay hiệu chỉnh lại.
    - SEDC tìm "một tập nhỏ" phân đoạn (nguồn: "a small set"), không phải "nhỏ nhất". Fong và Dabkowski tìm vùng nhỏ nhất mà khi xóa thì điểm phân loại giảm mạnh.
    - Adebayo 2018: một số phương pháp "không phụ thuộc vào cả mô hình lẫn quá trình sinh dữ liệu" (đúng câu tóm tắt).
    - LayerCAM: chỉ nêu điều tóm tắt nói (xét lại quan hệ giữa bản đồ đặc trưng và gradient để định vị chi tiết hơn). Câu cũ "giữ gradient theo từng vị trí" không có trong nguồn đã tải.
    - Bỏ "tác giả dùng fp32": bài gốc chỉ nói huấn luyện trên GPU A100.
    - Danh mục: số trang Fong 2017 thành 3449–3457 (bản ghi IEEE, DOI 10.1109/ICCV.2017.371); DeepLabv3+ thành 833–851 (bản ghi Springer, DOI 10.1007/978-3-030-01234-2_49).
  - **Lượt rà độc lập ngày 19/11** (một tác tử chỉ đọc, không được mở bảng đối chiếu, tự tính lại từ dữ liệu gốc):
    - Không thấy số nào sai trong tóm tắt, 5 bảng, mục 4 và hai hình.
    - Có 15 lỗi về nghĩa mà bảng đối chiếu không bắt được, vì bảng chỉ kiểm câu trích có trong nguồn, không kiểm câu viết lại có đúng nghĩa không. Đã kiểm lại từng phát hiện với nguồn rồi mới sửa:
      - Popordanoska: hiệu chỉnh trên từng ảnh là điều kiện **đủ, không phải cần** (câu cũ "chỉ ... khi" là sai).
      - Trình tự được viết đúng: ba tiêu chí đặt trước lần chạy thử cho τ = 1% với C2 cũ "giảm ≥ 30%". τ = 0,1% và C2 mới đặt sau đó. Việc đổi không làm phương pháp có lợi hơn (ở τ = 1% ba mức tốt hơn ngưỡng cố định, ở 0,1% thì không). Bỏ câu "τ chọn theo tài liệu, không theo kết quả" và bỏ chú thích cuối trang.
      - Chú thích Hình 1 nay nói: ô ảnh minh họa chứa 3 trong 14 ô bỏ sót, và Ô 1 (CHƯA CHẮC) cũng cần phun.
      - Bảng 1: cả hai bài Celikkan chỉ gợi ý không phun hoặc tránh phun sai khi bất định cao, không chuyển cho người kiểm tra; cột "Chờ người kiểm tra" nay là "Không" cho cả hai.
      - "Theo các chỉ số của Melki" thành: chỉ mức giảm diện tích phun là chỉ số của Melki.
      - Béc 0,5 m "thông thường" chỉ dẫn Allmendinger. San Martín dùng 0,5 m trong mô phỏng và tự ghi kích thước đó không phải loại thông dụng.
      - San Martín: tăng ngưỡng "có thể để lại vùng không được phun", không phải "bỏ sót nhiều hơn" nói chung.
      - Thêm câu: phép xóa không huấn luyện lại có thể đo cả lệch phân phối (Hooker).
      - "Nguyên nhân là mô hình nhìn cả ngữ cảnh" thành "có thể do …, hoặc do ô đất trống tạo tín hiệu mới (Dabkowski)".
      - **Số trường hợp vượt 10% nay tính trên cả 14 mô hình × 7 mức τ = 98 trường hợp** (trước chỉ 4 mô hình, 28 trường hợp): ngưỡng cố định 56, Weed in set 46, ba mức 15. Ba mức vượt nhiều nhất 12,5%: 14 trường hợp bỏ sót 10,05–12,44% và 1 trường hợp phun nhầm.
      - Phép thay từng dải đo trên s (cột `ablate_*`, lưu sẵn mức giảm) xếp RE đầu ở 104/181 ô, NIR 47; đã báo cáo cạnh con số 167/181 của IG.
      - "Hơn α × 194 = 19,4 đúng một ô" thành "hơn 19 ô (số lớn nhất trong giới hạn) đúng một ô".
      - 4,5 điểm phần trăm là do 22 ô để đánh giá, không do tập hiệu chỉnh 9 và 13 ô.
      - "Tái hiện độc lập" thành "kiểm chứng mã đánh giá bằng trọng số tác giả và tự huấn luyện lại".
      - Ghi "ở fp32" cho mức lệch dưới 0,005.
      - Chú thích Hình 2 nói rõ ví dụ chọn trong 150/181 ô không đổi ngược quyết định.
    - Còn để trống: đường dẫn mã nguồn.
    - Sau khi sửa: `kiem_tra.py` sạch (314 câu, 316 mục, 0 lỗi), bài 15 trang, gói Overleaf đã tạo lại.
  - **Lượt rà độc lập thứ hai ngày 19/11** (tác tử mới, chỉ đọc, tập trung vào nghĩa của câu):
    - Không có lỗi sai sự thật: diễn giải nguồn, mô tả phương pháp và các câu về quy trình đều khớp nguồn, mã và lịch sử git.
    - Có 4 lỗi gây hiểu nhầm. Đã kiểm lại số liệu của từng lỗi với file kết quả rồi mới sửa:
      - So sánh 15/98 với 56/98 chưa nêu giá phải trả. Nay ghi thêm ở tóm tắt, mục 4.3, 5.1 và kết luận: hệ thống chuyển hơn 30% số ô cho người kiểm tra ở 31/98 trường hợp, 28 trong số đó ở τ ≤ 0,06%; ở τ = 0 trung vị là 88%.
      - Mục 5.3 nói cỡ mẫu nhỏ làm bảo đảm conformal thành gần đúng, điều này sai: bảo đảm vẫn đúng theo kỳ vọng, cỡ mẫu nhỏ chỉ làm một lần hiệu chỉnh dao động mạnh.
      - Câu "không cộng dồn" viết như đã đo. Nay ghi đúng điều quan sát được: bỏ một vùng không làm s giảm đúng bằng số điểm ảnh cỏ của vùng. Lý do k không tối thiểu: thứ tự xếp theo điểm ảnh cỏ dự đoán, không theo tác động thật. Ba trong bốn ô "bỏ hết 100 vùng" có s giảm đều; cả bốn kết thúc ở CHƯA CHẮC, còn 2,19–3,69 cm² cỏ dự đoán; nay tách thành câu riêng.
      - "IG trung thực" nay ghi là IG hơn đối chứng ngẫu nhiên trong phép xóa vùng nhưng không hơn mốc điểm ảnh cỏ. Thông tin dải phổ của từng ô chưa kiểm chứng: dải đứng đầu theo IG chỉ trùng với phép thay từng dải ở 105/181 ô.
    - Đã sửa các điểm nhỏ:
      - Kết luận: "khi mô hình lệch về phía phát hiện thiếu cỏ" thay cho "khi mô hình yếu hơn". Mô hình batch 8 có mIoU thấp hơn RGB nhưng không được lợi.
      - Ghi rõ kết quả ở τ = 0,1% (điểm s cũ) đã có từ lần chạy thử: danh sách τ ban đầu ở commit 812cb14 là (0,001; 0,005; 0,01; 0,02).
      - Lịch 100 epoch của tác giả cho 79,60–81,74%.
      - 31/181 ô có quyết định đổi ngược.
      - Chú thích Hình 2 ghi "kèm nhãn thật".
      - Nêu cách xác định 8 vị trí (thứ tự trong file chia tập, kiểm tra bằng mắt).
      - Longchamps: chuyên gia quyết định từng ảnh, ngưỡng do tác giả suy ra.
      - San Martín: kết quả "qua mô phỏng".
      - Barber: độ hụt bị chặn theo mức lệch.
      - Adebayo và Hooker được diễn đạt lại để không hàm ý Grad-CAM thất bại theo hai bài này.
      - Phía "thêm cỏ" không được kiểm chứng bằng mô hình.
    - Chân Hình 1 và Hình 2 nay ghi "trong khoảng 0,06–0,31% của Longchamps và cộng sự, 2014". Đã sửa chữ trong `scripts/make_pipeline_figure.py` và `scripts/make_counterfactual_figure.py` (bản chi tiết, cả tiếng Việt lẫn tiếng Anh). 28 test của hai script và demo đạt. Đã vẽ lại 4 hình của bài. Hình của báo cáo 16/11 trong `data/weedsgalore/` chưa vẽ lại, vẫn mang chữ cũ; bản gọn `--simple` (`SIMPLE_NOTES`) chưa sửa.
    - Bài dài thêm khoảng 25 dòng nên lên 16 trang. Đã đưa về 15 trang bằng cách thu gọn khoảng cách quanh đề mục (`titlesec` tùy chọn `compact`), giữa các mục tài liệu tham khảo và quanh bảng, hình; nội dung giữ nguyên.
    - Sau khi sửa: `kiem_tra.py` sạch (316 câu, 318 mục, 0 lỗi), gói Overleaf đã tạo lại.
  - **Lượt rà có trọng tâm ngày 19/11** (tác tử mới, chỉ đọc 17 đoạn vừa viết lại và chân các hình):
    - Không có lỗi sai sự thật; mọi số tính lại đúng.
    - Có một lỗi gây hiểu nhầm, đã sửa: cơ chế "mức nền" ở mục 3.3. Tính lại từ bản đồ đã lưu, trên 7 ô không có cỏ, 90% mức nền nằm ở 76–481 điểm ảnh, còn các xác suất dưới 0,01 chỉ góp 3–20%. Câu cũ "xác suất rất nhỏ trên 40.000 điểm ảnh cộng lại" sai.
    - Các điểm nhỏ đã sửa:
      - tóm tắt ghi "trong ô";
      - câu Adebayo/Hooker không còn đọc như Grad-CAM thuộc nhóm thất bại; Hooker đánh giá bằng huấn luyện lại;
      - "được chúng tôi mở rộng cho ô CHƯA CHẮC";
      - "100 epoch cố định như mã công bố của tác giả" (README mã tác giả, đã tải vào `data/bai_bao/nguon/github_readme_weedsgalore.md`);
      - mục 4.1 ghi rõ là các mô hình chọn theo val;
      - mục 3.3 nói rõ cả hai thay đổi (τ chính và điểm s) đều làm sau khi có kết quả. Với điểm cũ, lúc chuyển ngưỡng, ngưỡng cố định ở τ = 0,1% phun nhầm 13,6% (git a18280d); lợi thế này của quy tắc ba mức mất đi khi đổi cách tính điểm;
      - mục 4.3 thêm: 7/15 trường hợp vượt giới hạn nằm trong nhóm 31 trường hợp chưa chắc trên 30%;
      - mục 4.5: "không nhất thiết làm s giảm đúng bằng", "vùng đất trống";
      - mục 4.6 và 5.1 ghi "λ_c = +∞, không ô nào được PHUN" thay cho "không đủ để đặt ngưỡng phun";
      - mục 5.1: 51/56 ô bị ngưỡng cố định bỏ sót thành CHƯA CHẮC, 5/56 thành PHUN;
      - mục 5.3 viết lại câu về bảo đảm cho khỏi tự mâu thuẫn.
    - Sau khi sửa: `kiem_tra.py` sạch (319 câu, 321 mục, 0 lỗi), bài 15 trang, gói Overleaf đã tạo lại. `kiem_tra.py` đọc kết quả điểm cũ từ git (`git show a18280d:...`), nên phải chạy trong repo git.

**Việc cần làm tiếp, theo thứ tự:**
1. **Bài báo:** người dùng đọc `data/bai_bao/bai_bao.pdf`, rồi tải `data/bai_bao/bai_bao_overleaf.zip` lên Overleaf (New Project → Upload Project). Còn để trống: đường dẫn mã nguồn. Chữ trong Hình 2 nhỏ. Khi dịch sang tiếng Anh, đổi tên file hình sang bản `_en` (có ghi chú cạnh lệnh chèn hình), rồi chạy `kiem_tra.py --en` trên bản dịch. **Mỗi lần sửa chữ trong `bai_bao.tex` phải chạy lại `kiem_tra.py`**; câu mới hoặc câu đổi nghĩa thì thêm hay sửa mục đối chiếu trong hàm `ledger`.
2. **Nếu người dùng cần, xuất báo cáo 16/11 ra PDF** từ bản có hình `data/weedsgalore/BAO_CAO_TIEN_DO_16_11_co_hinh.md`. Lần trước xuất bằng marked.js và trình duyệt Edge chạy ẩn; hỏi người dùng trước khi chạy Edge.
3. **Chờ thầy trả lời** ba điểm ở mục 1, ý 4.
4. **Đã làm ngày 21/11/2026: đối chiếu toàn văn các bài trước đó chỉ dựa trên tóm tắt** (chi tiết ở `data/bai_bao/doc_doc_lap_21_11.md`, cùng file với lượt đọc độc lập bản tiếng Anh; lượt rà ngày 21/11 ở `data/bai_bao/ra_soat_21_11.md`).
   - 4 bài trả phí người dùng tải (Longchamps, Christensen, LayerCAM, sách Vovk 2005); 15 bài công khai tải bằng `tai_nguon.full_texts()`. Chow 1970 vẫn chỉ có tóm tắt (DSpace@MIT chặn tải tự động), đủ cho câu trích.
   - **Longchamps sai nghĩa, đã sửa** ở bài báo (cả hai bản), báo cáo 16/11, CLAUDE.md, demo, `analyze.py` và mục 3.2 file này: ngưỡng là độ phủ cỏ trên phần đất giữa hai hàng ngô, chuyên gia xếp 3 mức chứ không quyết định phun cho cả ảnh. Chân Hình 1, 2 và vài câu ngắn trong demo chỉ ghi "trong khoảng 0,06–0,31% của Longchamps", vẫn đúng nên giữ.
   - Christensen: "diệt" thành "kiểm soát". Các bài khác khớp; ledger nay trích từ toàn văn.
   - Còn lại: Ali 2015 và Nikolić 2025 (mục 3.2) chưa đọc toàn văn; hai bài này không được trích trong bài báo.
   - Lượt đọc độc lập có trọng tâm (21–22/11, các đoạn sửa ngày 21/11) tìm thêm một lỗi trong câu cũ (ví dụ ở mục đóng góp: "ô không còn bị phun", trong khi 104/174 ô PHUN sang CHƯA CHẮC) và vài chỗ thiếu chính xác; đã sửa, ghi ở cuối `doc_doc_lap_21_11.md`.
5. **Đã làm ngày 22/11/2026: lượt đọc độc lập toàn bài bản tiếng Việt, chỉ xét nội dung.** Hai agent chỉ đọc chạy song song, mỗi agent nửa bài (khoảng 330 và 385 nghìn token), không mở ledger, file ghi chép, `docs/`; tự tính lại mọi khẳng định từ `results/`, bản đồ xác suất và code. **Không có lỗi số liệu nào** (riêng 630 dòng `decision_metrics.csv` của hai mô hình tác giả tính lại không lệch dòng nào). 14 điểm diễn đạt chưa chính xác hoặc nói quá; đã kiểm lại và sửa 13 ở cả hai bản, ví dụ: "90% mức nền nằm ở 80–481 điểm ảnh" (trước ghi 76, tính lệch định nghĩa; ledger đã sửa cách tính), phép xóa thay *mọi* điểm ảnh của vùng bằng một phổ đất không đổi, số ô đổi ngược chỉ tính trong phạm vi đã quét, trường hợp hiệu chỉnh trên val tách khỏi ví dụ "bảo đảm theo kỳ vọng", chi phí kiểm chứng cả ruộng định lượng là khoảng 11 giờ cho 1 ha. Chi tiết và lý do từng điểm ở cuối `data/bai_bao/doc_doc_lap_21_11.md`.
6. **Quyết định của người dùng ngày 23/11/2026 (chuẩn bị gửi thầy):**
   - Bỏ câu "Mã nguồn của nghiên cứu: [điền đường dẫn]" ở cả hai bản: chưa muốn công bố link repo. Mục cuối đổi tên thành "Dữ liệu" / "Data availability". Ngày bản thảo: 23/11/2026.
   - Giữ độ dài 17 trang (bản Anh 19), dù thầy dặn khoảng 12–15 trang: bài làm nhiều và giải thích kỹ.
   - Không đưa mô hình kinh doanh vào bài báo; để cho đề án (định hướng ứng dụng). Thêm 3 câu ở đầu mục 5.5 về cách dùng hệ thống trong quy trình thật (UAV bay chụp, bản đồ phun theo ô cho máy phun điều khiển từng béc theo Allmendinger 2024, ô CHƯA CHẮC chuyển cho người kiểm tra; 3,2% ô CHƯA CHẮC ở thiết lập chính).
   - Repo GitHub giữ công khai (người dùng chọn). README viết lại theo hiện trạng (kết quả chính ở τ = 0,1%, mọi số đọc từ `results/`).
   - **Lượt đọc độc lập thứ tư (23/11, người dùng yêu cầu trước khi gửi thầy):** hai agent song song, một đọc toàn bộ bản Việt, một đối chiếu bản Anh với bản Việt. Không có lỗi số liệu. Đã sửa 31/33 điểm ở cả hai bản; các điểm lớn nhất: chú thích Hình 2 nay nêu cả chiều hiệu chỉnh không có lợi (9/95 so với 5/95; cộng hai chiều 14 so với 12); đặt tên "ngưỡng phun" ($\lambda_{th}$) và "ngưỡng không phun" ($\lambda_c$), khác "ngưỡng cần phun" τ; ở τ ≤ 0,06% cả 28/28 trường hợp có trên 30% ô chưa chắc, còn ở τ ≥ 0,1% ngưỡng cố định vượt giới hạn 38/70 so với 8/70 của quy tắc ba mức; nêu kết quả không thuận lợi ở τ = 0 và 0,06%; IG và phép xóa dùng cùng ảnh nền đất trống nên phép thử thuận lợi cho IG. Chữ trên 3 hình tiếng Anh sửa trong `scripts/make_paper_figures.py`, `scripts/make_pipeline_figure.py` (hình tiếng Việt không đổi). Bài nay 18 trang (bản Anh 20). Chi tiết: cuối `data/bai_bao/doc_doc_lap_21_11.md`.
   - **Còn treo:** chữ trong Hình 5 (và một phần Hình 1) nhỏ khi in (khoảng 4 pt); cần làm lại bố cục hình hoặc đưa ba câu giải thích vào chú thích.
7. **Góp ý của thầy (28/11/2026, nay là `data/gop_y_cua_thay/2026-11-28_bai_bao_LNCS.docx`, không commit vì repo công khai):** bài phản biện theo thang NeurIPS (4/10). Đã kiểm từng điểm với PDF, `.tex`, `results/`:
   - Thầy đọc nhầm (bài không sai): mất ký hiệu τ, α, β, λ, ≥, ∪ (PDF hiển thị đúng và lớp chữ có đủ Unicode; công cụ của thầy trích chữ mất ký hiệu), chữ "0.418", "werd van", ngày 2023-06-25 ở Hình 1, "2.500 cm²", Bảng 4 đảo cột (không đảo), 83,74% "mâu thuẫn" (mô hình epoch cuối của `es_seed2`), n₀ < 9 cho "tập rỗng" (thực ra là cả hai nhãn, `decision.decide_conformal`). **Lưu ý:** `pdftotext` của `/mingw64` mặc định xuất Latin-1 và tự bỏ ký tự Hy Lạp; luôn dùng `-enc UTF-8`.
   - Đã làm: thêm câu mức nền trên tập val vào mục 3.3 cả hai bản (16 ô val không có cỏ: trung vị 1,23 cm², lớn nhất 6,77, ≥ τ ở 4/16; test: 0,83 và 3,36), có mục đối chiếu trong `kiem_tra.py` (354 câu, 0 lỗi); biên dịch lại hai PDF (18 và 20 trang), tạo lại gói Overleaf.
   - Đã làm: baseline độ bất định `src/weeds/uncertainty.py` cho hai mô hình tác giả (`results/weeds_uncertainty/`). Cùng số ô CHƯA CHẮC: chuyển ô entropy cao nhất **không bớt được lỗi nào** ở τ ≥ 0,1% (RGB, τ = 0,1%: vẫn bỏ sót 56/194, ba mức 0); chuyển ô có s gần τ nhất lại **tốt hơn ba mức với mô hình 5 dải** (τ = 0,1%: bỏ sót 9 so với 14; τ = 0,06%: 0 so với 11) nhưng kém hơn với RGB ở τ ≥ 0,31% (ví dụ 30 so với 14 ở τ = 0,5%), và phải mượn số ô CHƯA CHẮC từ conformal. **Chưa đưa vào bài:** chờ người dùng quyết cách trình bày và chờ kết quả MC dropout.
   - Đã chuẩn bị, chưa chạy: `notebooks/colab_weeds_mcdropout.ipynb` (MC dropout của tác giả, vài phút trên T4). Chạy xong thì giải nén vào `results/weeds_mcdropout/`, chạy `python -m src.weeds.uncertainty --probs results/weeds_mcdropout/<mô hình>/probs_test.npz --u-maps .../mc_uncertainty_test.npz --u-key entropy` (và `mutual_info`), so mIoU với Bảng 6 (82,94; 79,81).
   - Chưa làm (các đề nghị khác của thầy): mô hình epoch cuối của lần chạy 2 (ghi chú cũ ghi "Drive tài khoản khác" là phỏng đoán; 01/12 người dùng kiểm: thư mục `run_dlv3p_msi_seed0_b8` không còn trên Drive, xem mục 8), seed và số epoch dừng sớm (180, 102, 164), bảng 11 mô hình, ghi chú "--" ở Bảng 2, "τ = 2,5 cm² (0,1%)" trên Hình 2, chữ nhỏ ở Hình 5.
   - Test: 137 đạt (3 bỏ qua), test chậm XAI và demo 42 đạt (28/11).
   - **Kiểm tra độc lập (28/11, hai agent chỉ đọc, trên bản PDF/tex 23/11):** thầy đọc đúng bản tiếng Anh 23/11 (gần 40 số trang khớp), qua chữ do máy trích ra và nhận dạng chữ trên ảnh. Các ý sai của thầy chỉ thuộc hai nhóm: ký hiệu và chữ trên hình (không có lỗi trên bản in), và vài ý kỹ thuật (tập rỗng khi n₀ < 9, "dò ngưỡng", 83,74% "mâu thuẫn"). **Phần lớn ý về nội dung của thầy đúng hoặc đúng một phần.** Những chỗ trợ lý phản biện sai hoặc quá tay:
     - "dưới 20 phút/ha" gần đúng: ô DEFER và ô mong manh chỉ quét 8 ảnh, khoảng 0,4 s/ô (217,7 s / 4.343 lượt), nên mất 9–27 phút, không phải 26–80 phút;
     - việc đổi τ 1% → 0,1% (làm trước, khi còn điểm cũ) lại chuyển sang mức **lúc đó có lợi** cho phương pháp (ở 1% cả hai cách đều trong giới hạn; ở 0,1% ngưỡng cố định phun nhầm 13,64%). Chỉ việc đổi điểm s là làm mất lợi thế;
     - Popordanoska: hiệu chuẩn là điều kiện đủ, không phải cần (bài viết đúng, trợ lý diễn giải sai);
     - "không cách nào bảo đảm phun nhầm khi n₀ < 9" là quá: "không phun" vẫn bảo đảm 0%; dự phòng một phía chỉ trùng Weed in set ở τ = 0;
     - chữ Hình 5 khi in chỉ 2,8–3,4 pt (tiêu đề 4,9), Hình 1: 4,1–5,5 pt.
   - **Kiểm lại ở mức max (29/11, hai agent mới, độc lập với lượt trước):** cùng kết luận. Mục 1–2: 47 ý, 23 đúng, 6 đúng một phần, 12 sai (9 do khâu đọc PDF, 3 lỗi suy luận), 6 ý kiến. Mục 3–5: 79 ý, 31 đúng, 8 đúng một phần, 21 sai (15 đọc nhầm hình/bảng/ký hiệu), 19 ý kiến. Thầy đọc bản tiếng Anh 23/11 (72/76 số trang khớp) qua chữ máy trích và nhận dạng ảnh (thầy đoán ký hiệu mất là τ ở chỗ thật ra là β). Phát hiện mới, **đã kiểm lại trên máy**:
     - hiệu chỉnh gộp, τ = 0,1%, mô hình 5 dải: **đợt 25/5 bỏ sót 12/52 = 23,1%** (ngưỡng cố định 10/52), 30/5: 2/70, 6/6: 0/72; 20/22 ô không cần phun thuộc 25/5. Mức ≤ 10% chỉ đúng trên hỗn hợp ba đợt; bài chưa báo. RGB: ngưỡng cố định bỏ sót 45/52 ở 25/5, ba mức 0 (64 ô DEFER);
     - không có người kiểm tra: phun hết ô DEFER thì 5 dải giảm 16,2% (cả 7 ô DEFER đều cần phun; phần vượt mức tối đa 10,2% là do 14 ô bỏ sót), RGB thành phun cả ruộng (22/22 phun nhầm); không phun ô DEFER thì 5 dải bỏ sót 21/194 = 10,8%, RGB 57/194 = 29,4% (ngưỡng cố định 56). Lợi thế với RGB đến hoàn toàn từ người kiểm tra;
     - dữ liệu trao đổi được hoàn toàn (mô phỏng 95/99 ô, 200.000 lần): bỏ sót gộp trung bình 9,7%, vượt 10% ở 31% số lần, phân vị 95% là 11,9%; nên 15/98 vượt nhẹ không tự nó chứng tỏ vi phạm;
     - (agent tính, chưa kiểm lại) cách hiểu khác của "dự phòng một phía": λ_c = điểm lớn nhất của ô âm, ở τ = 0 cho 5 dải bỏ sót 7/209, phun nhầm 0/7, DEFER 6,9%, nhưng không còn bảo đảm phun nhầm;
     - C2 cũng đổi sau khi có kết quả; thứ tự đổi τ trước, s sau không chứng minh được bằng git (cùng commit 1c3faa7), chỉ bằng ghi chép và `data/ket_qua_cu/`; Hình 5 có 2 dòng ghi ngưỡng bị đường cong cắt qua; PhenoBench (TPAMI 2024) dùng được cho nhánh RGB; định lý chính của CRC giả định trao đổi được.
     - Câu mức nền trên val vừa thêm vào bài (mục 3.3) chưa đủ: trên val, tỉ lệ điểm ảnh ở ô không có cỏ có trung vị 0,56 cm² (lớn nhất 10,00), không sạch như trên test (0,00; 0,44). Cần so hai cách tính điểm ở mức quyết định trên val rồi viết lại câu (chờ người dùng đồng ý).
   - **Đã sửa bài theo 6 bước người dùng duyệt (29/11/2026)**, cả hai bản; `kiem_tra.py` sạch (396 câu, 404 mục, 0 lỗi; `--en` chỉ còn hai số "4" có từ trước); bản Việt 20 trang, bản Anh 22; gói Overleaf đã tạo lại; 142 test đạt (3 bỏ qua), 42 test chậm XAI và demo đạt.
     1. Mục 3.3: việc đổi điểm s chủ yếu làm đổi ngưỡng cố định (ba mức trên test: 13/1/2 với điểm cũ, 14/1/7 với điểm mới); kiểm trên tập val (không dùng khi chọn điểm và τ): với điểm cũ ngưỡng cố định phun nhầm 16/32, điểm mới 11/32, ba mức 16 bỏ sót / 1 phun nhầm với cả hai; nhắc C2 cũng viết lại. Mục 4.6 có đoạn mới "Quyết định trên tập val" (5 dải: ngưỡng cố định 7/184 bỏ sót, 11/32 phun nhầm; ba mức 16/184, 1/32, 13,0% chưa chắc; trên 35 cách chia vị trí: bỏ sót 13–22, phun nhầm 1–7, 15/35 cách chia vượt một giới hạn; RGB: ngưỡng cố định bỏ sót 45/184, ba mức 11/184). Mục 5.1 thêm câu: kết luận "không hơn ngưỡng cố định" phụ thuộc tập đánh giá. Tập val có 8 vị trí: `analyze.val_location_blocks` ghép ô ảnh lẻ 2023-06-06_0956 vào vị trí duy nhất thiếu ảnh 6/6 (chưa kiểm bằng mắt, bài ghi rõ).
     2. Tóm tắt, đóng góp 1, kết luận: bảo đảm theo kỳ vọng, khi hoán đổi được, áp cho ba đợt gộp; đoạn mới "Theo từng đợt bay" ở mục 4.2 (25/5: ba mức bỏ sót 12/52 = 23,1%, ngưỡng cố định 10/52; RGB ngưỡng cố định 45/52); mục 5.3 thêm mô phỏng `analyze.exchangeable_pooled_miss_rates` (vượt 10% ở khoảng 31% số lần, 95% số lần ≤ 11,9%) và câu về đợt 25/5; tóm tắt thêm câu tập val.
     3. Hình: `make_counterfactual_figure.py --paper` và `make_pipeline_figure.py --paper` vẽ đúng khổ in (chữ khoảng 7 pt), không còn tiêu đề và ghi chú (đã có trong chú thích); chế độ mặc định giữ nguyên từng byte (demo, báo cáo không đổi). Hình 5 đặt `[p]` (trang riêng) vì cao; chú thích Hình 5 thêm viền liền/đứt, thứ tự bỏ vùng, ngưỡng hiệu chỉnh chéo; chú thích Hình 1 ghi "độ phủ cỏ dự đoán của ô (%)". Hình 2: nhãn τ màu đậm hơn, có kiểm không chạm nhãn λ. Hình 3, 4 không đổi.
     4. Mục 3.2: seed 0, 1, 2 / 0 / 0, 1, 2; dừng sau 180, 102, 164 epoch; lần dừng sớm đầu tiên là lần chạy thử nên chỉ đánh giá mô hình chọn theo val (việc đánh giá thêm epoch cuối có sau). Mục 4.1: 83,74% là epoch cuối của lần dừng sớm seed 2 (cùng lần chạy có 83,57% theo val). Bảng 2: chú thích dấu "--".
     5. Mục 4.3: đoạn về hai cách dự phòng khi n₀ < 9 (`decision.fallback_decisions`, `crossfit_fallback`): λ_c = điểm lớn nhất cho 5 dải 6,9%/6,5% chưa chắc (thay 87,0%/45,4%), bỏ sót 3,3%/2,5%, 0 phun nhầm; RGB phun nhầm 1/7, 2/15. Mục con mới 4.4 "Chuyển ô theo độ bất định của mô hình" và Bảng `tab:batdinh` (τ = 0,1%; `results/weeds_uncertainty/`): entropy không bớt lỗi nào (5 dải mọi τ; RGB chỉ ở τ ≤ 0,06%); entropy của ô đi theo độ phủ cây (Spearman 0,96); quy tắc "gần τ" tốt với 5 dải, kém với RGB ở 0,31–1%. Tóm tắt và mục 5.1 thêm một câu.
     6. Chưa làm: hỏi thầy về nested CV và bộ dữ liệu thứ hai (thư nháp trong tin nhắn cho người dùng).
   - **Còn treo:** (a) chạy `notebooks/colab_weeds_mcdropout.ipynb`, giải nén vào `results/weeds_mcdropout/`, chạy `src.weeds.uncertainty` với `--u-maps` rồi thêm các dòng MC dropout vào Bảng `tab:batdinh` và câu tương ứng (kèm mục đối chiếu); (b) ~~nếu còn `last.pt` của lần chạy 2 trên Drive tài khoản cũ thì có thể đánh giá~~ thay bằng mục 8 (thư mục của lần chạy 2 không còn trên Drive; huấn luyện lại thành `es_seed0`); (c) các điểm nhỏ chưa làm: câu đổi đơn vị s × 2.500 cm², bảng 11 mô hình, trích Sadinle/Samek/Petsiuk, đoạn về CRC, link mã nguồn; (d) nên có một lượt đọc độc lập các đoạn mới trước khi gửi thầy; (e) gói gửi thầy phải tạo lại và chạy test từ bản giải nén (xem ghi nhớ về gói).
8. **Phiên 30/11–01/12/2026:**
   - **Rà soát các việc ngày 29/11** (tính lại độc lập từ nhãn và bản đồ xác suất; script ở thư mục tạm của phiên): mọi con số đúng; `kiem_tra.py` 404 mục, 0 lỗi. Điểm cần sửa khi viết lại: (i) kết quả tập val ở tóm tắt, mục 5.1, kết luận chỉ nêu phía phun nhầm (ba mức bỏ sót 16/184 so với 7/184 của ngưỡng cố định; 13–22 tùy cách chia; vượt một giới hạn ở 15/35 cách chia); (ii) tóm tắt và 5.1 chỉ nhắc baseline entropy, không nhắc "gần τ" (RGB, τ = 0,1%: bỏ sót 7/194, không phun nhầm); (iii) mục 3.3, cùng 7 ô kiểm tra có 1,02 cm² (trung bình P(cỏ)) và 0,83 cm² (P(cỏ) cộng trên điểm ảnh không xếp vào lớp cỏ): đúng cả hai nhưng là hai đại lượng; (iv) Giới thiệu chưa ghi "trên các ô kiểm tra"; ngày bản thảo vẫn 23/11. Ngoài ra `data/weedsgalore/so_do_pipeline_tac_gia.png` (demo, báo cáo 16/11) vẽ ngày 18/11, cũ hơn code ở dòng ghi chú Longchamps (sửa 22/11); thay đổi ngày 29/11 không làm đổi hình mặc định nào (script HEAD và hiện tại cho cùng từng byte).
   - **Thầy yêu cầu (30/11):** khuôn mẫu LNCS `template_conf_sp_huy.zip` (nay ở `data/luu_tru/`, không commit; `ref.bib` trong đó giống hệt `tai_lieu_en.bib`, hình trong đó là bản 23/11), chỉ bản tiếng Anh, 15 trang kể cả tài liệu tham khảo; chưa chọn nơi nộp. Bản tiếng Việt dừng, không cập nhật nữa. Bản Anh hiện tại đặt nguyên vào LNCS dài 31 trang (tóm tắt 665 từ; hình và bảng khoảng 7–7,5 trang; Bảng 2, 3, 4, 6 rộng hơn khổ 12,2 cm). Dàn ý 15 trang đã đề xuất: Giới thiệu 1,6; Liên quan 1,3 (giữ Bảng 1 thu gọn, người dùng chọn); Phương pháp 2,6; Thực nghiệm 6,4; Kết luận 0,4; tài liệu tham khảo 2,0. Giữ Hình 1, Hình 3 cũ (các trường hợp mô hình × τ), một ví dụ phản thực (ô CHƯA CHẮC), Bảng 1, bảng mới gộp Bảng 3 và Bảng 5 cũ (thêm MC dropout), Bảng 6 cũ; rút ngắn tiêu đề (người dùng đồng ý). Phải vẽ lại hình cho khổ 12,2 cm (hiện vẽ cho 6,5 in) và chuyển bảng đối chiếu sang bản Anh.
   - **Review MC dropout (01/12):** đối chiếu mã gốc GFZ/weedsgalore: Dropout(0,5) sau layer1–3 theo thứ tự `IntermediateLayerGetter`, đặc trưng mức thấp lấy trước dropout; Dropout(0,1) của ASPP cũng bật; output stride 8, ASPP 12/24/36; K = 5, trung bình softmax, BN ở chế độ đánh giá, batch 1, float32 — đều khớp `model.py`, `authors.py`. Chạy thử CPU 2 ô test: MC (K = 3) 86,28, cùng mô hình tắt dropout 86,31; thông tin tương hỗ rất nhỏ (trung bình khoảng 7e-5), nên chuyển ô theo MC dropout nhiều khả năng giống theo entropy.
   - **Bộ dữ liệu thứ hai:** thầy gợi ý SugarBeets2016 (robot mặt đất) và PhenoBench (UAV, chỉ RGB). Maize2024 (bài gốc mục 4.3) chưa được công bố. WeedMap (Sa và cộng sự, Remote Sensing 2018; ETH Zurich) là lựa chọn công khai hợp nhất (UAV đa phổ, 2 địa điểm, nhãn từng điểm ảnh), chưa kiểm phần có nhãn, giấy phép, link tải. Bài liên quan mới: Guarino và cộng sự (arXiv 2603.29941, ghi đã nhận ở CVPR 2026) dùng WeedsGalore, cho thấy gộp trung bình độ bất định là cách yếu; cần trích và thử thêm cách gộp khác (ví dụ phân vị cao của entropy trong ô).
   - **Lần chạy 2 thay bằng `es_seed0` (quyết định 01/12, trước khi huấn luyện).** Người dùng kiểm Drive: thư mục `run_dlv3p_msi_seed0_b8` không còn (lý do chưa rõ). `src/weeds/runs.py` thêm `es_seed0` (batch 8, seed 0, dừng sớm 30, tối đa 200 epoch, như lần chạy 2), test mới `test_es_seed0_retrains_run_2`; `colab_weeds_runs.ipynb` sinh lại (bỏ đoạn tìm thư mục cũ; 6 lần chạy đã xong tự bỏ qua; khoảng 1 giờ T4). **Quy tắc: `es_seed0` thay hẳn lần chạy 2 trong bài (cả mô hình chọn theo val và mô hình epoch cuối), dù kết quả ra sao, và báo cáo đúng như ra.** Kết quả cũ giữ ở `results/weeds_pilot_b8/` và trong git. Cho tới khi có `results/weeds_runs/es_seed0/`, `data/bai_bao/kiem_tra.py` sẽ lỗi (đọc `train_done.json` của mọi lần chạy dừng sớm); bảng đối chiếu này sẽ được làm lại cho bản Anh.
   - **Kết quả MC dropout (01/12):** `ket_qua_weeds_mcdropout.zip` giải nén vào `results/weeds_mcdropout/` (13 file). mIoU test khớp Bảng 6 bài gốc: 5 dải 82,96 (bài 82,94; ngô 74,00/73,90, cỏ 76,48/76,51), RGB 79,82 (79,81). `decision_metrics.csv` tính trên Colab khớp tính lại trên máy (0 giá trị lệch). So sánh với chuyển ô theo độ bất định MC (cùng số ô chuyển): `results/weeds_uncertainty/dlv3p_do_{msi,rgb}_3_{entropy,mutual_info}/`. Ở τ = 0,1% (bỏ sót/phun nhầm): MC 5 dải: ngưỡng cố định 24/0 (bỏ sót 12,4%, vượt giới hạn), chuyển 7 ô theo entropy hoặc thông tin tương hỗ 24/0 (không bớt lỗi nào), "gần τ" 20/0, **ba mức 12/0** (tốt hơn hẳn ngưỡng cố định, khác mô hình 5 dải thường). MC RGB: ngưỡng cố định 26/9 (phun nhầm 9/22), chuyển 49 ô theo entropy 26/9, theo thông tin tương hỗ 24/6, "gần τ" 3/6, ba mức 17/3 (phun nhầm 13,6%, vượt giới hạn). Entropy MC của ô đi theo độ phủ cây (Spearman 0,97; RGB 0,86), thông tin tương hỗ ít hơn (0,75; 0,54); ô bị ngưỡng cố định bỏ sót có độ bất định thấp (trung vị ở bách phân vị 14–28%). Chưa quyết định có đưa hai mô hình MC vào phân tích độ nhạy (thêm 14 trường hợp) hay không.
   - **Kết quả `es_seed0` (02/12):** `ket_qua_weeds_runs.zip`: 54 file của 6 lần chạy cũ giống từng byte bản trên máy; `runs_summary.csv` giữ nguyên 12 dòng cũ, thêm 2 dòng; đã giải nén 9 file của `es_seed0` và `runs_summary.csv`. `es_seed0` dừng sau 195 epoch; mô hình chọn theo val ở epoch thứ 165 (`best.json` ghi 164, đếm từ 0): val 83,82, **test 82,87**; mô hình epoch cuối: test 81,94 (lần chạy 2 cũ cùng thiết lập: 79,25, thêm một ví dụ dao động giữa các lần huấn luyện). **Bộ mô hình mới (theo quy tắc, `es_seed0` thay lần chạy 2): 15 mô hình, 105 trường hợp.** Ngưỡng cố định vượt 10% ở 60/105, Weed in set 49, ba mức 16 (tối đa 12,5%: 15 trường hợp bỏ sót 10,05–12,44%, gồm 6 ở τ = 0, 6 ở 0,31%, 3 ở mức khác; 1 trường hợp phun nhầm 12,5%); ba mức chuyển hơn 30% số ô ở 33/105 (cả 30 trường hợp τ ≤ 0,06% và 3/75 trường hợp còn lại; 7 trường hợp vượt giới hạn nằm trong số này; trung vị ở τ = 0 là 88%); riêng τ ≥ 0,1%: 40/75 so với 9/75. 7 mô hình chọn theo val: 79,60–83,57, trung bình 81,71, độ lệch chuẩn 1,27 (vẫn bao quanh 82,90; vẫn đúng một mô hình vượt bài báo); 12 mô hình tự huấn luyện: 66,93–83,74; ở thiết lập chính: giảm 13,4–19,0%, chưa chắc 0–6,9%, bỏ sót 3,6–10,3% (7–20/194), phun nhầm 0–9,1% (0–2/22), GO 11/12 (chỉ epoch cuối của `es_seed1` trượt C1). Kết luận của bài không đổi. Script kiểm tra (thư mục tạm của phiên) tái tạo đúng mọi số cũ với bộ 14 mô hình trước khi tính bộ mới. `scripts/make_paper_figures.py` (`model_dirs`) đã bỏ `weeds_pilot_b8` (15 mô hình), test `test_model_dirs_of_the_paper_are_the_15_models`; hình trong `data/bai_bao/hinh/` chưa vẽ lại (vẽ khi viết bản LNCS, khổ 12,2 cm). Demo vẫn hiển thị lần chạy 2 như lịch sử dự án. Test: 34 đạt (test_paper_figures, test_weeds_runs, test_demo) và 14 test chậm của demo đạt.
   - **Cách gộp độ bất định khác (02/12, theo Guarino và cộng sự 2026, đã đọc toàn văn arXiv v1):** `src/weeds/uncertainty.py --aggregators` xếp ô theo 13 cách gộp của họ áp ở mức ô (avg, plm10/20/50, aqa0.6/0.75/0.9, ata0.3/0.5/0.7, ica, bca, qfr; bản đồ chia log 3), cùng số ô chuyển như quy tắc ba mức; ghi `uncertainty_aggregators.csv`, `cell_aggregators.csv` trong 6 thư mục `results/weeds_uncertainty/` (hai file cũ không đổi byte nào; 13 test đạt). Kết quả: cách lấy trung bình (avg, cách cũ) gần như không bớt lỗi; các cách chỉ nhìn điểm ảnh cây (ica, bca, qfr) bớt nhiều hơn hẳn, vì chúng ngược chiều độ phủ cây (Spearman −0,44 đến −0,58, so với 0,96 của avg). Tổng lỗi bớt được trên 7 mức τ (ngưỡng cố định có 88/253/130/130/178/178 lỗi với 5 dải thường/RGB thường/MC 5 dải H/MC 5 dải MI/MC RGB H/MC RGB MI): avg 0/52/3/5/12/42; tốt nhất trong 13 cách 24/129/28/19/83/70; "gần τ" 42/168/43/43/115/115; ba mức −1/197/41/41/68/68. Ở τ = 0,1%, RGB thường (chuyển 78 ô): ngưỡng cố định 56/1 (bỏ sót/phun nhầm), avg 56/1, qfr 26/1, bca 22/1, "gần τ" 7/0, ba mức 0/1. Kết luận cho bài: câu "chuyển theo độ bất định không bớt được lỗi nào" chỉ đúng với cách lấy trung bình; phải báo cả cách gộp tốt (nên chọn trước một cách, ví dụ qfr mà Guarino thấy tốt nhất cho phát hiện lỗi, để tránh chọn cách tốt nhất trên tập test); dù vậy cách tốt nhất vẫn kém "gần τ", và với RGB ở τ = 0,1% kém xa ba mức. CRC (Angelopoulos và cộng sự, đã đọc toàn văn arXiv v4): bảo đảm chính giả định hoán đổi được; bản cho dịch chuyển hiệp biến cần biết trước tỉ lệ hợp lý (trường hợp ước lượng để cho nghiên cứu sau); có bản chặn bằng khoảng cách biến thiên toàn phần; không có bản theo lớp; nơi đăng ICLR 2024 chưa kiểm.
   - **Chi phí kiểm chứng phản thực khi chỉ kiểm một phần ô (02/12, từ `results/weeds_cfcheck/`):** mỗi ô tốn `k_scanned` ảnh (chấm theo lô 8) cộng phần của một lượt gốc mỗi ô ảnh; tổng 4.320 + 23 = 4.343 lượt, khớp file; 217,7 s / 4.343 = 0,050 s mỗi ảnh trên T4. Cho 1 ha (40.000 ô 0,5 m), tỉ lệ ô như tập kiểm tra ở τ = 0,1%, mô hình 5 dải: mọi ô PHUN và CHƯA CHẮC (83,8%) 11,2 giờ; chỉ ô CHƯA CHẮC (3,2%) khoảng 9 phút; thêm ô PHUN có k ước lượng ≤ 1 (tổng 9,3%) 25 phút; ≤ 2, đúng định nghĩa "mong manh" trong `counterfactual_check.py` (14,8%) 41 phút; ≤ 4 (24,5%) 70 phút. Các ô được chọn đều chỉ cần khoảng 8 ảnh (0,41–0,43 s/ô). Con số "9–27 phút" ghi ngày 28/11 dùng giả định 3,2–10% số ô của bài phản biện, không phải tỉ lệ thật.
   - **Chuẩn bị bản LNCS (02/12):** thư mục `data/bai_bao_lncs/` (không commit): `main.tex` theo khuôn mẫu của thầy (llncs.cls v2.20 đã đọc kiểm, splncs03_unsrt; khối tác giả giữ nguyên như khuôn mẫu để người dùng điền; tiêu đề rút gọn dạng đề xuất; các mục theo dàn ý, mỗi mục ghi số trang dự kiến và các ý cần viết), `ref.bib` (= `tai_lieu_en.bib`), `hinh/`. Biên dịch được: 4 trang (khung + 3 hình), không lỗi, không tràn. Ba hình ở khổ 12,2 cm, chữ khoảng 7 pt: Hình 1 `make_pipeline_figure.py --run results/weeds_authors/dlv3p_msi_3 --paper --width-in 4.8 --lang en` (ô chỉ ghi số thứ tự và % cỏ, màu là quyết định; hộp bước xử lý 2 dòng; bỏ hộp giải thích; PNG, cao 6,9 cm); Hình 2 `make_paper_figures.py --fig sensitivity --lncs --lang en --format pdf --out-dir data/bai_bao_lncs/hinh` (15 mô hình, 105 trường hợp; tiêu đề khung rút gọn; đường 30% không còn tên C3); Hình 3 `make_counterfactual_figure.py --lncs --lang en --out data/bai_bao_lncs/hinh/giai_thich_phan_thuc_en.pdf` (chỉ ví dụ ô CHƯA CHẮC 2023-05-25_0685 ô 6, một hàng 4 khung, bỏ ô ảnh 1,5 m, không tiêu đề; cao 7,0 cm). Các chế độ cũ (mặc định, `--simple`, `--paper` 6,5 in) cho đúng từng byte như trước (đã so). Test: 152 đạt, 3 bỏ qua; 14 test chậm của demo đạt.
   - **Thư gửi thầy** (người dùng quyết định ngày 02/12 chỉ hỏi hai câu; nháp trong tin nhắn, người dùng gửi): (1) kiểm tra trên tập val đã đủ chưa hay cần nested CV; (2) bộ dữ liệu thứ hai (PhenoBench hoặc WeedMap). Đoạn mở đầu báo các việc đã làm, kể cả MC dropout và huấn luyện lại lần chạy 2. Các thí nghiệm không làm (conformal có trọng số, CRC, LayerCAM, tập vùng nhỏ nhất) không hỏi trong thư; nêu trong phần hạn chế của bài (lý do: giới hạn 15 trang).
   - **Việc tiếp theo (cập nhật cuối phiên 02/12):** hai notebook đã chạy xong và đã xử lý (MC dropout, `es_seed0`; commit `d37df2f` đã push). **Chưa commit** các thay đổi ngày 02/12: `src/weeds/uncertainty.py` (`--aggregators`), `scripts/make_paper_figures.py` (`--lncs`, `--format`), `scripts/make_pipeline_figure.py` (`--width-in`), `scripts/make_counterfactual_figure.py` (`--lncs`), 4 file test, 12 file csv mới trong `results/weeds_uncertainty/`, CLAUDE.md, file này; hỏi người dùng trước khi commit (họ chọn commit thẳng vào main lần trước). Rồi: (1) chờ thầy trả lời hai câu (nested CV, bộ dữ liệu thứ hai), người dùng gửi thư; (2) viết bản LNCS trong `data/bai_bao_lncs/main.tex`: có thể bắt đầu Giới thiệu, Nghiên cứu liên quan, Phương pháp trước; Bảng 2 gộp quyết định chính với các cách chuyển ô (entropy trung bình, QFR chọn trước, MC dropout, gần τ); chuyển bảng đối chiếu số liệu sang bản Anh; mọi số đọc từ `results/`; (3) vẽ lại `data/weedsgalore/so_do_pipeline_tac_gia.png` cho demo (dòng ghi chú cũ).
   - **Nháp LNCS ba mục đầu (02/12, phiên sau, người dùng yêu cầu):** `data/bai_bao_lncs/main.tex` đã có Giới thiệu, Nghiên cứu liên quan (Bảng 1 thu gọn), Phương pháp, rút từ bản Anh 23/11 (có sửa 29/11). Biên dịch sạch (không tràn lề, không tham chiếu lỗi); tóm tắt, mục 4–5 chưa viết.
     - Độ dài đo trên PDF: Giới thiệu khoảng 1,45 trang (dàn ý 1,6), Liên quan 1,5 (1,3), Phương pháp 3,1 (2,6): dư khoảng 0,6 trang, chưa quyết lấy bớt từ phần Thực nghiệm hay cắt thêm.
     - Chuyển chỗ: số liệu chi tiết của việc "chọn điểm s và τ sau khi có kết quả" (test, val, ô val không có cỏ) sang 4.6 Thảo luận, mục 3.2 giữ một câu và trỏ tới đó; định nghĩa độ đo sang 4.2. Bỏ C1–C3. Không còn trích Christensen 2009, OCTET, Popordanoska 2021 (chen2018encoder, he2016deep, jiang2021layercam sẽ trích ở 4.2 và 4.6).
     - Thêm vào `ref.bib` (40 mục): Guarino và cộng sự, CVPR 2026, tr. 13145–13156 (kiểm trên trang CVF; thứ tự tác giả bản CVF khác bản arXiv, dùng bản CVF); Angelopoulos và cộng sự, Conformal Risk Control, ICLR 2024 (kiểm trên trang kỷ yếu ICLR). Bài viết báo QFR ("Above-Quantile Average for Foreground Ratio") vì Guarino thấy nó tốt nhất cho phát hiện lỗi, không vì kết quả trên ô của đề tài; khi viết mục 4 phải nêu QFR không phải cách tốt nhất trên tập test (RGB, τ = 0,1%: bca 22 ô bỏ sót, QFR 26).
     - Số trong ba mục tính lại bằng `data/bai_bao_lncs/so_lieu_lncs.py` (vài giây, chỉ đọc `results/` và bản đồ xác suất), khớp mọi số trong bản 23/11 và mục 8 ở trên. Hai điểm mới đã đưa vào bài: trên 16 ô val không có cỏ, tỉ lệ điểm ảnh cỏ ≥ τ ở 6 ô (trung bình P(cỏ): 7 ô); với điểm cũ, ngưỡng cố định trên test bỏ sót 4/194 (bản 23/11 chỉ nêu phía phun nhầm 3/22), nay nêu cả hai phía.
     - Chưa làm: tóm tắt, mục 4–5, chuyển bảng đối chiếu `kiem_tra.py` sang bản LNCS, lượt đọc độc lập.
9. **Thầy trả lời hai câu hỏi (02/12/2026, Zalo, người dùng gửi ảnh):**
   - Ba ý, đọc cùng góp ý 28/11 (`data/gop_y_cua_thay/2026-11-28_bai_bao_LNCS.docx`):
     1. "chia sao để đảm bảo không bị rò rỉ dữ liệu" (bắt buộc). Góp ý 28/11: chọn điểm s và phân tích mức nền chỉ trên train/val; thêm nested CV trên mọi vị trí ruộng hoặc một bộ dữ liệu thứ hai.
     2. "và cái tiếp nữa nếu có điều kiện": bộ dữ liệu thứ hai, nên làm nếu kịp.
     3. "đối sánh được nhiều bài báo để coi đóng góp thế nào": khớp ý "baseline yếu" của góp ý; còn thiếu Geifman & El-Yaniv (selective classification có bảo đảm rủi ro), CRC, conformal khi phân phối dịch chuyển (Tibshirani). Chưa rõ thầy có muốn mở rộng Bảng 1 hay không.
   - Người dùng duyệt thứ tự: A (tách bạch phát triển và đánh giá) → C (thêm baseline) → kiểm trang dữ liệu WeedMap (chưa tải) → chọn B1 (WeedMap, nguyên quy trình đã khóa) hay B2 (nested CV trên khoảng 48 vị trí, huấn luyện lại; vướng: `train.txt` xếp theo ngày, không có tọa độ, nên vị trí của 104 ô ảnh tập huấn luyện phải kiểm bằng mắt; số thứ tự ở cùng vị trí trong mỗi ngày có vẻ gần nhau nhưng chưa kiểm; trái quy tắc "không chia lại").
   - **A đã làm (02/12):** `src/weeds/score_check.py`, `results/weeds_score_check/`, `tests/test_score_check.py` (3 test đạt; cài lỗi cho điểm cũ dùng nhầm cột thì test báo lỗi). α = β = 0,1, ô 0,5 m và gộp ba đợt bay có từ lần chạy thử đầu (commit 812cb14), không đổi từ đó. Kết quả ở τ = 0,1%, trên 5 mô hình có bản đồ (5 dải, RGB, MC dropout 5 dải và RGB, lần chạy thử batch 2):
     - ô val không có cỏ: trung bình P(cỏ) ≥ τ ở 36/80 trường hợp, tỉ lệ điểm ảnh 15/80 (riêng mô hình 5 dải: 7 và 6 trên 16);
     - ở mức quyết định hai điểm đánh đổi nhau: quy tắc ba mức trên val 76 lỗi và 228 ô CHƯA CHẮC với điểm hiện tại, 99 và 168 với điểm cũ; trên test 49/210 so với 92/137;
     - với hai mô hình của tác giả, ba mức nằm trong giới hạn với cả hai điểm; ngưỡng cố định vượt giới hạn ở 3/4 trường hợp.
   - Bài LNCS đã sửa: mục 3.2 dùng số trên val; Bảng 2 mới "bước nào dùng dữ liệu nào"; đóng góp 4 nhắc việc tách bạch; đoạn lịch sử ở 4.6 viết lại. Không gọi được là "tiêu chí ghi trước", vì kết quả val của cả hai điểm đã tính từ 29/11; bài nói rõ phân tích trên val làm sau, chỉ ủng hộ chứ không quyết định việc chọn điểm. Bảng kết quả ở mục 4.3 (chưa viết) phải có cả hai điểm cho 5 mô hình.
   - Độ dài: Phương pháp nay khoảng 3,6 trang (dàn ý 2,6); bản nháp dư khoảng 1,1 trang, chưa quyết cắt ở đâu.
   - A đã commit (`9eeaf80`, chưa push).
   - **C đã làm (02/12):** `src/weeds/baselines.py`, `results/weeds_baselines/baselines.csv`, `tests/test_baselines.py` (6 test đạt; cài lỗi vào Weed top-1 thì test báo lỗi). Đã đọc toàn văn: Geifman & El-Yaniv mục 3 (Algorithm 1, Bổ đề 3.1, Định lý 3.2; bài dùng softmax response và δ = 0,001), Melki mục 2.3 (ba quy tắc), CRC (bản ICLR 2024: phương trình 4, Định lý 1, ví dụ FNR mục 3.1, mục 4.1 về dịch chuyển phân phối cần biết trước trọng số). Tham số đặt trước khi chạy: r* = 0,1; κ = softmax response (của bài) hoặc |s − τ|; δ = 0,001 (của bài) hoặc 0,1; CRC α = 0,1, FNR theo ô ảnh. Kết quả trên 5 mô hình × 7 mức τ = 35 trường hợp:
     - số trường hợp vượt 10% ở một tỉ lệ: ngưỡng cố định 24, Weed in set 23, Weed top-1 23, Weed singleton 27, SGR-|s − τ|-δ 0,1 là 7, CRC 30 (phun cả ruộng 16/35 trường hợp: CRC không giới hạn phun nhầm), ba mức 6;
     - SGR theo đúng lựa chọn của bài (softmax response, δ = 0,001) chuyển hết mọi ô ở cả 35 trường hợp. Ví dụ mô hình 5 dải, τ = 0,1%, phần hiệu chỉnh 108 ô: cả 8 lỗi của ngưỡng cố định nằm trong 40 ô có softmax response cao nhất (ô gần đất trống, cùng hiện tượng với entropy), nên bỏ ô theo κ này không bớt lỗi; và với δ = 0,001, 80 ô không có lỗi nào cũng chỉ cho cận 0,105 > 0,1;
     - SGR với |s − τ| và δ = 0,1: ít lỗi hơn ba mức (111 so với 403) nhưng nhiều ô CHƯA CHẮC hơn (3331 so với 2295; trước khi sửa điểm giữa của SGR ngày 06/12 là 113 và 3337) và chỉ bảo đảm tỉ lệ lỗi chung, không theo lớp;
     - với mô hình 5 dải ở τ = 0,1%, Weed top-1 và Weed singleton trùng Weed in set (hai ngưỡng cắt nhau nên tập không bao giờ có cả hai nhãn).
   - Bài LNCS: đoạn "Methods for comparison" thêm (iv) hai quy tắc của Melki, (vi) SGR, (vii) CRC; kết quả chưa viết (mục 4). Phương pháp nay khoảng 3,9 trang; bản nháp dư khoảng 1,4 trang.
   - C đã commit (`6797921`, chưa push).
   - **Kiểm WeedMap (02/12; chỉ đọc trang, bài gốc và 3 file tài liệu nhỏ, chưa tải dữ liệu):**
     - Bài gốc: Sa và cộng sự, Remote Sensing 10(9):1423, 2018 (MDPI), DOI 10.3390/rs10091423; cần thầy xác nhận tạp chí này đạt yêu cầu "bài báo uy tín".
     - Dữ liệu mở trên ETH Research Collection (DOI 10.3929/ethz-c-000788571, nộp 04/12/2025; link goo.gl trong bài đã chết): `Tiles.zip` 2,29 GB, `Orthomosaic.zip` 6,80 GB, kèm README, cấu trúc thư mục, LICENSE. Trang web ETH (projects.asl.ethz.ch) ghi 5,36 GB cho bản cũ.
     - Giấy phép: bản ghi trên kho ghi "In Copyright – Non-Commercial Use Permitted"; file LICENSE.txt trong gói là BSD 2 điều khoản (2022). Dùng cho nghiên cứu được; không đưa dữ liệu vào repo.
     - Nội dung: củ cải đường; Eschikon (Thụy Sĩ, 5–18/5/2017) và Rheinbach (Đức, 18/9/2017); hàng cách 50 cm. 8 ảnh ghép, tất cả có nhãn từng điểm ảnh do người gán (nền 0, cây 1, cỏ 2, 10000 = không thuộc lớp nào).
     - Cảm biến: 000–004 chụp bằng RedEdge-M (5 dải B, G, R, RE, NIR, cùng loại dải với WeedsGalore); 005–007 bằng Sequoia (4 dải). GSD khoảng 1 cm (WeedsGalore 0,25 cm).
     - Ô ảnh 480 × 360 cắt bằng cửa sổ trượt, có mặt nạ điểm ảnh hợp lệ; ảnh ghép có TIFF phản xạ 5 dải.
     - Cách chia của tác giả: RedEdge huấn luyện 000, 001, 002, 004, kiểm tra 003; Sequoia huấn luyện 006, 007, kiểm tra 005. Không có trọng số công bố. Bài đánh giá bằng AUC, không dùng mIoU.
     - Sửa: 5 ảnh ghép RedEdge (000–004) đều chụp ở Rheinbach (Đức), một lần bay ngày 18/9/2017 (Inspire 2); 3 ảnh ghép Sequoia ở Eschikon (Thụy Sĩ), 5–18/5/2017 (bảng chiến dịch trong README).
     - Thông số RedEdge (bảng ảnh trong README; khớp script MATLAB `redEdge_from_tile_to_ortho_ground_truth.m`): GSD 1,04 / 0,94 / 0,96 / 0,99 / 1,07 cm; diện tích 0,312 / 0,111 / 0,210 / 0,130 / 0,131 ha; ô ảnh hiệu dụng 107 / 90 / 145 / 94 / 61; lưới ô ảnh (hàng × cột) 17×13 / 16×11 / 18×14 / 17×12 / 13×9; phần đệm (hàng/cột) 266/245, 186/413, 75/317, 125/290, 174/1. Ô ảnh cao 360, rộng 480, cắt theo hàng, frame = hàng × số cột + cột, đánh số từ 0; đệm ở cạnh dưới và phải. Script ghi chú: nhãn cây trồng đôi khi bị lưu là 10000 (README gọi 10000 là "không thuộc lớp nào"): phải kiểm với ảnh nhãn màu.
     - Tải: chỉ còn kho ETH (trang cũ robotics.ethz.ch không trả lời). `Tiles.zip` 2.294.199.316 byte, MD5 080e6ef875c2ce8f0dcb179e64dd6889, https://www.research-collection.ethz.ch/server/api/core/bitstreams/3f3f5565-f89c-4dbf-b074-b695fc8121d5/content. Danh sách file trong zip bị chặn (401); kho giới hạn tần suất (429).
   - **Người dùng chọn B1 (02/12)** và không hỏi thầy thêm: coi câu trả lời của thầy là "tùy em", kể cả việc dùng bài MDPI.
   - **Thiết lập cho B1, khóa trước khi chạy trên WeedMap** (người dùng đồng ý ngày 02/12/2026):
     1. Dữ liệu: 5 ảnh ghép RedEdge-M (5 dải B, G, R, RE, NIR, ô ảnh PNG của `Tiles.zip`); nhãn iMap (0 nền, 1 cây, 2 cỏ); điểm ảnh ngoài mặt nạ hợp lệ bị bỏ qua; nhãn 10000 xử lý theo kết quả kiểm với ảnh nhãn màu, trước khi huấn luyện.
     2. Cách chia của tác giả: huấn luyện 000, 001, 002, 004; kiểm tra 003. Không chọn epoch: huấn luyện cố định 100 epoch, dùng mô hình epoch cuối, nên không cần tập val và không dữ liệu ngoài tập huấn luyện nào được dùng trước khi đánh giá.
     3. Mô hình: DeepLabv3+ ResNet-50 5 dải như các lần tự huấn luyện trên WeedsGalore (batch 8, Adam lr 0,001, seed 0, fp16); chỉ lật ảnh và xoay 180° vì ô ảnh không vuông.
     4. Ô 50 × 50 điểm ảnh (khoảng 0,5 m; 0,495 m trên ảnh ghép 003), cắt trong từng ô ảnh (9 × 7 ô, bỏ dải 30 điểm ảnh bên phải và 10 điểm ảnh bên dưới); chỉ dùng ô có mọi điểm ảnh hợp lệ.
     5. Điểm s, nhãn "cần phun", 7 mức τ, α = β = 0,1 như WeedsGalore; hiệu chỉnh chéo 2 phần trên ảnh ghép 003 theo bàn cờ trên lưới ô ảnh ((hàng + cột) mod 2); mọi quy tắc so sánh (ngưỡng cố định, Weed in set, ba mức, hai quy tắc Melki, SGR, CRC với ô ảnh làm đơn vị, chuyển ô theo entropy trung bình và QFR).
     6. Không chỉnh thiết lập nào theo kết quả trên WeedMap; báo đúng như ra.
   - Các bước: (a) notebook Colab CPU tải `Tiles.zip`, kiểm MD5, giải nén phần RedEdge, kiểm (số ô ảnh hiệu dụng, giá trị nhãn, nhãn iMap so với ảnh màu, kiểu dữ liệu), đóng gói npz lên Drive; (b) notebook T4 huấn luyện và lưu bản đồ xác suất của 003; (c) tầng quyết định chạy trên máy.
   - **(a) đã viết (02/12):** `src/weeds/weedmap.py`, `tests/test_weedmap.py`, `notebooks/colab_weedmap_data.ipynb`. **Review trước khi chạy (người dùng yêu cầu), đã sửa 5 lỗi có thể làm hỏng lần chạy:** curl thiếu `--fail` (lưu trang lỗi 429/5xx thành file zip, rồi `-C -` nối tiếp file hỏng; nay hàm `fetch` có `--fail` và xóa file sai cỡ hoặc sai MD5); thư mục `__MACOSX` làm thấy hai thư mục RedEdge; zip con từng ảnh ghép (`Tiles.zip` mới 2,29 GB, gần gấp đôi 1,08 GB của hai gói ô ảnh cũ, có thể chứa cả thư mục lẫn zip con: nay chỉ mở zip con khi thiếu ảnh ghép, ảnh ghép thấy hai lần thì ưu tiên thư mục và đòi cùng danh sách file); ảnh nhãn màu dạng bảng màu (nay chuyển RGB; ảnh dải hoặc mặt nạ dạng bảng màu thì báo lỗi); đọc nhãn của cả ô ảnh toàn đệm (nay chỉ đọc nhãn cho ô có điểm ảnh hợp lệ). 13 test đạt; cài lại 3 lỗi cũ thì mỗi lỗi bị một test bắt. Những gì chưa kiểm được khi chưa có dữ liệu thật đều hiện trong `prep_summary.json` hoặc thành lỗi rõ ràng: số ô ảnh hiệu dụng so với README, nghĩa nhãn (bảng đối chiếu nhãn chỉ số với ảnh màu), chế độ PNG và độ sâu bit. Riêng cách đánh số ô ảnh (theo hàng, từ 0) chỉ dựa trên script của tác giả: kiểm ở bước (c) bằng độ liền mạch của mép các ô ảnh kề nhau.
   - **Lần chạy 1 của (a) (02/12, tóm tắt ở `results/weedmap/prep_summary_v1.json`): dữ liệu chưa đúng, chưa dùng.** Ô ảnh hiệu dụng 167/134/158/159/76 so với README 107/90/145/94/61; vùng "hợp lệ" gần như toàn nền (ảnh ghép 000: 104 điểm ảnh cây, 154 điểm ảnh cỏ trên 23,1 triệu; bài gốc ghi cây khoảng 5,9%, cỏ 3,6%); vùng đó (23,1 triệu điểm ảnh) lớn hơn cả 117 ô ảnh có nội dung (tối đa 20,2 triệu). Giả thuyết: mặt nạ trắng ở vùng thiếu dữ liệu, ngược README. Phần còn lại ổn: 10000 là cây trồng (367 điểm ảnh, 100% xanh lá), nhãn chỉ số khớp ảnh màu (0 lệch), 5 dải 8 bit; ảnh ghép 000 là thư mục trong zip, 001–004 là zip con. **Đã sửa (PREP_VERSION 2):** phía hợp lệ của mặt nạ lấy từ dữ liệu cho từng ảnh ghép (`mask_polarity`: phía có ≤ 5% điểm ảnh đen ở mọi dải, phía kia ≥ 50%; không tách bạch thì dừng); tóm tắt ghi tỉ lệ điểm ảnh đen mỗi phía và số ô ảnh có điểm ảnh mỗi phía; notebook tự chuẩn bị lại khi dữ liệu trên Drive khác phiên bản. 16 test đạt; cài lại cách cũ (luôn lấy phía trắng) thì test báo lỗi. Phép kiểm độc lập cho giả thuyết: lần chạy lại phải cho số ô ảnh hiệu dụng bằng README và tỉ lệ cây, cỏ vài phần trăm.
   - **Lần chạy 2 của (a) (03/12, `results/weedmap/prep_summary.json`, PREP_VERSION 2): dữ liệu dùng được.** Mặt nạ trắng đúng ở vùng thiếu dữ liệu: ở cả 5 ảnh ghép, phía trắng 100% điểm ảnh đen ở mọi dải, phía đen 0%, nên mặt nạ chỉ là phần bù của vùng ảnh có nội dung. Tỉ lệ cây / cỏ trong vùng hợp lệ: 000 5,9% / 5,5%; 001 4,5% / 6,6%; 002 3,3% / 1,4%; 003 5,1% / 2,6%; 004 3,9% / 2,1% (cả 5 ảnh ghép: nền 92,1%, cây 4,4%, cỏ 3,4%). Mọi điểm ảnh cây đều mang nhãn 10000 (3.272.067 điểm ảnh, 100% xanh lá), nhãn chỉ số khớp ảnh màu (0 lệch). Ảnh ghép test 003: 102 ô ảnh, 13,0 triệu điểm ảnh hợp lệ.
     - **Dự đoán của tôi chỉ đúng một nửa:** tỉ lệ cây, cỏ đúng mức vài phần trăm, nhưng số ô ảnh giữ lại (117/97/159/102/82, bằng số ô ảnh có nội dung) vẫn hơn README (107/90/145/94/61; tổng 403 huấn luyện / 94 kiểm tra như bảng chiến dịch). Giả thuyết chưa kiểm: README chỉ đếm ô ảnh có nhãn cây hoặc cỏ (ảnh nhãn màu không toàn đen; các ô chỉ có nền lưu ảnh màu dạng L). Kiểm ở notebook (b) bằng số ô ảnh có nhãn cây hoặc cỏ của từng ảnh ghép.
     - Giữ đúng thiết lập đã khóa: giữ mọi ô ảnh có điểm ảnh hợp lệ (cả ô chỉ có đất, cho ô "không cần phun"), không đổi theo con số của README.
   - **(b) đã viết và review (03/12, chưa chạy):** `src/weeds/weedmap_train.py`, `notebooks/colab_weedmap_train.ipynb` (T4), `tests/test_weedmap_train.py`. Viết module riêng, không sửa `train.py` (các notebook WeedsGalore nhúng `train.py`; sinh lại thì 8 notebook cũ không đổi byte nào). Dùng lại `DeepLabV3Plus`, `confusion`, `iou_from_confusion`, `seed_worker`, `grad_scaler`, `torch_load` và cách checkpoint, chạy tiếp, dừng theo giờ của `train.py`.
     - Thiết lập đúng như đã khóa: DeepLabv3+ ResNet-50 5 dải (B, G, R, RE, NIR, ImageNet, lớp tích chập đầu mới), batch 8, Adam lr 0,001 không đổi, seed 0, fp16, cross-entropy không trọng số với `ignore_index` = 255, x uint8 chia 255, xoay 0° hoặc 180° rồi không lật / lật dọc / lật ngang. **Giữ nhiễu Gauss độ lệch chuẩn 1/25** như các lần tự huấn luyện: đọc "chỉ lật ảnh và xoay 180°" (thiết lập khóa, ý 3) là giới hạn phép biến đổi hình học vì ô ảnh không vuông, theo câu "còn lại như các lần tự huấn luyện" ở việc tiếp theo cũ. **Người dùng xác nhận giữ nhiễu Gauss ngày 03/12/2026, trước khi chạy** (chưa có kết quả nào trên WeedMap).
     - Không tập val, không chọn epoch: 100 epoch, đánh giá `last.pt` ở epoch cuối. Bước `test` từ chối khi chưa có `train_done.json` hoặc `last.pt` không phải epoch cuối. Chạy thử (`--smoke`) của bước `test` dùng 2 ô ảnh huấn luyện của 000, nên **không mô hình nào chạy trên 003 trước lần đánh giá chính**. Trong lúc huấn luyện chỉ in mIoU tính dồn trên các lô huấn luyện đã tăng cường (`running train mIoU`), không đánh giá gì khác.
     - Bước `check` (trước khi huấn luyện, chạy được trên CPU): sai kiểu hoặc kích thước mảng, nhãn ngoài 0/1/2/255, id không khớp hàng/cột, ô ảnh không có điểm ảnh hợp lệ, `prep_summary.json` khác phiên bản hoặc khác số ô ảnh hay số điểm ảnh từng lớp thì dừng. Hai phép kiểm chỉ ghi vào `data_checks.json`, không dừng và không đổi thiết lập: (i) số ô ảnh có nhãn cây hoặc cỏ so với README; (ii) độ liền mép: độ lệch tuyệt đối trung bình giữa hai hàng điểm ảnh gặp nhau ở mép hai ô ảnh kề nhau (`seam`), giữa hai hàng sát nhau trong cùng ô ảnh (`inner`), và giữa mép ô ảnh với mép ô ảnh cách một ô (`two_apart`); `joined` khi `seam` gần `inner` hơn `two_apart`.
     - Kết quả trong `MyDrive/De_Tai_Nong_San/weedmap/run_dlv3p_msi_e100_seed0/`; `ket_qua_weedmap_train.zip` gồm các file json, `probs_test.npz` (vào `results/weedmap/dlv3p_msi_e100_seed0/`) và nhãn 003 (ids, row, col, y; vào `data/weedmap/weedmap_003_labels.npz`, không commit). Ước tính khoảng 1 giờ T4 (từ 17,5 s/epoch trên WeedsGalore theo số điểm ảnh, chưa đo; notebook in thời gian thật sau epoch đầu). Bộ nhớ GPU chưa đo; ô ảnh 360 × 480 chỉ bằng 48% số điểm ảnh của ô 600 × 600 mà WeedsGalore đã huấn luyện với batch 8 trên T4. `last.pt` khoảng 0,5 GB, lưu 10 epoch một lần và khi dừng; Drive cần trống ít nhất khoảng 1,1 GB.
     - Kiểm trên máy lúc viết: 7 test đạt (34 s); cài lỗi "không xoay 180°" và "so mép theo nhầm trục" thì test báo lỗi; chạy dòng lệnh của module (`check`, `train --smoke`, `test --smoke`, `test` khi chưa xong thì từ chối) trên dữ liệu giả cỡ 360 × 480 ở thư mục tạm; mọi ô code của notebook biên dịch được, mã nhúng giống hệt file trên máy.
     - **Review trước khi chạy (03/12, người dùng yêu cầu):**
       - Sửa trong mã: `last.pt` lưu 10 epoch một lần (trước là 5), và khi thoát không lưu lại epoch vừa lưu (trước đó epoch cuối được lưu 2 lần liền). Lý do: mỗi lần lưu ghi 0,5 GB lên Drive, và bản bị thay có thể nằm trong Thùng rác (notebook `colab_weeds_runs` đã ghi "File xóa trên Drive nằm trong Thùng rác 30 ngày"). `train_done.json` ghi thêm phiên bản PyTorch và tên GPU, vì đầu ra của notebook không được lưu. Test mới `test_each_checkpoint_is_written_once`; cài lại lỗi lưu trùng thì test báo lỗi. 8 test đạt (36 s).
       - Sửa chữ trong notebook: dung lượng Drive (trước ghi 0,6 GB; nay ít nhất 1,1 GB, có thể thêm tới khoảng 5 GB trong Thùng rác); bỏ con số "khoảng 5 GB" bộ nhớ GPU vì không có nguồn; ghi rõ quy tắc `joined`, trường hợp `not measured` và ba dòng tóm tắt ở mục 2; câu về bài gốc ở mục 6. Câu này đã đối chiếu toàn văn: bài dùng SegNet, báo AUC của đường precision–recall từng lớp (mục 4.2), và Bảng 5 không có mô hình nào dùng đúng 5 dải gốc.
       - Mô phỏng 10 phiên Colab trên máy, 58 phép kiểm, tất cả đạt. Script nằm ở thư mục tạm của phiên. Nó chạy các ô mã của notebook theo thứ tự, dùng một Drive giả chung cho các phiên, ô ảnh 24 × 32 và 3 epoch. Các trường hợp đã chạy:
         - phiên đầu chạy hết;
         - phiên sau khi đã xong chỉ chạy bước `check`, bản đồ xác suất không đổi byte nào;
         - bản chép dữ liệu bị cắt dở thì được chép lại;
         - hết giờ sau epoch 0 thì dừng, phiên sau chạy tiếp, kể cả khi `history.json` đi trước `last.pt` vì phiên bị ngắt; 003 không được đánh giá trước khi huấn luyện xong;
         - runtime CPU dừng ở mục 3 nhưng đã ghi `data_checks.json`;
         - ảnh ghép đánh số theo cột thì ghi `NOT joined`;
         - `prep_summary.json` cũ thì dừng ở mục 2; thiếu dữ liệu thì dừng ở mục 1;
         - phiên chỉ còn 0,2 giờ thì không bắt đầu huấn luyện.
       - Chưa kiểm được trên máy:
         - bộ nhớ GPU và thời gian thật trên T4;
         - Thùng rác của Drive có giữ bản checkpoint bị thay hay không;
         - độ liền mép trên dữ liệu thật;
         - `/proc/uptime` trên Colab (cùng cách với các notebook trước).
       - Quan sát, không ảnh hưởng bước (b): diện tích vùng hợp lệ khớp README trong khoảng 4% ở 001–004 (003: 0,128 so với 0,130 ha). Riêng 000 chỉ có 0,163 ha, README ghi 0,312 ha. 107 ô ảnh 360 × 480 ở GSD 1,04 cm phủ tối đa 0,200 ha, nên con số 0,312 ha không khớp chính số ô ảnh và GSD mà README ghi.
   - **(b) đã chạy (04/12, `results/weedmap/dlv3p_msi_e100_seed0/`):** 100 epoch liền trong một phiên (Tesla T4, PyTorch 2.14.1+cu130, ghi trong `train_done.json`), 28,6 s mỗi epoch (trung vị), tổng 48 phút; loss 0,435 ở epoch 0, 0,060 ở epoch 99.
     - `data_checks.json`: mép ô ảnh liền nhau ở cả 5 ảnh ghép, cả hai chiều (`seam` lệch `inner` không quá 0,07; `two_apart` gấp 2,8–4,2 lần `seam`), nên cách đánh số ô ảnh đúng và bàn cờ của (c) dùng được. Giả thuyết về README sai: số ô ảnh có nhãn cây hoặc cỏ là 105/92/113/89/55, README ghi 107/90/145/94/61. Số của README vẫn chưa giải thích được; không ảnh hưởng, vì thiết lập giữ mọi ô ảnh có điểm ảnh hợp lệ.
     - Phân vùng 003 (mô hình epoch 99, 13.012.439 điểm ảnh hợp lệ): mIoU 76,81; nền 97,23, cây 75,88, cỏ 57,34. Tính lại trên máy từ `probs_test.npz` và nhãn: ma trận nhầm lẫn lệch tối đa 14 điểm ảnh (xác suất lưu ở float16), IoU trùng tới 2 chữ số thập phân. Nhãn 003 khớp `prep_summary.json` và cách đánh số ô ảnh. Bài gốc không có mIoU để so (SegNet, AUC của đường precision–recall).
   - **(c) đã làm (04/12):** `src/weeds/weedmap_decision.py` (chạy trên máy khoảng 50 s), `tests/test_weedmap_decision.py` (5 test; cài 3 lỗi là cắt ô từ góc dưới phải, chia phần theo hàng, giữ ô chỉ cần một điểm ảnh hợp lệ, thì mỗi lỗi bị test bắt). Phần mới chỉ là cách cắt ô; mọi quy tắc dùng nguyên hàm của `decision`, `baselines`, `uncertainty`. Kết quả trong `results/weedmap/dlv3p_msi_e100_seed0/`: `cells.csv`, `decision_metrics.csv`, `baselines.csv`, `uncertainty_baseline.csv`, `uncertainty_aggregators.csv` (chỉ avg và qfr, như thiết lập). Một script kiểm độc lập (thư mục tạm của phiên; duyệt từng ô bằng vòng lặp, cận nhị thức của SGR tính bằng scipy) cho đúng mọi số ở cả 7 mức τ.
     - 95/102 ô ảnh có ít nhất một ô 50 × 50 toàn điểm ảnh hợp lệ; tổng 4.533 ô (phần 0: 2.297, phần 1: 2.236).
     - τ = 0,1%: 1.801 ô cần phun (39,7%). Ngưỡng cố định bỏ sót 361/1.801 = 20,0%, phun nhầm 126/2.732 = 4,6%. Ba mức: bỏ sót 0, phun nhầm 170 (6,2%), **CHƯA CHẮC 2.847 ô (62,8%)**, giảm 56,5% (oracle 60,3%).
     - Lý do: cả hai ngưỡng của cả hai phần đều bằng 0. 2.847 ô có s = 0 (mô hình không thấy điểm ảnh cỏ nào). Trong số ô cần phun, 14,4% (phần 0) và 17,5% (phần 1) có s = 0, hơn α = 10%, nên λ_lo = 0; hơn 90% ô không cần phun có s = 0, nên λ_hi = 0. Quy tắc ba mức thành "phun khi s > 0, chuyển khi s = 0".
     - Các quy tắc khác ở τ = 0,1%: Weed in set và CRC phun cả ruộng; Weed top-1 và Weed singleton bỏ sót 15,8%; SGR với softmax response chuyển hơn 90% số ô; SGR với |s − τ|, δ = 0,001 chuyển 69,4% (không bỏ sót, phun nhầm 2,9%), δ = 0,1 chuyển 35,7% (bỏ sót 8,1%, phun nhầm 3,4%; SGR chỉ bảo đảm tỉ lệ lỗi chung). Cùng 2.847 ô chuyển: theo entropy trung bình bỏ sót 174 (9,7%), phun nhầm 36; QFR 157 (8,7%) và 15; gần τ 55 (3,1%) và 91.
     - Cả 7 mức τ: ngưỡng cố định bỏ sót trên 10% ở mọi mức (17,4–30,9%). Ba mức giữ cả hai tỉ lệ không quá 10% ở mọi mức (bỏ sót tối đa 9,2%, phun nhầm tối đa 9,7%), nhưng chuyển 62,8% số ô ở τ ≤ 0,31%, 30,5% ở 0,5%, 1,1% ở 1% và 0,9% ở 2%.
     - Đọc kết quả (không đổi thiết lập): WeedMap giống mô hình RGB của WeedsGalore, tức mô hình phát hiện thiếu cỏ. Ngưỡng cố định bỏ sót nhiều; ba mức giữ được giới hạn nhưng chuyển rất nhiều ô ở τ thấp. Giả thuyết, chưa kiểm: GSD khoảng 1 cm làm τ = 0,1% của ô 0,5 m chỉ còn khoảng 2,5 điểm ảnh cỏ (WeedsGalore, GSD 0,25 cm: khoảng 40 điểm ảnh).
   - **Việc tiếp theo (cập nhật 04/12/2026), theo thứ tự:**
     1. **Commit:** đã commit bước (b) và (c) ngày 04/12 theo yêu cầu của người dùng (`weedmap_train.py`, notebook, `weedmap_decision.py`, 2 file test, kết quả json và csv của WeedMap, CLAUDE.md, file này), chưa push. Trước khi commit: sinh lại notebook thì không notebook cũ nào đổi; 29 test WeedMap đạt. `probs_test.npz`, nhãn 003 và file zip bị `.gitignore` chặn; `goy_y_tu_thay.docx` và `template_conf_sp_huy.zip` (của thầy) để ngoài git.
     2. **Bài LNCS:** viết mục 4: cả hai cách tính điểm cho 5 mô hình có bản đồ, các quy tắc của bài khác, và WeedMap như trên (báo đúng như ra, kể cả 62,8% ô CHƯA CHẮC). Bản nháp đang dư khoảng 1,4 trang so với 15 trang, phần mới cần thêm chỗ nên phải cắt; chuyển bảng đối chiếu `data/bai_bao/kiem_tra.py` sang bản LNCS; một lượt đọc độc lập. (Phần viết và cắt đã làm 04–05/12, xem ý ngay dưới.)
   - **Bài LNCS, cập nhật 05/12/2026** (`data/bai_bao_lncs/`, không commit vì nằm trong `data/`):
     - **04/12, mục 4 đã viết:** Datasets (có WeedMap), Settings, Scenario 1–4, Discussion. Bảng 3 có mọi quy tắc (ngưỡng cố định, ba quy tắc của Melki, SGR, CRC, chuyển ô theo độ bất định) với cả hai cách tính điểm cho 5 mô hình có bản đồ; Bảng 4 là phép kiểm độ trung thực. Số của mục 4 tính lại bằng `data/bai_bao_lncs/so_lieu_muc4.py` (khoảng nửa phút; chỉ đọc `results/`, nhãn và bản đồ xác suất). Hết ngày 04/12 bài dài 17 trang, chưa có tóm tắt và kết luận.
     - **05/12, cắt còn 15 trang** (người dùng duyệt hai lượt; lượt sau: "cố gắng cắt sao còn trong 15 trang"): **15 trang kể cả tài liệu tham khảo, có nháp tóm tắt (195 từ) và kết luận (122 từ)**. Tài liệu tham khảo kết thúc ở 0,88 trang 15 (dư khoảng 6 dòng); không tràn lề, không tham chiếu lỗi.
       - Đã làm: Hình 2 thấp còn 8,5 cm, Hình 3 còn 6,1 cm (chỉ đổi chế độ `--lncs`; các bản mặc định, `--paper`, `--simple` giống từng byte, kiểm bằng `cmp`); Bảng 2 mỗi dòng một hàng; Bảng 1 cân lại cột, gộp hai dòng Celikkan; bỏ 10 tài liệu (37 còn 27); tên kỷ yếu dạng "Proc. <viết tắt>", tên tạp chí viết tắt theo ISO 4 trong `ref.bib`; rút câu chữ ở mọi mục (Phương pháp: bỏ tiêu đề "3.1 Overview", các phương pháp so sánh đánh số lại (i)–(v), có định nghĩa SGR và CRC). Mọi con số kết quả của mục 4 vẫn còn (so bằng script với bản trước khi cắt; chỉ bớt các lần nhắc lặp).
       - **Cần người dùng xem lại** (ngoài gói đã duyệt): viết tắt tài liệu tham khảo; các câu cắt ở Giới thiệu; câu về Celikkan ở Nghiên cứu liên quan; dòng "This paper" của Bảng 1 nay ghi thêm củ cải đường (WeedMap); đã bỏ câu nhắc thông tin tương hỗ (mutual information) và câu so IG theo từng dải, vì phần kết quả không báo hai điều này.
       - Bố cục: trang 11 bị giãn vì tiêu đề 4.6 không vừa cuối trang. Cắt ở trước trang 11 có thể không làm ngắn trang cuối; cắt sau trang 11 thì có.
       - **Biên dịch và đo:** `sh data/bai_bao_lncs/bien_dich.sh` (từ thư mục gốc repo, khoảng 4 giây; MiKTeX ở `/d/Tools/MainTEX/miktex/bin/x64/`) in số trang, mức đầy của trang cuối, cảnh báo, trang của từng mục, hình và bảng. Dùng pdftotext thì phải thêm `-enc UTF-8`.
       - **Bản cũ** (`main.tex` không có trong git, nên đây là bản duy nhất của phần đã cắt), trong `data/bai_bao_lncs/sao_luu/`: `main_muc4_ban_dai_0412.tex` (mục 4 lần viết đầu, dài hơn bản cuối ngày 04/12 khoảng 800 từ), `main_17_trang_cuoi_0412.tex` và `.pdf` (cuối ngày 04/12), `main_16_trang_truoc_cat_0512.tex` và `.pdf` (sau lượt cắt thứ nhất ngày 05/12), `ref_truoc_viet_tat.bib` (`ref.bib` của hai bản 17 và 16 trang).
       - Vẽ lại Hình 3: `.venv/Scripts/python scripts/make_counterfactual_figure.py --lncs --lang en --out data/bai_bao_lncs/hinh/giai_thich_phan_thuc_en.pdf`. Hình 2: `make_paper_figures.py --fig sensitivity --lncs --format pdf` như trong CLAUDE.md.
     - **05/12, sửa sau khi rà dàn ý (người dùng duyệt "OK bạn làm đi"):**
       - Bỏ đoạn "When the decision layer helps." ở mục Thảo luận. Ý SGR chuyển sang Kịch bản 2 (mục 4.4); các ý còn lại đã có ở Tóm tắt, Giới thiệu, mục 4.3, 4.5 và Kết luận.
       - Nhóm 1 (độ đúng): bảo đảm "theo kỳ vọng, khi các ô hoán đổi được", áp cho ba đợt bay gộp lại (Tóm tắt, Kết luận); IG "trung thực nhưng không hơn điểm ảnh cỏ của chính mô hình"; Bảng 2 đánh dấu * hàng phân tích điểm s (chọn sau khi đã có kết quả test); lý do báo cáo QFR; quy tắc dừng của phép quét phản thực; "s tăng ở một bước nào đó của phép quét" (76/181 ô); thời gian kiểm chứng trung bình 1,20 s mỗi ô, khoảng 0,4 s cho một ô CHƯA CHẮC (8 ảnh); chú thích Hình 3 ghi IG theo dải chưa kiểm chứng từng ô (105/181 ô trùng); kết quả trên val nêu cả hai phía (ngưỡng cố định bỏ sót 7/184, phun nhầm 11/32; ba mức bỏ sót 16 (8,7%), phun nhầm 1, chuyển 13,0%).
       - Nhóm 2 (góp ý của thầy ngày 28/11, `data/gop_y_cua_thay/2026-11-28_bai_bao_LNCS.docx`): câu về tương quan không gian và thời gian ở mục Hạn chế (trích Barber 2023; conformal có trọng số, Tibshirani 2019); số epoch dừng sớm 195, 102, 164; LayerCAM (Jiang 2021). Thêm lại 2 tài liệu này, tổng 29.
       - Để vừa trang: bỏ 3 tiêu đề in nghiêng ở mục Nghiên cứu liên quan (giữ đoạn văn), viết gọn các câu mới. So bằng script (bỏ comment): không mất con số nào của bản trước.
     - **05/12, khối tác giả và Giới thiệu (người dùng yêu cầu):**
       - Chỉ một tác giả là người dùng. Người dùng quyết định "chỉ cần 1 mình tên tôi thôi", nên đã bỏ tác giả liên hệ, các ô trống `...` và dòng FPT University của khuôn mẫu. Ghi "Do Hieu Nghia", College of Information and Communication Technology, Can Tho University, Can Tho, Vietnam, kèm email. Tên giữ đúng như người dùng viết (họ trước); đã báo người dùng rằng Springer coi chữ cuối là họ.
       - Đoạn kết quả cuối Giới thiệu rút từ 11 còn 8 dòng. Bỏ chi tiết entropy/QFR (còn ở mục 4.3) và 33 trường hợp chuyển hơn 30% số ô (còn ở Tóm tắt và mục 4.4). Thêm đoạn cấu trúc bài báo 3 dòng, theo khuôn mẫu.
     - **Hiện trạng cuối ngày 05/12:**
       - 15 trang, trang cuối đầy 0,98 (dư khoảng 1 dòng); không tràn lề, không tham chiếu lỗi; tóm tắt khoảng 210 từ. Trang 2–15 bắt đầu đúng chỗ như trước lượt khối tác giả.
       - Bản cũ thêm trong `sao_luu/`: `main_15_trang_truoc_sua_0512.tex`, `.pdf` và `ref_truoc_sua_0512.bib` (trước lượt sửa theo góp ý); `main_15_trang_truoc_tac_gia_0512.tex`, `.pdf` (trước lượt khối tác giả và Giới thiệu).
     - **06/12, rà soát thêm:**
       - Đã kiểm: mọi số của mục 4, Bảng 3 và 4 so với file kết quả; mọi câu về bài khác ở mục 1–2 so với toàn văn trong `data/bai_bao/nguon/`; các câu phương pháp so với code; các hình so với kết quả.
       - **Đã sửa ngày 06/12 (người dùng yêu cầu "sửa ngay cả 6 chỗ ở nhóm 1")**, không tốn chỗ (vẫn 15 trang, trang cuối 0,98, các mục bắt đầu đúng trang cũ):
         - (F1) Kết luận ghi "It does not improve a nearly unbiased model", nhưng bài không có số nào đo độ lệch. Tính từ bản đồ xác suất (`decisions` của `make_pipeline_figure.py`): mô hình 5 dải có tổng s / tổng w = 0,873 trên 108 ô test có w < 1%, và 1,16 trên cả 216 ô. Câu thay: "It is not better than a fixed threshold with the authors' 5-band model, but when the model detects too little weed, it turns the threshold's misses into deferrals". Bản dài hơn (có thêm "(the RGB model, WeedMap)") làm bài thành 16 trang.
         - (F2) Bảng 1, hàng Celikkan: Celikkan 2023 dùng Sugarbeets2016 (ảnh chụp từ robot trên ruộng) và PhenoBench (ảnh UAV, củ cải đường). Sửa thành "Sugar beet (robot, UAV); maize (UAV)"; hàng cao thêm một dòng chữ nhỏ.
         - (F3) Mục 4.2: lịch cosine chỉ chạy với seed 0; dừng sớm có patience 30 (`runs.py`).
         - (F4) Viết đầy đủ ở lần dùng đầu: Monte Carlo (MC), SR (softmax response, trong chú thích Bảng 3), QFR (above-quantile average for foreground ratio).
         - (F5) "1801 and 2732" thành "1,801 and 2,732" (chú thích Bảng 3).
         - (F6) Tiêu đề ngắt thành 4 dòng cân nhau, không còn dòng cuối chỉ có một chữ "Guarantees". Thêm `\toctitle{...}` (lệnh của LNCS) với cùng chữ nhưng không ngắt dòng, cho bookmark của PDF; thiếu lệnh này thì hyperref báo 3 cảnh báo "Token not allowed".
       - **Xóa comment nội bộ trong `main.tex` (người dùng yêu cầu ngày 06/12):** bỏ 26 dòng comment và 4 comment cuối dòng; giữ các dấu `%` cuối dòng có tác dụng. So `pdftotext -bbox` trước và sau khi xóa: vị trí mọi chữ trên cả 15 trang trùng nhau. Nguồn số liệu và lệnh vẽ hình trong các comment cũ đã có ở ý 9 này. **Từ nay ghi chú về bài viết vào file bàn giao, không viết vào `main.tex` hay `ref.bib`.** Sau đó người dùng yêu cầu xóa luôn 4 dòng comment tiếng Việt ở đầu `ref.bib` (ngoài các mục `@...` không còn chữ nào; trong các mục không có `%`). `main.bbl` không đổi byte nào, bố cục PDF trùng từng chữ. Tiếp đó người dùng yêu cầu xóa 11 mục không được trích. Đó là các tài liệu đã bỏ khi cắt bài: christensen2009site, vovk2005algorithmic, lei2018distribution, chow1970optimum, samek2017evaluating, petsiuk2018rise, adebayo2018sanity, fong2017interpretable, dabkowski2017real, zemni2023octet, popordanoska2021relationship. `ref.bib` còn đúng 29 mục được trích, giữ nguyên chữ và thứ tự; `main.bbl` không đổi byte nào. Đủ 40 mục có trong `sao_luu/ref_co_comment_0612.bib`: muốn trích lại tài liệu nào thì lấy mục từ bản đó.
       - Bản cũ thêm trong `sao_luu/`: `main_15_trang_truoc_ra_soat_0612.tex` và `.pdf` (trước 6 chỗ sửa); `main_15_trang_co_comment_0612.tex` (sau 6 chỗ sửa, còn comment, chữ in ra giống hệt `main.tex`); `ref_co_comment_0612.bib` (`ref.bib` còn comment).
       - Theo khuôn mẫu nhưng tốn chỗ (khoảng 9 dòng nếu viết đầy đủ); **bản ngắn đã thêm ngày 07/12**, xem dưới:
         - (E1) Môi trường chạy: huấn luyện trên Colab T4; tầng quyết định chạy trên CPU laptop. Cần người dùng xác nhận cấu hình laptop.
         - (E2) Kết quả của Peña (độ chính xác tổng thể 86%) và của Huang (độ chính xác trên 0,94, tiết kiệm thuốc 58,3–70,8%). Đã đối chiếu với toàn văn.
       - Trước khi nộp:
         - Kiểm mục "Disclosure of Interests" theo khuôn mẫu LNCS hiện hành khi chọn hội nghị.
         - Các tài liệu NeurIPS chưa có tập và trang.
         - Melki 2025 còn là preprint arXiv; kiểm lại xem đã được công bố chưa.
       - Bản thử và script đo nằm trong thư mục tạm của phiên, có thể đã bị xóa; mô tả ở trên đủ để làm lại.
     - **06/12 (tối), review bài LNCS rồi sửa nhóm A và B theo duyệt của người dùng.** Sao lưu trước khi sửa: `data/bai_bao_lncs/sao_luu/main_15_trang_truoc_sua_review_0612.tex` (và `.pdf`), `ref_truoc_sua_review_0612.bib`. Sau khi sửa: 15 trang, trang cuối đầy 0,98, không tràn, không thiếu tham chiếu.
       - **SGR sửa trong code** (`src/weeds/baselines.py`): điểm giữa của tìm kiếm nhị phân làm tròn lên như dòng 5 Thuật toán 1 của Geifman & El-Yaniv (trước đó làm tròn xuống, nên có thể tới z = 1, tức quyết định mọi ô); so κ với θ có dung sai `decision.TIE`, vì |s − τ| của hai ô cách τ cùng số điểm ảnh lệch nhau ở chữ số cuối. Chạy lại `baselines.csv` của cả hai bộ dữ liệu: WeedsGalore đổi 10 dòng (4 dòng đổi số đếm, đều `sgr_margin_d0.1`), WeedMap đổi 2 dòng (τ = 2% `sgr_margin_d0.1`, τ = 1% `sgr_margin_d0.001`); thiết lập chính τ = 0,1% không đổi ở cả hai. Số duy nhất của bài đổi: 113 thành 111 lỗi (mục 4.4). Hai test mới trong `tests/test_baselines.py` hỏng với code cũ, đạt với code mới; một script kiểm độc lập (thư mục tạm của phiên) khớp 350/350 dòng WeedsGalore và 70/70 dòng WeedMap.
       - **Hình 2, Hình 3:** chế độ `--lncs` của hai script hình nhúng font TrueType có bảng Unicode (`pdf.fonttype = 42`), nên chữ trong hình trích ra đọc được (trước là Type 3, trích ra thành chữ rác). Hình vẽ không đổi: dựng ảnh 300 dpi, chỉ khác mép chữ. Các chế độ khác không đổi (dòng mới nằm trong `if args.lncs`).
       - **main.tex, ref.bib:** bỏ `inputenc` và `babel` (khuôn mẫu không có); sửa câu Weed in set/CRC phun cả ruộng (mô hình RGB và mô hình yếu), các tỉ lệ bỏ sót ghi rõ "miss rate", Allmendinger (47% thuốc ở lần phun sớm), đóng góp 4 (hai lựa chọn đặt sau khi xem kết quả test), Bảng 1 (removal verified / tested), mức nền "cùng bậc với τ = 0,1%", WeedMap tự huấn luyện vì trọng số công bố chỉ cho WeedsGalore, 13 cách gộp "chọn sau"; câu đầu Kết luận nêu bảo đảm conformal theo kỳ vọng, cho ô hoán đổi được; thêm `number = {4}` cho San Martín 2016.
       - Mục 23 của bản review đã kiểm xong (07/12): CRC có trong kỷ yếu ICLR 2024; Guarino khớp thứ tự tác giả và số trang của trang CVF.
       - **Rút gọn Tóm tắt và Giới thiệu (người dùng duyệt):** Tóm tắt 219 còn 209 từ (gộp kết quả RGB và WeedMap vào một câu, bỏ "three flights pooled"); đoạn 3 của Giới thiệu bỏ các chi tiết về Melki đã có trong Bảng 1; đóng góp 2 thay tên từng phương pháp so sánh bằng "năm quy tắc của các bài khác và chuyển ô theo độ bất định của mô hình, kể cả MC dropout" (tên ở mục 3); đoạn kết quả của Giới thiệu bỏ các con số, giữ tỉ lệ chuyển ô 36,1% và 62,8%; bỏ đoạn giới thiệu cấu trúc bài. Không kết quả, phương pháp hay trích dẫn nào mất (đã tìm từng chi tiết trong bản mới); số thứ tự tài liệu tham khảo đổi vì Guarino nay được trích lần đầu ở mục 2. Sau khi cắt: 15 trang, trang cuối 0,74. Sao lưu: `sao_luu/main_15_trang_truoc_rut_gon_mo_dau_0612.tex` (và `.pdf`). Rồi người dùng cho thêm lại nguyên văn đoạn giới thiệu cấu trúc bài, vì khuôn mẫu của thầy có mục "Giới thiệu cấu trúc của bài báo" (dòng 117 của `00-main.tex`). Đoạn 3 dòng này làm trang cuối lên 0,92 (khoảng 4 dòng trống), vì cách ngắt trang thay đổi (mục 4.5 sang trang 11, Kết luận về trang 14; LaTeX giãn khoảng trắng trên trang khi tiêu đề hay hình không vừa).
       - **Bản ngắn của E1 và E2 (07/12, người dùng duyệt):** mục 4.2, cuối đoạn "Models": "We trained our models on a T4 GPU (Google Colab); the decision layer runs on a laptop CPU." (người dùng xác nhận mọi lần huấn luyện trên Colab đều dùng T4; không ghi RAM và hệ điều hành); mục 2: Peña "(86% overall accuracy on 28 sample frames)", Huang "(accuracies above 0.94, herbicide savings of 58.3–70.8%)", đọc lại từ `data/bai_bao/nguon/fulltext_*.xml`. 15 trang, trang cuối 0,98 (khoảng 1 dòng trống). Sao lưu: `sao_luu/main_15_trang_truoc_E1E2_0712.tex` (và `.pdf`).
       - **Hai lỗi trình bày (07/12):** Bảng 3 thêm dấu phẩy hàng nghìn ở 10 số của cột WeedMap; Hình 3 bỏ chữ "total 6" (các dải làm tròn cộng lại được 5, tổng thật 5,78) và ghi "0" thay "−0", chỉ ở chế độ `--lncs` (ba chế độ kia giống từng byte). Không dùng một chữ số thập phân: lời giải thích dài thêm một dòng làm bài thành 16 trang. Vẫn 15 trang, trang cuối 0,98. Sao lưu: `sao_luu/main_15_trang_truoc_bang3_hinh3_0712.tex` (và `.pdf`), `sao_luu/giai_thich_phan_thuc_en_truoc_0712.pdf`.
     - **Đã commit và push lên `main` (07/12):** SGR (`src/weeds/baselines.py`, test, hai file `baselines.csv`), hai script hình ở chế độ `--lncs` và file này, cùng 4 commit trước đó (`9eeaf80`, `6797921`, `80da001`, `e6d08f3`). Trước khi commit: 191 test đạt, 3 bỏ qua; sinh lại notebook không đổi byte nào. Bài báo (`data/bai_bao_lncs/`), góp ý và khuôn mẫu của thầy không commit.
     - **Lượt đọc cuối trước khi gửi thầy (07/12, tối):** đọc cả bài trên ảnh trang và kiểm từng câu đã đổi từ ngày 06/12. Người dùng duyệt sửa 6 chỗ và câu kết quả của Tóm tắt. Vẫn 15 trang, trang cuối 0,98, không tràn, không thiếu tham chiếu; bài sẵn sàng gửi thầy. Sao lưu: `sao_luu/main_15_trang_truoc_sua_doc_cuoi_0712.tex` (và `.pdf`).
       - (1) Mục 4.5: ở τ = 0,1% trên WeedMap, SGR (|s − τ|, δ = 0,1) và ba quy tắc "Defer by…" cũng trong giới hạn, nhưng ở τ ≥ 1% chúng bỏ sót 21,8–30,9%. Câu cũ "leaves 9.7 and 8.7% of misses" dễ đọc thành "chỉ còn 9,7% số lỗi", trong khi 9,7% là tỉ lệ bỏ sót.
       - (2) Mục 4.4: cả 7 trường hợp SGR vượt giới hạn đều do phun nhầm, ở τ ≤ 0,1%. Ví dụ cũ (mô hình MC RGB, phun nhầm 13,6%) cũng đúng với chính quy tắc ba mức.
       - (3) Kết luận: bỏ ý "số ô DEFER cho biết mô hình đáng tin tới đâu", vì trên WeedMap ở τ ≥ 1%, ngưỡng cố định bỏ sót 27,8–30,9% mà quy tắc ba mức chỉ DEFER khoảng 1%. Thay bằng kết quả ở τ = 0,1%.
       - (4) Mục 4.2 và 4.7: mức giảm diện tích phun tối đa chỉ đúng khi không bỏ sót ô nào, vì ô bị bỏ sót cũng là ô không phun (mô hình 5 dải: 16,2%, cao hơn mức "tối đa" 10,2%).
       - (5) Đóng góp 2: bỏ mức giảm diện tích phun của Melki (cả bài chỉ báo một số); ghi rõ năm quy tắc của các bài khác được so ở ít trường hợp hơn.
       - (6) Mục 4.7: "Real sprayers" thành "Some sprayers", vì Allmendinger nêu máy phun có vòi rộng 25 cm.
       - Tóm tắt: ghi rõ 28,9% và 20,0% là tỉ lệ bỏ sót của ngưỡng cố định, 36,1% và 62,8% là tỉ lệ ô DEFER, và 10% là giới hạn.
       - Đề xuất chưa sửa (người dùng không chọn): câu về 12 mô hình tự huấn luyện (mục 4.4), chú thích Bảng 2 và Hình 1, ô ảnh WeedMap kề nhau (Hạn chế), "the WeedsGalore dataset" và "the published 5-band model" (Giới thiệu), "both scores" (mục 3.1), `hidelinks`, vài câu chữ nhỏ.
     - **Rà mục 3 (Method) và sửa 8 chỗ (08/12):** người dùng cho một agent đọc mục 3; Claude kiểm lại từng phát hiện, người dùng duyệt sửa cả 8. Vẫn 15 trang, trang cuối 0,98, không tràn, không thiếu tham chiếu. Sao lưu: `sao_luu/main_15_trang_truoc_sua_method_0812.tex` (và `.pdf`), `sao_luu/so_do_xu_ly_en_truoc_0812.png`. Script hình, test, CLAUDE.md và file này đã commit và push (08/12).
       - (1) Weed top-1 (mục 3.2): "ranks first in it" thay cho "is in it and ranks first". Mã và Bảng 3 vẫn đúng theo Melki mục 2.3(b), chỉ câu chữ sai: làm theo câu cũ thì 3 trong 6 cột của Bảng 3 ra số khác.
       - (2) Phép kiểm độ trung thực: vùng đối chiếu (nhiều cỏ dự đoán nhất) lấy trong ô đang giải thích, không phải trong cả ô ảnh.
       - (3) Điều kiện dừng khi mô hình chấm lại: qua lần NO SPRAY đầu tiên của cả mô hình lẫn ước lượng ít nhất 2 vùng (đúng ở 181/181 ô).
       - (4) "Defer by closeness to τ" ghi thêm "ties in file order". Trên WeedMap ở τ = 0,1%, 2.865 ô hòa nhau ở điểm cắt: theo thứ tự file thì bỏ sót 55 ô, chọn ngẫu nhiên thì trung bình khoảng 23 (15–31); kết luận không đổi.
       - (5) Chú thích Hình 1: theo nhãn, cả 9 ô đều cần phun (câu cũ chỉ kể 4 ô); thêm hai ngưỡng 0,145% và 0,175%.
       - (6) Mục 3.1: "Table 3 gives results with both scores" (câu cũ nói mọi kết quả test đều có cả hai cách tính điểm).
       - (7) Đầu mục 3 nêu tên DeepLabv3+ và "output 3". Hình 1 vẽ lại, có thêm khối giải thích ô 1 (`draw_output3`, chỉ ở bản hẹp; bốn bản kia giống từng byte, kiểm bằng `cmp`). Vùng phải bỏ lấy từ `results/weeds_cfcheck` nên bản hẹp chỉ vẽ được với mô hình 5 dải của tác giả, mô hình khác thì script báo lỗi: `python scripts/make_pipeline_figure.py --run results/weeds_authors/dlv3p_msi_3 --paper --width-in 4.8 --lang en --out data/bai_bao_lncs/hinh/so_do_xu_ly_en.png`.
       - (8) Mục 4.2: thêm một câu về cách huấn luyện (đầu vào chia về [0, 1], cross-entropy, Adam, encoder huấn luyện sẵn, xoay, lật, thêm nhiễu).
       - Khi sửa tiếp: chú thích Hình 1 phải giữ 5 dòng (bản 6 dòng làm bài thành 16 trang). Đừng chạy `bien_dich.sh | head`, lệnh sẽ treo.
     - **Rà mục 4 (Experimental Results) và sửa 7 chỗ (08/12):** người dùng cho một agent rà; Claude kiểm lại từng phát hiện, người dùng duyệt sửa cả 7. Số liệu khớp, chỉ sửa câu chữ; vẫn 15 trang, trang cuối 0,98. Sao lưu: `sao_luu/main_15_trang_truoc_sua_muc4_0812.tex` (và `.pdf`).
       - (1) Mục 4.7, đổi cách tính điểm s: câu cũ làm như đổi điểm chỉ thiệt cho quy tắc ba mức. Nay nêu cả hai phía: qua 5 mô hình ở τ = 0,1%, lỗi của ba mức 92 → 49 (DEFER 137 → 210), của ngưỡng cố định 101 → 172; val 99 → 76, 168 → 228, 129 → 163 (`results/weeds_score_check/decisions_by_score.csv`).
       - (2) Mục 4.3 và 4.4, hai đối thủ mạnh: SGR (|s − τ|, δ = 0,1) ít lỗi hơn ba mức ở cả 5 mô hình nhưng DEFER nhiều hơn; qua 35 trường hợp, "Defer by closeness to τ" với cùng 2.295 ô DEFER có 340 lỗi (ba mức 403) nhưng vượt giới hạn 10 trường hợp (ba mức 6), tính bằng `uncertainty.selective_rows`. Để có chỗ, bỏ ý "80 ô không lỗi cũng chưa đủ chứng nhận r* = 0,1 ở δ = 0,001".
       - (3) Mục 4.4: bỏ câu "12 mô hình tự huấn luyện giống mô hình 5 dải"; nay ghi tỉ lệ bỏ sót của ba mức 3,6–10,3%, của ngưỡng cố định 3,6–22,2% (vượt 10% ở 4/12 mô hình, ba mức 1/12).
       - (4) Mục 4.7: Grad-CAM không tách được các ô vì mỗi kênh chỉ có một trọng số cho cả ô ảnh, không phải vì độ phân giải 1/4.
       - (5) Mục 4.6: 0,965 là trung vị qua các ô ảnh của tương quan trung bình từng cặp (câu cũ ghi "median correlation"; trung vị của mọi cặp là 0,983).
       - (6) Chú thích Hình 3: chỉ chữ đen là lời giải thích cho người vận hành (chữ xám có nhãn thật).
       - (7) Mục 4.1: thêm phân bố lớp theo khuôn mẫu của thầy (đất 92–93%, ngô 2–3%, cỏ 4–5% số điểm ảnh ở mỗi tập).
     - **Rà mục 2 (Related Work) và sửa 8 chỗ (08/12, tối):** người dùng cho một agent rà; Claude mở lại toàn văn các bài có phát hiện, người dùng duyệt sửa cả 8. Số liệu, Bảng 1 và 23 tài liệu khớp bài gốc, chỉ sửa câu chữ; vẫn 15 trang, trang cuối 0,98, chỉ trang 2–4 đổi. Sao lưu: `sao_luu/main_15_trang_truoc_sua_muc2_0812.tex` (và `.pdf`).
       - (1) Melki: họ thử 10 trại mới (Bảng 4–5 của họ), tỉ lệ phát hiện cỏ trung bình khoảng 90%, ba trại 78, 85 và 88%. Câu cũ chỉ kể hai trại tệ nhất.
       - (2) Celikkan: cả hai bài đều dùng MC dropout (2023 mục 3.2, 2025 mục 4.2). Câu cũ viết như bài 2023 dùng kỹ thuật khác ("Bayesian network"). Sửa cả câu ở Giới thiệu.
       - (3) Mức DEFER: Sadinle (mục 1.1) đã coi "từ chối" là một trường hợp của phân loại theo tập nhãn. Nay viết: chuyển ô có tập dự đoán không phải đúng một nhãn, nhờ đó chặn riêng bỏ sót và phun nhầm.
       - (4) SEDC cũng cho mô hình chấm lại sau mỗi lần bỏ vùng (Algorithm 1), nên không viết như điểm hơn; bỏ cụm "(we have not done a systematic search)".
       - (5) Hooker: khi huấn luyện lại mô hình, IG không hơn chọn ngẫu nhiên.
       - (6) Bốn chỗ dùng từ: "do not bound", "known shifts" (Tibshirani cần biết tỉ số khả dĩ), "expected error rates" (chú thích Bảng 1), "3 cover classes" (hàng Peña).
       - (7) San Martín: ngưỡng phun ảnh hưởng cả mức tiết kiệm lẫn bỏ sót và phun nhầm (Bảng 2–3 của họ, mô phỏng trên một lô ngô).
       - (8) Thêm mIoU 82,90 và 79,33% của WeedsGalore, và "we therefore report seven thresholds".
       - Agent gợi ý thêm 3 tài liệu (SWIM của Ercolini và cộng sự 2026; Melki và cộng sự, ICCV Workshops 2023; Szabadváry và cộng sự 2025). Không thêm: một tài liệu nữa là thành 16 trang.
     - **Rà Tóm tắt, Giới thiệu, Kết luận và sửa 7 chỗ (09/12):** người dùng cho một agent rà; Claude kiểm lại với file kết quả và toàn văn, người dùng duyệt sửa cả 7. Số liệu khớp, không câu nào sai; vẫn 15 trang, trang cuối 0,98, chỉ trang 1–4 và 14 đổi. Sao lưu: `sao_luu/main_15_trang_truoc_sua_mo_dau_0912.tex` (và `.pdf`).
       - (1) Tóm tắt: "the rule misses no cell, as it sprays or defers every cell" (câu cũ có chữ "it" đọc thành mô hình hoặc ngưỡng cố định).
       - (2) Giới thiệu, đoạn kết quả: chuyển ô theo độ bất định để lại nhiều ô bỏ sót hơn nhưng trên WeedMap phun nhầm ít hơn (entropy 36, QFR 15, gần τ 91 ô so với 170 của ba mức, `results/weedmap/.../uncertainty_baseline.csv`, `uncertainty_aggregators.csv`). Bỏ câu "We report the results as they are."; ghi "main threshold (0.1% weed cover)".
       - (3) Giới thiệu: Zhai 2020 không nói hệ thống phải giải thích (mục về giao diện còn viết nông dân quan tâm lời khuyên hơn cách tính). Nay: "Farmers lack trust in opaque networks [Melki], so a Decision Support System [Zhai] should also show why a cell is sprayed" (tóm tắt của Melki). Giữ chữ "the operator" thì thành 16 trang.
       - (4) Kết luận: thêm 16/105 trường hợp vượt 10% (ngưỡng cố định 60) trên WeedsGalore, 0/7 (ngưỡng cố định 7/7) trên WeedMap, "at the cost of deferrals".
       - (5) Tóm tắt và Kết luận: "IG beats random removal but not the model's own weed pixels", "Grad-CAM did not tell cells apart" thay "IG is faithful", "Grad-CAM failed it" (phép thử không huấn luyện lại và thiên về IG; không có tiêu chí đạt/trượt). Mục 4.6 vẫn ghi "IG is thus faithful", kèm số liệu.
       - (6) Đóng góp 2: WeedMap "(all settings fixed beforehand)".
       - (7) Tóm tắt nêu mức 10% ở câu về hai ngưỡng; từ khóa "Decision support system" thay "Decisions with a reject option"; số trích dẫn tăng dần (đổi thứ tự khóa trong 6 lệnh `\cite`, số tài liệu không đổi); "each main step".
       - Không làm: nêu SGR trong Giới thiệu (thêm `\cite` thì thành 16 trang); định vị "nghiên cứu đầu tiên chỉ ra probability floor" theo gợi ý cũ của thầy (chưa tra cứu, và bằng chứng trên val yếu với mô hình 5 dải).
     - **Overleaf (08/12):** người dùng đưa bài lên Overleaf để thầy sửa, bằng `data/bai_bao_lncs/bai_bao_lncs_overleaf.zip` (7 file, không commit; tạo lại ngày 09/12 sau khi sửa Tóm tắt, Giới thiệu, Kết luận; đã biên dịch thử từ chính zip: 15 trang, chữ giống `main.pdf`). Khi thầy đã sửa thì bản trên Overleaf là bản chính: trước khi sửa tiếp, xin người dùng bản tải về từ Overleaf và so với zip này.
     - **Việc tiếp theo (cập nhật 08/12):** người dùng gửi bài cho thầy. Các việc trước đó: (0) nhóm sửa không tốn chỗ và việc xóa comment đã xong; E1, E2 đã thêm bản ngắn (07/12); (1) người dùng đọc nháp tóm tắt, kết luận và các thay đổi ở ý "Cần người dùng xem lại"; (2) khối tác giả: đã điền; (3) chuyển bảng đối chiếu `data/bai_bao/kiem_tra.py` sang bản LNCS (chưa làm); lượt đọc độc lập đã làm (07/12); (4) commit và push: đã làm (07/12). Sau khi thêm E1, E2 bản ngắn (07/12) chỉ còn khoảng 1 dòng trống (trang cuối 0,98): thêm gì cũng phải bớt chỗ khác.
     - Còn ghi nhận, chưa làm: các dòng chuyển ô theo độ bất định của mô hình yếu trong Bảng 3 để "--" (chưa tính). (Lỗi chữ khi trích từ PDF của Hình 2 và 3 đã sửa ngày 06/12.)
   - Commit trên `main`, chưa push: `9eeaf80` (việc A), `6797921` (việc C), và commit WeedMap bước (a). Sinh lại các notebook: các notebook cũ không đổi byte nào. Nhãn 10000 thành cây trồng chỉ khi ≥ 99,9% số điểm ảnh 10000 hợp lệ có màu xanh lá trên ảnh nhãn màu, ngược lại bỏ qua; số điểm ảnh lệch giữa nhãn chỉ số và ảnh màu chỉ ghi lại, đọc trước khi huấn luyện. (Việc ghi lúc đó, "người dùng chạy notebook (a), kiểm `prep_summary.json` rồi mới viết notebook (b)", đã làm: lần chạy 2 của (a) ở trên, notebook (b) viết ngày 03/12.)

10. **Phần ứng dụng cho đề án (11–14/12/2026).** Người dùng cần đưa đề tài thành đề án thạc sĩ định hướng ứng dụng, nên cần phần triển khai và kiểm nghiệm, không chỉ kết quả nghiên cứu. Đề cương do người khác soạn, Claude không soạn. Cách chạy và số liệu của các việc dưới đây ở CLAUDE.md.
   - **Đo thời gian xử lý** trên laptop (`results/weeds_timing/cpu.json`) và GPU T4 (`results/weeds_timing/colab.json`).
   - **Trang demo "Xử lý cả đợt bay"** (13/12, người dùng yêu cầu "hãy làm phần triển khai"): nhận ảnh của một đợt bay, xuất file Excel liệt kê ô CHƯA CHẮC, PHUN, KHÔNG PHUN và bản đồ từng ô ảnh.
     - Một agent độc lập kiểm lại (13–14/12): tự viết mã tính lại thì quyết định, ngưỡng và file Excel khớp ở cả 216 ô; mô hình chạy thật trên laptop cho cả ba đợt bay cũng ra đúng 216/216 ô đã báo cáo.
     - Agent nêu 9 nhóm phát hiện, đã sửa hết ngày 14/12, không đổi cách tính quyết định:
       1. Trang đánh dấu kết quả của lần chạy trước khi ảnh đang chọn là đợt khác; tên file tải về và dòng "Ảnh đã xử lý" trong file Excel cho biết là của đợt nào.
       2. Trang và file Excel phân biệt ô ảnh đã đánh giá, ô ảnh ngoài phạm vi và ô ảnh mô hình đã học.
       3. Thời gian cho 1 ha ghi theo ảnh mới (9 đến 13 giờ trên laptop), vì con số 7,8 giờ chỉ đúng khi có 3,2% ô CHƯA CHẮC.
       4. Quy trình thêm: ghi hướng đầu ảnh, GPS lệch tới khoảng 5 m, phần đất không có quyết định, tải hai file ngay, cách mở hệ thống, chia nhiều lần chạy.
       5. Câu về nhãn được viết lại cho đúng: nhãn của một ô ảnh không ảnh hưởng đến quyết định của chính nó, còn hai ngưỡng thì hiệu chỉnh bằng nhãn của nửa vị trí còn lại.
       6. File zip hỏng hoặc có mật khẩu được báo bằng tiếng Việt; trang báo thiếu `openpyxl` trước khi chạy.
       7. Upload lại cùng bộ ảnh theo thứ tự khác thì không phải chạy lại.
       8. Test cho bản đồ và hai file tải về. Gài thử 42 lỗi, trong đó có 16 lỗi mà test cũ bỏ lọt: test nhanh bắt được cả 42.
       9. File Excel ghi rõ số vùng cần bỏ ở ô PHUN chỉ là ước lượng: trùng với mô hình ở 68/174 ô, lệch nhiều nhất 32 vùng.
     - Hai mã ô ảnh chỉ khác nhau chữ hoa, chữ thường vẫn được coi là hai ô ảnh; trên Windows, giải nén file bản đồ thì hai ảnh này trùng tên. Chưa xử lý vì hiếm gặp.
   - **Quy trình cho người vận hành:** `docs/QUY_TRINH_VAN_HANH.md`.
   - **Chưa có:** trang hiệu chỉnh lại hai ngưỡng cho ruộng mới (nay phải chạy bằng mã nguồn), tọa độ của ô, tự căn khớp dải phổ và cắt ảnh, thử ngoài ruộng thật.

11. **Bản Procedia của trợ lý, góp ý "rò rỉ dữ liệu" của thầy, kiểm tài liệu tham khảo (15/12/2026).** Đã chép chữ ngày 09/12 vào file của trợ lý (gạch đầu dòng cuối). Các góp ý của thầy chưa sửa gì trong bài; chờ người dùng quyết.
   - **Bản của trợ lý** (`*__conf_procedia.zip`, nay ở `data/luu_tru/`, không commit; template Elsevier Procedia của ICCSCI 2024): phần chữ trùng từng chữ bản `data/bai_bao_lncs/sao_luu/main_15_trang_truoc_sua_mo_dau_0912.tex` (tối 08/12), chỉ đổi `[t]` thành `[!htbp]` và Hình 1, 2 rộng 0,8 khổ. `ref.bib` và 3 hình giống từng byte bản LNCS. Thiếu cả 7 chỗ sửa ngày 09/12 (ý 9), trong đó có câu trích Zhai và "(all settings fixed beforehand)" của WeedMap. Trợ lý thêm: tiêu đề mới; mục "Declaration of AI Use" ghi ChatGPT, Codex, Gemini (không có Claude); chữ thân bài 9,5 pt, giãn dòng 0,90 và thu khoảng cách quanh hình, trong khi template ghi "Please do not alter the formatting and style layouts". Biên dịch: 10 trang; bỏ các dòng chỉnh này thì 12 trang. Thứ tự số trích dẫn có chỗ ngược ("[2, 1]", "[5, 6, 1]") vì `elsarticle` không tự sắp xếp. PDF trong zip chỉ là file mẫu của template.
   - **Tài liệu tham khảo:** 29/29 có thật và khớp bản ghi gốc (Crossref, trang kỷ yếu NeurIPS, PMLR, ICLR, CVF, arXiv, PDF của Harvard JOLT; DBLP chặn truy cập tự động). Bảng có đường dẫn: `data/bai_bao_lncs/kiem_tra_tai_lieu_tham_khao_15_12.md`. Melki 2025 vẫn là preprint. Kỷ yếu ICLR 2024 nay có trang cho CRC (55198–55218).
   - **Góp ý của thầy** (`*__conf_procedia-kiemtra-ro-ri-dulieu.docx`; thầy đọc đúng bản của trợ lý, "[6]" là Huang 2018). Đánh giá từng ý:
     - Ý 1 (đổi điểm s và τ sau khi có kết quả test): đúng, bài đã tự khai (Bảng 2, mục 4.7). Chỉ lệch nhỏ về thứ tự: τ đổi trước (14/11), s đổi sau khi thấy mức nền ở τ = 0,1% (15/11).
     - Ý 2a (hiệu chỉnh chéo "dùng hai chiều" tập test): không phải rò rỉ theo nghĩa kỹ thuật. Mỗi ô được quyết định bằng ngưỡng của 4 vị trí kia, mỗi phần là một lần hiệu chỉnh split-conformal hợp lệ. Đây đã là phương án chính ngay trong file kết quả đầu tiên (lần chạy thử, commit `812cb14`, 05/11; file đó có cả biến thể hiệu chỉnh trên val). Code và kết quả nằm cùng một commit, nên git không chứng minh được code có trước kết quả.
     - Ý 2b (hai cách dự phòng one-sided, max-score): đúng, thêm ngày 29/11 sau khi có kết quả test; bài chưa ghi điều này.
     - Ý 3a (tương quan trong ô ảnh và qua các đợt bay): đúng, đã có ở mục Hạn chế. Ý 3b (bàn cờ trên WeedMap làm ô hiệu chỉnh nằm sát ô đánh giá): đúng là hạn chế, bài chưa nêu. Cách chia này nằm trong thiết lập khóa ngày 02/12, không phải chọn sau.
     - Ý 4: đúng; phổ đất trống là trung vị điểm ảnh nền của tập huấn luyện (`src/weeds/explain.py:70-75`, `:336-342`).
     - Khuyến nghị 1: có nguồn đỡ (Huang 2018 so "weed coverage of each grid" 0,5 m của bản đồ phân lớp điểm ảnh với ngưỡng).
     - Khuyến nghị 2: lấy một ảnh ghép huấn luyện làm tập hiệu chỉnh thì sai, vì mô hình WeedMap đã học trên cả 000, 001, 002, 004. Muốn làm thì phải huấn luyện lại trên Colab và đổi thiết lập đã khóa. Phương án "phần không gian độc lập của 003" (ví dụ chia khối liền) chạy được trên máy, nhưng phải báo là phân tích làm sau.
   - **Hiệu chỉnh một chiều trên val** (biến thể `val (also used for model selection)` có sẵn trong mọi `decision_metrics.csv`; bản tiếng Việt cũ từng báo, bản LNCS và Procedia không có). Tính lại bằng `model_dirs`, `above_limit` của `scripts/make_paper_figures.py`; với hiệu chỉnh của bài, phép tính ra lại đúng 60/16/33. Kết quả: qua 15 mô hình × 7 mức τ, quy tắc ba mức vượt 10% ở **48/105** trường hợp (hiệu chỉnh chéo trên test: 16; ngưỡng cố định: 60). Có 45 trường hợp vượt vì bỏ sót (cao nhất 18,1%) và 7 trường hợp vượt vì phun nhầm (cao nhất 21,2%, mô hình yếu `weeds_pilot` ở τ = 0,31%), trong đó 4 trường hợp vượt cả hai; 21 trường hợp có ít nhất một tỉ lệ trên 12,5%, riêng bỏ sót là 17 (sửa 19/12/2026, trước đó ghi nhầm 21,2% là tỉ lệ bỏ sót); chỉ 2 trường hợp chuyển hơn 30% số ô. Ở τ = 0,1%: mô hình 5 dải bỏ sót 21/194 = 10,8%, phun nhầm 0/22, DEFER 3,2%; RGB bỏ sót 0, phun nhầm 2/22, DEFER 28,7%. Nguyên nhân có thể là val và test ở hai khu ruộng khác nhau, cộng với việc val đã dùng để chọn epoch (chưa kiểm). Chưa quyết có đưa vào bài không.
   - **Chép chữ 09/12 vào file Procedia (người dùng yêu cầu 15/12; thầy yêu cầu bài tối đa 10 trang với template này, chưa rõ có tính tài liệu tham khảo không, tạm tính là có như bản LNCS).**
     - Thư mục `data/bai_bao_procedia/` (không commit) là zip của trợ lý giải nén, chỉ thay `PROCS-ICCSCI 2024.tex`. Tóm tắt, từ khóa và thân bài lấy từ `data/bai_bao_lncs/main.tex` (đã kiểm: chỉ khác 9 chỗ trợ lý chọn, gồm `[!htbp]` ở 4 bảng và 3 hình, Hình 1 và 2 rộng 0,8 khổ). Phần còn lại giữ nguyên từng byte: tiêu đề, tác giả, "Declaration of AI Use", phần đầu file.
     - `sh data/bai_bao_procedia/bien_dich.sh` biên dịch ra `bai_bao.pdf` (đặt tên job để không ghi đè `PROCS-ICCSCI 2024.pdf`, là file mẫu của template), báo số trang, độ đầy trang cuối, trang của từng mục, rồi đóng gói `bai_bao_procedia_overleaf.zip` (21 file như zip của trợ lý, chỉ khác file .tex). Muốn sửa bài thì sửa file .tex này rồi chạy lại script.
     - Số trang (đo 15/12):
       - định dạng của trợ lý (Latin Modern, chữ 9,5 pt, khoảng dòng 9,95 pt): **10 trang**, trang cuối đầy 0,64;
       - định dạng của template (Times 10 pt, khoảng dòng 12 pt, đo giống hệt file mẫu): 11 trang, trang cuối 0,86;
       - template và 3 hình rộng 12,2 cm như bản LNCS (trợ lý để 13,1 và 16,4 cm): 11 trang, trang cuối 0,69. Phải bớt thêm khoảng 0,7 trang chữ (khoảng 35 dòng, 18 từ một dòng).
     - Comment của trợ lý trong file ghi "Layout-only optimization approved by the author: 9.5pt body text". Chờ người dùng chọn: giữ định dạng của trợ lý, hay theo template rồi cắt.
   - **Thêm các ý quan trọng của góp ý rò rỉ vào bản Procedia (16/12, người dùng: "phần nào quan trọng thì thêm vào").** Chỉ sửa `data/bai_bao_procedia/PROCS-ICCSCI 2024.tex`; bản LNCS `main.tex` không đổi. Bản trước khi sửa: `data/bai_bao_procedia/sao_luu/PROCS-ICCSCI 2024_truoc_ro_ri_1612.tex` (và `.pdf`); `bien_dich.sh` bỏ thư mục `sao_luu/` khỏi zip.
     - Mục 3.2, đoạn "Cross-calibration by location" (ý 2a): mỗi phần dùng một lần để hiệu chỉnh, một lần để đánh giá, không bao giờ cho cùng một ô, nên mỗi chiều là một lần hiệu chỉnh split thông thường.
     - Cuối mục 4.4: hiệu chỉnh một lần trên 216 ô val của cùng ba đợt bay (khu ruộng khác), áp lên ô test: vượt giới hạn 48/105 trường hợp (bỏ sót trên 10% ở 45, cao nhất 18,1%; phun nhầm trên 10% ở 7, cao nhất 21,2%; câu trong bài sửa 19/12/2026), chỉ 2 trường hợp chuyển hơn 30% số ô. Số tính lại ngày 16/12 bằng script ở thư mục tạm (`model_dirs`, `KEY`, `above_limit` của `scripts/make_paper_figures.py` với `calibration = 'val (also used for model selection)'`), khớp lần tính 15/12; với hiệu chỉnh của bài ra lại 16, ngưỡng cố định 60.
     - Mục 4.7, Limitations (ý 3b): bàn cờ trên WeedMap đặt ô hiệu chỉnh cạnh ô đánh giá, có thể giống nhau hơn so với ô của một ruộng mới.
     - Mục 4.7, "Choices made after test results" (ý 2b): hai cách dự phòng của mục 4.4 cũng thêm sau khi có kết quả test và không dùng ở chỗ nào khác.
     - Tóm tắt và Kết luận: thêm con số 48/105 khi hiệu chỉnh trên khu ruộng val; công việc tiếp theo thêm "field areas".
     - Không sửa: ý 1 và khuyến nghị 1 (mục 3.1 đã ghi điểm s là "the predicted weed cover", có trích Huang 2018); ý 3a (đã có trong Limitations); không chạy phép chia khối liền trên WeedMap.
     - Kết quả: 10 trang, trang cuối đầy 0,80 (định dạng của trợ lý), không lỗi, không trích dẫn thiếu.
   - **Thêm ngày 16/12 (người dùng duyệt):**
     - Mục "Declaration of AI Use" theo ý người dùng: ChatGPT kiểm tra ngữ pháp, Claude Code viết code và vẽ hình. Câu này chưa nêu việc Claude viết nháp và sửa chữ của bài; đã báo người dùng, người dùng quyết.
     - Khuyến nghị 1 vào mục 4.7: điểm s mới là độ phủ cỏ dự đoán của ô, đại lượng Huang 2018 so với ngưỡng.
     - Khuyến nghị 2 trên WeedMap, phân tích làm sau: `scripts/weedmap_halves.py` hiệu chỉnh một lần trên một nửa liền của 003 (cột ô ảnh 0–5 và 6–11, cách chia chốt trước khi chạy), đánh giá trên nửa kia, cả hai chiều; kết quả ở `results/weedmap/dlv3p_msi_e100_seed0/halves_one_way.csv`. Script tự kiểm: cách chia bàn cờ ra lại đúng `decision_metrics.csv`. Ở τ = 0,1% hai ngưỡng vẫn là 0, nên quyết định giống hệt kết quả trong bài (ba mức: phun nhầm 3,9% và 8,1%, chưa chắc 63,4% và 62,3%; ngưỡng cố định bỏ sót 20,0% cả hai chiều). Qua 7 mức τ, ba mức vượt 10% ở 0 và 3 mức (phun nhầm 11,6% ở τ = 0,5%, 11,8% ở τ = 1%, bỏ sót 10,7% ở τ = 2%), ngưỡng cố định ở 7 và 7. Bài ghi kết quả này ở mục Limitations.
     - Kết quả: vẫn 10 trang, trang cuối đầy 0,89.
     - **Overleaf (project "Huy--conf-procedia"):** thầy sửa trực tiếp hai lần tối 15/12, sau đó sáng 16/12 người dùng dán bản trên máy đè lên. Bản tải về `Huy--conf-procedia (Version 57).zip` (thư mục gốc, không commit) chỉ khác zip gốc của trợ lý ở file `.tex`, đúng 2 chỗ của thầy: Hình 3 rộng 0,8 khổ (đã đưa vào file trên máy, vẫn 10 trang, trang cuối 0,80) và đoạn "Declaration of AI Use" của thầy (không đưa vào: người dùng đã xem đoạn này rồi chọn câu riêng). Bản trước khi gộp: `sao_luu/PROCS-ICCSCI 2024_truoc_gop_overleaf_1612.tex`. Trước khi dán đè lên Overleaf lần sau, xem History xem có ai sửa không (bản miễn phí chỉ giữ lịch sử 24 giờ).
   - **Sửa câu về SEDC (18/12/2026, người dùng duyệt), sau khi đối chiếu bản Vermeire 2022.**
     - File `data/bai_bao/nguon/oapdf_vermeire2022explainable.pdf` trước đây thật ra là bản thảo arXiv 2004.07511v1 (16/4/2020), nên các lượt kiểm trước đối chiếu câu về Vermeire với bản thảo. Người dùng đã tải bản 2022 từ Springer (*Pattern Anal. Appl.* 25:315–335). Bản này nay mang tên file cũ, và `pdf_vermeire2022explainable.txt` được trích lại từ nó. Cặp file bản thảo đổi tên thành `oapdf_vermeire2020_ban_thao_arxiv.pdf` và `.txt`, không xóa.
     - Câu "SEDC finds a small set of image segments whose removal changes the predicted class": đúng với bản 2022 (tr. 319: "an irreducible set of segments that leads to another classification after removal").
     - Câu "Like SEDC, our explanations remove regions and let the model check the result" chỉ đúng một phần:
       - SEDC cho mô hình chấm từng tổ hợp vùng ngay trong lúc tìm theo kiểu tốt nhất trước (tr. 319), nên lời giải thích luôn làm đổi lớp và không có bước kiểm tra lại. Bài này ước lượng từ điểm ảnh cỏ, rồi mới cho mô hình chấm lại.
       - Vùng và cách xóa cũng khác (tr. 323): SEDC dùng siêu điểm ảnh quick shift và làm mờ; bài này dùng ô 20 × 20 điểm ảnh và thay bằng đất trống.
       - Câu mới: "As in SEDC, the model's own decision on the edited image is the criterion, but SEDC queries the model while searching, whereas we estimate removals from predicted weed pixels, then let the model rescore the three-level decision." Câu đề xuất ban đầu dài hơn một dòng, đẩy đầu mục 3.2 sang trang 4 và làm trang 3 giãn ra, nên đã rút gọn.
     - Chỉ sửa `data/bai_bao_procedia/PROCS-ICCSCI 2024.tex`. Bản trước khi sửa: `data/bai_bao_procedia/sao_luu/PROCS-ICCSCI 2024_truoc_sua_sedc_1812.tex`. Bản LNCS `main.tex` (dòng 157–160) còn câu cũ; không sửa vì bản đó đã dừng.
     - Kết quả: vẫn 10 trang, trang cuối đầy 0,80; mọi mục, bảng và hình ở đúng trang như trước khi sửa; không lỗi. Zip cho Overleaf đã được đóng gói lại; nếu đang sửa trên Overleaf thì phải cập nhật câu này ở đó.

12. **Sửa bài theo phản biện của FTNCT-09 (22/12/2026).** Bài 1071 (bản Procedia) được nhận, yêu cầu sửa nhỏ. Hội thảo diễn ra 18–20/02/2027, bắt buộc trình bày. Hạn nộp bản cuối, file trả lời phản biện và đăng ký (tác giả nước ngoài) là **30/12/2026**. Ý kiến phản biện người dùng dán vào phiên ngày 22/12: phản biện #1 đề nghị trích 1–2 bài FTNCT ở Procedia CS tập 282; #2 không có nhận xét; #3 có 7 ý, #4 có 6 ý. **Nguyên văn thư báo, ý kiến phản biện, cách xử lý dự kiến cho từng ý và thứ tự việc tiếp theo nằm ở `data/bai_bao_procedia/phan_bien_ftnct09.md`** (không commit, vì repo công khai). Phiên mới đọc file đó trước.
   - **Cập nhật 24/12:** người dùng rà bản 10 trang theo từng mục: dịch, đối chiếu trích dẫn với toàn văn, kiểm hình, bảng và công thức. Đã xong mục 1–3 và đã sửa một số chỗ (bỏ đóng góp 4, viết lại câu về Babu, thêm Samek 2017 làm [20], đổi ký hiệu ngưỡng thành λ_1 và λ_0, sửa Bảng 1). Sau đó rà và sửa xong mục 4–5, Declaration, References, rồi biên dịch một lần: ra 11 trang (3 dòng tài liệu tham khảo tràn sang); người dùng chọn bỏ câu về việc bỏ ra một đợt bay ở đoạn Limitations (chuyển sang file trả lời ý #3.4), bài còn 10 trang, trang cuối đầy 0,95, không lỗi. Chi tiết ở mục 7.6, việc tiếp theo ở mục 7.7 của file ghi chú phản biện.
   - **Người dùng quyết (22/12):** nộp cả PDF và DOCX; cắt về 10 trang theo đúng định dạng của template (không dùng định dạng nén 9,5 pt của trợ lý); chạy trên Colab hai phân tích mà phản biện #4 đề nghị, vì thời gian GPU ngắn.
   - **Thiết lập của hai phân tích mới, khóa ngày 22/12 trước khi viết code và trước mọi kết quả.** Không chỉnh theo kết quả; bài ghi rõ đây là phân tích thêm khi sửa bài. Kết quả chính đã báo cáo (WeedMap 100 epoch, xóa vùng bằng phổ đất trống) giữ nguyên.
     - **(a) WeedMap có tập val (phản biện #4, ý 2), module mới `src/weeds/weedmap_val.py`; không sửa `weedmap_train.py`.**
       - Giữ mọi thiết lập của lần chạy 100 epoch: mô hình, batch 8, Adam lr 0,001 không đổi, seed 0, tăng cường dữ liệu, fp16, 100 epoch.
       - Chỉ khác ở dữ liệu: huấn luyện trên 000, 001, 002 (373 ô ảnh); tập val là 004 (82 ô ảnh). 004 được chọn vì là ảnh ghép huấn luyện nhỏ nhất (giữ lại 82% số ô ảnh huấn luyện), không dựa trên kết quả nào.
       - Sau mỗi epoch tính mIoU trên các điểm ảnh hợp lệ của 004, không tăng cường dữ liệu. Mô hình được chọn là epoch có mIoU val cao nhất; bằng nhau thì lấy epoch sớm nhất.
       - Sau khi huấn luyện xong, đánh giá một lần trên 003 hai mô hình: mô hình được chọn (kết quả chính của phân tích) và mô hình epoch cuối của chính lần chạy này (để tách ảnh hưởng của việc bớt 004 khỏi tập huấn luyện).
       - Tầng quyết định chạy trên máy bằng `weedmap_decision.py`, không đổi thiết lập.
       - Báo cáo: epoch được chọn, đường mIoU val theo epoch, mIoU trên 003, các cột của Bảng 3 ở τ = 0,1%, và số mức τ (trong 7 mức) có tỉ lệ vượt 10%, đặt cạnh lần chạy 100 epoch.
     - **(b) Cách xóa vùng ít làm hỏng ảnh hơn (phản biện #4, ý 5): thêm một tùy chọn vào `explain.py` và `counterfactual_check.py`.** Mặc định vẫn là phổ đất trống, nên kết quả cũ không đổi.
       - Cách thay: mỗi vùng 20 × 20 điểm ảnh bị xóa nhận nguyên nội dung 5 dải của vùng gần nhất trong cùng ô ảnh mà mô hình (chạy trên ô ảnh chưa sửa) không xếp điểm ảnh nào vào lớp ngô hay cỏ. "Gần nhất" tính theo khoảng cách Euclid giữa hai vị trí trên lưới vùng; bằng nhau thì lấy vùng đứng trước theo thứ tự hàng. Vùng vốn toàn đất thì nhận lại chính nó.
       - Ô ảnh không có vùng toàn đất nào thì dùng phổ đất trống, và ghi lại số ô ảnh như vậy.
       - Đường cơ sở của IG và phép bỏ từng dải vẫn dùng phổ đất trống.
       - Mọi thứ khác giữ như lần chạy đã báo cáo: mô hình `dlv3p_msi_3`; `decisions.csv`, ngưỡng và phổ đất của `results/weeds_xai`; vùng 20 × 20; 5 mức số vùng xóa; seed 0; 10 lần ngẫu nhiên.
       - Chạy lại phép thử độ trung thực và phép kiểm chứng phản thực với cách thay này, vào thư mục Drive mới.
       - Báo cáo cạnh kết quả cũ: các cột của Bảng 4 ở cả 5 mức; k đã kiểm chứng (trung vị, tứ phân vị, số ô mong manh k = 1, số ô ước lượng nhanh đúng k và lệch không quá 1 vùng, số ô CHƯA CHẮC thành KHÔNG PHUN khi xóa 1 vùng, số ô PHUN không bao giờ thành KHÔNG PHUN).
       - Tiêu chí, đặt trước: kết luận của mục 4.6 coi là giữ nguyên nếu ở cả 5 mức, mức giảm trung bình của s xếp đúng thứ tự: vùng nhiều cỏ dự đoán nhất ≥ IG > Grad-CAM > ngẫu nhiên trong ô.
   - **Thời gian GPU ước tính:**
     - (a): khoảng 1 giờ. Lần trước 100 epoch mất 48 phút; lần này ít ô ảnh huấn luyện hơn nhưng thêm đánh giá val sau mỗi epoch.
     - (b): khoảng 30 phút cho phép thử độ trung thực (12.965 ảnh xóa vùng cộng IG của 216 ô) và khoảng 4 phút cho phép kiểm chứng phản thực (lần trước 3,6 phút).
   - **Trạng thái (22/12, tối):**
     - (a) đã commit `b1eb669` (thiết lập cùng code). Notebook `notebooks/colab_weedmap_val.ipynb` cho kết quả `ket_qua_weedmap_val.zip`, giải nén vào `results/weedmap/dlv3p_msi_val004_seed0/` (thư mục `last/` là mô hình epoch cuối). Sau đó chạy `python -m src.weeds.weedmap_decision --run <thư mục>` cho cả hai thư mục.
     - (b) đã viết: tùy chọn `--fill nearest_soil_patch` (`explain.soil_patch_fill`, `removal_fill`; `occlude` nhận cả ảnh thay thế). Notebook `notebooks/colab_weeds_fill.ipynb` chạy cả hai phép trong một phiên, với quyết định và phổ đất nhúng từ `results/weeds_xai`; kết quả `ket_qua_weeds_fill_tau0.001_argmax.zip`, giải nén vào `results/weeds_xai_soilpatch/` và `results/weeds_cfcheck_soilpatch/`. Test nhanh và test chậm (`WEEDS_SLOW_TESTS=1`) đều đạt. Các notebook cũ chỉ đổi dòng mã nguồn nhúng.
     - **Kiểm độc lập (22/12, người dùng chưa tin code đúng).** Script nằm ở thư mục tạm, không đưa vào repo.
       - Với phổ đất trống, code mới cho kết quả giống từng bit code của commit `b1eb669`: `explain_tile` và `verify_tile` trên mô hình nhỏ, và `verify_tile` trên ô CHƯA CHẮC thật (ô 1 của 2023-05-30_0039, mô hình tác giả chạy CPU; k = 2 như kết quả đã báo cáo).
       - Trên ô ảnh đó, `soil_patch_fill` trùng từng điểm ảnh với một cách cài đặt viết lại bằng vòng lặp. 836/900 vùng là toàn đất. Vùng nguồn cách vùng bị xóa tối đa 1,4 vùng.
       - Test mới `test_training_is_the_frozen_protocol_plus_a_validation`: với cùng tập huấn luyện, `weedmap_val.train` cho trọng số giống từng bit `weedmap_train.train`.
       - 4 bản code cố ý làm hỏng đều bị test bắt: hòa lấy vùng cuối, coi ngô là đất, không dùng cách thay mới, bước val rút số ngẫu nhiên.
       - Chưa kiểm trên máy: chạy trên GPU với fp16, và `weedmap_val` trên dữ liệu WeedMap thật (dữ liệu chỉ có trên Drive). Bước chạy thử của notebook sẽ kiểm phần này trước khi huấn luyện.
   - **Cập nhật cuối ngày 22/12 (phiên hết context; chi tiết và số liệu ở mục 5, 6 của `data/bai_bao_procedia/phan_bien_ftnct09.md`):**
     - Đã nhận, giải nén và kiểm hai gói Colab: `results/weedmap/dlv3p_msi_val004_seed0/` (cùng `last/`, đã chạy `weedmap_decision.py`), `results/weeds_xai_soilpatch/`, `results/weeds_cfcheck_soilpatch/`. Chưa commit.
     - (a) Kết luận về WeedMap không đổi. Mô hình chọn theo val (epoch thứ 41) có mIoU 75,78% trên 003; quy tắc ba mức vượt 10% ở 1/7 mức τ (bỏ sót 10,4% ở τ = 2%), ngưỡng cố định ở 7/7.
     - (b) **Tiêu chí đã khóa không đạt ở 2/5 mức, nhưng trên kết quả gốc cũng không đạt ở đúng 2 mức đó**: tiêu chí đòi Grad-CAM hơn xóa ngẫu nhiên trong ô, trái với chính kết luận của mục 4.6. Các kết luận thật của mục 4.6 vẫn giữ. Không sửa tiêu chí; báo đúng như vậy.
     - Đã tính, chưa đưa vào bài: kết quả theo đợt bay và hòa vốn chi phí (script ở `data/bai_bao_procedia/phan_tich_22_12/`). Đã chọn 2 bài FTNCT08 sau khi đọc toàn văn. Template Word FTNCT-09 (thân bài Times New Roman 10 pt, khoảng dòng cố định 12 pt) ở `data/bai_bao_procedia/ftnct09/`.
     - Chờ người dùng: kế hoạch dọn `data/bai_bao/`, `data/bai_bao_lncs/` (giữ `nguon/` và các file còn dùng, xem mục 6 file ghi chú) và hai câu trích. Chưa sửa gì trong file `.tex`.
   - **Cập nhật 22/12 khuya và 23/12 (chi tiết ở mục 7 của `data/bai_bao_procedia/phan_bien_ftnct09.md`):**
     - Người dùng duyệt dọn thư mục: đã xóa `data/bai_bao/` và `data/bai_bao_lncs/`, những thứ còn dùng đã chuyển sang `data/bai_bao_procedia/` (CLAUDE.md, mục "Bài LNCS"). Người dùng cũng duyệt hai câu trích FTNCT08 (Bopche, Babu).
     - Script theo đợt bay và hòa vốn đã chuyển thành module có test: `src/weeds/per_flight.py` → `results/weeds_per_flight/`, `src/weeds/patch_labels.py` → `results/weeds_patch_labels/` (cách chạy ở CLAUDE.md). Script cũ ở `data/bai_bao_procedia/phan_tich_22_12/` không dùng nữa.
     - **`PROCS-ICCSCI 2024.tex` đã sửa theo từng ý phản biện (người dùng duyệt 22/12) và cắt về 10 trang theo đúng định dạng template** (Times 10 pt, khoảng dòng 12 pt; đã bỏ khối nén định dạng của trợ lý; đầu trang và dòng bản quyền theo template Word FTNCT09). Kết quả `bien_dich.sh`: 10 trang, trang cuối đầy 0,92, không lỗi, 27 tài liệu tham khảo đúng thứ tự trích.
       - Đã bỏ 4 hình và bảng (bảng so sánh công trình liên quan, hình độ nhạy theo τ, hình ví dụ phản thực, bảng độ trung thực; số của bảng độ trung thực chép vào chữ) và một số kết quả phụ. Danh sách đầy đủ ở mục 7.1 file ghi chú. Bản 10 trang có Hình 1, Bảng 1 (dữ liệu), Bảng 2 (theo đợt bay), Bảng 3 (bảng chính).
       - Một agent kiểm bản nháp cắt: không số nào mới hay bị đổi, nhưng các chỗ cắt làm sai hoặc làm yếu một số câu (ví dụ "no cell can be SPRAY" ở τ ≤ 0,06%). Tất cả đã sửa trước khi áp vào bài (mục 7.3).
       - Người dùng quyết khai báo AI: ghi thêm việc agent của Claude Code review bài, không ghi việc viết nháp. Câu hiện tại: "…Claude Code (Anthropic) to write the code, prepare the figures and, with its agents, review the manuscript…".
       - Đã sửa thêm hai lỗi có từ trước: đóng góp 2 ("in fewer cases" nay chỉ áp cho bốn quy tắc kia, vì Weed in set được đánh giá ở mọi trường hợp); đoạn chi phí chuyển ô có thêm "(added during revision)". Kết quả WeedMap nào thêm khi sửa bài cũng đã được đánh dấu.
       - Sao lưu ở `data/bai_bao_procedia/sao_luu/`: bản trước khi sửa theo phản biện (`_truoc_sua_phan_bien_2212`) và bản trước khi cắt (`_truoc_cat_trang_2312`). Theo lựa chọn của người dùng, giữ cả hai tới khi viết xong file trả lời phản biện, rồi mới xóa bản cũ.
     - Mục 7.4 file ghi chú ghi mỗi ý phản biện nằm ở mục và trang nào của bản 10 trang, dùng cho file trả lời. File trả lời phải ghi thẳng rằng tiêu chí của phân tích (b) đặt sai so với kết luận của mục 4.6.
   - **Việc tiếp theo (theo thứ tự; chi tiết từng ý phản biện ở `data/bai_bao_procedia/phan_bien_ftnct09.md`):**
     1. (Xong 22/12.) Người dùng chạy xong `colab_weedmap_val.ipynb`, rồi chạy `colab_weeds_fill.ipynb` (Colab miễn phí chỉ chạy một phiên GPU một lúc), và tải hai zip về thư mục gốc repo.
     2. (Xong 22/12.) Giải nén theo đường dẫn ở trên; với WeedMap chạy `weedmap_decision.py` trên cả `dlv3p_msi_val004_seed0/` và `last/`. Đọc kết quả theo đúng tiêu chí đã khóa ở trên, báo cả khi kết luận đổi.
     3. (Xong 22/12.) Các phép tính cục bộ phản biện cần: kết quả từng đợt bay, điểm hòa vốn chi phí, số ô ảnh của mỗi phần hiệu chỉnh, vùng bị xóa có nhãn cỏ hay không.
     4. (Xong 22/12.) Tài liệu: 1–2 bài FTNCT ở Procedia Computer Science tập 282 (phản biện #1), các bài 2026, giai đoạn sinh trưởng và loài cỏ.
     5. Sửa bản LaTeX và cắt về 10 trang: xong 23/12. File trả lời phản biện và bản DOCX, PDF: xong 25/12 (mục 7.7 của file ghi chú phản biện). Yêu cầu của bước này: bản DOCX từ template Word của hội thảo (`data/bai_bao_procedia/ftnct09/PROCS_FTNCT09_Template.docx`; phương trình gõ bằng Equation Editor, tài liệu tham khảo kiểu 3a), bản PDF, và file trả lời phản biện (trả lời từng ý, ghi trang, mục, đoạn đã sửa). Hạn 30/12/2026. Lỗi dấu câu "(Huy Hong Nguyen)., " ở chú thích email của bản LaTeX sẽ hết ở bản Word.

**Lưu ý kỹ thuật (16/11):**
- **Nhãn "cần phun":** mọi chỗ xác định ô có cần phun không phải dùng `decision.needs_spray(w, tau)`. Ở τ = 0 ("có cỏ là phun") nó là `w > 0`; viết `w >= tau` thì ô nào cũng thành cần phun.
- **Hòa giữa điểm và ngưỡng:** điểm và ngưỡng là tỉ lệ điểm ảnh nên có thể bằng nhau đúng. Mọi phép so điểm với ngưỡng phải đi qua `decision.decide_conformal` hoặc `decide_threshold`, vì hai hàm này dùng `decision.TIE` (mục 3.7).
- **Sai số chữ số cuối trên GPU:** torch chia bằng cách nhân với 1/cell², nên điểm s tính trên Colab có thể lệch số tính bằng numpy 1 đơn vị ở chữ số cuối. Muốn so "giống hệt" giữa hai nguồn thì so số điểm ảnh, không so số thực.
- **Hai lần chạy mô hình lệch nhau:** chạy mô hình theo lô 1 ảnh và lô 2 ảnh trên GPU có thể lệch 1–2 điểm ảnh cỏ trong một ô (16/216 ô). Vì vậy `check_example` cho phép lệch 2 điểm ảnh.
- **Báo cáo cũ:** không sinh lại `data/weedsgalore/BAO_CAO_TIEN_DO_co_hinh.md` (bản 11/11 có hình cũ). `scripts/embed_report_images.py` mặc định dùng bản 16/11.
- **Bản sao lưu (không commit):**
  - kết quả điểm cũ ở τ = 0,1% (xai, counterfactual, cfcheck): `data/ket_qua_cu/tau0.001_diem_cu/`;
  - kết quả ở τ = 1%: `data/ket_qua_cu/tau1/`;
  - hình của báo cáo 11/11: `data/weedsgalore/hinh_bao_cao_11_11/`.
- **Tên zip:** zip kết quả XAI và cfcheck mới mang tên lần chạy (`ket_qua_weeds_xai_tau0.001_argmax.zip`, `ket_qua_weeds_cfcheck_tau0.001_argmax.zip`), để không lẫn với zip cũ còn trên Drive.

13. **Nhóm B của đề án: phần mềm và năm phân tích đã hứa trong đề cương (26/12/2026).** Danh sách gốc ở mục 4.1 của `data/luan_van/BAN_GIAO_DE_AN.md`.
   - **Thiết lập các phân tích, khóa ngày 26/12/2026 trước khi viết mã và trước khi chạy** (đã biết từ trước: kết quả ở mức sai 10% với cách chia chính, 35 cách chia trên tập kiểm định, và số mảnh phải xóa trong `results/weeds_cfcheck*`). Không chỉnh theo kết quả.
     - **Chung:** ô 0,5 m, gộp ba đợt bay trước ngày phun, bảy mức τ của `analyze.TAUS`, điểm s hiện tại, các hàm có sẵn của `decision.py`. Mô hình: năm mô hình WeedsGalore có bản đồ xác suất trên máy (`score_check.MODELS`; mô hình chính `dlv3p_msi_3`) và hai mô hình WeedMap (`dlv3p_msi_e100_seed0`, `dlv3p_msi_val004_seed0`). "Vượt giới hạn" nghĩa là một trong hai tỉ lệ sai lớn hơn mức sai đang xét (quá `decision.TIE`).
     - **(1) Mức sai:** α = β = 5%, 10%, 15%, quy tắc ba mức, kèm ngưỡng cố định để so. WeedsGalore: hiệu chỉnh chéo theo vị trí (cách b) và hiệu chỉnh một lần trên tập kiểm định (cách a). WeedMap: bàn cờ và hai nửa liền nhau. Lớp có ít hơn 19 ô hiệu chỉnh ở mức 5% (9 ô ở 10%, 6 ô ở 15%) thì ngưỡng là −∞ hoặc +∞, báo cáo đúng như vậy.
     - **(2) Cách chia vị trí:** đủ 35 cách chia 8 vị trí của tập kiểm tra thành hai phần 4 vị trí, mỗi cách hiệu chỉnh chéo hai chiều, mức sai 10%. Báo cáo ở thiết lập chính: khoảng và trung vị của số ô bỏ sót, phun nhầm, CHƯA CHẮC, số cách vượt giới hạn, và vị trí của cách chia đã báo cáo trong 35 cách.
     - **(3) Điểm s + wH:** H là entropy trung bình của ô (`uncertainty.pixel_entropy`) chia ln 3. Lưới w: 0; 0,0001; 0,0002; 0,0005; ... (bước 1–2–5) ...; 0,5; 1. Chọn w với mô hình chính trên tập kiểm định, hiệu chỉnh chéo theo vị trí của tập kiểm định, τ = 0,1%, mức sai 10%: trong các w có cả hai tỉ lệ sai ≤ 10%, lấy w cho ít ô CHƯA CHẮC nhất, bằng nhau thì lấy w nhỏ hơn. Không w nào đạt thì w = 0 (giữ s) và báo cáo như vậy. Một giá trị w đó dùng cho mọi mô hình, mọi τ, cả hai bộ dữ liệu; đánh giá theo cách (b) trên WeedsGalore và bàn cờ trên WeedMap, không dùng cách (a). s vẫn là điểm chính dù kết quả thế nào.
     - **(4) Biên giả (cần GPU, notebook Colab):** mô hình chính, 216 ô của tập kiểm định và 216 ô của tập kiểm tra. Trong mỗi ô, xóa ngẫu nhiên 1, 4, 9 và 22 mảnh trong số các mảnh 5 cm không có điểm ảnh cỏ dự đoán (1, và ba tứ phân vị của số mảnh phải xóa đã kiểm chứng để ô hết PHUN), mỗi cỡ 5 lần, và xóa mọi mảnh như vậy cùng lúc một lần; ô không đủ mảnh thì bỏ cỡ đó. Hai cách xóa dùng cùng các mảnh. Chỉ số chính: phần tăng của s, max(0, s sau − s trước), trung bình theo các lần xóa, rồi theo cỡ, rồi theo ô (không tính lần xóa mọi mảnh, báo cáo riêng). Hệ thống dùng cách xóa có chỉ số này nhỏ hơn trên tập kiểm định; bằng nhau thì giữ phổ đất trống đang dùng. Tỉ lệ ô có cùng số mảnh phải xóa ở hai cách tính trên máy từ `results/weeds_cfcheck` và `results/weeds_cfcheck_soilpatch`.
     - **(5) Số ô phải xem trên 1 ha:** tỉ lệ ô CHƯA CHẮC × 40.000 ô, ghi kèm mọi kết quả trên. Đây là phép quy đổi, vì các ô ảnh không được lấy mẫu để đại diện cho 1 ha.
   - **Phần mềm (xong 26/12/2026).** `demo/store.py`: SQLite tám bảng như Hình 3.5 của đề án, ở `data/he_thong/he_thong.db` (không commit; đổi chỗ bằng biến `WEEDS_SYSTEM_DIR`); quyết định của hệ thống không bị sửa, nhật ký chỉ ghi thêm. `demo/calibration.py`: tính lại hai ngưỡng và mIoU từ các ô ảnh có nhãn. Hai trang mới: "Kiểm tra và lập bản đồ phun" (`demo/views/review.py`) và "Mô hình và hai ngưỡng" (`demo/views/settings.py`). Trang "Xử lý cả đợt bay" lưu kết quả vào cơ sở dữ liệu, và mặc định chấm lại cả các ô PHUN có ước lượng k ≤ 2. Chưa có đăng nhập bằng mật khẩu. Test: `tests/test_demo_system.py` (mỗi ca sử dụng và mỗi ngoại lệ có ít nhất một ca).
   - **Thời gian khi chấm lại cả các ô PHUN k ≤ 2:** 1 ha mất khoảng 27 đến 34 giờ trên laptop, 38 đến 44 phút trên T4. Số này **suy từ** số ảnh phải chấm và thời gian đã đo cho mỗi ảnh, chưa đo trực tiếp; đề án và quy trình vận hành ghi rõ là ước tính.
   - **Kết quả (1), (2), (3), (5):** `src/weeds/sensitivity.py` (chạy cục bộ, khoảng 50 giây), ghi vào `results/weeds_sensitivity/`; test `tests/test_sensitivity.py` đối chiếu dòng mức 10% với các file kết quả đã có. Mô hình năm dải của tác giả, τ = 0,1%, trừ khi ghi khác:
     - (1) Mức sai 5 / 10 / 15%, hiệu chỉnh chéo: bỏ sót 7 / 14 / 13 trong 194 ô, CHƯA CHẮC 189 / 7 / 16 trong 216 ô. Mức 5% không dùng được ở ngưỡng này: hai phần chỉ có 13 và 9 ô không cần phun (cần 19), nên λ₀ = +∞ và cả năm mô hình chuyển 87,5–100% số ô. Mô hình RGB: CHƯA CHẮC 100 / 36,1 / 8,3%, ở mức 15% bỏ sót 14,4%. Trên 35 trường hợp (năm mô hình × bảy τ), ba mức vượt giới hạn ở 9 / 6 / 6 trường hợp, ngưỡng cố định ở 33 / 24 / 21, ba mức hiệu chỉnh trên tập kiểm định ở 21 / 18 / 11.
     - (1) WeedMap, bàn cờ: CHƯA CHẮC 65,5 / 62,8 / 30,5%, bỏ sót 0 / 0 / 8,1%; số mức τ vượt giới hạn 1 / 0 / 0 trong 7. Hai nửa liền nhau: 0 / 0 / 0 theo một chiều, 7 / 3 / 0 theo chiều kia. Mô hình thứ hai (004), bàn cờ: 0 / 1 / 0.
     - (2) 35 cách chia: bỏ sót 7–28 ô (trung vị 14, bằng cách đã báo cáo), phun nhầm không quá 1, CHƯA CHẮC 4–86 (trung vị 15; cách đã báo cáo 7); 6 cách vượt giới hạn. Cả 22 ô không cần phun nằm ở 4 trong 8 vị trí. Ở 17 cách, một phần có ít hơn 9 ô loại này nên λ₀ = +∞ và 67–86 ô CHƯA CHẮC; 6 cách vượt đều thuộc nhóm này. 18 cách còn lại (có cách đã báo cáo) không vượt. Cách đã báo cáo chỉ vừa đủ: một phần có đúng 9 ô.
     - (3) s + wH: theo quy tắc đã khóa, w = 0 (w từ 0 đến 0,005 cho cùng 28 ô CHƯA CHẮC trên tập kiểm định, w lớn hơn cho 29–46), nên điểm s giữ nguyên và không có kết quả riêng cho s + wH.
     - (5) Ở mức sai 10%, người kiểm tra xem khoảng 1.300 ô trên 1 ha (năm dải), 14.400 (RGB), 25.100 (WeedMap).
   - **Sửa thiết lập (4) ngày 26/12/2026, sau khi rà lại mã theo yêu cầu của người dùng và trước lần chạy đầu tiên trên Colab** (trước đó mới chạy thử 2 ô cắt nhỏ trên laptop để kiểm mã). Ở cách xóa "mảnh toàn đất gần nhất" của `explain.py`, một mảnh vốn toàn đất nhận chính nó, nên xóa nó không làm ảnh thay đổi. 91% (tập kiểm định) và 94% (tập kiểm tra) số mảnh không có cỏ dự đoán là toàn đất (đếm từ bản đồ xác suất đã lưu), nên với thiết lập cũ cách này gần như chắc chắn thắng dù có gây biên giả hay không; lời giải thích thật thì chỉ xóa mảnh có cỏ nên không gặp trường hợp này. **Thiết lập mới:** chỉ trong phép thử này, mảnh toàn đất nhận mảnh toàn đất gần nhất khác nó (`fake_edges.soil_fill`; ô ảnh có ít hơn 2 mảnh như vậy thì dùng phổ đất trống, và số ô ảnh đó được báo cáo). Phần còn lại giữ nguyên: các mảnh, các cỡ, chỉ số chính, quy tắc chọn trên tập kiểm định. Báo cáo thêm độ lệch của s giữa các bản giống nhau trong một lô (`max_copy_spread_cm2`). Khi viết vào đề án phải nêu chỗ khác này so với Mục 3.5.3.
   - **(4) Biên giả: có kết quả (Colab T4, 26/12/2026, 990 giây).** `src/weeds/fake_edges.py` (VERSION 2, đúng bản đã chạy, không sửa nữa), test `tests/test_fake_edges.py`, notebook `notebooks/colab_weeds_edges.ipynb`; kết quả ở `results/weeds_fake_edges/`.
     - **Theo quy tắc đã khóa, hệ thống dùng mảnh toàn đất gần nhất** (`chosen_on_val`): mức tăng trung bình của s trên tập kiểm định là 1,28 cm² so với 1,43 cm² của phổ đất trống; trên tập kiểm tra 0,88 so với 1,17 cm².
     - Không cách nào giữ được "s không tăng": khi xóa 22 mảnh không có cỏ dự đoán, s tăng trung bình 2,2–3,4 cm² (ngưỡng phun là 2,5 cm²). Chênh lệch giữa hai cách trên tập kiểm định nhỏ: mảnh đất gần nhất thấp hơn ở 132/216 ô, cao hơn ở 78 ô.
     - Kiểm tra kỹ thuật: không ô ảnh nào thiếu mảnh toàn đất, các bản giống nhau trong một lô cho cùng s, s ban đầu lệch bản đồ đã lưu tối đa 2 điểm ảnh.
     - **Phân tích thêm sau khi có kết quả** (`src/weeds/fake_edges_by_content.py`, chạy cục bộ vài giây, ghi `by_content.csv` và `margin.csv`): với 22 mảnh toàn đất, s tăng 0,69/1,04 cm² (kiểm định/kiểm tra) khi dùng phổ đất trống, 0,09/0,11 khi dùng mảnh đất gần nhất; khi có mảnh chứa lá ngô, 4,56/4,44 so với 4,36/3,85. Phần lớn mức tăng gắn với những lần xóa có đụng tới cây ngô.
   - **Demo đã đổi cách xóa (26/12/2026):** `REMOVAL` và `CHECK_RUN` ở đầu `demo/pipeline.py`; `removal_image` tạo ảnh thay thế, `model_check` nhận thêm bản đồ xác suất. Hai trang chạy hệ thống dùng mảnh đất gần nhất và số liệu của `results/weeds_cfcheck_soilpatch/`. Trang "Giải thích" trong nhóm kết quả vẫn dùng phổ đất trống (`results/weeds_cfcheck/`), đúng như báo cáo và bài báo, và trang ghi rõ chỗ khác này. `results/weeds_timing/` được đo khi demo còn dùng phổ đất trống; mỗi ô CHƯA CHẮC nay cần trung bình 3,0 ảnh thay vì 3,3.
   - **Đề án (82 trang):** thiết lập ở Mục 3.5.3, kết quả ở Mục 4.5.3 với Bảng 4.13 mới (bảng thời gian nay là Bảng 4.14).

## 1. Đề tài đang ở đâu

**Đề tài giáo sư giao:** *"Nghiên cứu mô hình hỗ trợ ra quyết định điều hành sản xuất theo thời gian thực tích hợp AI giải thích được (XAI-driven DSS) trong chuỗi chế biến nông sản."* Người làm việc với Claude là người nhận bàn giao dự án từ ngày 12/10/2026.

**Các hướng đã đi qua:**
1. **Lên men penicillin (IndPenSim):** đã bỏ. Code còn trong lịch sử git, từ commit `14a3857` trở về trước.
2. **Xoài, phổ NIR** (Anderson 2020, file CSV):
   - Bước 1 (tái hiện baseline PLS) và Bước 2 (tầng quyết định) đã chạy xong. Bước 3 (ANN, CNN trên Colab) đã viết code nhưng chưa chạy.
   - Ngày 18/10, thầy nhận xét dữ liệu chỉ có CSV thì "đề tài yếu"; luận văn cần dữ liệu **ảnh hoặc video**, tốt nhất là **UAV**. Phần NIR có thể dùng để **viết bài báo**.
   - **Ngày 05/11/2026 đã xóa toàn bộ phần xoài khỏi nhánh main.** Code, kết quả và đặc tả nằm ở tag git `xoai-nir` (commit `812cb14`), lấy lại bằng `git checkout xoai-nir`. File CSV và PDF của phần xoài cũng đã xóa khỏi máy; nếu cần, tải lại từ Mendeley Data (doi:10.17632/46htwnp833).
3. **Tìm dữ liệu UAV** (18–30/10). Các bộ đã loại:
   - lúa: quá nhiều người làm;
   - cam UAV đa phổ CampanetaOrangeFruit: 21 GB, nặng so với Colab miễn phí;
   - cà phê chụp bằng drone (Makerere): quả chín chỉ khoảng 1%, không có chuỗi thời gian;
   - CADI-AI (điều): bài gốc chỉ là workshop; bản Hugging Face bị trộn ảnh điện thoại, mất GPS, khoảng 10% ảnh test trùng với train;
   - ngô bệnh đốm lá lớn (NLB): 55 GB;
   - đậu tương MH-SoyaHealthVision: chỉ khoảng 28 video, nhãn lệch theo ngày quay.
4. **Hướng hiện tại: WeedsGalore.** Phân vùng cỏ dại trên ảnh UAV đa phổ, rồi **quyết định phun thuốc trừ cỏ theo ô lưới**.
   - **Chưa có xác nhận của thầy** về ba điểm: (a) cỏ dại có được tính là dịch hại không; (b) dữ liệu 1 ruộng, 1 mùa có đủ không; (c) có chấp nhận dữ liệu công bố ở hội nghị, hoặc bài báo dữ liệu kiểu *Data in Brief*, không.
   - Ngày 04–05/11, Claude đã soạn giúp người dùng các tin nhắn gửi thầy: phần trình bày đề tài, ba câu hỏi ở trên, và câu trả lời về input/output của dữ liệu (thầy hỏi). Claude cũng tạo gói ảnh xem trước của toàn bộ dữ liệu, vì thầy muốn xem ảnh trông như thế nào.
   - **Ngày 05/11, thầy góp ý về input/output:** "output không phải là model quyết định; output phải xác định: kết quả phân lớp / vùng...". Vì vậy output được trình bày thành hai kết quả:
     - output 1: kết quả phân vùng (segmentation) cho từng điểm ảnh;
     - output 2: kết quả phân lớp (classification) cho từng ô 0,5 m: phun / không phun / chưa chắc.
     Người dùng đã gửi thầy sơ đồ xử lý vẽ trên một ô ảnh test thật (`scripts/make_pipeline_figure.py`, ảnh lưu tại `data/weedsgalore/so_do_pipeline.png`) và bài báo gốc.
   - **Yêu cầu của thầy (05/11):** "chạy thử rồi đối sánh với bài báo có dataset đó, xem thế nào; nếu ổn thì viết rồi hẹn vô gặp mình họp chốt".
   - **Ngày 13/11** người dùng gửi thầy kết quả đối sánh, báo cáo PDF và video demo. Thầy trả lời: "triển khai lên Overleaf bài báo luôn", "làm tiếp cho phần này".
   - **Chỉ đạo của thầy (14/11, qua Zalo):**
     - viết **bài báo** khoảng 12–15 trang trên Overleaf để thầy nộp, vì thời gian phản biện rất lâu;
     - trong bài phải có thực nghiệm và **đối sánh kết quả với các nghiên cứu khác**;
     - đề án (luận văn) làm sau: người dùng chưa đăng ký đề cương. Thứ tự là bài báo → nộp → viết đề cương → phát triển dần thành đề án.

## 2. Dữ liệu WeedsGalore (đã kiểm tra trực tiếp)

- **Bài báo gốc:** Celikkan và cộng sự, WACV 2025 (IEEE/CVF).
- **Nơi lưu:** https://doidata.gfz.de/weedsgalore_e_celikkan_2024/
  - `weedsgalore-dataset.zip`: 336.989.804 byte, giấy phép CC BY 4.0. Bản trên máy: `data/weedsgalore/weedsgalore-dataset.zip`, đã bị gitignore.
  - Ảnh ghép toàn ruộng: 11,4 GB, là thứ duy nhất có tọa độ. Trong mỗi file TIFF, phần thông tin tọa độ nằm ở khoảng 1 GB tính từ đầu file.
- **Bối cảnh thu thập:**
  - Một ruộng ngô ở Potsdam (Đức), năm 2023.
  - Drone DJI P4 Multispectral bay ở độ cao 5 m, mỗi điểm ảnh 2,5 mm.
  - 4 đợt bay: 25/5, 30/5, 6/6, 15/6. **Ruộng được phun thuốc trừ cỏ ngày 12/6.**
- **Cấu trúc:**
  - 156 ô ảnh 600×600, mỗi ô tương đương 1,5 m × 1,5 m ngoài ruộng. Ba đợt đầu mỗi đợt có 48 ô, đợt 15/6 có 12 ô.
  - 5 dải phổ, kiểu số nguyên 16 bit, thứ tự R, G, B, NIR, RE. Giá trị điểm ảnh khoảng 5.000–65.000.
  - Mặt nạ phân vùng ngữ nghĩa (thư mục `semantics/`) có 6 lớp: nền, ngô, dền, cỏ lồng vực, cúc dại, cỏ khác. Bài toán 3 lớp gộp mọi loại cỏ thành một.
  - Ngoài ra có mặt nạ tách từng cây (`instances/`); đề tài chưa dùng.
  - Tập train/val/test là 104/26/26 ô ảnh, chia theo vị trí trên ruộng.
- **Ghép vị trí qua các ngày:** trong file chia tập val và test, mỗi khối các ô có ngày giảm dần là cùng một vị trí. Đã kiểm tra bằng mắt với tập test: có 8 vị trí. Tập train không ghép được theo cách này.
- **Độ phủ cỏ (trung vị theo ô ảnh):** 0,2% / 0,9% / 4,9% / 34% theo 4 đợt bay.
- **Ảnh xem trước:** `scripts/export_weeds_images.py` tạo ra `data/weedsgalore/anh_xem_truoc/`, gồm 4 ảnh tổng quan theo ngày, 156 ảnh chi tiết, README và LICENSE. Gói zip của thư mục này là `data/weedsgalore/anh_WeedsGalore_156_o_anh.zip` (76 MB).

## 3. Tính mới (đã đọc kỹ ba bài gần nhất; PDF nằm trong `data/tai_lieu/`)

PDF bài WACV 2025 tải ngày 05/11/2026 từ CVF Open Access: `data/tai_lieu/Celikkan_2025_WeedsGalore_WACV.pdf`. Đã đối chiếu: Bảng 3 ghi DeepLabv3+ ảnh 5 dải, 3 lớp, mIoU 82,90; phần cài đặt ghi batch 8, Adam lr 0,001.

- **Celikkan và cộng sự 2025 (bài gốc WeedsGalore):** độ bất định bằng MC dropout, đo ECE. Chỉ **gợi ý** hệ thống "không phun khi độ bất định cao", không xây dựng thành quy tắc quyết định.
- **Celikkan và cộng sự 2023 (ICCVW):** bản đồ độ bất định cho phân vùng cỏ và cây trồng. Không có quy tắc quyết định, không dùng conformal.
- **Melki và cộng sự 2025 (bản thảo arXiv):**
  - Dữ liệu riêng của công ty (EXXACT Robotics): 510.600 ảnh RGB 224 × 224 từ 21 trang trại; mỗi ảnh được giả định ứng với vùng phun của một béc. Bài không nói ảnh được chụp bằng thiết bị gì. (Sửa ngày 17/11: trước đây file này ghi "chụp từ máy phun mặt đất", là suy đoán, không có trong bài.)
  - Phân loại ảnh, conformal theo lớp, chỉ có quyết định **phun hoặc không phun**.
  - Không hiệu chỉnh lại khi gặp trang trại mới, không có trạng thái "chưa quyết", không có XAI.
  - Bài có định nghĩa sẵn các chỉ số "sprayed ratio", "spray reduction" và "spray surplus"; đề tài có thể dùng lại và trích dẫn.
- **Khoảng trống của đề tài:**
  - quyết định **phun / không phun / chưa quyết** cho từng ô lưới, dựa trên kết quả phân vùng ảnh UAV đa phổ công khai;
  - bảo đảm conformal theo từng lớp;
  - hiệu chỉnh lại khi sang đợt bay mới;
  - XAI có kiểm chứng độ trung thực, bằng phép che vùng có đối chứng ngẫu nhiên.
- **Ngưỡng phun:** đã tra cứu ngày 14/11, xem mục 3.2. Ngưỡng τ chính đổi từ 1% (minh họa) sang 0,1% ngày 14/11, xem mục 3.3.

### 3.1. Tra cứu tính mới của giải thích phản thực (14/11/2026)

Cách tra: công cụ tìm kiếm web, chủ yếu đọc tóm tắt. **Chưa tra Google Scholar / Scopus**, nên khi viết bài dùng "theo hiểu biết của chúng tôi".

**Đã có người làm, phải trích dẫn, không được nhận là mới:**
- **Xóa tập vùng ảnh nhỏ nhất đến khi kết quả đổi.** Câu "bỏ k vùng 5 cm thì ô hết PHUN" của đề tài thuộc họ này:
  - SEDC: Vermeire và cộng sự, *Pattern Analysis and Applications* 2022, doi:10.1007/s10044-021-01055-y, arXiv:2004.07511. Xóa một tập phân đoạn ảnh tối giản làm đổi lớp dự đoán (bỏ bớt phân đoạn nào thì lớp không đổi nữa; không bảo đảm số phân đoạn ít nhất; bản 2022, tr. 319);
  - Fong & Vedaldi, ICCV 2017 ("meaningful perturbation");
  - Dabkowski & Gal, NeurIPS 2017.
- **Phản thực cho tập dự đoán conformal:** Maalej, Sönströd & Johansson, COPA 2025, PMLR 266:405–424. Dữ liệu bảng, phân loại; tóm tắt không nói đến trạng thái từ chối / chưa quyết.
- **Phản thực cho quyết định từ chối (reject option):** Artelt, Brinkrolf, Visser & Hammer, IJCCI 2022 (bộ phân loại LVQ); Artelt, Visser & Hammer, ESANN 2022 (không phụ thuộc mô hình).
- **Phản thực cho mô hình phân vùng ảnh:** OCTET, Zemni và cộng sự, CVPR 2023 (ảnh xe tự lái).
- **Phản thực trong nông nghiệp:** Morales & Sheppard, IJCNN 2023 (đường cong đáp ứng phân bón, dữ liệu bảng).

**Chưa tìm thấy, có thể nêu là đóng góp:**
- phản thực cho **quyết định phun cỏ** từ ảnh UAV (các bài XAI về tìm cỏ hầu như chỉ dùng Grad-CAM);
- tổ hợp: quyết định 3 mức có bảo đảm conformal + phản thực ở mức quyết định với phép xóa có nghĩa ngoài ruộng (thay cỏ bằng đất) + ước lượng nhanh từ bản đồ xác suất, có mô hình kiểm chứng + chỉ chỗ cần ra xem cho ô CHƯA CHẮC.

**Cách viết đề nghị:** "áp dụng giải thích phản thực dạng xóa vùng (như SEDC) cho quyết định phun 3 mức có bảo đảm conformal…", không viết "đề xuất phương pháp phản thực mới".

### 3.2. Tra cứu ngưỡng phun và kích thước ô (14/11/2026)

| Bài | Đã đọc | Cây | Ngưỡng phun | Ô / vùng phun |
|---|---|---|---|---|
| Allmendinger, Spaeth, Saile, Peteinatos & Gerhards, *Plants* 13(15):2164, 2024, doi:10.3390/plants13152164 | toàn văn (PMC11314123) | ngô | **0** (thấy cỏ là phun): "Due to the low competitive ability of maize to suppress weeds [2], a zero weed threshold was used" | béc cách 0,5 m, vùng phun nhỏ nhất 1 m × 1 m (0,5 m trước và sau mỗi cây cỏ). Ảnh 1,4 mm/điểm ảnh. Phun sớm tiết kiệm 47% thuốc, năng suất không giảm có ý nghĩa |
| Sapkota, Stenger, Ostlie & Flores, *Sci Rep* 13:6548, 2023 | bản arXiv v1 (2301.07519) | ngô | ô có ít nhất 1 cây cỏ thì phun | ô 1,67 × 10 ft, vệt phun mỗi béc 0,5 m; tiết kiệm 26% diện tích |
| Longchamps, Panneton, Simard & Leroux, *Weed Science* 62(1):177–185, 2014 | toàn văn (21/11/2026; trước đó chỉ tóm tắt) | ngô (Quebec, hàng cách 75 cm) | ngưỡng kinh tế **0,06–0,31% độ phủ cỏ trên phần đất giữa hai hàng ngô**, tác giả suy ra từ cách 3 chuyên gia xếp phần giữa hai hàng nằm ở giữa mỗi ảnh, trên hơn 2.500 ảnh, vào 3 mức (rõ ràng không cần phun, trung gian, rõ ràng cần phun); khoảng này tùy chuyên gia và cách tính các ảnh mức trung gian | đoạn giữa hai hàng khoảng 0,35 m × 1,6 m (ảnh 2 m × 3 m) |
| San Martín, Andújar, Barroso, Fernández-Quintanilla & Dorado, *Weed Technology* 30:888–897, 2016, doi:10.1614/WT-D-16-00039.1 | toàn văn | ngô (Tây Ban Nha) | 6 và 12 cây/m² (theo các ngưỡng đã công bố) | ô 0,75 × 0,5 m; mô phỏng máy phun béc cách 0,5 m |
| Peña và cộng sự, *PLoS ONE* 8(10):e77151, 2013 | toàn văn | ngô (UAV, 2 cm/điểm ảnh) | **không chốt ngưỡng**; chia mức cỏ: không cỏ, <5%, 5–20%, >20% | 1 m × khoảng cách hàng (0,7 m); "lưới và ngưỡng tùy theo máy phun" |
| López-Granados và cộng sự, *Precision Agriculture* 2016, doi:10.1007/s11119-015-9415-8 | đoạn trích tìm kiếm | hướng dương | thử 7 ngưỡng 0–15%, bước 2,5% | – |
| Nikolić, Pappalardo, De Marchi & Masin 2025, "From detection to action…" | đoạn trích tìm kiếm (toàn văn bị chặn) | ngô (đông bắc Ý) | thử >1%, >5%, >10% điểm ảnh là cỏ | 0,25 m², 2 m², 3 m². **Chưa xác nhận tạp chí** |
| Ali, Streibig, Christensen & Andreasen, *Weed Research* 55:26–33, 2015, "Image-based thresholds for weeds in maize fields" | chưa đọc | ngô | – | – |

**Ý chính rút ra từ San Martín 2016 (toàn văn):**
- ngưỡng kinh tế nói chung rất thấp (trích Longchamps 2014);
- với loài cỏ sinh sản mạnh hoặc kháng thuốc nên dùng ngưỡng 0 (trích Norsworthy 2014);
- tăng ngưỡng thì tiết kiệm thuốc hơn nhưng bỏ sót nhiều hơn.

**Kết luận:**
- Với ngô, tài liệu nghiêng về ngưỡng rất thấp: 0, hoặc 0,06–0,31% độ phủ cỏ trên phần đất giữa hai hàng (Longchamps). τ = 1% là mức lỏng; nguồn ủng hộ duy nhất (Nikolić 2025) chưa xác nhận được.
- `results/weeds_authors/dlv3p_msi_3/decision_metrics.csv` đã có τ = 0,1%, 0,5%, 1%, 2% (ô 100 và 200 điểm ảnh). τ = 0,1% nằm trong khoảng của Longchamps. **τ = 0 chưa tính.**
- Ngưỡng của Longchamps đo trên phần đất giữa hai hàng ngô (đoạn khoảng 0,35 m × 1,6 m), không phải trên cả ảnh 2 m × 3 m (sửa 21/11/2026 sau khi đọc toàn văn); trên ô 0,25 m², 0,1% chỉ là khoảng 2,5 cm² cỏ, nên không chuyển thẳng ngưỡng giữa hai kích thước được. τ tính trên cả ô. Cỏ phân bố đều thì hai tỉ lệ bằng nhau; cỏ chỉ mọc giữa hai hàng thì 0,1% của cả ô ứng với khoảng 0,21% của phần giữa hàng (0,35 m trong khoảng cách hàng 75 cm), hoặc 0,20% với hàng 70 cm của WeedsGalore. Cả hai đều trong khoảng 0,06–0,31%, tính trung bình trên ruộng.
- Ô 0,5 m khớp khoảng cách béc phun 0,5 m (Allmendinger 2024, Sapkota 2023, San Martín 2016). Theo chiều xe chạy, máy thật cần khoảng 1 m vì độ trễ đóng mở béc (Allmendinger 2024).
- **Đã quyết (người dùng, 14/11):** τ chính = 0,1%, báo cáo thêm độ nhạy theo 7 mức τ (mục 3.3).

### 3.3. Đổi τ chính sang 0,1% và phân tích độ nhạy (14/11/2026)

**Code:**
- `decision.needs_spray`: τ = 0 (`ANY_WEED`) nghĩa là "có cỏ là phun", tức `w > 0`; định nghĩa cũ `w >= 0` sẽ coi cả ô không có cỏ là cần phun.
- `analyze.TAUS` = (0; 0,06%; 0,1%; 0,31%; 0,5%; 1%; 2%), có ghi nguồn trong comment. `PRIMARY['tau']` = 0,001.
- `analyze.main` ghi file bằng LF trên mọi hệ điều hành.

**Kết quả đã tính lại trên máy** (chỉ numpy và pandas, từ bản đồ xác suất đã lưu):
- `decision_metrics.csv` và `go_no_go.json` của 4 thư mục có `probs_*.npz` (2 mô hình tác giả, 2 lần chạy thử). Các dòng của 4 mức τ cũ trùng file cũ (sai khác ≤ 4,4·10⁻¹⁶).
- **Sự cố ngày 14/11 (đã sửa):** `go_no_go.json` tính lại từ `decision_metrics.csv` đọc bằng pandas ghi `lam_lo`/`lam_hi` thành chữ, ví dụ `"(0.0023, 0.0015)"`, vì CSV lưu tuple thành chữ. Notebook XAI vì vậy dừng ở `decision_check` với lỗi numpy `ufunc 'subtract' … <U44`.
  - Cách sửa: `analyze.per_fold` đổi chữ về danh sách số (kể cả `inf`); 4 thư mục có `probs_*.npz` được ghi lại bằng lệnh `analyze`.
  - Hai test mới bắt lỗi này: `test_go_no_go_reads_the_thresholds_back_from_csv`, và `test_go_no_go_is_what_the_xai_notebook_checks_against` (chạy đúng phép đối chiếu của notebook trên file thật).
- 12 lần tự huấn luyện không có `probs_*.npz` trên máy, nên không có các mức τ mới. `go_no_go.json` và `runs_summary.csv` được tính lại ở τ = 0,1% từ `decision_metrics.csv` có sẵn; các cột khác của `runs_summary.csv` giữ nguyên. (Từ 15/11 đã thay bằng kết quả tính lại trên Drive với điểm s mới, đủ 7 mức τ: mục 3.7.)
- **Tiêu chí C2 đổi (người dùng yêu cầu, 14/11):** từ "giảm ≥ 30%" (đặt cho τ = 1%) sang "giảm ít nhất 60% mức giảm tối đa có thể (oracle)". Hệ số 0,6 = 30% / 50%, tức mức tối đa ở τ = 1%, nên ở τ = 1% hai tiêu chí giống hệt nhau. Ở τ = 0,1%, mức tối đa là 10,2% nên yêu cầu là ≥ 6,11%.
  - Lý do: ở τ = 0,1% không mô hình nào đạt được mức cũ, kể cả khi biết trước đáp án.
  - Kết luận GO/NO-GO của cả 16 thư mục không đổi so với τ = 1% với tiêu chí cũ: 14 GO; 2 NO-GO vì C1 (lần chạy thử 1, và es_seed1 ở epoch cuối).
  - Trang Tổng quan của demo vẫn gọi đây là "tiêu chí đề ra trước khi chạy thử": cần ghi chú việc đổi C2 khi cập nhật demo.

**Bảng độ nhạy, mô hình chính** (5 dải; 216 ô, ô 50 cm, gộp 3 đợt bay, hiệu chỉnh chéo). DT = đề tài (conformal 3 mức), NCĐ = ngưỡng cố định; số trong ngoặc là số ô:

| τ | Cần / không cần phun | Giảm tối đa | DT: giảm / CHƯA CHẮC / bỏ sót / phun nhầm | NCĐ: bỏ sót / phun nhầm |
|---|---|---|---|---|
| có cỏ là phun | 209 / 7 | 3,2% | 13,9% / 186 / **11,0% (23)** / 0% (0) | 0% / 100% (7) |
| 0,06% | 201 / 15 | 6,9% | 15,7% / 86 / 9,5% (19) / 0% (0) | 0,5% / 26,7% (4) |
| **0,1%** | 194 / 22 | 10,2% | 15,7% / 2 / 6,7% (13) / 4,5% (1) | 2,1% / 13,6% (3) |
| 0,31% | 164 / 52 | 24,1% | 29,2% / 21 / 8,5% (14) / 5,8% (3) | 4,3% / 17,3% (9) |
| 0,5% | 144 / 72 | 33,3% | 37,5% / 11 / 9,0% (13) / 5,6% (4) | 3,5% / 9,7% (7) |
| 1% | 108 / 108 | 50,0% | 49,5% / 9 / 3,7% (4) / 4,6% (5) | 3,7% / 7,4% (8) |
| 2% | 75 / 141 | 65,3% | 65,7% / 21 / 1,3% (1) / 0% (0) | 1,3% / 7,8% (11) |

- **Mô hình RGB:** đề tài giữ cả hai tỉ lệ ≤ 10% ở mọi mức τ; ở 0,1% và 0,06% phải đẩy 47 và 123 ô sang CHƯA CHẮC. Ngưỡng cố định vượt giới hạn ở 5/7 mức: phun nhầm 100% ở 2 mức thấp nhất, 50% ở 0,1%; bỏ sót 21,3%, 20,8%, 16,7% ở 0,31%, 0,5%, 1%.
- **Mọi mô hình có kết quả** (4 mô hình ở mức mới, 16 ở mức cũ), số mô hình có bỏ sót hoặc phun nhầm vượt 10%:
  - đề tài: 2/4, 1/4, 3/16, 1/4, 3/16, 1/16, 0/16 (theo thứ tự τ ở bảng trên); mức vượt lớn nhất 13,9%;
  - ngưỡng cố định: 4/4, 4/4, 16/16, 4/4, 7/16, 5/16, 2/16; mức vượt lớn nhất 100%.
- **Lưu ý khi viết:**
  - Ở τ thấp, "giảm" của đề tài lớn hơn mức tối đa là do bỏ sót, không phải tiết kiệm thật.
  - Ở τ = 0,1% chỉ có 22 ô không cần phun, nên 1 ô = 4,5 điểm phần trăm; các trường hợp vượt (13,6% = 3/22 ô) chỉ cách giới hạn 1 ô.
  - "Có cỏ là phun" và 0,06% gần như không còn bài toán ở ruộng này: hầu hết ô cần phun, và bảo đảm phải đổi bằng rất nhiều ô CHƯA CHẮC.
- **Ước lượng phản thực nhanh ở τ = 0,1%** (trên máy, từ bản đồ float16, chưa kiểm chứng bằng mô hình):
  - quyết định 180 PHUN / 2 CHƯA CHẮC / 34 KHÔNG PHUN (ở 1% là 104 / 9 / 103);
  - ngưỡng phun 4,2–5,9 cm² (ở 1% là 24,8–33,0 cm²);
  - số vùng cần bỏ để hết PHUN: trung vị 11 (tứ phân vị 5–22, lớn nhất 57), ở 1% là 9 (5–21, 48); 11 ô "mong manh" ở cả hai mức.

### 3.4. Kết quả XAI và phản thực ở τ = 0,1% (15/11/2026)

Người dùng chạy `colab_weeds_xai.ipynb` (thư mục Drive `xai_authors_msi3_tau0.001`). Kết quả được giải nén vào `results/weeds_xai/`; bản τ = 1% chép sang `data/ket_qua_cu/tau1/` (không commit).

- **Đối chiếu quyết định:** 180 PHUN / 34 KHÔNG PHUN / 2 CHƯA CHẮC. Khớp `go_no_go.json` (sai khác 0,0); chấm lại không đổi ô nào.
- **Độ đầy đủ của IG:** gần như không đổi so với τ = 1% (sai số tương đối trung vị 0,26%), vì IG tính theo ô, không phụ thuộc τ.
- **Kiểm chứng độ trung thực trên 182 ô PHUN và CHƯA CHẮC** (ở τ = 1% là 113 ô). Mức che 1% số vùng của ô ảnh, tức 9 vùng = 9% diện tích một ô, là mức dùng trong báo cáo:

| Cách chọn vùng để xóa | s giảm (τ 0,1% / 1%) | Ô PHUN bị đổi (0,1% / 1%) | Thắng ngẫu nhiên trong ô (0,1% / 1%) |
|---|---|---|---|
| IG | 62,5% / 63,5% | 30,6% / 45,2% | 99,5% (181/182) / 100% |
| Bản đồ xác suất cỏ của mô hình | 68,6% / 66,6% | 40,6% / 46,2% | 99,5% / 100% |
| Grad-CAM | 5,2% / 9,3% | 1,1% / 3,8% | 49,5% / 45,1% |
| Ngẫu nhiên trong ô | −1,6% / 4,7% | 0,7% / 3,3% | – |

  - **Kết luận giữ nguyên so với τ = 1%:** IG trung thực (thắng ngẫu nhiên cả ô ảnh ở 179/182 ô); Grad-CAM không giải thích được từng ô (khoảng 50%, như tung đồng xu); IG không hơn bản đồ xác suất cỏ của chính mô hình.
  - Tỉ lệ ô PHUN bị đổi thấp hơn vì ngưỡng phun thấp hơn, nên phải xóa gần hết cỏ của ô mới hết PHUN.
- **Phản thực, ước lượng nhanh** (`results/weeds_counterfactual/`, chạy trên máy 0,08 giây; module giờ ghi LF):
  - 180 ô PHUN: số vùng cần bỏ để hết PHUN có trung vị 11 (tứ phân vị 5–22, lớn nhất 57); 11 ô chỉ cần 1 vùng, 44 ô tối đa 4 vùng.
  - 2 ô CHƯA CHẮC: bỏ 1 vùng là KHÔNG PHUN.
  - 34 ô KHÔNG PHUN: thêm 1,4–5,6 cm² cỏ dự đoán (trung vị 3,3) là thành PHUN.
- **Ước lượng nhanh khớp mô hình kém hơn hẳn:**
  - quyết định trùng ở 84,9% trường hợp (78,2% nếu chỉ tính trường hợp quyết định có đổi), so với 96,5% và 95,1% ở τ = 1%;
  - 129/137 trường hợp lệch là ước lượng lạc quan;
  - lý do: ngưỡng phun chỉ khoảng 4–6 cm² cỏ dự đoán, trong khi sai số trung vị của ước lượng 1–2 cm².
  - **Lời giải thích trong bài phải dùng k đã được mô hình kiểm chứng** (bước 3 ở mục 6, 3b).

### 3.5. Kiểm chứng phản thực bằng mô hình ở τ = 0,1% (15/11/2026)

Người dùng chạy `colab_weeds_cfcheck.ipynb` (thư mục Drive `cfcheck_authors_msi3_tau0.001`; 5 251 lượt chạy mô hình, 4,9 phút, 1,6 giây mỗi ô). Kết quả ở `results/weeds_cfcheck/`; bản τ = 1% ở `data/ket_qua_cu/tau1/`. Mã băm `decisions.csv` và giá trị đất khớp kết quả XAI; 182 ô; chấm lại không đổi quyết định ô nào.

| | τ = 0,1% | τ = 1% |
|---|---|---|
| Ô PHUN: k (bỏ đến vùng thứ mấy thì hết PHUN) theo mô hình = ước lượng | 59/180 (33%) | 46/104 (44%) |
| Ô PHUN: lệch không quá 1 vùng | 97/180 (54%) | 81/104 (78%) |
| Ô PHUN "mong manh" (ước lượng ≤ 2 vùng): đúng chính xác / lệch ≤ 1 | 16/22 / 20/22 | 14/18 / 18/18 |
| Ô mô hình cần nhiều hơn ước lượng từ 20 vùng trở lên | 11 | 0 |
| Ô bỏ hết 100 vùng vẫn chưa KHÔNG PHUN | 2 | 0 |
| Ô quyết định đổi ngược lại khi bỏ thêm vùng (về PHUN / khỏi KHÔNG PHUN) | 30 / 37 | 5 / 5 |
| Từng bước bỏ vùng: quyết định của ước lượng trùng mô hình | 68,0% | 91,7% |

**Nguyên nhân: ngưỡng nằm sát "mức nền" của mô hình.**
- Thay toàn bộ ô bằng đất trống (7 ô quét tới k = 100), mô hình vẫn chấm 3,1 cm² cỏ dự đoán (trung vị; lớn nhất 5,5 cm²). Đó là tổng các xác suất cỏ rất nhỏ trên 40 000 điểm ảnh.
- Ngưỡng phun ở τ = 0,1% là 4,2–5,9 cm², ngưỡng không phun 3,75–4,34 cm².
- Vì vậy quyết định nằm ở mức nhiễu của mô hình: có ô (`2023-05-30_0099` ô 3, ô 4, ô 7; `2023-05-25_0681` ô 1; `2023-05-25_0109` ô 1) ước lượng chỉ cần 3–8 vùng mà mô hình cần 89–100 vùng.
- Sai số tuyệt đối của ước lượng không đổi (trung vị 3,6 cm², ở τ = 1% là 3,9 cm²); chỉ là so với ngưỡng nhỏ thì nó thành lớn.

**Ý nghĩa khi viết bài:**
- Bảo đảm conformal vẫn giữ (mục 3.3), nhưng lời giải thích "bỏ k vùng" kém ổn định hơn ở τ thấp.
- Với các ô PHUN mong manh, lời giải thích vẫn đáng tin (20/22 lệch ≤ 1 vùng).
- Đây là hạn chế của cách tính điểm s bằng trung bình xác suất: ngưỡng phải cao hơn mức nền của mô hình ở kích thước ô. Một hướng sửa (chưa làm): trừ mức nền đất trống khỏi s, hoặc tính diện tích cỏ từ lớp dự đoán (argmax) thay vì xác suất.

### 3.6. Thử điểm s tính từ nhãn dự đoán (15/11/2026; mới thử, chưa đổi code)

**Điểm thử:** s_hard = tỉ lệ điểm ảnh của ô mà mô hình xếp vào lớp cỏ (argmax). Trừ một hằng số khỏi s không có tác dụng: ngưỡng conformal dịch theo đúng hằng số đó, nên quyết định giữ nguyên.

**Tài liệu:**
- Popordanoska, Bertels, Vandermeulen, Maes & Blaschko, MICCAI 2021 (arXiv:2112.12560): trung bình xác suất từng điểm ảnh cho diện tích (thể tích) không lệch khi mô hình được hiệu chỉnh tốt trên từng ảnh; độ lệch bị chặn bởi sai số hiệu chỉnh. Mức nền của s là dấu hiệu hiệu chỉnh chưa tốt ở diện tích rất nhỏ.
- Bản đồ phun từ phân vùng cỏ thường tính độ phủ cỏ của ô bằng tỉ lệ điểm ảnh được xếp vào lớp cỏ: Huang và cộng sự, *Sensors* 18(10):3299, 2018 (ngưỡng độ phủ 0–0,25, theo đoạn tóm tắt); Nikolić 2025 (mục 3.2, chưa xác nhận tạp chí).

**Tầng quyết định** (từ bản đồ đã lưu, trên máy):
- Ô không có cỏ theo nhãn (7 ô): điểm cũ trung vị 1,02 cm² (95% số ô dưới 3,07); điểm mới 0,00 cm² (95% dưới 0,40).
- Mô hình chính, τ = 0,1%:
  - đề tài: giảm 16,2%, 7 ô CHƯA CHẮC, bỏ sót 7,2%, phun nhầm 4,5% (điểm cũ: 15,7% / 2 / 6,7% / 4,5%);
  - ngưỡng cố định: bỏ sót 6,2%, phun nhầm 4,5% (điểm cũ: 2,1% / 13,6%).
- Số mô hình (trên 4) vượt giới hạn 10%, theo 7 mức τ (0; 0,06%; 0,1%; 0,31%; 0,5%; 1%; 2%):
  - đề tài, điểm mới: 2, 0, 0, 0, 2, 0, 0 (điểm cũ: 2, 1, 1, 1, 1, 1, 0);
  - ngưỡng cố định, điểm mới: 4, 2, 2, 3, 3, 2, 0 (điểm cũ: 4, 4, 4, 4, 2, 2, 1).
- RGB, τ = 0,1%: đề tài bỏ sót 0% nhưng 36,1% ô CHƯA CHẮC (điểm cũ 21,8%); ngưỡng cố định bỏ sót 28,9%.

**Phản thực, ô `2023-05-30_0099` ô 3** (mô hình chạy trên CPU):
- điểm mới 14,0 cm², ngưỡng 3,62 / 4,38 cm²;
- ước lượng và mô hình cùng thành KHÔNG PHUN ở k = 2 (điểm cũ: ước lượng 3, mô hình 96);
- nhưng ở k = 4 mô hình lại PHUN (4,50 cm²), và khi đã bỏ hết 8 vùng có cỏ, mô hình vẫn thấy 2,38 cm² điểm ảnh cỏ mới, có thể là vết mép của các ô vuông đất trống dùng để che.

### 3.7. Đã đổi điểm s sang tỉ lệ điểm ảnh cỏ (15/11/2026, người dùng chọn phương án A)

**Code:**
- `decision.predicted_weed(p_crop, p_weed)`: lớp có xác suất cao nhất là cỏ (argmax; bằng nhau thì lớp đứng trước), sau khi làm tròn hai xác suất về float16 như `train.evaluate` lưu. `cell_table(ids, y3, p_crop, p_weed, cell)`.
- `analyze.SCORE = 'argmax'`, `PRIMARY['score']`, cột `score` trong `decision_metrics.csv`. `go_no_go` và `runs.decision_row` từ chối bảng không có cột này (điểm cũ). Thêm `analyze.write_results`.
- `explain.py` (XAI_VERSION 3): `weed_pixels`, `cell_fractions`, `cell_scores` (điểm s, float64; khớp từng bit với `cell_table` trên CPU, còn trên GPU torch chia bằng cách nhân với 1/cell² nên có thể lệch 1 đơn vị ở chữ số cuối, vì vậy các phép so dùng `decision.TIE`), `cell_prob_scores` (P(cỏ) trung bình cho IG). Phép xóa vùng và mức quan trọng dải đo bằng s; cách xếp hạng `predicted_weed` = số điểm ảnh cỏ × 1024 + khối P(cỏ). Cột mới `p_model` trong `xai_cells.csv`.
- `counterfactual.py`: xếp hạng vùng theo số điểm ảnh cỏ, bằng nhau thì theo P(cỏ) (`ranked_patches(..., tie=)`); ước lượng = trừ số điểm ảnh; module ghi LF.
- `counterfactual_check.py` (CHECK_VERSION 2): `weed_map` trả về điểm ảnh cỏ và P(cỏ); chấm lại bằng s.
- Demo (`ui.cells`, `pipeline.decide_tile/explain_estimate/estimate_steps`), `make_pipeline_figure.py`, `make_counterfactual_figure.py`: phần tính toán dùng điểm mới (chữ hiển thị chưa sửa).
- Notebook: thư mục Drive `xai_authors_msi3_tau0.001_argmax`, `cfcheck_authors_msi3_tau0.001_argmax`; notebook mới `colab_weeds_runs_rescore.ipynb` (CPU; metadata không xin GPU) tính lại quyết định của 12 mô hình tự huấn luyện (6 lần chạy, mỗi lần có mô hình chọn theo val và mô hình epoch cuối) trên Drive, gói `ket_qua_weeds_runs_argmax.zip`. Review ngày 15/11: notebook dừng ở mục 2, trước khi ghi gì lên Drive, nếu thiếu kết quả hay bản đồ xác suất của bất kỳ mô hình nào (ví dụ mở bằng tài khoản Google khác), và không ghi `runs_summary.csv` thiếu dòng. Đã chạy thử code của notebook trên một Drive giả: mỗi file tính lại khớp từng byte với `analyze` trên máy cho cùng bản đồ xác suất, zip có đúng 55 tên file như `results/weeds_runs/`, xuống dòng LF.

**Kiểm tra** (cập nhật 15/11 sau khi chạy XAI và phản thực: 105 test đạt, kể cả test chậm; 4 test dưới đây nay đạt). Lúc đổi điểm: 93 test nhanh đạt; 4 test lỗi đúng dự kiến, vì so với kết quả XAI, phản thực đang lưu bằng điểm cũ. Test chậm đạt: XAI toàn quy trình, mọi trang demo, upload. Test upload nay tự chọn ảnh "ngoài bộ dữ liệu" theo quy tắc cố định: ô val đầu tiên có đủ 3 quyết định, đổi tên. Mô hình chạy trên CPU khác bản đồ Colab ở 2–10 trên 360 000 điểm ảnh; điểm ô lệch tối đa 0,125 cm².

**Kết quả quyết định mới (τ = 0,1%, tính trên máy):**
- 5 dải: GO, giảm 16,2%, CHƯA CHẮC 3,2% (7 ô), bỏ sót 7,2%, phun nhầm 4,5%.
- RGB: NO-GO vì C3: CHƯA CHẮC 36,1%, bỏ sót 0%, phun nhầm 4,5%, giảm 9,7%.
- Lần chạy thử 1: NO-GO (C1, và CHƯA CHẮC 31,9%). Lần chạy thử 2: GO, giảm 17,1%, CHƯA CHẮC 0,9%, bỏ sót 8,2%, phun nhầm 4,5%.
- **12 mô hình tự huấn luyện** (tính lại trên Drive bằng `colab_weeds_runs_rescore.ipynb`, 15/11, giải nén vào `results/weeds_runs/`). Kiểm tra trước khi giải nén: 30 file json huấn luyện giống từng byte bản trên máy (đúng các mô hình của phiên 2), mỗi `go_no_go.json` khớp kết luận tính lại từ `decision_metrics.csv` của nó, `runs_summary.csv` giữ nguyên các cột huấn luyện.
  - Kết luận không đổi ở cả 12 dòng: 11 GO, 1 NO-GO (`es_seed1` epoch cuối, vì C1: mIoU 66,93).
  - **Chạy lại ngày 16/11** sau khi sửa plug-in ở τ = 0. Kiểm tra trước khi giải nén:
    - 55 tên file trùng bản trên máy; 30 file json huấn luyện, 12 `go_no_go.json` và `runs_summary.csv` giống từng byte.
    - Trong `decision_metrics.csv` chỉ dòng plug-in ở τ = 0 đổi: 12–14/18 dòng mỗi mô hình. Dòng không đổi là nơi ô nào cũng có điểm ảnh cỏ dự đoán, nên vẫn phun 100%.
    - Bản cũ phun 100% ở mọi dòng plug-in ở τ = 0, nên phép kiểm tra đòi mỗi file phải có dòng đổi. Chỉ đòi "không dòng nào khác đổi" thì zip cũ, hay zip của bản notebook cũ, vẫn lọt qua.
    - Kết quả: ở ô 0,5 m gộp 3 đợt bay (96,8% số ô cần phun), plug-in phun 85,6–99,5% số ô; ở ô 0,25 m (76,9% cần phun), 64,6–81,4%.
  - 11 mô hình khác nhau (10 mô hình của `runs_summary.csv` và lần chạy 2): 10 GO; giảm 13,4–19,0%; CHƯA CHẮC 0–6,9%; phun nhầm 0–9,1% (0–2 trên 22 ô không cần phun); bỏ sót 3,6–10,3% (7–20 trên 194 ô cần phun).
  - `es_seed2` (chọn theo val) bỏ sót 20 ô, hơn mức α × 194 = 19,4 ô đúng một ô. Bảo đảm conformal chỉ đúng theo kỳ vọng, nên một lần đo trên 194 ô có thể vượt; phải báo cáo đúng như vậy. Các ô KHÔNG PHUN của mọi mô hình chỉ chứa 0,35–0,84% tổng diện tích cỏ (`missed_weed_area`).
  - So với điểm cũ (cùng τ = 0,1%, 12 dòng), điểm mới thay đổi như sau. Phun nhầm 4,5–13,6% thành 0–9,1%; hai mô hình phun nhầm 13,6% (3/22 ô, vượt β) nay còn 4,5%. CHƯA CHẮC 0,5–26,4% thành 0–6,9%; `e100_seed2` (chọn theo val) giảm từ 26,4% xuống 3,2%. Bỏ sót 6,2–9,8% thành 3,6–10,3%; giảm 14,4–18,5% thành 13,4–19,0%.
- **XAI** (Colab 15/11, thư mục Drive `xai_authors_msi3_tau0.001_argmax`, kết quả ở `results/weeds_xai/`):
  - Quyết định 174 PHUN, 35 KHÔNG PHUN, 7 CHƯA CHẮC, khớp tuyệt đối kết quả đã báo cáo; 181 ô được kiểm chứng.
  - Kết luận như trước:
    - IG và điểm ảnh cỏ của mô hình làm s giảm mạnh hơn đối chứng ngẫu nhiên ở 95–100% số ô.
    - Grad-CAM không hơn ngẫu nhiên trong ô (chỉ thắng `random_cell` ở 30–55% số ô).
    - IG không hơn điểm ảnh cỏ của chính mô hình: ở mọi mức xóa, s giảm ít hơn.
  - Số cụ thể ở `xai_summary.json`. Bản điểm cũ (gồm cả `xai_maps.npz`) lưu ở `data/ket_qua_cu/tau0.001_diem_cu/` (không commit).
- **Giải thích phản thực** (`results/weeds_counterfactual/`, chạy trên máy) so với điểm cũ:
  - ước lượng khớp mô hình chấm lại 92,3% (điểm cũ 84,9%);
  - chỉ tính các dòng có đổi quyết định: 89,2% (78,2%);
  - kết luận hết PHUN khớp 95,4% (88,8%);
  - sai số trung vị khi xóa 10% vùng: 0,06 cm² (0,82 cm²).
- **Kiểm chứng phản thực bằng mô hình** (Colab 16/11, thư mục Drive `cfcheck_authors_msi3_tau0.001_argmax`, kết quả ở `results/weeds_cfcheck/`; 181 ô, 4343 lượt chạy mô hình, 3,6 phút), so với điểm cũ (182 ô):
  - k hết PHUN (174 ô PHUN): ước lượng đúng 68 ô (39,1%; điểm cũ 32,8%), lệch không quá 1 vùng ở 114 ô (65,5%; 53,9%). Mô hình cần nhiều vùng hơn ước lượng ở 56 ô (32,2%; 46,7%), ít hơn ở 50 ô.
  - Ô PHUN mong manh (ước lượng ≤ 2 vùng): đúng 20/25 (80%), lệch không quá 1 vùng 23/25.
  - k thành KHÔNG PHUN: đúng 64/177 (36,2%), lệch không quá 1 vùng 113/177 (63,8%); 4 ô đã bỏ hết vùng vẫn không thành KHÔNG PHUN.
  - 29 ô PHUN (16,7%) lại thành PHUN khi bỏ thêm vùng sau lúc đã hết PHUN, và 1 ô CHƯA CHẮC (`2023-05-25_0170` ô 3) bị chuyển thành PHUN khi bỏ vùng. Số 30 trong `cfcheck_summary.json` (`reverts_to_spray`) đếm cả ô CHƯA CHẮC. Có 24 ô rời KHÔNG PHUN rồi đổi lại.
  - Kết luận giữ nguyên: ước lượng nhanh chỉ gần đúng vì mô hình nhìn cả ngữ cảnh quanh vùng bị bỏ, nên lời giải thích trong báo cáo dùng k đã được mô hình kiểm chứng. Điểm mới làm ước lượng khớp hơn.
  - Kiểm tra trước khi giải nén:
    - cấu hình đúng, kể cả mã băm `decisions.csv` của lần chạy XAI;
    - bảng tóm tắt tính lại từ các file csv khớp;
    - không ô nào đổi quyết định ở k = 0;
    - điểm ở k = 0 trùng từng điểm ảnh với điểm XAI chấm lại. Hai bên chỉ lệch khoảng 1e-17 vì XAI chia trên GPU bằng cách nhân với 1/40000, còn cfcheck chia bằng numpy;
    - so với bản đồ đã lưu: 16 ô lệch 1–2 điểm ảnh (đã biết từ XAI), 1 ô khác k ước lượng, 2 ô khác thứ tự vùng, đều nằm trong 16 ô đó.
  - Bản điểm cũ lưu ở `data/ket_qua_cu/tau0.001_diem_cu/weeds_cfcheck/`.
- **Hai lỗi do đổi sang điểm đếm điểm ảnh, sửa ngày 15/11.** Lần review notebook XAI trước đó đã bỏ sót cả hai. Điểm và ngưỡng có thể bằng nhau đúng (hòa), và sai số làm tròn lại quyết định trường hợp hòa:
  - (a) `explain.faithfulness` tính "thắng đối chứng" khi hòa tùy theo làm tròn. Tính lại trên máy từ csv thì lệch 1/181 ô ở Grad-CAM, mức xóa 0,5%. Nay hòa không tính là thắng. Summary của lần chạy Colab không đổi.
  - (b) `decide_conformal` so điểm trên đường trừ dần vùng bị bỏ với ngưỡng đọc từ csv, nên 7/216 ô có k phản thực lệch một vùng. Nay dùng `decision.TIE` = 1e-9.
  - Kiểm chứng: `decision_metrics.csv` và `go_no_go.json` của 4 thư mục có bản đồ xác suất giống từng byte; phản thực trùng với phép tính đúng tuyệt đối trên lưới điểm ảnh; các test mới bắt được cả hai lỗi trên code cũ.
- **Plug-in ở τ = "có cỏ là phun" (sửa 16/11, người dùng đồng ý):** trước đó dùng `s >= 0` nên phun mọi ô, giống phun toàn ruộng; nay phun khi mô hình thấy ít nhất một điểm ảnh cỏ (`s > 0`), như cách định nghĩa "cần phun" ở mức này. Chỉ các dòng plug-in ở τ = 0 đổi; mọi dòng khác và `go_no_go.json` giữ nguyên từng byte. Đã tính lại 4 thư mục có bản đồ xác suất. Ví dụ mô hình 5 dải của tác giả, thiết lập chính: phun 95,8%, giảm 4,2%, bỏ sót 1,9%, phun nhầm 28,6%. 12 thư mục tự huấn luyện đã chạy lại `colab_weeds_runs_rescore.ipynb` ngày 16/11 (kết quả và phép kiểm tra ở mục "12 mô hình tự huấn luyện" phía trên).

## 4. Code

**Các module:**
- `src/weeds/data.py`: đọc file zip và tạo npz; `location_blocks` ghép vị trí qua các ngày.
- `src/weeds/model.py`: DeepLabv3+ ResNet50, output stride 8, theo kiến trúc VainF mà tác giả dùng; lớp tích chập đầu 5 kênh khởi tạo ngẫu nhiên.
- `src/weeds/train.py`:
  - Adam lr 1e-3, cross-entropy, tăng cường bằng xoay 90°/lật/nhiễu Gauss (độ lệch chuẩn 1/25), dùng fp16.
  - Chọn mô hình theo mIoU trên val, dừng sớm khi 30 epoch không cải thiện, tự dừng trước 3,5 giờ.
  - Chạy tiếp được nhờ `last.pt` cộng `best.json`. Lưu xác suất dự đoán vào `probs_*.npz`.
  - `train_done.json` ghi batch, lr và seed của lần chạy.
  - Tùy chọn `--no-pretrained` chỉ dùng cho test trên máy.
- `src/weeds/decision.py`:
  - Chia ô ảnh thành ô lưới. Điểm số của ô là xác suất cỏ trung bình, tính bằng float64.
  - Ngưỡng conformal theo lớp: `lower_threshold` (bỏ sót ≤ α) và `upper_threshold` (phun nhầm ≤ β).
  - Các chính sách: phun toàn ruộng, oracle, plug-in, conformal chỉ chặn bỏ sót, conformal 3 lựa chọn.
  - `evaluate_crossfit`: hiệu chỉnh chéo 2 phần theo vị trí.
- `src/weeds/analyze.py`:
  - **Phương án chính:** hiệu chỉnh chéo 2 phần trên tập test theo vị trí, vì val đã dùng để chọn mô hình.
  - Phương án phụ: hiệu chỉnh bằng val.
  - Tiêu chí đề xuất: mIoU test ≥ 77,90; giảm thuốc ≥ 30%; "chưa quyết" ≤ 30%.
  - Thiết lập chính: ô lưới 200 điểm ảnh (0,5 m), τ = 1%, α = β = 0,1, gộp 3 ngày trước khi phun.

- `src/weeds/authors.py`: đánh giá mô hình công bố sẵn của tác giả bằng code của đề tài.
  - Nguồn: `ckpts.zip` (887 MB) trên trang dữ liệu, chứa 6 mô hình. Module dùng 4 mô hình thường: ảnh 5 dải và RGB, bài toán 3 lớp và 6 lớp. Hai mô hình MC dropout (`dlv3p_do_*`) chưa dùng.
  - Cách nạp: mạng của tác giả là DeepLabV3Plus theo VainF, chỉ khác tên tham số. Module đổi tên rồi nạp với `strict=True` và `weights_only=True`.
  - Cách đánh giá: dùng **chính hàm `train.evaluate`** đã cho ra kết quả lần chạy 2 (hàm này đã được mở rộng cho 6 lớp, cho RGB và cho tùy chọn fp32/fp16). Mỗi mô hình được đánh giá hai lần:
    - fp32, như `evaluate.py` của tác giả, để so với Bảng 3 và Bảng 4;
    - fp16, như lần chạy 2, để tách riêng phần chênh lệch do fp16.
  - Với mô hình 3 lớp, module lưu xác suất (từ lần đánh giá fp16) theo đúng định dạng của `train.py`, để chạy tiếp được `src.weeds.analyze`.
  - Tiêu chí C1 trong `analyze.go_no_go` so mIoU với số của bài báo cho đúng loại đầu vào (khóa `paper_test`, ví dụ RGB là 79,33 − 5). Các lần chạy của đề tài vẫn so với 82,90 − 5 = 77,90.
- Ngày 06/11 đã review lại code và sửa các lỗi review tìm ra; kết quả lần 2 tính lại bằng code mới khớp hoàn toàn với `decision_metrics.csv` và `go_no_go.json` đã lưu. Các thay đổi:
  - `decision.crossfit_decisions` trả về quyết định cho từng ô; `evaluate_crossfit` và script vẽ sơ đồ cùng dùng hàm này.
  - Lời giải thích trên sơ đồ đúng cho cả trường hợp ngưỡng không "bắt chéo", và cả khi ngưỡng là vô cực.
  - Bước giải nén checkpoint kiểm tra kích thước file.
- Đã đọc code của tác giả (github.com/GFZ/weedsgalore):
  - lệnh mẫu huấn luyện 100 epoch cố định, batch 8, lưu checkpoint mỗi 100 vòng lặp, rồi chọn theo val;
  - tính ở fp32, không dùng fp16;
  - ảnh đầu vào chia 65535; RGB là 3 dải R, G, B đầu tiên.

**Notebook và test:**
- `notebooks/colab_weeds_pilot.ipynb` được sinh bởi `scripts/make_weeds_notebook.py`, nhúng sẵn các module. **Sửa `src/weeds` thì phải chạy lại script sinh notebook.**
  - Biến `BATCH` ở mục 1 quyết định batch, thư mục kết quả trên Drive (`run_dlv3p_msi_seed0_b<BATCH>`) và tên gói kết quả (`ket_qua_weeds_pilot_b<BATCH>.zip`, giải nén ra `results/weeds_pilot_b<BATCH>/`).
  - Nếu chạy lần mới với cùng batch (ví dụ seed khác), phải đổi tên thư mục và tên gói trong script, nếu không sẽ bị bỏ qua hoặc ghi đè.
- `notebooks/colab_weeds_authors.ipynb` (sinh bởi cùng script): tải `ckpts.zip` lên Drive, đánh giá 4 mô hình của tác giả, chạy tầng quyết định trên 2 mô hình 3 lớp, rồi đóng gói thành `ket_qua_weeds_authors.zip`. Giải nén gói này vào `results/weeds_authors/`.
- Trên runtime T4 chỉ cần bấm Run all; lỗi ở bước nào thì dừng ở bước đó.
- `src/weeds/runs.py` định nghĩa các lần huấn luyện thêm và hàm tổng hợp; `train.py` có thêm `--lr-schedule cosine`, lưu trạng thái lịch learning rate trong checkpoint để chạy tiếp đúng; `train_done.json` ghi thêm epochs, patience, lr_schedule. `notebooks/colab_weeds_runs.ipynb` sinh bởi cùng script.
- `src/weeds/counterfactual.py`: giải thích phản thực ở mức quyết định, tính từ bản đồ xác suất, không chạy lại mô hình (xem mục 6, 2b).
- `src/weeds/counterfactual_check.py`: cho mô hình kiểm chứng giải thích phản thực trên Colab; notebook `notebooks/colab_weeds_cfcheck.ipynb`.
- Có 68 test trong `tests/` (các file `test_weeds_*.py` và `test_pipeline_figure.py`). Bộ mặc định chạy khoảng 2 phút; test chạy cả quy trình XAI chỉ chạy khi đặt `WEEDS_SLOW_TESTS=1`. Chạy test cần dữ liệu bằng `WEEDSGALORE_ZIP=data/weedsgalore/weedsgalore-dataset.zip .venv/Scripts/python -m pytest`. Venv đã có torch 2.6.0 bản CPU.

## 5. Kết quả thí nghiệm thử

**Lần 1** (`results/weeds_pilot/`, batch 2, chạy ngày 03/11/2026): **NO-GO, chỉ vì C1.**
- Dừng sớm sau 45 epoch, tốt nhất ở epoch 14 (mIoU val 71,69); 17,8 giây mỗi epoch.
- mIoU val dao động 31–72 giữa các epoch.
- mIoU test 58,20. Trên 2 ô ảnh test ngày 15/6, 69% điểm ảnh cỏ bị đoán thành ngô.

**Lần 2** (`results/weeds_pilot_b8/`, batch 8, mọi thiết lập khác giữ nguyên, chạy ngày 04/11/2026): **GO, đạt cả 3 tiêu chí.**
- **Huấn luyện:** dừng sớm sau 180 epoch, tốt nhất ở epoch 149 (mIoU val 83,94); 17,5 giây mỗi epoch, tổng 52,8 phút.
- **Val ổn định hơn nhiều:** 156/180 epoch có mIoU ≥ 70. Vẫn còn dao động: trong 30 epoch cuối, trung vị 82,9 nhưng có epoch tụt xuống 50,7.

| Phân vùng, IoU % (`segmentation_metrics.json`) | Lần 1 | Lần 2 | Bài báo |
|---|---|---|---|
| mIoU test, cả 4 ngày | 58,20 | **79,25** | 82,90 |
| IoU nền / ngô / cỏ | 97,93 / 36,98 / 39,70 | 98,12 / 65,16 / 74,46 | 98,45 / 72,93 / 77,31 |
| mIoU test, 3 ngày trước khi phun (tính lại từ `probs_test.npz`) | 73,1 | 84,2 | – |
| mIoU test theo ngày 25/5, 30/5, 6/6, 15/6 (tính lại) | 49,2 / 64,5 / 77,2 / 40,7 | 71,9 / 78,5 / 86,2 / 61,4 | – |

- Chênh lệch của lần 2 so với bài báo nằm chủ yếu ở lớp ngô: 15,5% điểm ảnh ngô bị đoán là nền, 12,7% bị đoán là cỏ.
- Ngày 15/6: tỉ lệ điểm ảnh cỏ bị đoán thành ngô giảm từ 69% xuống 0,4%, nhưng IoU ngô chỉ còn 26,4 (2 ô ảnh).

**Tầng quyết định, lần 2** (`decision_metrics.csv`, thiết lập chính, 216 ô lưới, 108 ô cần phun):

| Chính sách | Giảm thuốc | Chưa quyết | Bỏ sót | Phun nhầm |
|---|---|---|---|---|
| Conformal 3 lựa chọn | 49,5% | 6,5% (14 ô) | 0,9% (1 ô) | 1,9% (2 ô) |
| Plug-in | 51,4% | 0% | 5,6% (6 ô) | 2,8% (3 ô) |
| Oracle | 50,0% | 0% | 0% | 0% |
| *Conformal, lần 1* | *50,9%* | *13,9%* | *10,2%* | *8,3%* |

- **Hiệu chỉnh bằng val (lần 2):** bỏ sót 2,8%, phun nhầm 0%, chưa quyết 9,7%, đều trong giới hạn α, β. Lần 1 phun nhầm 14,8%, vượt β.
- **Hiệu chỉnh riêng từng ngày vẫn yếu do ít mẫu:** ngày 25/5 có 86% số ô chưa quyết (phần hiệu chỉnh chỉ có 2 ô cần phun), ngày 6/6 có 93% (97% số ô cần phun). Ngày 30/5 chỉ có 4,2%.
- **Ngưỡng bị "bắt chéo":** ở cả 2 phần hiệu chỉnh, λ_hi (khoảng 0,0076–0,0078) nhỏ hơn λ_lo (khoảng 0,0097–0,0109). Vì vậy 14 ô chưa quyết là các ô có điểm số sát ngưỡng 1%, nơi conformal loại được cả "cần phun" lẫn "không cần phun" (tập dự đoán rỗng). Khi viết phải diễn giải đúng điểm này.
- **Plug-in đã gần bằng oracle.** Conformal không giảm thuốc nhiều hơn plug-in; nó đổi 14 ô phải kiểm tra lấy việc giảm bỏ sót từ 6 xuống 1 ô.

**Đối sánh bằng mô hình công bố của tác giả** (`results/weeds_authors/`, chạy trên Colab ngày 06/11/2026):
- **Code đánh giá của đề tài được kiểm chứng.** Cả 4 mô hình ra đúng số của bài báo, lệch dưới 0,005 điểm mIoU, và mọi IoU từng lớp khớp đến 2 chữ số thập phân. Số liệu (fp32, `authors_vs_paper.json`):
  - ảnh 5 dải, 3 lớp: 82,90 (bài báo 82,90);
  - RGB, 3 lớp: 79,33 (79,33);
  - ảnh 5 dải, 6 lớp: 55,52 (55,52);
  - RGB, 6 lớp: 50,81 (50,81).
- Đánh giá bằng fp16 chỉ lệch so với fp32 dưới 0,002 điểm. Vì vậy chênh lệch 3,65 điểm của lần chạy 2 **hoàn toàn nằm ở khâu huấn luyện**. Mô hình 5 dải do đề tài tự huấn luyện chỉ ngang mô hình RGB của tác giả.
- Ma trận nhầm lẫn của mô hình tác giả (ảnh 5 dải) khớp Hình 4 của bài: ngô 0,079 / 0,792 / 0,130; cỏ 0,070 / 0,006 / 0,924. Mô hình đề tài bỏ sót thành nền nhiều hơn: ngô 15,5%, cỏ 12,0%.
- **Tầng quyết định**, thiết lập chính (216 ô, 108 ô cần phun), `decision_metrics.csv`:

| Mô hình | Chính sách | Giảm thuốc | Chưa quyết | Bỏ sót | Phun nhầm |
|---|---|---|---|---|---|
| Đề tài, 5 dải (79,25) | conformal / plug-in | 49,5% / 51,4% | 6,5% / 0% | 0,9% / 5,6% | 1,9% / 2,8% |
| Tác giả, 5 dải (82,90) | conformal / plug-in | 49,5% / 48,1% | 4,2% / 0% | 3,7% / 3,7% | 4,6% / 7,4% |
| Tác giả, RGB (79,33) | conformal / plug-in | 51,4% / 58,3% | 3,2% / 0% | 6,5% / **16,7%** | 3,7% / 0% |

- **Nhận xét:**
  - Với cả 3 mô hình, conformal giữ tỉ lệ bỏ sót và phun nhầm dưới α = β = 0,1, và tỉ lệ chưa quyết chỉ 3–7%.
  - Plug-in phụ thuộc vào mô hình: với mô hình RGB, plug-in bỏ sót 16,7% (18 ô). Đó là vì mô hình này đoán thiếu cỏ, nên ngưỡng 1% cố định là sai; conformal tự hạ ngưỡng xuống khoảng 0,6–0,8% và kéo tỉ lệ bỏ sót về 6,5%. Đây là luận điểm chính cho tầng quyết định.
  - mIoU cao hơn không có nghĩa là quyết định tốt hơn. Mô hình tác giả hơn 3,65 điểm mIoU nhưng bỏ sót 4 ô so với 1 ô của mô hình đề tài. Tuy nhiên chênh lệch chỉ vài ô nên chưa kết luận được mô hình nào tốt hơn ở mức quyết định.
  - Hiệu chỉnh riêng từng ngày yếu như nhau với cả 3 mô hình (25/5 và 6/6 có 85–93% ô chưa quyết), nên đây là giới hạn của dữ liệu, không phải của mô hình.

**Huấn luyện thêm** (`results/weeds_runs/`, đủ 6 lần chạy, Colab ngày 08/11/2026; batch 8, ảnh 5 dải; khoảng 17,3 giây mỗi epoch; tổng 3,26 giờ huấn luyện):

| Lần chạy | mIoU test, mô hình val cao nhất (epoch) | mIoU test, mô hình epoch cuối (epoch) |
|---|---|---|
| 100 epoch cố định, seed 0 | 79,60 (99) | 79,60 (99) |
| 100 epoch cố định, seed 1 | 81,74 (89) | 80,77 (99) |
| 100 epoch cố định, seed 2 | 81,53 (86) | 83,26 (99) |
| 100 epoch, lr cosine, seed 0 | 81,49 (99) | 81,49 (99) |
| Dừng sớm, seed 0 (lần chạy 2, `results/weeds_pilot_b8/`) | 79,25 (149) | chưa đánh giá |
| Dừng sớm, seed 1 | 81,20 (71) | **66,93** (101) |
| Dừng sớm, seed 2 | **83,57** (133) | 83,74 (163) |

- **Kết luận chính: khoảng cách 3,65 điểm là dao động ngẫu nhiên của quá trình huấn luyện, không phải code sai.**
  - 7 mô hình chọn theo val có mIoU test 79,25–83,57, trung bình 81,20 (độ lệch chuẩn 1,44).
  - `es_seed2` vượt bài báo (83,57 so với 82,90).
- **Cùng seed vẫn ra kết quả khác:** GPU dùng thuật toán không tất định (`cudnn.benchmark`).
  - Phiên 2 đã huấn luyện lại từ đầu cả 4 lần chạy 100 epoch đã xong ở phiên 1, không chạy tiếp; có thể do thư mục `runs` trên Drive không còn (lý do chưa rõ; ghi chú cũ đoán là do dùng tài khoản Google khác, chưa từng được kiểm).
  - Số của phiên 1 (chỉ còn ghi lại, file đã bị ghi đè khi giải nén zip mới) lệch so với phiên 2 từ −2,90 đến +3,89 điểm cho cùng seed:
    - seed 0: 81,76 (phiên 1) so với 79,60 (phiên 2);
    - seed 1: 77,85 so với 81,74;
    - seed 2: 84,42 so với 81,53;
    - cosine: 81,74 so với 81,49.
  - Gộp cả 11 mô hình chọn theo val của hai phiên: trung bình 81,29, độ lệch chuẩn 1,86, khoảng 77,85–84,42; 2 mô hình đạt từ 82,90 trở lên.
  - **Khi báo cáo chỉ dùng số của phiên 2**, vì phiên 1 không còn file.
- **Chọn theo val an toàn hơn lấy epoch cuối.** Mô hình epoch cuối dao động mạnh hơn nhiều: độ lệch chuẩn 6,25, và `es_seed1` ở epoch cuối chỉ đạt 66,93 (IoU ngô 48,4). Giả thuyết "chọn val may mắn" bị bác bỏ. Learning rate cosine làm hai cách chọn trùng nhau.
- **Dao động tập trung ở ngày 15/6** (2 ô ảnh sau khi phun): mIoU 55,3–80,5 giữa 12 mô hình. Các ngày khác: 25/5 63,3–72,6; 30/5 71,3–78,5; 6/6 75,6–85,9 (`test_by_date`).
- **Tầng quyết định vững với cả 11 mô hình khác nhau** (mIoU test 66,93–83,74, thiết lập chính). Sửa ngày 11/11: trước đây ghi 13 là sai. `runs_summary.csv` có 12 dòng, nhưng ở `e100_seed0` và `e100_cosine_seed0` mô hình chọn theo val chính là mô hình epoch cuối (cùng epoch 99), nên chỉ có 10 mô hình, cộng lần chạy 2 thành 11. Câu "giữa 12 mô hình" ở trên cũng là 12 dòng, tức 10 mô hình. Các khoảng giá trị không đổi:
  - giảm thuốc 49,5–51,4%;
  - chưa quyết 0–7,9%;
  - bỏ sót tối đa 8,3%, phun nhầm tối đa 7,4%, cả hai đều dưới α = β = 10%.
  - Các số trên ở τ = 1% với điểm s cũ. Ở thiết lập chính hiện tại (τ = 0,1%, điểm mới) xem mục 3.7: một mô hình bỏ sót 10,3%, vượt α đúng một ô.
- Lần chạy 2 không có trên Drive của phiên Colab này, nên mô hình epoch cuối của nó chưa được đánh giá.

**Hạn chế:** lịch 100 epoch và lịch dừng sớm mỗi lịch có 3 seed, lịch cosine chỉ có 1; kết quả huấn luyện không tất định, nên cần báo cáo theo phân bố, không theo một lần chạy; tập test nhỏ (26 ô ảnh, 8 vị trí), nên các tỉ lệ bỏ sót và phun nhầm chỉ dựa trên 1–3 ô lưới; mIoU chỉ vượt ngưỡng C1 1,35 điểm.

**Giải thích quyết định (XAI)** (`results/weeds_xai/`, Colab ngày 09/11/2026; mô hình tác giả `dlv3p_msi_3`, fp16, IG 32 điểm, vùng che 20×20 điểm ảnh tức 5 cm × 5 cm, 10 lần ngẫu nhiên, seed 0; số liệu từ `xai_summary.json`, `xai_cells.csv`, `xai_deletion.csv`, `xai_maps.npz`):
- **Các phép kiểm tra đều đạt:**
  - quyết định tính lại khớp số đã báo cáo, chênh 0 (104 PHUN, 103 KHÔNG PHUN, 9 CHƯA CHẮC);
  - điểm số chấm lại lệch tối đa 8·10⁻⁶, không ô nào đổi quyết định;
  - ảnh "đất trống" có s gần 0 ở mọi ô (dưới 5·10⁻⁶);
  - tính đầy đủ của IG: sai số tương đối trung vị 0,26% (riêng các ô PHUN/CHƯA CHẮC: 0,12%, tối đa 4,7%). Sai số tương đối lớn nhất (18%) rơi vào một ô KHÔNG PHUN có s chỉ 0,03%.
- **Độ trung thực** (113 ô PHUN và CHƯA CHẮC; tỉ lệ đổi quyết định tính trên 104 ô PHUN). Tỉ lệ che tính theo 900 vùng của cả ô ảnh: 0,5% là 5 vùng, bằng 5% diện tích một ô lưới; 1% là 9 vùng; 2% là 18 vùng.

| Cách chọn vùng che | Mức giảm s, che 0,5% / 1% / 2% | Ô PHUN bị đổi quyết định | Thắng che ngẫu nhiên trong ô |
|---|---|---|---|
| Integrated Gradients | 45,5% / 63,5% / 82,7% | 25,0% / 45,2% / 67,3% | 100% / 100% / 100% |
| Grad-CAM | 5,3% / 9,3% / 17,2% | 1,9% / 3,8% / 9,6% | 38% / 45% / 54% |
| Xác suất cỏ của mô hình (mốc) | 47,3% / 66,6% / 85,1% | 26,9% / 46,2% / 69,2% | 100% / 100% / 100% |
| Ngẫu nhiên trong ô | 3,1% / 4,7% / 10,9% | 2,5% / 3,3% / 5,5% | – |
| Ngẫu nhiên trên cả ô ảnh | 0,35% / 0,53% / 1,05% | 0,29% / 0,19% / 0,58% | – |

- **Nhận xét:**
  - **IG trung thực.** IG thắng cả hai đối chứng ngẫu nhiên ở 113/113 ô tại mọi mức che từ 0,5% đến 5%. Ở mức 10%, đối chứng "ngẫu nhiên trong ô" che 90/100 vùng của ô, gần như xóa cả ô, nên so sánh ở mức này không còn ý nghĩa (IG vẫn thắng 93,8% số ô).
  - **Grad-CAM không trung thực ở mức ô lưới:** không hơn che ngẫu nhiên trong ô. Nguyên nhân: chỉ khoảng 10% phần dương của bản đồ Grad-CAM nằm trong ô đang quyết định, bằng đúng tỉ lệ diện tích 1/9, tức là bản đồ không định vị theo ô. Với IG, tỉ lệ này là 73% (ô PHUN) đến 88% (ô CHƯA CHẮC), tính theo trung vị. Đây là kết quả âm, nên báo cáo.
    - Đã kiểm tra (10/11) rằng đây là bản chất của phương pháp, không phải lỗi code. Bản đồ Grad-CAM của các ô khác nhau trong cùng một ô ảnh gần như giống hệt nhau: hệ số tương quan trung bình theo ô ảnh có trung vị 0,965 (thấp nhất 0,817, 24 ô ảnh). Với IG, hệ số này là 0,002. Grad-CAM gộp gradient thành một trọng số cho mỗi kênh trên cả bản đồ đặc trưng, nên nó chỉ ra mọi chỗ "giống cỏ" trên ô ảnh.
    - Claude đề xuất (10/11, chờ người dùng đồng ý): **không sửa Grad-CAM để chạy lại.** Code đúng công thức gốc; sửa sau khi đã thấy kết quả là chỉnh phương pháp cho đến khi qua được phép kiểm chứng. Nếu cần giải thích nguyên nhân trong bài viết, có thể thêm LayerCAM (Jiang và cộng sự 2021, *IEEE Transactions on Image Processing*), phương pháp giữ gradient theo từng vị trí, như một phương pháp thứ tư được khai báo rõ. Việc này cần chạy lại trên Colab, ưu tiên thấp.
  - **IG không trung thực hơn mốc "xác suất cỏ"**: mốc giảm s nhiều hơn một chút ở mọi mức che, và IG chỉ hơn mốc ở 11–28% số ô. Điều này dễ hiểu, vì s chính là trung bình xác suất cỏ trong ô. Vì vậy bản đồ vùng trình bày cho người dùng có thể lấy thẳng từ xác suất cỏ; IG có thêm ba điều: chia đóng góp theo dải phổ, cho thấy 12–27% đóng góp dương nằm ngoài ô (ngữ cảnh xung quanh), và tổng đóng góp bằng đúng s − s(đất trống). Khi viết phải trình bày đúng như vậy.
  - Theo ngày: mức giảm s khi che 1% tương tự nhau (60–71%), nhưng tỉ lệ đổi quyết định khác nhau: 25/5 100% (chỉ 2 ô), 30/5 77% (30 ô), 6/6 31% (72 ô). Nguyên nhân là ô ngày 6/6 nhiều cỏ (s trung vị 6,5%, so với ngưỡng khoảng 1%).
- **Dải phổ:**
  - Theo IG, **RE (red edge)** đóng góp lớn nhất ở 105/113 ô PHUN/CHƯA CHẮC. Trung vị tỉ lệ đóng góp: RE 70%, NIR 30%, R 9%, G −3%, B −10%.
  - Phép thay từng dải bằng giá trị đất xếp RE đầu ở 68/113 ô (R 24, NIR 18). Dải đứng đầu trùng với IG ở 60% số ô.
  - **Phép thay từng dải tạo phổ không có thật**: ở 57/103 ô KHÔNG PHUN, thay RE bằng giá trị đất đẩy s vượt 1%, tức mô hình "thấy cỏ" ở nơi không có. Vì vậy lời giải thích theo dải phổ nên dựa vào IG; phép thay dải chỉ dùng tham khảo.
  - IG đo so với ảnh đất trống, nên trả lời câu hỏi "vì sao là cỏ mà không phải đất", **không** trả lời "vì sao là cỏ mà không phải ngô".

**Giải thích phản thực, kiểm chứng bằng mô hình** (`results/weeds_cfcheck/`, Colab ngày 10/11/2026; mô hình tác giả `dlv3p_msi_3`, fp16, vùng 5 cm, quét thêm 2 vùng; số liệu từ `cfcheck_summary.json`, `cfcheck_cells.csv`, `cfcheck_steps.csv`). Cách làm ở mục 6, 2b.
- **Các phép kiểm tra đều đạt:**
  - Colab dùng đúng `results/weeds_xai/decisions.csv` (mã băm trùng);
  - không ô nào đổi quyết định khi mô hình chấm lại;
  - ước lượng trên Colab (bản đồ fp32) trùng với `results/weeds_counterfactual/` (bản đồ float16 trên máy) ở cả 113 ô, cả hai giá trị k, và thứ tự vùng trùng nhau. Như vậy chính các con số của bước 2 đã được kiểm chứng.
- **Thời gian:** 2.273 lần chạy mô hình, 119 giây trên T4, tức 1,05 giây mỗi ô (0,052 giây mỗi lần chạy). Ước lượng chỉ mất 0,42 ms mỗi ô trên laptop.
- **104 ô PHUN, "bỏ bao nhiêu vùng thì hết PHUN" (k theo đúng thứ tự vùng của lời giải thích):**
  - ước lượng đúng chính xác ở 46 ô (44%), thiếu vùng ở 49 ô, thừa vùng ở 9 ô;
  - phân bố mô hình trừ ước lượng: −3: 1, −2: 4, −1: 4, 0: 46, +1: 31, +2: 11, +3: 2, +4: 4, +5: 1. Lệch không quá 1 vùng ở 81/104 ô (78%), không quá 2 vùng ở 96/104 ô (92%);
  - sai lệch tương đối có trung vị 0, phân vị 90% là 17,7%, lớn nhất 42,9%. Sai lệch tăng theo k: ô có k ước lượng ≤ 2 lệch trung bình +0,22 vùng, ô có k > 20 lệch +1,22 vùng;
  - theo ngày: 30/5 đúng 19/30 ô, 6/6 đúng 26/72 ô, 25/5 đúng 1/2 ô;
  - **các quyết định "mong manh" là có thật:** mô hình xác nhận 11 ô PHUN hết phun chỉ khi bỏ 1 vùng 5 cm (ước lượng cũng ra 11 ô), 14 ô với tối đa 2 vùng (ước lượng 18), 25 ô với tối đa 4 vùng (ước lượng 26). Trong 18 ô có k ước lượng ≤ 2, ước lượng đúng 14 ô và thiếu 1 vùng ở 4 ô.
- **Câu giải thích "bỏ k vùng này thì ô hết PHUN", lấy k = k ước lượng + m, đúng theo mô hình ở:** m = 0: 54/104 ô (51,9%); m = 1: 85/104 (81,7%); m = 2: 95/104 (91,3%); m = 3: 98/104 (94,2%); m = 4: 98/101 ô đã quét (97,0%). Với câu "... thì KHÔNG PHUN" (113 ô): 56,6%, 74,3%, 87,6%, 91,6% (98/107), 94,0% (94/100). **Lưu ý:** m được chọn trên chính tập test, nên đây là con số trong mẫu.
- **9 ô CHƯA CHẮC:** 8 ô đúng chính xác. Bỏ 1 vùng thì mô hình cho KHÔNG PHUN, đúng như ước lượng. Ô còn lại ước lượng 2 vùng, mô hình cần 3. Như vậy câu "chỉ cần ra kiểm tra 1–3 vùng 5 cm này" đã được mô hình xác nhận cho cả 9 ô.
- **Tính cộng dồn của ước lượng không đúng hoàn toàn (ảnh hưởng của vùng xung quanh):**
  - mức giảm s của ước lượng lớn hơn mô hình khoảng 4–8% (trung vị tỉ số: 1,08 ở k = 1, 1,04 ở k = 10); sai số trung vị theo đường cong là −3,4 cm² (ước lượng thấp hơn), phân vị 95% của trị tuyệt đối là 14,5 cm². Sai số lớn hơn ở ngày 6/6, khi có nhiều cỏ;
  - ở 20 ô, bỏ thêm một vùng lại làm s **tăng** hơn 1 cm² (lớn nhất 10,1 cm²); ví dụ `2023-05-30_0720` ô 2: bỏ vùng thứ 2 làm s tăng từ 48,8 lên 56,0 cm²;
  - 7 ô có quyết định đổi rồi đổi ngược lại khi bỏ thêm vùng (5 ô quay lại PHUN, 5 ô rời KHÔNG PHUN, có ô thuộc cả hai). Tất cả đều xảy ra sát ngưỡng.
- **Độ trùng quyết định dọc đường quét:** 91,7% trên 2.256 trường hợp, 81,4% trên 1.003 trường hợp có đổi quyết định. Con số này thấp hơn 95,1% ở bước 1 vì phép quét dồn vào vùng sát ngưỡng; hai con số đo trên hai tập trường hợp khác nhau, không so trực tiếp được.
- **Kết luận cho luận văn:**
  - lời giải thích phản thực đưa vào báo cáo nên lấy **k đã được mô hình kiểm chứng** (từ phép quét), không lấy k ước lượng;
  - ước lượng là xấp xỉ nhanh, lệch tối đa 1 vùng ở 78% ô, nhưng thường lạc quan;
  - kiểm chứng bằng mô hình tốn khoảng 1 giây mỗi ô trên T4, chấp nhận được cho các ô người vận hành cần xem.

## 6. Việc tiếp theo

1. **Đối sánh với bài báo** (thầy yêu cầu ngày 05/11), làm theo từng bước:
   - **Bước 1: đã xong ngày 06/11.** Code đánh giá khớp bài báo; kết quả ở mục 5.
   - **Bước 2 (người dùng yêu cầu ngày 06/11, notebook đã sẵn sàng, chưa chạy):** `notebooks/colab_weeds_runs.ipynb` chạy 6 lần huấn luyện định nghĩa trong `src/weeds/runs.py`, theo thứ tự ưu tiên:
     - 3 seed với lịch của tác giả: 100 epoch cố định, learning rate không đổi;
     - 1 lần 100 epoch với learning rate giảm dần (cosine);
     - 2 seed với lịch của lần chạy 2 (dừng sớm).
     Tổng khoảng 4 giờ GPU, 2 phiên Colab; notebook tự chạy tiếp phiên sau. Kết quả: `ket_qua_weeds_runs.zip`, giải nén vào `results/weeds_runs/`, chỉ gồm json và csv.
     - Đã đối chiếu kỹ code huấn luyện của tác giả: loss, tăng cường ảnh, DataLoader, khởi tạo mô hình đều giống. Chỉ khác lịch huấn luyện, cách chọn checkpoint và fp32/A100. fp32 không thử vì batch 8 ở fp32 nhiều khả năng không vừa bộ nhớ T4.
     - Lần chạy 2: mIoU val tốt nhất trong 100 epoch đầu là 83,19 (epoch 94), cả quá trình là 83,94 (epoch 149). Như vậy chỉ rút về 100 epoch chưa chắc giúp ích.
   - Mô hình phân vùng chính trong báo cáo gửi thầy là mô hình công bố của tác giả; các lần tự huấn luyện là phép kiểm tra khả năng tái hiện.
   - **Phát hiện khi review (06/11): có thể đang chọn mô hình "may mắn" trên val.**
     - Mô hình của tác giả: val 79,53, test 82,90 (RGB: val 74,26, test 79,32).
     - Lần chạy 2 thì ngược lại: val 83,94, test 79,25.
     - Chọn epoch có val cao nhất trong 180 epoch dao động mạnh có thể chọn trúng một epoch may mắn trên val. Vì vậy mỗi lần chạy giờ được đánh giá thêm **mô hình ở epoch cuối** (`--stage test --weights last`, kết quả trong `<run>/last/`). Mô hình epoch cuối của lần chạy 2 cũng được đánh giá ở đầu notebook.
     - `segmentation_metrics.json` có thêm `test_by_date` (mIoU test theo từng ngày bay) và `model` (mô hình nào, epoch nào).
   - **Sửa sau review (06/11):**
     - Đồng hồ phiên tính từ lúc máy Colab khởi động (`/proc/uptime`).
     - Cuối notebook gọi `drive.flush_and_unmount()`.
     - Chạy tiếp với thiết lập khác checkpoint thì báo lỗi.
     - Trạng thái bộ sinh ngẫu nhiên được lưu trong `last.pt`.
     - "patience" đếm lại khi `best.pt` mới hơn `last.pt`.
     - Epoch cuối không bị tính là "hết giờ".
     - `runs.py` không còn phụ thuộc giá trị mặc định của `train.py` (dùng `LEGACY`).
     - Bảng tổng hợp có cột batch và cột cách chọn mô hình, và xử lý được trường hợp chưa có lần chạy nào xong.
   - **Báo cáo gửi thầy (đã soạn ngày 06/11, dùng mô hình của tác giả làm chính theo lựa chọn của người dùng):** https://claude.ai/artifact/J1XPMkEg2d4pwGXoFKVeCs. Gồm tóm tắt, input/output kèm sơ đồ, dữ liệu, đối sánh, tầng quyết định kèm biểu đồ bỏ sót/phun nhầm, tính mới, hạn chế và kế hoạch, 6 điểm xin thầy chốt. Ngày 08/11 đã cập nhật báo cáo với kết quả 7 lần tự huấn luyện (thêm biểu đồ) và kết quả tầng quyết định trên 15 mô hình. Việc tiếp theo: người dùng gửi thầy và hẹn họp chốt.
2. **Chờ thầy trả lời** ba điểm ở mục 1.4.
2b. **XAI (người dùng yêu cầu làm ngay ngày 08/11, trước khi thầy chốt): đã chạy trên Colab ngày 09/11, kết quả và phân tích ở cuối mục 5.**
   - Module `src/weeds/explain.py`, notebook `notebooks/colab_weeds_xai.ipynb`. Mô hình được giải thích là mô hình công bố của tác giả (`dlv3p_msi_3`), trên 216 ô của 24 ô ảnh test trước ngày phun.
   - **Giải thích:**
     - Integrated Gradients từ ảnh "đất trống" (trung vị các điểm ảnh nền của tập train, từng dải), 32 điểm trên đường tích phân; tổng đóng góp phải bằng s(ảnh) − s(đất trống).
     - Grad-CAM trên đặc trưng của bộ giải mã.
     - Bản đồ xác suất cỏ của mô hình, dùng làm mốc so sánh.
     - Mức quan trọng của từng dải phổ, đo bằng cách thay từng dải bằng giá trị đất.
   - **Kiểm chứng độ trung thực** (chỉ cho các ô PHUN và CHƯA CHẮC):
     - xóa (thay bằng đất) 0,5–10% số vùng 20×20 điểm ảnh mà mỗi phương pháp xếp cao nhất;
     - so với xóa cùng số vùng ngẫu nhiên trên cả ô ảnh và ngay trong ô lưới (10 lần mỗi loại);
     - chỉ số: mức giảm tương đối của s, tỉ lệ thắng đối chứng ngẫu nhiên, tỉ lệ ô PHUN bị đổi quyết định.
   - Kết quả lưu theo từng ô ảnh trong `parts/`, nên chạy tiếp được nếu bị ngắt. Gói kết quả: `ket_qua_weeds_xai.zip`, giải nén vào `results/weeds_xai/`. Riêng `xai_maps.npz` (khoảng 20 MB) đã bị gitignore.
   - **Đã review và sửa (08/11):**
     - Gradient lấy theo **tổng** xác suất cỏ trong ô rồi chia lại, vì trung bình trên 40.000 điểm ảnh tràn về 0 ở fp16; có tùy chọn `--no-amp`.
     - Bản đồ lưu ở fp32.
     - Mốc "xác suất cỏ" chỉ tính trong ô.
     - Quyết định tính một lần (`decisions.csv`) và đối chiếu với `results/weeds_authors/dlv3p_msi_3/go_no_go.json`, giá trị này được nhúng vào notebook.
     - Thiết lập cố định theo thư mục (`xai_config.json`, `XAI_VERSION`).
     - Tỉ lệ đổi quyết định tính theo điểm số chấm lại.
     - Kiểm tra lưới che vùng.
     - Phép che ngẫu nhiên trên cả ô ảnh dùng chung cho mọi ô.
     - `DeepLabV3Plus.features/head` nằm trong lớp mô hình.
     - Hàm dùng chung `analyze.primary_decisions` (cả `make_pipeline_figure.py` cũng dùng). Hàm này ra đúng quyết định đã báo cáo cho mô hình tác giả: 104 PHUN, 103 KHÔNG PHUN, 9 CHƯA CHẮC, chênh 0. Như vậy có 113 ô được kiểm chứng độ trung thực.
     - Kết quả lần 2 và của mô hình tác giả tính lại khớp hoàn toàn với file đã lưu.
   - **Phân tích độ trung thực: đã xong ngày 10/11** (cuối mục 5).
   - **Hướng mới, người dùng đồng ý ngày 10/11: giải thích phản thực (counterfactual) ở mức quyết định** (Wachter và cộng sự 2018, *Harvard Journal of Law & Technology*). Ví dụ: "bỏ k đám cỏ 5 cm × 5 cm này thì ô không còn PHUN"; "ô CHƯA CHẮC cách ngưỡng phun Z cm² cỏ"; "ô KHÔNG PHUN cần thêm V cm² cỏ mới phải phun". Lý do chọn:
     - quyết định chỉ là ngưỡng trên s, nên câu hỏi người vận hành cần trả lời là "đổi gì thì quyết định đổi";
     - thay cỏ bằng đất là thay đổi có thật ngoài ruộng;
     - nếu tính được từ bản đồ xác suất thì giải thích có ngay, phù hợp yêu cầu thời gian thực.
     IG giữ lại cho phần dải phổ, Grad-CAM giữ làm đối chứng âm. **Chưa tra cứu tài liệu, chưa được nói là mới.**
   - **Bước 1 (10/11, chạy trên máy, chỉ đọc file): ước lượng phản thực từ bản đồ xác suất có khớp với mô hình không.**
     - Cách làm: ước lượng s sau khi xóa bằng phép trừ, s − (tổng xác suất cỏ của các vùng bị xóa)/200². So với s do mô hình tính lại trong `xai_deletion.csv`, phương pháp `predicted_weed`, vì phương pháp này xóa đúng các vùng có xác suất cỏ cao nhất trong ô. Dùng `results/weeds_authors/dlv3p_msi_3/probs_test.npz`, file bị gitignore và chỉ có trên máy.
     - Kết quả trên 113 ô × 5 mức che:
       - quyết định sau khi xóa trùng với mô hình ở 545/565 trường hợp (96,5%);
       - với ô PHUN, dự đoán "còn phun hay không" trùng ở 97,3%;
       - sai số trung vị khoảng 1–3,5 cm² cỏ dự đoán (s × 2500 cm²), phân vị 95% tối đa 13,6 cm², trong khi ngưỡng phun tương đương 28–33 cm².
     - **Ước lượng lệch có hệ thống về một phía:** nó đánh giá mức giảm s cao hơn mô hình khoảng 1–6% (trung vị theo mức che). 18/20 trường hợp lệch là ước lượng cho rằng ô đã hết PHUN trong khi mô hình vẫn PHUN hoặc CHƯA CHẮC. Các trường hợp lệch đều nằm sát ngưỡng.
     - Kết luận: ước lượng dùng được để hiển thị ngay, nhưng số vùng tối thiểu k có thể thiếu ở ô sát ngưỡng. Bản dùng trong luận văn nên được mô hình kiểm chứng lại, mỗi ô vài lần chạy xuôi trên Colab, bắt đầu từ k ước lượng.
   - **Bước 2 (10/11, chạy trên máy): giải thích phản thực ước lượng cho cả 216 ô.**
     - Module `src/weeds/counterfactual.py` (chỉ dùng numpy và pandas) và 8 test trong `tests/test_weeds_counterfactual.py`.
     - Lệnh chạy: `python -m src.weeds.counterfactual --probs results/weeds_authors/dlv3p_msi_3/probs_test.npz --decisions results/weeds_xai/decisions.csv --deletion results/weeds_xai/xai_deletion.csv --out results/weeds_counterfactual`.
     - Kết quả nằm trong `results/weeds_counterfactual/`, gồm `counterfactual_cells.csv` (từng ô, kèm danh sách vùng cần bỏ) và `counterfactual_summary.json`. Phần đối chiếu với mô hình tái hiện đúng số của bước 1.
     - Diện tích tính là diện tích cỏ dự đoán, tức tổng xác suất cỏ nhân diện tích điểm ảnh 0,0625 cm². Mỗi vùng 5 cm × 5 cm rộng 25 cm².
     - **104 ô PHUN:** số vùng tối thiểu phải bỏ để hết PHUN có trung vị 9 (nhỏ nhất 1, tứ phân vị 4,75–21, lớn nhất 48). Diện tích cỏ dự đoán trong các vùng đó có trung vị 72,5 cm² (4,5–651).
       - Có 11 ô chỉ cần bỏ 1 vùng, 18 ô bỏ tối đa 2 vùng, 26 ô bỏ tối đa 4 vùng. Đây là các quyết định "mong manh", cũng là chỗ ước lượng dễ lệch nhất; bước 3 cần kiểm chứng kỹ các ô này.
       - Trung vị theo ngày: 25/5 là 3 vùng (2 ô), 30/5 là 4,5 vùng, 6/6 là 13 vùng.
     - **9 ô CHƯA CHẮC:**
       - thêm 2,6–7,8 cm² cỏ (trung vị 5,3) thì ô sẽ PHUN;
       - bớt 0,2–5,6 cm² (trung vị 2,0) thì KHÔNG PHUN;
       - bỏ 1 vùng là đủ (1 ô cần 2 vùng).
       Như vậy mỗi ô CHƯA CHẮC chỉ cách quyết định khoảng một vùng 5 cm. Danh sách vùng cho người kiểm tra biết chính xác cần ra xem chỗ nào.
     - **103 ô KHÔNG PHUN:** cần thêm 3,5–32,6 cm² cỏ (trung vị 21,8) mới phải phun. Phía thêm cỏ chỉ tính theo quy tắc, không kiểm chứng bằng mô hình được.
     - Thời gian: 216 ô mất 0,09 giây trên laptop (0,42 ms mỗi ô), không cần GPU, không cần chạy lại mô hình. Thời gian của IG chưa đo.
   - **Review bước 1 và 2 (10/11, người dùng yêu cầu): thuật toán đúng, kết quả giữ nguyên.**
     - Kiểm tra độc lập từ điểm ảnh, bằng vòng lặp và mặt nạ điểm ảnh thay cho cách tính của module, trên cả 216 ô: 0 lỗi. Cụ thể:
       - các vùng liệt kê nằm trong đúng ô và là các vùng có nhiều cỏ dự đoán nhất;
       - bỏ k vùng thì đổi quyết định; không tập k − 1 vùng nào trên lưới cố định làm đổi được;
       - các mức "thêm/bớt cm²" đúng là ranh giới của quy tắc;
       - diện tích tính đúng.
     - s tính từ bản đồ trùng với `decisions.csv` (lệch 1·10⁻¹⁶). Thứ tự đánh số ô khớp với `analyze.primary_decisions`.
     - Kích thước điểm ảnh 2,5 mm khớp với Bảng 1 của bài báo gốc (GSD 2,5).
     - Bước 1 (script tạm) và phần đối chiếu của bước 2 (module) là hai cách viết độc lập và ra cùng số.
     - Đã sửa nhỏ, không đổi kết quả:
       - cách tính số vùng che viết giống hệt `explain.py`;
       - bỏ cách dùng NaN làm khóa của dict;
       - ghi rõ phạm vi trong docstring (lưới cố định, chỉ bỏ vùng trong ô, chỉ đối chiếu ở 5 mức che).
     - Thêm chỉ số: bỏ 155 trường hợp cả hai cách đều không đổi quyết định (trùng hiển nhiên), còn 410 trường hợp, trùng 95,1%. **Nên báo cáo con số 95,1% cùng với 96,5%.** Các trường hợp không độc lập, vì 113 ô × 5 mức che.
     - Còn lại, không phải lỗi:
       - phép đối chiếu chỉ ở 5 mức che cố định, chưa ở đúng k của từng ô (vì vậy cần bước 3);
       - bản đồ lưu ở float16 có thể xếp hạng khác bản fp32 trên Colab khi hai vùng gần bằng nhau, nhưng khi đó ước lượng chỉ thay đổi tối đa bằng hiệu khối lượng giữa hai vùng.
   - **Bước 3: đã chạy trên Colab ngày 10/11, kết quả ở `results/weeds_cfcheck/`, phân tích ở cuối mục 5.**
     - Module `src/weeds/counterfactual_check.py` (GPU) và 6 test trong `tests/test_weeds_counterfactual_check.py` (CPU, khoảng 25 giây). Notebook: `notebooks/colab_weeds_cfcheck.ipynb`, sinh bởi `scripts/make_weeds_notebook.py`.
     - **Cách làm:** với mỗi ô PHUN/CHƯA CHẮC (113 ô), xếp hạng các vùng 5 cm trong ô theo xác suất cỏ của mô hình (fp32, như mốc `predicted_weed`). Lần lượt thay 1, 2, 3, ... vùng bằng đất rồi cho mô hình chấm lại. Dừng khi mô hình đã cho KHÔNG PHUN và k đã vượt cả hai số ước lượng thêm 2 vùng (`--extra`), hoặc khi đã bỏ hết 100 vùng của ô.
     - **Ghi lại:**
       - k theo mô hình (hết PHUN, thành KHÔNG PHUN) cạnh k ước lượng. k theo mô hình là vùng thứ mấy trong đúng thứ tự mà lời giải thích chỉ ra, nên nó kiểm chứng câu "bỏ k vùng này thì ô hết phun". **Nó không phải số vùng ít nhất đối với mô hình**: vì mô hình nhìn cả vùng xung quanh, một tập vùng khác có thể làm đổi quyết định với ít vùng hơn. Khi viết phải trình bày đúng như vậy;
       - đường cong s của mô hình và của ước lượng ở mọi k đã quét;
       - quyết định có đổi ngược lại khi bỏ thêm vùng không (`reverts_*`);
       - mức tăng s lớn nhất giữa hai bước liên tiếp.
     - **Đầu vào:** `decisions.csv` và `soil_baseline.json` của `results/weeds_xai` được nhúng vào notebook lúc sinh, để kiểm chứng đúng các quyết định đã phân tích. Notebook chỉ cần tập test.
     - **Khối lượng:** khoảng 2.200 lần chạy mô hình nếu mô hình khớp ước lượng, bằng khoảng 1/4 phép che của notebook XAI (khoảng 8.200 lần). Mục 5 chạy thử 1 ô ảnh và in thời gian ước tính, là cận dưới.
     - Kết quả: `ket_qua_weeds_cfcheck.zip` (csv và json), giải nén vào `results/weeds_cfcheck/`. Sau khi có kết quả, đối chiếu thêm k ước lượng trên Colab (bản đồ fp32) với k trong `results/weeds_counterfactual/` (bản đồ float16 lưu trên máy).
     - **Review (10/11, người dùng yêu cầu):** thuật toán quét đúng. Đã sửa:
       - câu chữ về ý nghĩa của k (xem trên);
       - thiết lập lưu cho thư mục kết quả nay ghi cả mã băm của `decisions.csv` và giá trị đất, để không trộn kết quả của đầu vào khác;
       - mô tả thời gian ước tính.
       Thêm test kiểm chứng độc lập với mạng DeepLab ngẫu nhiên: tự xếp hạng vùng và chấm từng ảnh một cho mọi k. Điểm số trong test này tăng ở 8/16 bước, quyết định đổi rồi đổi ngược lại; thứ tự vùng, điểm số, k và cờ đổi ngược đều khớp với phép quét theo lô.
     - Test với mô hình giả theo từng điểm ảnh: ước lượng khớp mô hình, k tính tay đúng, điều kiện dừng đúng. Riêng ô toàn đất có ngưỡng rất nhỏ thì ước lượng đạt KHÔNG PHUN còn mô hình thì không, vì ước lượng coi đất có xác suất cỏ bằng 0. Đây đúng là loại sai lệch cần đo.
   - **Hình giải thích (10/11):** `scripts/make_counterfactual_figure.py` vẽ `data/weedsgalore/hinh_giai_thich_phan_thuc.png` (2200 × 1793 điểm ảnh, nằm trong `data/` nên không commit). Script chạy khoảng 10 giây trên máy, dùng matplotlib 3.10.9 (đã thêm vào `requirements.txt`).
     - **Mỗi ví dụ một hàng:** ô ảnh 1,5 m có viền ô lưới; ô phóng to với các vùng cần bỏ (đánh số khi không quá 9 vùng); bản đồ xác suất cỏ; đường cong lượng cỏ dự đoán theo số vùng bỏ (mô hình chấm lại và ước lượng nhanh, nền tô theo vùng quyết định); đóng góp IG của từng dải tính bằng cm²; ba câu giải thích: vì sao, đổi gì thì quyết định đổi (k đã kiểm chứng), dải phổ và nhãn thật.
     - **Ví dụ được chọn theo quy tắc cố định** (hàm `pick_examples`), bỏ qua các ô có quyết định đổi ngược lại:
       1. PHUN mong manh: ô có nhiều cỏ dự đoán nhất trong các ô mà mô hình xác nhận bỏ 1 vùng là hết PHUN → `2023-05-30_0649` ô 5 (đánh số từ 1). Bỏ 1 vùng thì thành CHƯA CHẮC, bỏ 2 vùng thì KHÔNG PHUN; nhãn thật 1,38%.
       2. CHƯA CHẮC: ô có nhiều cỏ dự đoán nhất trong các ô chỉ cần bỏ 1 vùng → `2023-05-30_0649` ô 6. Bỏ 1 vùng thì KHÔNG PHUN; nhãn thật 0,94%, tức ô thực ra không cần phun.
       3. Ngày phun gần nhất (6/6), ước lượng thiếu từ 2 vùng trở lên, lấy ô có k ở giữa → `2023-06-06_0770` ô 1. Mô hình cần 29 vùng, ước lượng nhanh 27 vùng; nhãn thật 13,62%.
     - **Kiểm tra trước khi vẽ:** điểm số từ bản đồ xác suất trên máy khớp với Colab, và thứ tự vùng khớp với `results/weeds_counterfactual`. 6 test trong `tests/test_counterfactual_figure.py`.
     - **Màu:** màu CHƯA CHẮC đổi từ `#f5aa00` (màu của hình sơ đồ cũ) sang `#c98500`, để bộ ba màu quyết định đạt bộ kiểm tra màu: dải độ sáng, độ phân biệt với người mù màu và tương phản 3:1. Hình sơ đồ cũ giữ nguyên.
     - Đóng góp IG hiển thị bằng cm² cỏ dự đoán vì các dải cộng lại đúng bằng lượng cỏ dự đoán của ô. Hiển thị theo % thì ra số lớn hơn 100%, vì có dải đóng góp âm.
     - **Bản gọn cho báo cáo (11/11):** `--simple` vẽ `data/weedsgalore/hinh_giai_thich_don_gian.png` cho khổ A4. Cùng 3 ví dụ; mỗi ví dụ gồm ô 50 cm (chỗ máy cho là cỏ tô đỏ, các vùng đánh số), đường cong chỉ của mô hình chấm lại, và 3 dòng chữ (vì sao, đổi gì thì quyết định đổi, nhãn thật). Bản này được nhúng vào `docs/BAO_CAO_TIEN_DO.md`; bản chi tiết vẫn giữ. Phần vẽ đường cong đã tách thành hàm `draw_curve` dùng chung; bản chi tiết vẽ lại cho ra đúng từng byte như trước.
   - **Báo cáo tiến độ bằng Markdown (11/11, người dùng yêu cầu):** `docs/BAO_CAO_TIEN_DO.md`, văn phong đơn giản, gồm 4 mục: Đặt vấn đề, Mô tả bài toán, Phương pháp đề xuất, Kết quả.
     - Bản trong `docs/` chỉ có chữ và được commit; hình là đường dẫn tới `data/weedsgalore/so_do_pipeline_tac_gia.png` và `hinh_giai_thich_don_gian.png`.
     - Để xuất PDF: chạy `python scripts/embed_report_images.py`, script sinh `data/weedsgalore/BAO_CAO_TIEN_DO_co_hinh.md` có hình nhúng sẵn (không commit vì chứa ảnh của bộ dữ liệu). Sửa chữ thì sửa bản trong `docs/` rồi chạy lại script.
     - Đã review 4 lần theo yêu cầu người dùng; mọi câu có số liệu hoặc khẳng định đều được kiểm bằng file kết quả, code, hoặc PDF của bài báo (Celikkan 2025 trang 4 và 8, Celikkan 2023 trang 1, Melki 2025 trang 1–3 và 7–10, code của tác giả trên GitHub).
   - **Việc tiếp theo:** gửi báo cáo cho thầy; có thể cập nhật thêm artifact báo cáo cũ (https://claude.ai/artifact/J1XPMkEg2d4pwGXoFKVeCs).
0. **Việc chính từ 14/11: viết bài báo 12–15 trang trên Overleaf** theo chỉ đạo của thầy (mục 1), có thực nghiệm đối sánh với các nghiên cứu khác. Đề án làm sau.
3. **Ngưỡng phun:** đã tra cứu (mục 3.2) và đổi τ chính sang 0,1% (mục 3.3). Còn đọc Ali 2015 và toàn văn Nikolić 2025.
3c. **Chạy lại với điểm s mới (mục 3.7):** (1) người dùng chạy `colab_weeds_runs_rescore.ipynb` (CPU, độc lập với các bước sau; **xong 15/11**, đã kiểm tra và giải nén, kết quả ở mục 3.7) và `colab_weeds_xai.ipynb` (GPU; **xong 15/11**, in đúng `216 cells, decisions {'spray': 174, 'no_spray': 35, 'defer': 7}`, lệch 0 so với kết quả đã báo cáo; review trước khi chạy đã bỏ sót lỗi hòa, xem mục 3.7; zip mang tên lần chạy, `ket_qua_weeds_xai_tau0.001_argmax.zip`, cfcheck là `ket_qua_weeds_cfcheck_tau0.001_argmax.zip`, vì zip cũ cùng tên vẫn còn trên Drive); (2) Claude giải nén (với zip của `runs_rescore`: trước khi giải nén đè, so `segmentation_metrics.json`, `best.json`, `train_done.json`, `history.json` trong zip với bản trên máy; phải giống từng byte, khác là mô hình của phiên hay tài khoản khác), chạy `src.weeds.counterfactual`, sinh lại `colab_weeds_cfcheck.ipynb` (**xong 15/11**: notebook đã mở khóa, kiểm chứng 181 ô, thư mục Drive `cfcheck_authors_msi3_tau0.001_argmax`); (3) người dùng chạy notebook đó (**xong 16/11**, kết quả ở mục 3.7). Review ngày 16/11 không thấy lỗi logic. Phép thử: chạy `counterfactual_check.run()` trên 24 ô ảnh test thật với một mô hình giả lập trả về đúng bản đồ đã lưu và biến vùng bị che thành đất. Kết quả: k của mô hình bằng ước lượng ở 174/174 và 181/181 ô, trùng `results/weeds_counterfactual/` ở cả 181 ô, điều kiện dừng và số lượt đều đúng (3671 lượt = 23 ô ảnh có ô được kiểm chứng + 3648 bước); (3b) **việc cho bước 4, khi nhận kết quả cfcheck:** (i) `demo/views/explanation.py` gọi `check_example` với bản đồ P(cỏ), tức điểm cũ, nên phải truyền điểm ảnh cỏ `predicted_weed(p_crop, p_weed)` (**đã sửa 16/11**: trước khi sửa, test mọi trang demo báo lỗi ở trang này; sau khi sửa, toàn bộ 105 test đạt); (ii) `SCORE_TOL` = 1e-5 (trong `make_counterfactual_figure.py`) nhỏ hơn một điểm ảnh, trong khi 16/216 ô có điểm do mô hình chạy lại trên Colab (lô 1 ảnh) lệch bản đồ đã lưu (lô 2 ảnh) 1–2 điểm ảnh, và thứ tự vùng có thể đảo ở chỗ hai vùng bằng số điểm ảnh cỏ với tổng P(cỏ) rất sát, nên `check_example` phải cho phép vài điểm ảnh và các trường hợp đó; (4) người dùng đồng ý 16/11, làm từng phần:
   - 4.1 xong: `check_example` cho lệch tới 2 điểm ảnh.
   - 4.2 xong: chữ trong demo theo τ = 0,1% và điểm mới; sửa lỗi sập trang ở 4 ô không bao giờ ra KHÔNG PHUN; thanh chọn τ có đủ 7 mức.
   - 4.3 xong: vẽ lại 3 hình. Ngưỡng nhỏ có chữ số thập phân; khung IG ghi "xác suất cỏ"; sơ đồ chọn ô ảnh theo quy tắc (`2023-05-25_0750`); sửa số thứ tự ví dụ.
   - 4.4 xong 16/11. Người dùng chọn viết bản mới `docs/BAO_CAO_TIEN_DO_16_11.md` và giữ nguyên bản 11/11 để đối chiếu. Mọi số tính từ `results/` bằng một script. Bản mới trình bày đúng phát hiện sau, vì câu chuyện đổi ở τ = 0,1% (số từ `decision_metrics.csv`, ô 50 cm, gộp 3 đợt bay, hiệu chỉnh chéo):
     - 194/216 ô cần phun, mức giảm tối đa 10,2%.
     - Mô hình 5 dải: conformal giảm 16,2%, CHƯA CHẮC 3,2% (7 ô), bỏ sót 7,2% (14/194), phun nhầm 4,5% (1/22). Ngưỡng cố định: giảm 15,3%, bỏ sót 6,2% (12/194), phun nhầm 4,5%. Tức là conformal không hơn ngưỡng cố định, và cả hai giảm nhiều hơn mức tối đa vì có bỏ sót.
     - Mô hình RGB: ngưỡng cố định bỏ sót 28,9% (56/194); conformal bỏ sót 0% nhưng CHƯA CHẮC 36,1% (78 ô), vượt C3.
     - Ở τ = 1% (điểm mới), conformal vẫn hơn: mô hình 5 dải bỏ sót 2,8% so với 6,5%; RGB 6,5% so với 21,3%.
3b. **Chạy lại XAI ở τ = 0,1% (bước 1–3 xong ngày 15/11, kết quả ở mục 3.4 và 3.5; bước 4 chuyển sang 3c vì đã đổi điểm s):**
   1. Người dùng chạy `notebooks/colab_weeds_xai.ipynb`; kết quả ghi vào thư mục Drive mới `xai_authors_msi3_tau0.001`. Notebook đối chiếu quyết định với `go_no_go.json` mới, và xai_config.json ghi cả thiết lập chính. Tải `ket_qua_weeds_xai.zip`, giải nén vào thư mục gốc repo (ghi đè `results/weeds_xai/`). Bản cũ của các file csv/json còn trong git; riêng `xai_maps.npz` thì không, muốn giữ thì đổi tên thư mục cũ trước khi giải nén.
   2. Claude chạy `src.weeds.counterfactual` trên máy (lệnh ở mục 2b), rồi chạy lại `scripts/make_weeds_notebook.py`. Notebook kiểm chứng phản thực chỉ nhúng quyết định khi `results/weeds_xai/xai_config.json` có đúng thiết lập chính; nếu chưa, notebook dừng ở mục 4.
   3. Người dùng chạy `notebooks/colab_weeds_cfcheck.ipynb` (thư mục Drive mới `cfcheck_authors_msi3_tau0.001`), giải nén vào `results/weeds_cfcheck/`.
   4. Claude cập nhật hình (`make_counterfactual_figure.py`, `make_pipeline_figure.py` có chữ "ngưỡng minh họa", và in τ với 0 chữ số thập phân nên sẽ ra "0%"), demo (`ui.SOURCE`, trang Tổng quan, Dữ liệu, Giải thích, Chạy thử: còn ghi "τ = 1%" hoặc in "0%"), báo cáo; chạy lại test (kể cả `WEEDS_SLOW_TESTS=1`).
4. **Thiết kế cách hiệu chỉnh lại khi sang đợt bay mới:** hiệu chỉnh riêng từng ngày hiện có quá ít mẫu.
5. **Mô-đun giải thích (XAI)** và phép kiểm chứng độ trung thực: đã chạy (mục 2b). Còn lại phần hình, lời giải thích bằng chữ và đưa vào báo cáo.

## 7. Lưu ý về cách làm việc

Các lưu ý này đã có trong CLAUDE.md hoặc bộ nhớ, nhắc lại ở đây cho đủ:
- Mọi tin nhắn viết bằng tiếng Việt; code và comment viết bằng tiếng Anh.
- Chỉ cài thư viện vào `.venv`, và thêm vào `requirements.txt` đúng phiên bản đã dùng.
- Không chạy tính toán nặng trên máy người dùng. Notebook Colab phải tính đến giới hạn khoảng 5 giờ GPU mỗi phiên.
- Không bịa số liệu.
- Dữ liệu phải công khai và có bài báo uy tín.
- **Không gửi email hay thông tin cá nhân của người dùng tới dịch vụ bên ngoài.** Đã từng lỡ gửi email cho Unpaywall một lần.
- Văn bản gửi thầy dùng cụm "Hệ thống hỗ trợ ra quyết định", viết đầy đủ.
- Chỉ commit hoặc push khi người dùng đồng ý.

Bài học thêm từ phiên 15–16/11:
- **Review code hay notebook thì phải chạy thử, không chỉ đọc.**
  - Chạy cả quy trình trên dữ liệu thật với một mô hình giả lập (ví dụ ở mục 6, bước 3c), và đối chiếu số liệu bằng một đường tính độc lập.
  - Lần review notebook XAI ngày 15/11 chỉ đọc code nên bỏ sót hai lỗi hòa (mục 3.7).
  - Lần review báo cáo 16/11 nhờ đếm lại từ bảng từng ô mà phát hiện một số đếm sai: 30 ô "quay lại PHUN" thật ra gồm cả 1 ô CHƯA CHẮC.
- **Trên Windows, heredoc của Bash có thể làm hỏng dấu `\`.** Sửa file bằng công cụ Edit, hoặc viết script Python ra file rồi chạy.
- **Người dùng muốn làm từng phần và được hỏi khi có quyết định về nội dung**, ví dụ cách viết báo cáo gửi thầy. Khi kết quả đổi câu chuyện thì báo trước, không tự viết lại.

Bài học từ các lần review demo 16–17/11 (người dùng hỏi vì sao lần nào cũng còn lỗi):
- **Review demo phải phủ hết các trạng thái và kiểm tự động, không xem vài trạng thái bằng mắt.** Hai lượt đầu chỉ xem vài trạng thái nên lần nào cũng thấy lỗi mới, ở các nhánh chưa xem: τ = 0, ô CHƯA CHẮC hoặc KHÔNG PHUN, thiết lập phụ. Một test còn ghi sẵn công thức sai (`w >= tau`).
  - Cách làm:
    - liệt kê mọi câu và số hiển thị, cùng điều kiện mà chúng xuất hiện;
    - kiểm tự động mọi trạng thái bằng chính các hàm mà trang gọi (lượt 3 ở mục 0: 1 809 thiết lập của trang 3, 216 ô của trang 4, 468 ô của trang đầu);
    - cho mỗi nhánh giao diện chạy ít nhất một lần (Streamlit AppTest);
    - đưa phép kiểm vào test, rồi thử đưa lại lỗi cũ để chắc test bắt được.
  - Kiểm cả ý nghĩa của câu trong từng điều kiện, không chỉ con số. Ví dụ "chấm đỏ nằm dưới đường ngang" đúng khi τ > 0 nhưng sai khi τ = 0.
