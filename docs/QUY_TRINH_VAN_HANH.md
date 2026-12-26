# Quy trình sử dụng cho người vận hành

Hệ thống hỗ trợ ra quyết định nhận ảnh của một đợt bay drone và trả về danh sách ô phải phun, ô không phun và ô cần người kiểm tra. Hệ thống chỉ hỗ trợ; người phụ trách ruộng quyết định cuối cùng.

Ba vai trò: **người vận hành** (chạy hệ thống, xem lại quyết định, lấy bản đồ phun), **người kiểm tra** (ra ruộng xem các ô CHƯA CHẮC rồi ghi kết quả) và **kỹ thuật viên** (cập nhật mô hình và hai ngưỡng). Một người có thể giữ nhiều vai trò: thêm tên một lần cho mỗi vai trò.

## 1. Kiểm tra điều kiện trước khi dùng

- Mô hình tìm cỏ và hai ngưỡng hiện có được làm từ bộ dữ liệu WeedsGalore: ruộng ngô non ở Đức, drone DJI P4 Multispectral bay cao 5 m.
- Nếu đổi ruộng, cây trồng, máy ảnh hoặc độ cao bay thì kết quả tìm cỏ có thể kém đi, và giới hạn sai 10% không còn được bảo đảm. Trước khi dùng thật, phải gán nhãn cỏ cho một số ô chọn ngẫu nhiên trên ruộng mới, xem mô hình có tìm đúng không, rồi hiệu chỉnh lại hai ngưỡng. Cần ít nhất 9 ô cần phun và 9 ô không cần phun, nên có nhiều hơn. Kỹ thuật viên làm việc này ở trang "Mô hình và hai ngưỡng": upload năm dải của mỗi ô ảnh kèm ảnh nhãn `<mã ô ảnh>.png` (8 bit; 0 là đất, 1 là cây trồng, 2–5 là cỏ), rồi bấm "Hiệu chỉnh và lưu". Trang báo mIoU của mô hình trên các ô ảnh đó và cảnh báo khi quá ít ô.

## 2. Bay và chuẩn bị ảnh

1. Bay cao 5 m, dừng lại khi chụp, chụp đủ 5 dải: đỏ (R), lục (G), lam (B), cận hồng ngoại (NIR), rìa đỏ (RE). Ở độ cao này mỗi điểm ảnh là 2,5 mm.
2. Dùng ảnh gốc của drone, không dùng ảnh ghép toàn ruộng, vì mô hình học trên ảnh gốc. Với mỗi ảnh, căn khớp 5 dải (chúng lệch nhau vài điểm ảnh) rồi cắt ô vuông 600 × 600 điểm ảnh ở giữa. Mỗi ô ảnh là 1,5 m × 1,5 m. Không chỉnh màu hay độ sáng. Hệ thống chưa làm bước này: cần người biết xử lý ảnh làm trước, theo tài liệu "P4 Multispectral Image Processing Guide" của DJI.
3. Chọn các ô ảnh không chồng lên nhau, để mỗi chỗ trên ruộng chỉ có một quyết định. **Phần đất không nằm trong ô ảnh nào thì không có quyết định; đừng coi đó là KHÔNG PHUN.** Muốn phủ kín ruộng thì tâm hai ảnh kề nhau phải cách nhau khoảng 1,5 m.
4. Lưu mỗi dải thành một file PNG 16 bit, đặt tên `<mã ô ảnh>_R.png`, `_G.png`, `_B.png`, `_NIR.png`, `_RE.png`. Mã ô ảnh nên có ngày bay và tên ruộng, ví dụ `2026-12-14_ruongA_001`, để không lẫn hai đợt bay.
5. Với mỗi mã ô ảnh, ghi lại chỗ nằm ngoài ruộng và **đầu ảnh (mép trên) quay về hướng nào**. Thiếu hướng thì ra ruộng không biết ô số 1 ở góc nào. GPS của điện thoại thường lệch tới khoảng 5 m ([GPS.gov](https://archive.gps.gov/systems/gps/performance/accuracy/)), còn ô ảnh chỉ rộng 1,5 m, nên GPS chỉ giúp tới gần. Muốn tìm đúng ô ảnh thì cắm cọc đánh dấu, hoặc so cây và đá trên bản đồ với mặt ruộng.

## 3. Chạy hệ thống

1. Mở hệ thống: trong File Explorer, mở thư mục của dự án, gõ `powershell` vào thanh địa chỉ rồi nhấn Enter. Ở cửa sổ hiện ra, gõ `.venv\Scripts\streamlit run demo/app.py` rồi nhấn Enter. Trình duyệt tự mở trang (nếu không, mở http://localhost:8501). Không đóng cửa sổ đó khi đang dùng. Việc cài đặt chỉ làm một lần, theo `README.md`.
2. Mở trang "Xử lý cả đợt bay", chọn "Upload ảnh của đợt bay", rồi chọn mọi file PNG của đợt bay, hoặc file zip chứa chúng (mỗi zip tối đa 200 MB, khoảng 90 ô ảnh). Đợt bay lớn hơn thì chia thành nhiều lần chạy, mỗi lần khoảng 90 ô ảnh, để máy đủ bộ nhớ.
3. Xem số ô ảnh trang đếm được có đúng số ô ảnh đã chụp không. Ô ảnh nào thiếu dải, sai kích thước hoặc không phải ảnh 16 bit thì trang báo tên và chưa cho chạy.
4. Ghi tên ruộng, rồi bấm nút "Chạy … ô ảnh". Trên laptop của đề tài, mỗi ô ảnh mất khoảng 3 giây. Hệ thống cho mô hình chấm lại các ô CHƯA CHẮC (thêm khoảng 10 giây mỗi ô) và các ô PHUN sát ngưỡng, tức các ô mà bỏ 1–2 vùng cỏ 5 cm là hết PHUN (thêm khoảng 12 giây mỗi ô). Cần nhanh thì tắt phần chấm lại: quyết định không đổi, chỉ lời giải thích kém chính xác hơn. Tải lại trang (F5) khi đang chạy thì phải chạy lại từ đầu.
5. Tải hai file để mang ra ruộng: danh sách ô (Excel) và bản đồ các ô ảnh (zip). Kết quả đã chạy xong được lưu trên máy (thư mục `data/he_thong/`), nên có thể tải lại sau ở trang "Kiểm tra và lập bản đồ phun".
6. Mở sheet "Tóm tắt" của file Excel, xem dòng "Ảnh đã xử lý" có đúng các ô ảnh của ruộng mình không.

## 4. Ra ruộng và lập bản đồ phun

1. **Kiểm tra các ô CHƯA CHẮC trước.** Mở sheet "CHƯA CHẮC", tìm ô ảnh theo vị trí đã ghi, rồi đứng quay mặt theo hướng đầu ảnh: ô số 1 ở góc trái phía xa, số tăng từ trái sang phải rồi từ xa về gần, như trên bản đồ. Xem các khung trắng có số trước, vì đó là chỗ máy nghi có cỏ, rồi xem cả ô. Cỏ che từ 2,5 cm² trở lên (cỡ 1,6 cm × 1,6 cm) thì ghi PHUN, ít hơn thì ghi KHÔNG PHUN.
2. **Ghi kết quả vào hệ thống.** Mở trang "Kiểm tra và lập bản đồ phun", chọn đợt bay và tên mình, chọn PHUN hoặc KHÔNG PHUN cho từng ô CHƯA CHẮC rồi bấm "Ghi vào nhật ký". Ghi nhầm thì ghi lại: lần ghi cuối có hiệu lực, các lần trước vẫn còn trong nhật ký.
3. **Lấy bản đồ phun cuối cùng.** Khi không còn ô CHƯA CHẮC, người vận hành xem lại, đổi quyết định của ô nào thấy không đúng, rồi tải bản đồ phun (Excel và ảnh). Còn ô CHƯA CHẮC thì hệ thống chưa cho tải.
4. **Phun** các ô ở sheet "PHUN" của bản đồ phun cuối cùng.
5. Phun sớm sau khi bay, vì cỏ lên rất nhanh: trên ruộng của WeedsGalore, từ 25/5 đến 30/5 số ô KHÔNG PHUN giảm từ 31 xuống 4 (trong 72 ô).

## 5. Những việc hệ thống chưa làm

- Chưa tự căn khớp dải phổ, cắt ảnh, gắn tọa độ hay điều khiển máy phun.
- Chưa được thử ngoài ruộng thật, mới đánh giá trên dữ liệu công khai. Giới hạn sai 10% tính chung cho cả ba đợt bay trước ngày phun; riêng đợt 25/5, hệ thống bỏ sót 12 trong 52 ô cần phun.
- Laptop chỉ hợp với mảnh nhỏ. 1 ha có khoảng 4.444 ô ảnh, tức khoảng 50 lần chạy; laptop cần khoảng 27 đến 34 giờ nếu 4–8% số ô là CHƯA CHẮC và 13–15% là PHUN sát ngưỡng, như trên ảnh WeedsGalore, hoặc khoảng 4 giờ nếu tắt phần chấm lại. GPU T4 trên Colab nhanh hơn nhiều (ước tính khoảng 38 đến 44 phút cho 1 ha, kể cả chấm lại), nhưng chưa có bản chạy trên GPU cho người vận hành.
