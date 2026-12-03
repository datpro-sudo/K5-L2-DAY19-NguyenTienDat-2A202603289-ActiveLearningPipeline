# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định xuyên suốt baseline và các vòng `round0`, `round1`, `round2` với cấu hình 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): **30 ảnh test** (thuộc 3 đoạn ghi `R04`, `R05`, `R06`), tổng cộng **95 box** hợp lệ gồm: `car`: **74**, `truck`: **11**, `pedestrian`: **10** (có 2 ảnh không có vật đạt tiêu chí là `d19_139.jpg` và `d19_267.jpg`).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng lệnh `al.py init --seed 42` để lấy mẫu phân tầng trải đều trên toàn bộ 7 đoạn ghi của tập pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh và `R10` 2 ảnh), đồng thời đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập huấn luyện khởi tạo (20 ảnh: `car` 26, `truck` 7, `pedestrian` 8) bao phủ nhiều điều kiện ánh sáng, làn đường và mật độ giao thông khác nhau thay vì bị trùng cảnh liên tiếp khi xe dừng đèn đỏ.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Bám sát hướng dẫn gán nhãn chung và thống nhất thêm quy ước xử lý các ca biên giữa test và các vòng train: (1) Với xe pickup thùng thấp tiêu chuẩn dù nhìn từ phía sau ở cự ly gần (như `d19_084.jpg`) vẫn gán nhất quán là `car`, chỉ gán `truck` khi có thùng kín/thùng chuyên dụng cao hơn cabin (như xe tải thùng trắng ở `d19_253.jpg`, `d19_037.jpg`); (2) Loại bỏ triệt để xe buýt/xe khách cỡ lớn (`d19_084.jpg`), người đang ngồi đạp xe (`d19_253.jpg`) và thùng rác ven đường dưới bóng cây (`d19_091.jpg`); (3) Với xe ở xa sát ngưỡng 16 px (như `d19_035.jpg`, `d19_068.jpg` cao đúng 16 px và thấy rõ hình dáng xe), kiểm tra bằng tọa độ số trên editor để gán nhất quán, bỏ các chấm xe xa dưới 16 px.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.818 | 0.806 | 0.832 | 0.819 | 0.898 | 0.736 | 0.819 |
| round0 | 20 | 0.811 | 0.852 | 0.789 | 0.820 | 0.916 | 0.671 | 0.845 |
| round1 | 35 | 0.808 | 0.816 | 0.842 | 0.829 | 0.888 | 0.683 | 0.853 |
| round2 | 50 | 0.808 | 0.839 | 0.821 | 0.830 | 0.901 | 0.685 | 0.838 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 52 / 4 / 1 / 6 / 8 | `d19_091.jpg` (uncertainty `0.9191`), `d19_129.jpg` (`0.8987`): đường rợp bóng cây xen ngược sáng gắt ở giữa ảnh, hai bên lề có dãy xe đỗ nối đuôi từ gần đến rất xa kèm dãy thùng rác đen sát lề phải làm độ tin cậy các box dao động quanh 0,5. |
| round2 | 15 / 15 | 38 / 1 / 1 / 4 / 4 | `d19_271.jpg` (uncertainty `0.8840`), `d19_172.jpg` (`0.7121`): tán cây đổ bóng râm đậm bao phủ mặt đường và dãy xe đỗ sát lề phải, có xe trắng bên trong hàng rào sắt bị che khuất một phần và xe tối màu đi xa phía trước khiến model khó tách biên vật thể khỏi nền tối. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với `baseline` COCO (`yolo26n.pt` chưa tinh chỉnh), model sau 2 vòng active learning (`round2`, 50 ảnh train) cải thiện rõ **Precision tổng thể** từ `0.806` lên `0.839` (+3,3 điểm phần trăm, giảm tổng số box nhận nhầm FP từ 19 xuống 15) và tăng đều **F1** qua từng mốc (`0.819` ở baseline -> `0.820` ở round0 -> `0.829` ở round1 -> `0.830` ở round2). Xét theo AP50 từng lớp từ `baseline` đến `round2`: `pedestrian` tăng từ `0.819` lên `0.838` (đạt đỉnh `0.853` ở `round1`), `car` tăng nhẹ từ `0.898` lên `0.901` (F1 của `car` tăng từ `0.859` lên `0.877`), trong khi `truck` giảm từ `0.736` xuống `0.685` (kéo mAP50 trung bình 3 lớp giảm nhẹ từ `0.818` xuống `0.808`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện tốt nhất là `pedestrian`** (AP50 tăng +0,019 ở `round2` và +0,034 ở `round1`) cùng độ chính xác của **`car`** (Precision tăng từ `0.853` lên `0.889`): nhờ nhãn huấn luyện giúp đầu phát hiện (`freeze=23`) thích nghi tốt hơn với kích thước vật thể trên khung hình 480x300 và lọc bớt các dự đoán thừa ở vùng xa dưới 16 px.
  - **Kém nhất là `truck`** (AP50 giảm từ `0.736` ở baseline xuống `0.671` ở `round0`, sau đó phục hồi dần lên `0.683` ở `round1` và `0.685` ở `round2` khi được bổ sung thêm 15 box `truck` qua hai vòng active learning): nguyên nhân chính là số lượng mẫu `truck` trong tập train ít hơn nhiều so với `car` (22 box `truck` so với 110 box `car` sau 3 vòng) và quy ước phân lớp của bài lab khác với nhãn COCO gốc — cụ thể COCO thường gộp pickup thùng thấp vào `truck`, còn guideline bài lab quy định pickup chuẩn là `car` và bỏ hẳn xe buýt, khiến model với chỉ 50 ảnh train vẫn còn nhầm lẫn ở ranh giới giữa pickup/van/xe buýt và `truck`.
- **Lỗi theo ID ảnh** (đối chiếu `labels/test.xml`, `results/round2/test_predictions.csv` và `preview.jpg`):
  - **Ví dụ bỏ sót (FN = 17 trên toàn bộ test):** Ở ảnh `d19_042.jpg`, nhãn test có 1 `pedestrian` (`369, 132, 380, 164`) và 1 `truck` ở xa (`296, 139, 317, 161`), nhưng model chỉ phát hiện được chiếc `car` bên trái (`conf = 0.7178`) và bỏ sót cả hai vật còn lại. *Giả thuyết:* người đi bộ mặc đồ tối đứng ngay dưới bóng râm dày của hàng cây phía sau cột biển báo STOP làm độ tương phản với nền cây gần như triệt tiêu, còn chiếc xe tải trắng ở xa bị che khuất phần thân dưới và chỉ cao 22 px. Tương tự, ở `d19_035.jpg`, chiếc `car` ở xa (`186, 149, 204, 165`) cao sát ngưỡng 16 px cũng bị bỏ sót do độ phân giải đặc trưng sau khi qua backbone quá nhỏ.
  - **Ví dụ nhận nhầm (FP = 15 trên toàn bộ test):** Ở ảnh `d19_253.jpg`, model dự đoán thừa một box `pedestrian` với `conf = 0.7118` tại mép phải (`440.9, 122.8, 465.5, 181.6`). *Giả thuyết:* vị trí này thực tế là một người đang ngồi đạp xe đạp trên vỉa hè (theo guideline phải bỏ qua), nhưng nửa thân trên thẳng đứng giống người đi bộ trong khi bánh xe đạp khuất tối dưới bóng cây nên model nhận nhầm. Ngoài ra ở `d19_084.jpg`, model dự đoán nhầm chiếc xe pickup đen ở giữa làn (`132.4, 123.4, 225.2, 210.5`, nhãn thật là `car`) thành `truck` (`conf = 0.8715`) và bắt thừa thêm 1 box `truck` (`conf = 0.3178`) lên chiếc xe khách cỡ lớn bên phải (vật cần bỏ qua) do hình khối đuôi xe vuông lớn tương đồng với xe tải.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Ở vòng 0, 20 ảnh chọn theo seed phân tầng có nhiều cảnh thoáng, đủ sáng, ít vật thể chồng lấn (trung bình ~2 box/ảnh: 41 box/20 ảnh). Ngược lại, ở vòng 1 và vòng 2, cơ chế chọn theo độ bất định `1 - |2c - 1|` tự động tập trung vào những khung hình đông phương tiện, ngược sáng, bóng râm gắt, xe đỗ san sát hoặc có vật dễ gây nhầm lẫn (mật độ tăng vọt lên 63 box/15 ảnh ở vòng 1, trong đó riêng `truck` có tới 12 box). Qua hai vòng, số thao tác phải chỉnh sửa so với pre-label cũng giảm rõ từ 19 thao tác ở `round1` (chỉnh 4, đổi lớp 1, thêm 6, xóa 8) xuống còn 10 thao tác ở `round2` (chỉnh 1, đổi lớp 1, thêm 4, xóa 4), cho thấy gợi ý của model ngày càng sát quy chuẩn gán nhãn hơn.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Quy mô 30 ảnh từ chỉ 3 đoạn ghi (`R04`, `R05`, `R06`) có phương sai đánh giá cao và chưa đại diện hết các điều kiện thời tiết, ban đêm hay góc quay khác. Đặc biệt, số lượng nhãn thật của lớp thiểu số rất nhỏ (`truck` chỉ có 11 box và `pedestrian` chỉ có 10 box), nên chỉ cần thay đổi 1 dự đoán đúng/sai (tương đương ~9–10% Recall của lớp đó) đã kéo theo biến động lớn trên AP50 của lớp và làm mAP50 dao động nhẹ 0,003–0,010 giữa các vòng mà chưa chắc phản ánh sự suy giảm năng lực tổng quát hóa thực sự.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng ở **`round2`** (tổng 50 ảnh train) vì đã hoàn thành đầy đủ hai vòng active learning bắt buộc, chỉ số F1 đã tăng ổn định lên `0.830` và lượng chỉnh sửa trên pre-label đã giảm gần một nửa so với vòng 1. Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp `round3` và bổ sung thêm các ảnh khó chứa pickup, van, xe buýt và người đi xe đạp để model phân biệt sắc nét hơn ranh giới `car` / `truck` / nền; (2) tách một tập validation nhỏ riêng biệt từ pool (không chạm vào bộ test) để thử nghiệm mở khóa thêm một vài tầng cuối trước detection head (giảm `freeze`) hoặc so sánh với `yolo26s.pt` nhằm cải thiện khả năng phát hiện các vật nhỏ ở xa sát ngưỡng 16 px.
