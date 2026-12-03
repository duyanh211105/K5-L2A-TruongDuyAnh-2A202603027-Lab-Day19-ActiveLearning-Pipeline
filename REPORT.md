# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (trọng số tiền huấn luyện COCO, dùng thống nhất cho baseline, `round0`, `round1`, `round2` với cấu hình 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh cố định (đã chốt SHA-256 trước khi chạy baseline và train), gồm tổng cộng **100 box**: **84 `car`**, **6 `truck`**, **10 `pedestrian`** (4 ảnh không có vật đạt ngưỡng chiều cao ≥ 16 px nhưng vẫn được duyệt).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng `python tools/al.py init --seed 42` để lấy 20 ảnh hợp lệ trải đều qua các đoạn ghi khác nhau trong `data/pool/images/`, đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách lấy mẫu phân tầng theo đoạn ghi giúp tập huấn luyện ban đầu bao phủ đa dạng bối cảnh ánh sáng (ngược sáng, bóng râm, ngoài trời), mật độ giao thông và có đủ cả ba lớp (`car`: 32, `truck`: 5, `pedestrian`: 4) ngay từ vòng đầu.
- **Quy ước tôi tự thêm khi gán nhãn**: Áp dụng chặt chẽ `docs/GUIDELINE.md` và thống nhất thêm một số điểm xử lý nhất quán cho cả test lẫn mọi vòng train:
  - Xe bán tải thùng hở chuẩn luôn gán `car` (`d19_037.jpg`, `d19_084.jpg`, `d19_184.jpg`, `d19_212.jpg`, `d19_220.jpg`, `d19_060.jpg`, `d19_051.jpg`); chỉ gán `truck` khi lắp thùng chuyên dụng/hộp dụng cụ cao hơn cabin (`d19_070.jpg`, `d19_173.jpg`).
  - Rơ-moóc đứng riêng hoặc rơ-moóc khung lưới che khuất xe kéo bị bỏ hoàn toàn (`d19_220.jpg`, `d19_007.jpg`, `d19_047.jpg`, `d19_060.jpg`, `d19_127.jpg`, `d19_264.jpg`, `d19_286.jpg`, `d19_051.jpg`).
  - Loại bỏ hoàn toàn xe buýt (`d19_084.jpg`, `d19_156.jpg`, `d19_093.jpg`), người ngồi trong xe (`d19_084.jpg`), người đang đạp xe (`d19_253.jpg`), phần nắp capo/mặt đường sát đáy ảnh (`d19_160.jpg`, `d19_272.jpg`, `d19_116.jpg`, `d19_271.jpg`) và mảnh xe quá hẹp ở sát mép không rõ hình dạng (`d19_045.jpg`).
  - Xe nhìn thẳng đầu/đuôi ở xa không phân biệt rõ thân kín hay cửa kính bên được gán `car` (`d19_042.jpg`, `d19_088.jpg`).

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.680 | 0.816 | 0.800 | 0.808 | 0.899 | 0.474 | 0.667 |
| round0 | 20 | 0.746 | 0.856 | 0.830 | 0.843 | 0.933 | 0.719 | 0.587 |
| round1 | 35 | 0.773 | 0.853 | 0.870 | 0.861 | 0.937 | 0.719 | 0.663 |
| round2 | 50 | 0.820 | 0.859 | 0.850 | 0.854 | 0.942 | 0.738 | 0.779 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 38 / 18 / 0 / 14 / 10 | `d19_286.jpg` (uncertainty `0.9051`, 5 box): có đồng thời xe bán tải, rơ-moóc khung lưới giữa đường và người đi bộ dưới bóng cây nên độ tin cậy dao động quanh `0,5`. `d19_177.jpg` (`0.8545`): dãy xe đỗ xa chồng lấn và thân cây tối màu dễ nhầm thành `pedestrian`. |
| round2 | 15 / 15 | 37 / 0 / 1 / 4 / 7 | `d19_088.jpg` (uncertainty `0.8158`, 9 box): giao lộ nhiều xe nhỏ và người đi bộ cao 19 px đứng sát cột đèn. `d19_173.jpg` (`0.5728`): ảnh ngược sáng mạnh có xe bán tải lắp thùng kín cao hơn cabin nằm sát ranh giới giữa `car` và `truck`. |

Nhận xét xu hướng chỉnh sửa pre-label: từ `round1` sang `round2`, số box phải chỉnh tọa độ giảm từ 18 xuống 0, số box bị bỏ sót phải thêm giảm từ 14 xuống 4, và số box nhiễu phải xóa giảm từ 10 xuống 7, cho thấy chất lượng gợi ý của model cải thiện rõ rệt sau mỗi vòng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO**:
  - Tổng thể **mAP50** tăng liên tục qua mọi vòng: từ `0.680` (baseline) → `0.746` (`round0`, +0.066) → `0.773` (`round1`, +0.093) → `0.820` (`round2`, **+0.140**). Precision tăng từ `0.816` lên `0.859`, Recall tăng từ `0.800` lên `0.850`, F1 tăng từ `0.808` lên `0.854`.
  - Theo từng lớp từ baseline đến `round2`: `car` tăng `0.899` → `0.942` (+0.043), `truck` tăng `0.474` → `0.738` (+0.264), `pedestrian` tăng `0.667` → `0.779` (+0.112).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất**: `truck` (+0.264 AP50, từ `0.474` lên `0.738`). Ở baseline COCO, model có tới 9 FP cho `truck` (precision chỉ `0.400`) do quy ước COCO xếp xe bán tải (pickup) và rơ-moóc vào `truck`. Khi được fine-tune theo guideline của bài lab, model giảm mạnh các dự đoán sai trên pickup/rơ-moóc nên AP50 tăng vọt ngay từ `round0` (`0.719`) và đạt `0.738` ở `round2`.
  - **Cải thiện ít nhất theo độ tăng tuyệt đối là `car` (+0.043)** vì baseline COCO đã rất mạnh sẵn ở lớp phổ biến này (`0.899`), tuy nhiên `car` vẫn đạt AP50 cao nhất (`0.942`). **Lớp có AP50 thấp nhất sau cùng vẫn là `truck` (`0.738`)** (và `pedestrian` có recall thấp nhất ở ngưỡng 0,25 là `0.500` với 5/10 FN), do số mẫu huấn luyện của hai lớp hiếm này rất ít (tổng 50 ảnh train chỉ có 12 box `truck` và 10 box `pedestrian` so với 131 box `car`). Đáng chú ý, `pedestrian` giảm tạm thời ở `round0` (`0.667` → `0.587`) khi mới có 4 box train, nhưng nhờ active learning chọn thêm ảnh có người đi bộ ở `round1` và `round2`, AP50 đã bật tăng lên `0.779`.
- **Lỗi theo ID ảnh** (ở mô hình cuối `round2` trên bộ test):
  - **Ví dụ bỏ sót (FN)**: `d19_042.jpg` — bỏ sót 1 `pedestrian` tại `[368.5, 131.7, 379.8, 165.2]` (cao ~33 px, rộng ~11 px). *Giả thuyết*: người đi bộ đứng trong vùng bóng râm đậm sát cột biển báo trên vỉa hè, độ tương phản với hậu cảnh thấp và tập train mới chỉ có 10 mẫu `pedestrian` nên model chưa đủ tự tin vượt ngưỡng `conf >= 0,25`.
  - **Ví dụ nhận nhầm (FP)**: `d19_037.jpg` — nhận nhầm 1 chiếc xe bán tải trắng (ground truth là `car`) thành `truck` tại `[164.1, 125.0, 411.1, 213.9]` với `conf = 0.8829` (đồng thời gây 1 FN cho `car`). *Giả thuyết*: ảnh chụp góc ngang cỡ lớn của pickup vốn rất giống khuôn mẫu `truck` trong trọng số tiền huấn luyện COCO, trong khi cấu hình `freeze=23` chỉ cập nhật đầu phát hiện trên 50 ảnh nên thiên kiến COCO ở các mẫu pickup kích thước lớn vẫn chưa bị xóa hoàn toàn. (Ngoài ra, ở `d19_084.jpg`, model cũng nhận nhầm hai xe buýt thành `truck` với `conf = 0.395` và `0.304`).
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Vòng 0 chọn ngẫu nhiên phân tầng theo đoạn ghi nên có nhiều khung hình đường thoáng, ít vật thể (trung bình ~2,05 box/ảnh, 4/20 ảnh rỗng).
  - Ngược lại, ở vòng 1 và vòng 2, cơ chế chọn theo độ bất định (`1 - |2c - 1|`) tập trung mạnh vào các khung hình khó và giàu thông tin: mật độ xe dày/chồng lấn (`d19_008.jpg`, `d19_088.jpg`, `d19_177.jpg`), ngược sáng hoặc bóng râm mạnh (`d19_173.jpg`, `d19_089.jpg`, `d19_193.jpg`), và các trường hợp biên dễ nhầm theo guideline như xe bán tải, rơ-moóc khung lưới, xe buýt và người đi bộ nhỏ (`d19_286.jpg`, `d19_060.jpg`, `d19_051.jpg`, `d19_015.jpg`). Nhờ đó mỗi ảnh được gán thêm ở vòng 1–2 mang lại hiệu quả cải thiện rõ rệt hơn so với lấy mẫu ngẫu nhiên.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả như thế nào?**
  - Cỡ mẫu rất nhỏ đối với hai lớp hiếm: chỉ có **6 box `truck`** và **10 box `pedestrian`** trên toàn bộ test. Chỉ một hoặc hai dự đoán đúng/sai thay đổi cũng làm AP50 hoặc Recall của lớp đó biến động 10–17 điểm phần trăm, nên độ biến thiên (variance) cao.
  - Ba đoạn ghi có bối cảnh đường phố và điều kiện ánh sáng tương đối gần nhau (ban ngày, đường đô thị/ngoại ô tại cùng khu vực), chưa đại diện cho ban đêm, trời mưa hay cao tốc đông đúc; do đó mAP50 cao trên 30 ảnh test chưa đảm bảo khả năng tổng quát hóa ngoài miền dữ liệu này.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **vòng 2 (`round2`, 50 ảnh train)** vì đã hoàn thành đầy đủ lộ trình chính của bài lab (baseline + `round0` + `round1` + `round2`), mAP50 tăng ổn định lên `0.820` và chất lượng pre-label đã hội tụ tốt.
  - Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp **vòng 3** (đã có sẵn `selections/round3.txt` gồm 15 ảnh do `round2` chọn) để bổ sung thêm mẫu khó cho `truck` và `pedestrian`; (2) kiểm tra phân bố lớp trong pool còn lại để ưu tiên bổ sung thêm các trường hợp pickup cỡ lớn, xe buýt (làm mẫu âm cho `truck`) và người đi bộ ở xa trong bóng râm; (3) thử nghiệm riêng (ngoài bảng so sánh chính) một cấu hình mở khóa thêm vài tầng cuối hoặc tăng nhẹ trọng số loss cho lớp hiếm để giảm FP giữa pickup/buýt và `truck`.
