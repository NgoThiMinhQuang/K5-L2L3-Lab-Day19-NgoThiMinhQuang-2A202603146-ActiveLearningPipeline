# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt`, dùng cho baseline và cả ba vòng round0, round1, round2.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh đã duyệt; 78 box car, 6 box truck, 12 box pedestrian (96 box tổng cộng).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng `al.py init --seed 42`, giữ nguyên danh sách công cụ gợi ý. Công cụ chọn luân phiên từ các đoạn ghi và bảo đảm các ảnh trong cùng đoạn cách nhau ít nhất 3 giây, nhằm phân bố ảnh giữa các đoạn và giảm ảnh gần nhau theo thời gian. Đã duyệt đủ 20 ảnh, gồm 34 box car, 4 box truck và 5 box pedestrian.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) …

## 2. Kết quả từng phase

Bảng lấy từ `results/summary.md`, được tạo bằng `al.py summary` sau khi nhập kết quả vòng 2.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.656 | 0.796 | 0.812 | 0.804 | 0.899 | 0.387 | 0.682 |
| round0 | 20 | 0.755 | 0.871 | 0.844 | 0.857 | 0.928 | 0.625 | 0.712 |
| round1 | 35 | 0.752 | 0.830 | 0.865 | 0.847 | 0.940 | 0.568 | 0.747 |
| round2 | 50 | 0.834 | 0.796 | 0.896 | 0.843 | 0.940 | 0.833 | 0.730 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 35 / 24 / 0 / 12 / 9 | … |
| round2 | 15 / 15 | 30 / 7 / 1 / 7 / 4 | … |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) …
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? …
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) …
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? …

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? …
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? …
