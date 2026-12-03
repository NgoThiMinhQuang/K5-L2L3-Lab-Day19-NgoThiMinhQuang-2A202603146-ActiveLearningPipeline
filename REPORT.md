# Báo cáo Day 19 · Active learning

Báo cáo dựa trên nhãn đã duyệt, các ZIP kết quả Colab và việc đối chiếu ảnh với dự đoán. Các giải thích nguyên nhân bên dưới là giả thuyết, chưa được kiểm chứng bằng thí nghiệm riêng.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt`, dùng cho baseline và cả ba vòng round0, round1, round2.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh đã duyệt; 78 box car, 6 box truck, 12 box pedestrian (96 box tổng cộng).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng `al.py init --seed 42`, giữ nguyên danh sách công cụ gợi ý. Công cụ chọn luân phiên từ các đoạn ghi và bảo đảm các ảnh trong cùng đoạn cách nhau ít nhất 3 giây, nhằm phân bố ảnh giữa các đoạn và giảm ảnh gần nhau theo thời gian. Đã duyệt đủ 20 ảnh, gồm 34 box car, 4 box truck và 5 box pedestrian.
- **Quy ước bổ sung**: N/A — không ghi nhận quy ước riêng ngoài `docs/GUIDELINE.md`. Pickup thùng tiêu chuẩn có giá chở đồ vẫn là `car`; rơ-moóc không được gán; box chỉ bao phần nhìn thấy và cao từ 16 px trên ảnh gốc. Áp dụng cùng hướng dẫn cho test và các vòng train.
- **Dữ liệu train**: pool có 258 ảnh; đã dùng 20 ảnh round0, thêm 15 ảnh round1 và 15 ảnh round2, tổng 50 ảnh khác nhau. Số box của từng lô lần lượt là 43 (34 car, 4 truck, 5 pedestrian), 71 (65 car, 3 truck, 3 pedestrian) và 45 (37 car, 2 truck, 6 pedestrian).
- **Quy trình so sánh**: test được commit chốt trước kết quả model và giữ nguyên. Mỗi vòng khởi tạo lại từ cùng weight COCO, train trên toàn bộ nhãn tích lũy; cấu hình 50 epoch, imgsz=640, batch=8, freeze=23, AdamW, lr0=0.001, seed=19. Các lượt chạy ghi nhận Ultralytics 8.4.215 và Torch 2.14.1+cpu.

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

Số ảnh lấy từ `selections/roundN.txt`; thống kê box lấy từ `labels/roundN.edits.json`. Cả hai vòng đều duyệt hết danh sách model chọn. Điểm bất định lấy từ `results/round0/scores.csv` cho round1 và `results/round1/scores.csv` cho round2.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 35 / 24 / 0 / 12 / 9 | `d19_097.jpg`: uncertainty=0.8716, có 6 dự đoán ở conf từ 0.05. Ảnh giao lộ có xe nhỏ, xe chồng lấp và xe cắt mép; đây là giả thuyết khiến việc định vị thiếu chắc chắn. Đối chiếu nhãn cho thấy 6 box gợi ý được sửa thành 5 box cuối. |
| round2 | 15 / 15 | 30 / 7 / 1 / 7 / 4 | `d19_088.jpg`: uncertainty=0.6959, có 9 dự đoán ở conf từ 0.05 nhưng chỉ 4 box gợi ý đạt conf 0.25. Ảnh giao lộ rộng có vật nhỏ ở xa; nhãn cuối bổ sung một pedestrian tại (287,134)-(295,153), cao 19 px. Kích thước nhỏ là giả thuyết cho việc model bỏ sót người này trong pre-label. |

Không thực hiện vòng 3. Giữ `selections/round3.txt` và `prelabels/round3.xml` do round2 sinh ra theo hướng dẫn nộp bài. Các thống kê giữ/chỉnh/đổi lớp/thêm/xóa là kết quả ghép box của công cụ, không phải số lần thao tác chuột.

## 4. Phân tích

**So sánh với baseline COCO.** mAP50 tăng từ 0.6559 lên 0.8344, tương đương khoảng 17.85 điểm phần trăm. AP50 car tăng từ 0.8986 lên 0.9399 (+4.13 điểm phần trăm); truck từ 0.3867 lên 0.8333 (+44.66); pedestrian từ 0.6822 lên 0.7299 (+4.77). Đây là kết quả trên bộ test đã chốt, không phải tỷ lệ đúng của mọi dự đoán ngoài thực tế.

Truck cải thiện AP50 nhiều nhất; car cải thiện ít nhất vì baseline car đã cao. Pedestrian có AP50 cuối thấp nhất. Một giả thuyết là việc sửa nhãn theo đúng quy ước lớp giúp đầu phát hiện thích nghi với bài, còn người nhỏ và trong bóng râm vẫn khó phát hiện. Tuy nhiên test chỉ có 6 box truck và 12 box pedestrian nên chưa thể kết luận mức tăng này ổn định.

**Các vòng không tăng đều và các chỉ số có đánh đổi.** mAP50 round1 giảm nhẹ từ 0.7549 xuống 0.7518: AP50 car và pedestrian tăng nhưng truck giảm từ 0.6250 xuống 0.5682. Đến round2, truck đạt 0.8333, car gần như giữ nguyên 0.9399 và pedestrian giảm từ 0.7466 xuống 0.7299. Ở ngưỡng confidence 0.25, recall tổng tăng từ 0.8125 ở baseline lên 0.8958, trong khi precision cuối 0.7963 gần baseline 0.7959. So với round1, round2 phát hiện được nhiều vật hơn nhưng cũng có thêm dự đoán không khớp nhãn. F1 round2 là 0.8431, thấp hơn round0 0.8571 dù mAP50 cao hơn. AP50 đánh giá cả thứ hạng confidence, còn precision/recall/F1 trong bảng được tính tại một ngưỡng cố định nên không nhất thiết tăng cùng nhau.

**Ví dụ bỏ sót — `d19_042.jpg`, round2.** Test có hai box pedestrian tại (369,133)-(380,166) và (385,137)-(393,165). Trong `results/round2/test_predictions.csv` không có dự đoán pedestrian khớp hai box này ở confidence từ 0.25. Quan sát ảnh cho thấy người ở vỉa hè bên phải, trong vùng tối dưới cây. Giả thuyết là thân người hẹp, ít tương phản và hòa với cây/cột làm model không phát hiện đủ chắc chắn. Bỏ sót ở đây được xác định tại ngưỡng 0.25, không khẳng định model không có dự đoán yếu hơn.

**Ví dụ nhận nhầm theo phép ghép box — `d19_096.jpg`, round2.** Dự đoán car confidence=0.4178 tại (230.2,148.1)-(247.6,170.2) không khớp box test car tại (234,145)-(257,169): IoU khoảng 0.436, dưới 0.50. Đối chiếu ảnh cho thấy xe nhỏ trong dãy xe đỗ; box dự đoán lệch trái và không bao đủ vật. Giả thuyết là xe xa, bị che và sát xe khác làm sai vị trí. Đây là lỗi định vị: dự đoán được tính FP và nhãn không được ghép thành TP, dù vùng ảnh vẫn có xe; không phải một vật hoàn toàn tưởng tượng. Các tổng FP/FN trong metrics còn bao gồm những lỗi khác.

Ở round2, thống kê tại confidence 0.25 là car: TP=73, FP=17, FN=5; truck: TP=5, FP=1, FN=1; pedestrian: TP=8, FP=4, FN=4. Tổng TP=86, FP=22, FN=10. Các con số lấy từ `results/round2/metrics.json`. CSV chỉ lưu dự đoán từ 0.25 nên không dùng CSV để tính lại toàn bộ AP50, vốn còn dùng dự đoán confidence thấp hơn.

**Ảnh active learning so với vòng 0.** Vòng 0 dùng danh sách seed 42 trải giữa các đoạn ghi, không dựa vào dự đoán model. Hai vòng sau ưu tiên bất định: confidence box gần 0.5, tính trên tối đa ba box bất định nhất; đồng thời lọc ảnh gần nhau theo thời gian và hình ảnh. Ví dụ `d19_097.jpg` có xe chồng lấp/cắt mép, `d19_088.jpg` có người nhỏ bị thiếu pre-label. Các ảnh này cung cấp lỗi cụ thể để kiểm sửa. Pre-label giảm việc vẽ lại box đúng nhưng vẫn cần rà toàn ảnh: round1 phải thêm 12, xóa 9 box; round2 thêm 7, xóa 4 box. Chưa có đối chứng chọn ngẫu nhiên với cùng số ảnh qua nhiều seed nên không thể quy toàn bộ mức tăng cho chiến lược active learning; lượng dữ liệu train cũng tăng từ 20 lên 50 ảnh.

## 5. Giới hạn

- **Phạm vi test**: chỉ 30 ảnh từ ba đoạn ghi, cùng nguồn dữ liệu lái xe và kích thước 480 x 300. Kết quả chưa đại diện cho thời tiết, ban đêm, địa điểm và camera khác. Ảnh trong cùng đoạn có thể tương quan; số vật mỗi lớp mất cân bằng (78 car, 6 truck, 12 pedestrian). Một vài box có thể làm AP của lớp ít mẫu biến động mạnh. Chưa đo khoảng tin cậy hay lặp lại nhiều seed.
- **Giới hạn nhãn**: nhãn thủ công có thể có sai lớp, thiếu vật hoặc box lệch; checker kiểm tính hợp lệ và tính nhất quán của tệp, không bảo đảm mọi vật được gán đúng. Khi đối chiếu sau train, vùng (312,148)-(358,164) ở `d19_253.jpg` có nhãn test pedestrian nhưng hình ảnh trông giống xe và model dự đoán car. Đây là điểm nghi ngờ về nhãn cần ghi nhận, không tự coi là lỗi model chắc chắn. Giữ nguyên bộ test đã chốt và toàn bộ số liệu; nếu rà lại trong một thí nghiệm tương lai, phải tạo phiên bản test riêng và đánh giá lại tất cả model trên cùng phiên bản đó.
- **Thiết kế thí nghiệm**: cùng test, weight và cấu hình cho phép đối chiếu các vòng nhưng chưa tách riêng tác động của tăng dữ liệu, sửa nhãn và cách chọn ảnh. Confidence gần 0.5 chỉ là tiêu chí chọn mẫu, không chứng minh ảnh đó hữu ích nhất. Không dùng điểm test để chọn lại cấu hình hay sửa bộ test.
- **Điểm dừng**: dừng sau round2 vì đã hoàn thành hai vòng active learning bắt buộc và 50 ảnh train đã duyệt. `models/final.pt` là bản sao model round2, vòng cuối đã train và nhập kết quả; không chọn vòng theo điểm test. Round3 là tự chọn và chưa gán/train.
- **Nếu có thêm hai giờ**: ưu tiên rà nhãn train, nhất là các trường hợp car/truck và người nhỏ; thử vòng 3 từ danh sách model đã chọn nếu đủ thời gian; lập đối chứng chọn ngẫu nhiên với cùng ngân sách ảnh và cấu hình. Thu thập thêm test độc lập, đa dạng và rà nhãn trước khi chốt cho thí nghiệm mới; không thay test hiện tại để cải thiện điểm đã đo.
