# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

+ Mã số: 2A202603277
+ Link fork GitHub: https://github.com/STSGx5/K5-L2L3-Lab-Day18-TranDucKy-2A202603277-DomainGap-Augmentation.git
+ Nơi train và thiết bị (CPU/GPU): GG Colab 

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả lệnh `python scripts/lab.py labels` so với nhãn YOLO26x gán sẵn:

| Tập | Giữ nguyên | Chỉnh | Thêm | Xóa | Nhãn cuối |
|---|---:|---:|---:|---:|---|
| test_real (24 ảnh) | 99 | 5 | 0 | 39 | 90 car, 14 person (104 box) |
| real_train (30 ảnh) | 124 | 0 | 3 | 53 | 122 car, 5 person (127 box) |

Lỗi chính của nhãn gán sẵn là gán thừa, nên số box bị xóa lớn hơn nhiều so với số box thêm. Ở tập `test_real`, 18 trong 32 box `person` bị xóa: các hình người rất nhỏ, mờ hoặc bị cây che trong ảnh r011 (4 người), r015 (3 người) và r032 (2 người), cùng với những vật không phải người đi bộ. Ở r019, model gán một ô tô lớn ở góc dưới bên trái nhưng đó chính là nắp capo xe quay phim nên tôi xóa; ở r019 tôi còn xóa thêm 4 xe quá nhỏ ở xa. Tập `real_train` có 45 box `car` và 8 box `person` bị xóa, phần lớn là xe nhỏ ở xa hoặc bị che khuất, ví dụ r059 (4 xe), r057 và r062 (3 xe mỗi ảnh). Tôi chỉ thêm 3 box ở tập train, điển hình là hai người đi bộ bị bỏ sót ở r058. Vì vậy tập train chỉ còn 5 người so với 122 xe, rất lệch lớp, điều này giải thích vì sao AP50 của `person` ở các lượt sau dao động mạnh. Một ca khó quyết định là r014: ảnh có vật trắng bị cắt ở mép trái và một hình người nhỏ gần ngôi nhà ở xa, vừa nhỏ vừa lẫn nền nên khó biết có đạt ngưỡng khoảng 12×12 pixel hay không, và cuối cùng tôi xóa hết nên ảnh này không có nhãn (r034 cũng vậy). Ở r011, hình tạo dáng người đứng cạnh gốc cây bên phải cũng khó, vì không rõ đó là người đi bộ hay người đang đi xe đạp.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 55.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 42.9 | 66.4 | 19.3 | 83.0 |
| synth_only | 39.8 | 43.7 | 35.9 | 95.5 |

Model chỉ train bằng ảnh mô phỏng đạt AP50 95.5 trên ảnh synth nhưng chỉ 39.8 trên ảnh thật, nên domain gap là 95.5 − 39.8 = 55.7 điểm. Lỗi chủ yếu là bỏ sót chứ không phải đoán bừa: `synth_only` có precision 78.6 nhưng recall chỉ 31.7 trên ảnh thật, và lớp `car` chỉ đạt AP50 43.7 so với 66.4 của `real_only`. Trong `results/synth_only_misses.jpg`, ảnh r026 bỏ sót chiếc bán tải trắng lớn sát mép phải cùng nhiều xe nhỏ ở xa bên trái, còn ảnh r020 bỏ sót chiếc xe trắng bị cắt ở mép phải và các xe nhỏ phía xa, dù vẫn tìm được người đi bộ và xe gần giữa ảnh. Một khác biệt rõ giữa hai miền là ảnh thật có cảnh phức tạp hơn: nhiều xe nhỏ và dày ở xa, xe bị che hoặc bị cắt ở mép ảnh, nền lẫn cây, biển báo, nhà cửa, trong khi ảnh mô phỏng sạch hơn và chỉ có vài vật thể mỗi ảnh (cột `n_car`, `n_person` trong `data/synth.csv`). Vì vậy model synth chưa quen vật nhỏ, dày và bị che trong ảnh thật. Riêng lớp `person`, `synth_only` (35.9) lại hơn `real_only` (19.3) có thể vì 30 ảnh thật có rất ít người để học, còn ảnh synth có nhiều hơn.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng seed 0, 400 bước, imgsz 480, freeze 10 và cùng bộ nhãn đã rà. Ảnh synthetic được lấy ngẫu nhiên theo seed từ 448 ảnh, chưa lọc theo ngày/đêm, mưa hay sương. Mỗi lượt chỉ đổi một yếu tố so với lượt trước.

**thu1: 30 ảnh thật + 200 synth.** Giả thuyết: thêm ảnh mô phỏng giúp model thấy nhiều xe và người hơn nên AP50 trên ảnh thật tăng. Kết quả: AP50 thật 57.4, hơn `real_only` 14.5 điểm, trong đó person tăng từ 19.3 lên 44.2 và car từ 66.4 lên 70.6. Quyết định: giữ ý tưởng trộn, thử giảm số synth để xem có cần nhiều ảnh đến vậy không.

**thu2: 30 ảnh thật + 100 synth.** Giả thuyết: ít synth hơn sẽ giảm lệch miền nên không kém hơn. Kết quả: AP50 thật 54.2, thấp hơn `thu1` 3.2 điểm; precision của person giảm còn 38.5 (8 dự đoán sai). Quyết định: giữ 200 ảnh synth cho các lượt sau.

**thu3: thu1 + `fliplr` 0.5 và `hsv_v` 0.4 (augmentation đơn giản).** Giả thuyết: lật ngang và đổi độ sáng làm model bớt phụ thuộc ánh sáng của simulator. Kết quả: AP50 thật 55.9, thấp hơn `thu1` 1.5 điểm và precision giảm từ 75.9 xuống 67.4, nên augmentation đơn giản không giúp ở thiết lập này; chênh lệch nhỏ nên có thể chỉ là nhiễu. Quyết định: vẫn giữ làm nền cho lượt nâng cao để đo riêng tác động của việc dán vật thể.

**thu4: thu3 + dán vật thể (`offline.copies` 1, `apply_to` real, `paste_car` 3, `paste_person` 2).** Giả thuyết: dán thêm xe và người nhỏ cắt từ simulator vào ảnh thật tạo thêm vật nhỏ, dày giống ảnh thật. Kết quả: AP50 thật 59.0, cao nhất, hơn `real_only` 16.1 điểm và hơn `thu3` 3.1 điểm; recall tăng lên 66.3 và car đạt 75.0, nhưng precision của person chỉ 43.8 (9 dự đoán sai). Khi soát `results/thu4_augmented.jpg`, box vẫn khớp vật dán, nhưng một số vật dán trông thiếu thực tế: chiếc xe đỏ ở hàng trên nằm trên vỉa hè, chiếc xe đen ở hàng giữa quá lớn so với các xe ở xa trên cùng làn. Quyết định: chọn `thu4` là cấu hình tốt nhất.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 42.9 | 66.4 | 19.3 | 58.7 | 72.6 | 83.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 39.8 | 43.7 | 35.9 | 31.7 | 78.6 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 57.4 | 70.6 | 44.2 | 60.6 | 75.9 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 54.2 | 71.2 | 37.2 | 61.5 | 72.7 | 97.5 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 55.9 | 69.9 | 41.8 | 59.6 | 67.4 | 99.6 |
| thu4 | 30+200+30 | 400 | 480 | 10 | 59.0 | 75.0 | 43.1 | 66.3 | 75.8 | 99.8 |

Cấu hình đã chọn là `thu4` (30 ảnh thật, 200 ảnh synth, lật ngang và đổi độ sáng khi train, cộng 30 ảnh thật được dán thêm xe và người). Nó đạt AP50 thật 59.0, hơn `real_only` (42.9) 16.1 điểm, với car cao nhất (75.0) còn person (43.1) gần bằng `thu1` (44.2). Thêm ảnh synth vào ảnh thật (`thu1`) đã mang lại phần lớn mức tăng (+14.5), phần còn lại từ việc dán vật thể là +1.6 so với `thu1` nên khá nhỏ. Giới hạn chính: bốn thử nghiệm đều được chọn dựa trên cùng 24 ảnh thật với chỉ 104 vật, trong đó 14 người, nên chênh vài điểm (như `thu3` so với `thu1`, hay `thu4` so với `thu1`) có thể chỉ là nhiễu và cấu hình được chọn có thể hơi quá khớp với tập này. Mỗi cấu hình chỉ chạy một seed nên chưa đo được độ dao động giữa các lần train.
