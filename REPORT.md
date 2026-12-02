# Báo cáo Day 18

Họ và tên: Phi Minh Quan
Mã số: 2A202603081
Link fork GitHub: https://github.com/minhquanphi04-AIVinUni/K5-L2-Lab-Day18-PhiMinhQuan-2A202603081-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): máy cá nhân, Apple M1 Pro, RAM 16 GB, GPU qua PyTorch MPS; Python 3.12, Ultralytics 8.4.214. Có sử dụng trợ giúp AI để rà nhãn, thực thi thí nghiệm và tổng hợp báo cáo; các số liệu bên dưới được tính từ kết quả chạy local, không phải số liệu giả lập.

## 1. Dữ liệu và rà nhãn

Rà toàn bộ 24 ảnh `test_real` và 30 ảnh `real_train` trước khi chạy thí nghiệm. `person` chỉ gồm người đứng/đi bộ; loại người đang đi xe đạp hoặc xe máy. `car` gồm ô tô, SUV, bán tải, van và xe tải, không gồm xe buýt. Box chỉ bao phần nhìn thấy. Với ngưỡng vật nhỏ khoảng 12×12 px, dùng cách lọc diện tích 144 px² của `scripts/lab.py`; do đó một người cao, hẹp vẫn có thể được giữ nếu đủ diện tích và nhận diện được.

| Tập | car | person | Giữ | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 109 | 24 | 122 | 9 | 2 | 12 |
| real_train (30 ảnh) | 137 | 13 | 145 | 2 | 3 | 30 |

Các số trên do lệnh `python scripts/lab.py labels` tính theo phép ghép IoU, nên số thao tác thủ công có thể khác số “chỉnh/thêm/xóa” mà công cụ đối chiếu. Nhật ký thay đổi ở [results/label_review.csv](results/label_review.csv); ảnh soát là [test_labels.jpg](results/test_labels.jpg) và [train_labels.jpg](results/train_labels.jpg).

Lỗi lặp lại nhiều nhất là nhận phần nắp ca-pô/phản chiếu của xe gắn camera ở đáy ảnh thành xe khác, ví dụ `r045.jpg`, `r047.jpg`, `r053.jpg` và `r061.jpg`. Những box này đã được xóa. Ở `r011.jpg`, hai người đang đi xe đạp bên phải bị gán `person` nên loại, còn người đứng phía sau xe chính được bổ sung. `r058.jpg` có người qua đường bị bỏ sót và box người chỉ phủ phần dưới, đã thêm và chỉnh phần thân. Một ca khó là `r077.jpg`: van sau chiếc Prius chỉ còn lộ mái và mép bên, vì vậy thu box về phần nhìn thấy thay vì giữ toàn xe suy đoán. Nhãn simulator và ảnh gốc không bị sửa.

Tập train có ít người hơn xe (13 person so với 137 car) nên số liệu AP người sẽ nhạy với vài trường hợp. `test_real` chỉ dùng đánh giá/chọn cấu hình; không đưa vào train, không lấy màu hay cắt vật thể từ tập này. Bộ nhãn đã chốt giữ nguyên trong tất cả các lượt.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 63.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 48.6 | 60.9 | 36.4 | 86.6 |
| synth_only | 36.5 | 48.7 | 24.4 | 99.8 |

Gap được tính đúng trên cùng model `synth_only`: 99.8 − 36.5 = 63.3 điểm AP50. Đây không phải độ chênh giữa hai baseline. `synth_only` thấp hơn `real_only` 12.1 điểm trên ảnh thật, dù gần hoàn hảo trên tập mô phỏng. Kết quả cho thấy khả năng nhận diện tốt trong simulator không đảm bảo chuyển sang ảnh đường thật.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), `r028.jpg` có nhiều xe đỗ sát nhau và người băng qua bị bỏ sót; `r032.jpg` có xe xa và người trên vỉa hè trong bóng tối; `r015.jpg` có xe đỗ bị che và người nhỏ bên trái. Khung đỏ là vật bị bỏ sót ở ngưỡng confidence 0,25, không đồng nghĩa model không đưa ra bất kỳ dự đoán nào ở ngưỡng thấp hơn. AP50 dùng toàn bộ đường precision–recall theo cách tính của lab.

Ảnh CARLA có dáng người, vật liệu và bố cục lặp lại; nhiều ảnh đặt một người khá rõ ở gần xe buýt trên đường thoáng. Ảnh thật có bóng cây, tương phản mạnh, hàng xe nhỏ chồng lấp và xe bị cắt ở mép. Ví dụ batch [synth_only_batch.jpg](results/synth_only_batch.jpg) có người rõ ở `train-s-01-0004.jpg`, trong khi người ở `r011.jpg` rất nhỏ giữa xe và cây. Đây là những khác biệt quan sát được, chưa tách riêng được tác động của từng nguyên nhân.

## 3. Quá trình thử nghiệm

Giữ nguyên hai baseline, `scripts/lab.py`, `scripts/augment.py` và nhãn simulator. Các lượt đều dùng seed 0, imgsz 480, freeze 10, batch 8 và mục tiêu 400 iterations; luôn đánh giá trọng số `last.pt` theo script. Không dùng `test_real` để train hay làm ảnh tham chiếu. Cấu hình và danh sách mẫu có thể đối chiếu tại `experiments/` và `datasets/<tên>/train.txt`.

Lọc synthetic theo `night=0` để gần điều kiện ban ngày của tập train thật: còn 224/448 ảnh. Qua xem mẫu, loại `m031`, `train-s04-0015`, `train-s04-0033` vì xe buýt lơ lửng/khoảng hở bánh và mặt đường không tự nhiên; còn 221 ứng viên. Danh sách loại ở [synth_exclude.txt](experiments/synth_exclude.txt). Giữ cả trời khô và mưa ban ngày; không chỉ chọn cảnh đẹp. Hàm `pick_synth` xếp theo hash với seed 0 để chọn đúng 200 hoặc 100 ảnh, nên tập 100 là một phần của tập 200. Đây là lọc metadata kèm rà mẫu, không tuyên bố đã kiểm định kỹ toàn bộ 448 ảnh.

| Lượt | Ảnh thật + synthetic | Thay đổi | AP50 thật | Chênh so với đối chứng |
|---|---|---|---:|---:|
| mix_day200 | 30 + 200 | Thêm synthetic ban ngày đã lọc | 48.5 | -0.1 so với real_only |
| mix_day100 | 30 + 100 | Chỉ giảm lượng synthetic | 50.1 | +1.6 so với mix_day200 |
| mix_day100_flip | 30 + 100 | Thêm fliplr = 0,5 | 50.8 | +0.7 so với mix_day100 |
| mix_day100_mosaic | 30 + 100 | Giữ lật ngang, thêm mosaic = 0,5 | 60.6 | +9.8 so với mix_day100_flip |

Lượt 1 (`mix_day200`) kiểm tra giả thuyết rằng thêm nhiều ảnh mô phỏng sẽ bổ sung người cho tập thật vốn chỉ có 13 box person. Kết quả 48.5 AP50, chênh -0.1 so với baseline thật. Bước tiếp theo giảm lượng synthetic để kiểm tra rủi ro ảnh mô phỏng chiếm ưu thế (200/230 lượt ảnh trong cấu hình này).

Lượt 2 (`mix_day100`) giữ cách lọc và ngân sách train, giảm synthetic còn 100. Kết quả 50.1 AP50, chênh +1.6. Tỉ lệ ảnh thật tăng từ khoảng 13% lên 23%; khác biệt vừa liên quan độ đa dạng synthetic vừa liên quan tỉ trọng ảnh thật, nên chưa thể kết luận chỉ số lượng synthetic gây ra toàn bộ thay đổi. Dùng tập 30+100 cố định cho hai lượt augmentation tiếp theo để tách tác động phép biến đổi.

Lượt 3 (`mix_day100_flip`) chỉ thêm lật ngang xác suất 0,5, đạt 50.8 AP50 (+0.7). Giả thuyết là giảm phụ thuộc hướng người/xe mà giữ nguyên nội dung và tỉ lệ mẫu. Đây là thử nghiệm augmentation đơn giản riêng, không bật mosaic, mixup hay biến đổi offline. Sau lượt này thử ghép mosaic trên cùng tập dữ liệu để xem đa dạng vị trí và kích thước có bù được các vật nhỏ hay không.

Lượt 4 (`mix_day100_mosaic`) thêm mosaic xác suất 0,5 vào cấu hình lật ngang, đạt 60.6 AP50 (+9.8). Mosaic là phép nâng cao duy nhất được thêm; `mixup`, `cutmix` và offline đều tắt. Không có ảnh `*_augmented.jpg` vì không tạo bản sao offline; bằng chứng biến đổi là ảnh batch thực sự đưa vào model. Kết quả có thể tăng hoặc giảm vì ghép ảnh làm đa dạng cảnh nhưng cũng phá bố cục đường và cắt vật thể.

Soát ảnh batch thực tế: [mix_day200_batch.jpg](results/mix_day200_batch.jpg) có `train-s-03-0071.jpg` với người và xe nhỏ vẫn có box, `train-s-04-0042.jpg` bị giảm tương phản do mưa nhưng vật thể còn nhìn được. Batch đầu của lượt 200 toàn synthetic, minh họa tỉ trọng synthetic lớn chứ không chứng minh mọi batch đều như vậy. [mix_day100_batch.jpg](results/mix_day100_batch.jpg) có cả ảnh thật `r059.jpg`, `r046.jpg` và ảnh CARLA; box đi cùng vật thể sau resize/letterbox. Các xe buýt không được gán car vì không thuộc hai lớp của bài.

Trong [mix_day100_flip_batch.jpg](results/mix_day100_flip_batch.jpg), `r059.jpg` và `train-s-03-0015.jpg` đã đảo trái/phải so với batch không lật: hàng xe và người chuyển sang phía đối diện, box chuyển cùng vật thể, không có box đứng yên ở tọa độ cũ. Hình dạng xe/người không bị biến dạng vì lượt này chỉ lật ngang; các box xe nhỏ vẫn khó đánh giá bằng mắt ở kích thước batch thu nhỏ.

Ở [mix_day100_mosaic_batch.jpg](results/mix_day100_mosaic_batch.jpg), ô mang tên `train-s-04-0043.jpg` ghép nhiều mảng trời/đường với đường biên rõ, người vẫn được bao box trên mảng chứa người. Ô `r046.jpg` có đường bị cắt và lặp sang mảng kế bên; box xe bám phần nhìn thấy, có box chạm mép ghép. Ô `val-s-03-0002.jpg` có hai mảng xe buýt và người; xe buýt không có box car, người vẫn có box person. Cảnh ghép không còn hợp lý như một ảnh dashcam liên tục, đây là đánh đổi của mosaic. Tên bắt đầu bằng `val-` ở vài ảnh CARLA là tên tài sản gốc trong `data/images/synth/`, không phải đưa tập `test_real` hay `test_synth` vào train.

Batch [balanced100_flip_batch.jpg](results/balanced100_flip_batch.jpg) có bốn ảnh thật (`r061.jpg`, `r057.jpg`, `r052.jpg`, `r060.jpg`) trong tám ảnh mẫu, xen kẽ CARLA. Ở `r061.jpg`, hai xe và box đã lật cùng nhau; `r052.jpg` vẫn có box người ở vỉa hè phải. Không thấy box nhãn nắp ca-pô xuất hiện lại sau khi lặp mẫu.


Lượt 5 bổ sung (`balanced100_flip`) được đặt sau khi lượt lật ngang chỉ tăng nhẹ: giữ 100 synthetic và fliplr=0,5, tăng `real` từ 1 lên 3. Dataset có 90 lượt ảnh thật + 100 ảnh synthetic, nhưng chỉ có 30 ảnh thật phân biệt; đây là lặp mẫu, không thêm nguồn ảnh thật. Kết quả 50.9 AP50, chênh +0.1 so với mix_day100_flip. So sánh này kiểm tra riêng việc tăng trọng số dữ liệu thật; số lần xuất hiện của người thật cũng tăng ba lần.

## 4. Kết quả và kết luận


| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 48.6 | 60.9 | 36.4 | 55.6 | 74.0 | 86.6 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 36.5 | 48.7 | 24.4 | 30.1 | 90.9 | 99.8 |
| mix_day100_mosaic | 30+100+0 | 400 | 480 | 10 | 60.6 | 71.6 | 49.6 | 62.4 | 79.0 | 99.8 |
| balanced100_flip | 90+100+0 | 400 | 480 | 10 | 50.9 | 63.2 | 38.6 | 51.1 | 71.6 | 99.5 |
| mix_day100_flip | 30+100+0 | 400 | 480 | 10 | 50.8 | 64.0 | 37.6 | 54.1 | 76.6 | 99.8 |
| mix_day100 | 30+100+0 | 400 | 480 | 10 | 50.1 | 62.9 | 37.3 | 51.1 | 80.0 | 99.5 |
| mix_day200 | 30+200+0 | 400 | 480 | 10 | 48.5 | 65.2 | 31.9 | 51.9 | 75.0 | 99.8 |

Cấu hình đã chọn: **`mix_day100_mosaic`**. AP50 ảnh thật **60.6**, chênh **+12.0 điểm AP50** so với `real_only`; AP50 car **71.6**, person **49.6**. Chọn theo AP50 chung trên 24 ảnh thật đã rà, không chọn theo AP50 synthetic hay kết quả tốt nhất trên batch train. Các lượt không hiệu quả vẫn được giữ để thể hiện bằng chứng thay vì chỉ báo cáo cấu hình thắng.

Bảy lượt cùng mục tiêu 400 bước nhưng làm tròn epoch tạo ra 400 bước ở real_only, 448 bước ở synth_only, 406 bước ở mix_day200 và 408 bước ở ba lượt 30+100 và lượt cân bằng 90+100. Mosaic đóng ở 5 epoch cuối theo script. Vì vậy ngân sách thực tế không hoàn toàn bằng nhau; không sửa baseline hoặc script để ép số bước. PyTorch MPS cũng cảnh báo một số phép toán chưa tất định dù đã dùng seed 0, nên lần chạy khác có thể lệch nhẹ.

Tập chọn cấu hình chỉ có 24 ảnh, trong đó 24 box person; việc thử nhiều cấu hình trên cùng tập có thể làm kết quả lạc quan. Chưa chạy nhiều seed, chưa có khoảng tin cậy và chưa có tập chấm riêng của Coach, nên không khẳng định mức cải thiện sẽ giữ nguyên trên dữ liệu mới hoặc đạt 5 điểm cải thiện của rubric. Ảnh thật ở cùng nguồn/bối cảnh và synthetic có nhiều cảnh tương tự nhau cũng giới hạn khả năng khái quát. Bước tiếp theo hợp lý là kiểm tra cấu hình được chọn trên tập độc lập và lặp seed trước khi kết luận hiệu quả ổn định.

Trọng số và log train được giữ cục bộ trong `work/`, không đưa lên GitHub. Repo giữ JSON kết quả, dự đoán của cả hai tập đánh giá, ảnh batch/ảnh lỗi, XML nhãn và danh sách train để kiểm chứng. Chưa thực hiện thao tác nộp link lên LMS.
