# Báo cáo Day 16 · Neural Network Foundation

**Mã số:** 2A202604075 · **Seed:** 98610554 · **PyTorch:** 2.15.0+cpu · **labkit:** 1.1.0.

> Bản hoàn thiện có trợ lý hỗ trợ để nghiên cứu theo yêu cầu học viên. A giữ dự đoán và lý do gốc của học viên; từ B trở đi, các giả thuyết và phần giải thích do trợ lý soạn sau khi xem example và DEMO, không phải dự đoán độc lập của học viên.

## 0. Kết quả

Final chọn **L-smooth** theo val, chạy lại từ đầu với seed_offset=0: **val 92.89%**, macro-F1 **89.98%**, **1,070,635 tham số**. Nhật ký có 20 lượt; ba lượt minh họa nhiễu seed tách khỏi nhật ký như starter hướng dẫn, không dùng chọn seed. Test coach cấp có 12.630 ảnh; đã sinh predictions.csv gồm cột index,label. **Chưa biết accuracy test vì không có nhãn.**

## 1. Vì sao A học kém?

Loss bước 0 **3.75**, gần ln(43)=3,76: không thấy bất thường lớn ở thang loss ban đầu, chưa đủ chứng minh pipeline hoàn toàn đúng. Sau 200 bước học 16 ảnh, loss thô **1.6846**, chuẩn hóa **0.0150**: mạng có khả năng học batch nhỏ; đầu vào thô có thể làm tối ưu chậm, không nhất thiết backprop sai.

HOG có mean từng cột 0,019–0,318 / std 0,047–0,205; màu 0,267–0,390 / 0,186–0,275. A đạt train 53.10% / val 46.25%, cả hai loss còn giảm: underfit. B chỉ bật normalize đạt val **88.91%**, tăng **42.66 điểm**. Đây là bằng chứng thang đo ảnh hưởng việc học. Mean/std chỉ tính trên train để không rò rỉ val/test; split theo nhóm 30 ảnh cùng biển giữ cố định.

## 2. Bảng thí nghiệm

| Mã | Tham chiếu | Khóa đổi | Dự đoán (%) | Val (%) | Hiện tượng | Giải thích |
|---|---|---|---:|---:|---|---|
| A | khởi điểm | khởi điểm | 90.00 | 46.25 | underfit | Train và val cùng thấp; loss còn giảm |
| B | A | normalize | 89.00 | 88.91 | ổn | Căn giữa và đưa các cột về cùng thang đo |
| C | B | momentum | 91.00 | 90.98 | ổn | Tích lũy hướng cập nhật |
| D-small | C | lr | 53.00 | 50.03 | underfit | Bước cập nhật nhỏ, học chưa đủ |
| D-large | C | lr | 10.00 | 52.30 | phân kỳ; gradient nổ | Loss không hữu hạn; accuracy ghi trước phân kỳ |
| E | C | optimizer | 88.00 | 86.25 | overfit | Giữ lr của SGD chưa chắc phù hợp Adam |
| E-lr | E | lr | 91.00 | 90.90 | ổn | Đo riêng tác động giảm lr với Adam |
| F | C | batch_size | 85.00 | 89.95 | ổn | Batch lớn làm ít cập nhật hơn mỗi epoch |
| F-lr | F | lr | 89.00 | 90.96 | ổn | Giữ batch, đo riêng tác động tăng lr |
| G | C | hidden | 91.00 | 91.99 | ổn | Tăng dung lượng không bảo đảm tăng val |
| H | G | epochs | 90.00 | 92.22 | ổn | Đọc val loss để phân biệt học thêm với overfit |
| M-relu | C | hidden | 81.00 | 80.70 | overfit | Mạng sâu học train nhưng gap lớn |
| M-sigmoid | M-relu | activation | 5.00 | 5.43 | không học được; gradient biến mất | Tích đạo hàm làm gradient về lớp đầu suy giảm |
| M-tanh | M-relu | activation | 80.00 | 84.91 | overfit | Gradient truyền được nhưng tổng quát hóa còn kém |
| I | H | dropout | 92.00 | 92.45 | overfit | Dropout giảm đồng thích nghi, kiểm tra bằng val |
| J | I | weight_decay | 92.00 | 92.38 | ổn | Weight decay hạn chế trọng số, val không luôn tăng |
| K | J | scheduler | 92.00 | 92.27 | ổn | Giảm lr dần không bảo đảm thắng lr cố định |
| L-noise | J | input_noise | 92.00 | 92.14 | ổn | Nhiễu feature chỉ thêm khi train |
| L-smooth | J | label_smoothing | 92.00 | 92.89 | ổn | Hạn chế quá tự tin; val tăng trong lần đo này |
| final | L-smooth | không đổi | 92.89 | 92.89 | ổn | Chạy lại L-smooth, giữ nguyên seed/cấu hình |

Mỗi phép đối chiếu đổi một khóa; final không đổi cấu hình tham chiếu. Dự đoán đều được gọi trước run và nhật ký do labkit ghi. A dùng 90% là trung điểm khoảng gốc 88–92% với giả định MNIST; kết quả thấp hơn dự đoán 43,75 điểm. Các lượt sau là giả thuyết minh họa của trợ lý.

### 2b. Ba hình trình chiếu

- **D-small · curves:** train 58.03% / val 50.03%, loss còn giảm → underfit do bước học nhỏ; đối chiếu C chỉ khác lr.
- **M-relu · curves/gradients:** train 99.03% / val 80.70%, gap 18.34 điểm → overfit; mạng sâu hơn chưa giúp tổng quát hóa. Thử mạng nhỏ hơn là một giả thuyết sửa.
- **D-large · curves/gradients:** chuẩn gradient lớn nhất 4.19e+18, loss thành NaN/vô cực → phân kỳ; giảm lr là phép kiểm tiếp theo. Không dùng accuracy epoch cũ để đánh giá trọng số đã hỏng.

Các hình nằm ngay dưới ô run tương ứng trong starter.ipynb. Bổ sung: M-sigmoid có tỷ số gradient đầu/cuối **5.91e-05**, val **5.43%**; nhiều đạo hàm sigmoid nối tiếp làm tín hiệu về đầu mạng yếu. ReLU không sửa được mọi vấn đề: mạng ReLU sâu vẫn overfit.

## 3. Cấu hình cuối và lỗi theo lớp

Chọn L-smooth vì có val cao nhất trong các phép kiểm đã định trước; test chỉ dùng sau khi chọn. MLP 1812 → 512 → 256 → 43, ReLU; SGD lr=0,01, momentum=0,9, batch=128, 40 epoch; normalize=True, dropout=0,4, weight_decay=5e-4, label_smoothing=0,1, scheduler=None, input_noise=0. Normalize cải thiện tối ưu; dung lượng/epoch cho phép học train; dropout và weight decay kiểm soát quá khớp; label smoothing hạn chế quá tự tin. Đây là lựa chọn theo val quan sát, không khẳng định từng kỹ thuật luôn giúp.

Ba lượt tốt nhất (không tính final chạy lại): **L-smooth (92.89%), I (92.45%), J (92.38%)**. Ba lượt kém nhất còn hữu hạn: **M-sigmoid (5.43%), A (46.25%), D-small (50.03%)**; D-large là lượt hỏng do phân kỳ, xét riêng.

Năm lớp F1 thấp nhất: Roundabout mandatory: F1=0.000, recall=0.000 (n_val=30); Go straight or left: F1=0.333, recall=0.200 (n_val=30); Dangerous curve left: F1=0.524, recall=0.367 (n_val=30); Turn left ahead: F1=0.763, recall=0.617 (n_val=60); Slippery road: F1=0.819, recall=0.983 (n_val=60).

STOP: precision **1.000**, recall **0.989**, F1 **0.994**. Các cặp nhầm nổi bật: Go straight or left → Ahead only (24); Speed limit 30 → Speed limit 50 (21); Dangerous curve left → Slippery road (18). Lớp hiếm và hình dạng tương tự là giả thuyết; cần xem ảnh để phân biệt với ảnh tối/mờ, không coi thống kê nhầm là bằng chứng nhân quả.

## 4. Điều chưa chắc và tái lập

Cùng C, ba seed đã định cho val 90.98% / 91.21% / 90.49%, dao động **0.72 điểm**; không chọn seed tốt nhất. Một split và ba seed chưa định lượng hết bất định; thử nhiều lần trên val cũng có thể làm lựa chọn quá khớp val. Accuracy chưa phản ánh mọi lớp hiếm, calibration hay an toàn xe thật. Loss train có dropout/smoothing/noise nên không luôn so trực tiếp với loss val.

Final đã chạy lại từ đầu với seed_offset=0, khớp nhãn val với lượt chọn; checkpoint lưu/nạp lại khớp nhãn trên toàn bộ val. Config, seed và fingerprint được labkit lưu. Predictions được tạo từ đúng checkpoint đó. Giữ nguyên labkit và không huấn luyện trên val/test.

## 5. Nếu có thêm 30 phút

Xem ảnh sai của lớp F1 thấp nhất và nhóm 30 ảnh của lớp đó trước. Sau đó thử **chỉ thay số epoch** quanh cấu hình cuối, giữ seed_offset=0, dự đoán trước rằng val có thể dao động nhẹ trong khi train gần 100%; dùng cả val loss và macro-F1 để kiểm tra. Không kỳ vọng tăng chắc chắn và không chọn lại cấu hình theo test.
