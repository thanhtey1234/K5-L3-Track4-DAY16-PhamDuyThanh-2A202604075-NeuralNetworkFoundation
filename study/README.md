# Day 16 · Bài thực hành tham khảo

Mở [study.ipynb](study.ipynb) và đọc từ trên xuống. Notebook dùng dữ liệu thật, danh tính `DEMO / DEMO`, các giả thuyết do trợ lý đặt và nhật ký riêng. Những giả thuyết này được viết sau khi đọc `example.ipynb`; chúng không phải dự đoán cá nhân của học viên.

Từ thư mục gốc repo, mở bằng:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab study\study.ipynb
```

Notebook giữ output để đọc ngay. Khi chạy lại toàn bộ, mỗi lần tạo một thư mục mới trong `study/output/`, chứa nhật ký, bảng thí nghiệm, tổng hợp số liệu và checkpoint DEMO. Các tệp này được bỏ qua bởi Git. Notebook tìm `labkit` từ thư mục repo, dùng môi trường `.venv` đã chuẩn bị.

## Cách đọc

1. Đọc phần ảnh → HOG + màu để hiểu 1812 số đầu vào đại diện cho điều gì.
2. Xem A và các phép chẩn đoán: loss ban đầu, học thuộc 16 ảnh, thống kê đặc trưng.
3. So sánh A–B–C để tách chuẩn hóa khỏi momentum. Mỗi bước chỉ đổi một khóa cấu hình.
4. Xem các phép kiểm learning rate, optimizer, batch size, kiến trúc và số epoch.
5. Đọc gradient của mạng sâu với ReLU, sigmoid, tanh và phần khởi tạo.
6. So sánh dropout, weight decay, scheduler, nhiễu đầu vào và label smoothing theo đúng lượt tham chiếu.
7. Xem nhiễu theo seed, các lớp yếu và macro-F1; rồi đọc bước xuất / nạp lại model.
8. Đọc ví dụ tay máy để hiểu MSE gặp bài toán nhiều nghiệm.

## Những điểm dễ đọc nhầm

- Train accuracy trong `labkit` đo trên mẫu ngẫu nhiên cố định 3000 ảnh; val accuracy đo trên cả 3870 ảnh validation.
- Loss train đo khi đang huấn luyện, có thể chịu dropout, input noise hoặc label smoothing. Loss val đo ở chế độ đánh giá; không phải mọi chênh lệch loss đều là overfit.
- `diagnose` dùng các ngưỡng để gợi ý. Cần đối chiếu đường cong và gradient, không chỉ chép nhãn kết luận.
- Learning rate lớn gây phân kỳ có thể vẫn in accuracy của epoch hữu hạn cuối. Trọng số sau khi phân kỳ không trở nên dùng được nhờ con số đó.
- Accuracy cuối run là của epoch cuối, không tự chọn checkpoint có val tốt nhất.
- Kết quả validation chưa phải kết quả test. Chỉ tạo dự đoán test khi có đúng tệp coach cấp; không tải bổ sung test hoặc nhãn.

## Số liệu và giải thích của lần chạy kèm theo

Notebook đã chạy toàn bộ, không có ô lỗi. Các số dưới đây thuộc **seed DEMO 382190756**, khác seed của bài cá nhân.

| Lượt | Tham chiếu / thay đổi duy nhất | Train (%) | Val (%) | Điều đọc được |
|---|---|---:|---:|---|
| A | Cấu hình đầu | 52,77 | 45,06 | Underfit, gradient ổn |
| B | A / chuẩn hóa | 97,93 | 89,51 | Tăng 44,45 điểm chỉ nhờ thay thang đầu vào |
| C | B / momentum | 100,00 | 90,88 | Hội tụ nhanh hơn, không bảo đảm tốt hơn trên test |
| D-small | C / lr nhỏ | 62,13 | 52,92 | Bước học quá ngắn, loss vẫn giảm |
| D-large | C / lr lớn | 61,70* | 55,61* | Phân kỳ; dấu * là số ghi trước khi trọng số hỏng |
| E | C / Adam, giữ lr | 98,50 | 86,36 | Val loss tăng mạnh; optimizer khác cần kiểm tra lr |
| E-lr | E / giảm lr | 100,00 | 91,29 | Tăng 4,93 điểm so với E |
| F | C / batch lớn | 98,47 | 89,79 | Cùng epoch nhưng ít bước cập nhật hơn |
| F-lr | F / tăng lr | 99,37 | 90,65 | Tăng 0,85 điểm; một lượt chưa xác định lr tối ưu |
| G | C / mạng rộng hơn | 100,00 | 91,45 | Dung lượng thêm không tạo cải thiện quá lớn |
| H | G / thêm epoch | 100,00 | 91,55 | Val loss tăng từ 0,3001 lên 0,3402 nhưng chưa chạm ngưỡng overfit của diagnose |
| M-relu | C / sáu lớp ẩn | 98,83 | 82,33 | Train–val cách 16,50 điểm, overfit |
| M-sigmoid | M-relu / sigmoid | 6,00 | 4,65 | Gradient lớp đầu / cuối ≈ 6,53×10⁻⁵, gần như không học |
| M-tanh | M-relu / tanh | 100,00 | 85,97 | Gradient tốt hơn sigmoid nhưng tổng quát hóa vẫn kém |
| I | H / dropout | 100,00 | 92,27 | Val accuracy tăng nhưng val loss vẫn tăng lại; hai metric kể hai khía cạnh |
| J | I / weight decay | 100,00 | 92,07 | Val accuracy giảm nhẹ, trong khi val loss cuối giảm |
| K | J / cosine scheduler | 100,00 | 92,64 | Tăng 0,57 điểm trong lần đo này |
| L-noise | J / nhiễu đầu vào | 100,00 | 92,27 | Tăng nhỏ, chưa đủ để kết luận chắc hơn theo nhiều seed |
| L-smooth | J / label smoothing | 100,00 | 92,74 | Không so trực tiếp loss train với run không smoothing để chấm hơn/kém |
| final | Chạy lại J từ example | 100,00 | 92,07 | Khớp dự đoán J; model lưu/nạp khớp toàn bộ val |

### Chẩn đoán A

Loss ban đầu **3,78**, gần ln(43) ≈ 3,76. Loss trên batch 16 ảnh sau 200 bước: **1,4420** khi chưa chuẩn hóa, **0,0152** khi đã chuẩn hóa. Phép kiểm cho thấy mạng có thể học batch nhỏ, còn việc tối ưu với đầu vào thô chậm hơn nhiều. Không thể dùng kết quả này để khẳng định nhãn không có lỗi hoặc test chắc chắn đạt cao.

### Vì sao cần nhiều biểu đồ?

I đạt val cao hơn H, nhưng `diagnose` vẫn báo overfit vì val loss cuối lớn hơn 1,15 lần mức thấp nhất. H lại được nhãn “ổn” dù val loss cuối cao hơn mức thấp nhất khoảng 13%. Đây là ngưỡng gợi ý chứ không phải ranh giới tuyệt đối của hiện tượng. J giảm val loss cuối từ khoảng 0,3400 xuống 0,2879 nhưng val accuracy giảm từ 92,27% xuống 92,07%; mức tự tin và số ảnh đúng không phải cùng một thứ.

Ba seed của cấu hình C cho **90,88% / 91,52% / 91,24%**, khoảng dao động 0,65 điểm. Không chọn seed tốt nhất. Ba mẫu nhỏ cũng chưa cho phép khẳng định mọi thay đổi dưới 0,65 điểm đều vô nghĩa.

### Lỗi theo lớp của final DEMO

Model có **1.070.635 tham số**, val accuracy **92,07%** nhưng macro-F1 chỉ **90,46%**. Lớp `Roundabout mandatory` có 30 ảnh val và recall **0%**; `Go straight or left` có recall **50%**. Lớp STOP có precision **100%**, recall **98,89%** trên 90 ảnh val. Những con số này cho thấy accuracy tổng thể có thể che giấu lớp yếu.

Một số nhầm lẫn: `Speed limit 30 → Speed limit 50` có 20 ảnh, `Go straight or left → Ahead only` có 14 ảnh. Số lượng train và hình dạng tương tự là các giả thuyết; ảnh xấu hoặc dịch chuyển giữa các nhóm biển cũng có thể góp phần. Hãy xem hình dự đoán sai và số mẫu từng lớp trước khi giải thích nguyên nhân.

### Model và test

Checkpoint DEMO đã được lưu, nạp lại bằng `weights_only=True` và so nhãn với model trước khi lưu trên toàn bộ validation. File test coach cấp có **12.630 ảnh**, đầu ra DEMO có 12.630 hàng `index,label`. Không có nhãn test nên **không biết accuracy test**.

### Tay máy

Ví dụ MSE cho sai số đầu tay trung vị khoảng **42 cm**, phân vị 95% khoảng **112 cm**, dù tay chỉ dài 1,8 m. Một điểm đích có hai bộ góc; lấy trung bình hai bộ góc không nhất thiết cho ra điểm đích vì động học thuận phi tuyến. Học một đầu ra duy nhất bằng MSE có thể sai về cấu trúc bài toán, không chỉ thiếu tham số.
