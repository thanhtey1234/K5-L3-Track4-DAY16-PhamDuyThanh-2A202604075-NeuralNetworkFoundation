# Mở demo web Sign / Lab

Mở PowerShell tại thư mục gốc repo rồi chạy:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Trình duyệt sẽ mở tại **http://localhost:8501**. Nếu chưa tự mở, dán địa chỉ này vào Chrome hoặc Edge. Giữ tiến trình chạy trong lúc sử dụng; nhấn **Ctrl+C** trong terminal để dừng. Nếu cổng 8501 đã bận, thêm `--server.port 8502` và mở http://localhost:8502.

Nếu mở trên máy khác, cài môi trường / dependency theo README, chuẩn bị dữ liệu, và có checkpoint `submission/model.pt`. Sau khi có `.venv`, cập nhật dependency web bằng:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Trình diễn trong 3–5 phút

1. **Nhận diện biển báo:** chọn một loại biển và đổi ảnh trong lớp. Đối chiếu nhãn thật, dự đoán và top 3 điểm softmax. Thử cả lớp dễ như STOP và lớp khó như Vòng xuyến.
2. **Tải ảnh lên:** dùng PNG/JPG/WEBP, tối đa 10 MB và 16 triệu điểm ảnh. Cắt sát một biển báo trước khi tải. Ảnh được chuyển RGB, resize 32×32 bằng bilinear rồi trích đặc trưng đúng pipeline của lab; ảnh không lưu vào repo.
3. Mở **Theo dõi ảnh → đặc trưng → dự đoán** để xem HOG và lưới màu. Điểm softmax cao không bảo đảm đúng, đặc biệt với ảnh khác dữ liệu học.
4. **So sánh thí nghiệm:** chọn A/B/C để thấy tác động chuẩn hóa và momentum; xem M-sigmoid để giải thích gradient biến mất. Biểu đồ lấy từ nhật ký đã có; không chạy lại training.
5. **Hiểu mô hình:** trình bày pipeline, bảng precision/recall/F1 theo lớp và báo cáo. Validation accuracy không phải accuracy test.

Demo đọc checkpoint và nhật ký, không sửa `labkit`, seed hoặc sáu tệp bài nộp. Chỉ lắng nghe trên máy hiện tại (`127.0.0.1`); dữ liệu GTSRB và test không được đưa lên dịch vụ web công khai.
