<p align="center">
  <img src="docs/assets/hero.svg" alt="Neural Network Foundation · Day 16 · Buổi 1 Track 4" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-2e548a?style=flat-square">
  <img alt="PyTorch CPU" src="https://img.shields.io/badge/PyTorch-CPU%20only-c83538?style=flat-square">
  <img alt="Lab" src="https://img.shields.io/badge/lab-120%20ph%C3%BAt-1a3355?style=flat-square">
  <img alt="Dataset" src="https://img.shields.io/badge/data-GTSRB%2043%20l%E1%BB%9Bp-2f8f5b?style=flat-square">
  <img alt="Track" src="https://img.shields.io/badge/AI20K-K5%20%C2%B7%20Day%2016%20%C2%B7%20Track%204-667085?style=flat-square">
</p>

<h3 align="center">Dạy một mạng nơ-ron nhận 43 loại biển báo.<br>Rồi học cách <em>nhìn</em> nó học: đúng ở đâu, sai ở đâu, vì sao.</h3>

---

**Day 16 · Buổi 1 Track 4 · Bài nộp cá nhân.** Xem [hướng dẫn nộp bài](SUBMISSION.md).

**Demo web:** chạy `.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py` rồi mở http://localhost:8501. Xem [hướng dẫn demo](DEMO.md) để thử ảnh, xem thí nghiệm và giải thích mô hình.

Xe tự hành phải biết ngay đó là biển STOP hay giới hạn tốc độ. Trong 120 phút bạn huấn luyện một **MLP** nhận biển báo **ngay trên laptop (CPU)**, vặn từng núm (learning rate, momentum, optimizer, batch, dropout…) và đọc ra điều chúng làm với đường cong loss, với từng ảnh đoán đúng/sai, với gradient của từng lớp.

Mục tiêu không phải *gõ* backprop, mà là **kiểm soát được một lần huấn luyện**: đoán trước kết quả, nhìn đường cong để biết mô hình *underfit* hay *overfit*, nhận ra gradient *nổ* hay *biến mất*, rồi giải thích bằng bằng chứng.

## Bạn sẽ nhìn thấy gì

Mỗi hình dưới đây là **một dòng lệnh** (`L.viz.…`). Xem `example.ipynb` để biết chúng trông ra sao trên một lần chạy thật, đã chạy sẵn.

<table>
<tr>
<td width="50%"><img src="docs/assets/predictions.png" alt="Ảnh đoán đúng (khung xanh) và sai (khung đỏ)"></td>
<td width="50%"><img src="docs/assets/overfit.png" alt="Overfit: val loss tăng trở lại"></td>
</tr>
<tr>
<td><sub><b>Đúng / sai.</b> <code>L.viz.predictions(r)</code>: khung xanh là đúng, đỏ là sai, kèm tên thật → tên đoán và xác suất.</sub></td>
<td><sub><b>Overfit.</b> <code>L.viz.curves(r)</code>: train gần hoàn hảo, nhưng val loss tăng trở lại.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/assets/vanishing.png" alt="Gradient biến mất: bậc thang qua các lớp"></td>
<td width="50%"><img src="docs/assets/exploding.png" alt="Gradient nổ: tăng theo cấp số nhân đến NaN"></td>
</tr>
<tr>
<td><sub><b>Gradient biến mất.</b> <code>L.viz.gradients(r)</code>: mạng sâu dùng sigmoid, lớp đầu chỉ còn cỡ 10⁻⁴.</sub></td>
<td><sub><b>Gradient nổ.</b> learning rate quá lớn: gradient tăng theo cấp số nhân cho tới khi thành NaN.</sub></td>
</tr>
</table>

## Chuẩn bị trước buổi học

Dùng Python **3.10 trở lên** và chạy các lệnh từ thư mục gốc của repo. Bước chuẩn bị dữ liệu tải khoảng 224 MB.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe check_setup.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/prepare_data.py
.venv/bin/python check_setup.py
```

> [!TIP]
> Trên Linux, để cài bản PyTorch CPU, chạy `.venv/bin/python -m pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cpu` trước khi cài `requirements.txt`.

Khi thấy “Sẵn sàng”, mở `starter.ipynb` bằng JupyterLab trong môi trường ảo. Trên Windows chạy `.\.venv\Scripts\python.exe -m jupyterlab starter.ipynb`. Trên macOS hoặc Linux chạy `.venv/bin/python -m jupyterlab starter.ipynb`.

## Luồng của buổi lab

```mermaid
flowchart LR
    P["Trước buổi<br/>cài + tải dữ liệu"] --> M["Phút 0<br/>coach đưa mã phiên"]
    M --> A["A · Thử nghiệm đầu<br/>report: đúng/sai,<br/>đường cong, gradient"]
    A --> D["Chẩn đoán<br/>vì sao A kém?"]
    D --> E["C → H<br/>đoán trước, chạy,<br/>quan sát"]
    E --> T["Tinh chỉnh<br/>val &gt; 90% để nộp"]
    T --> S["Phút 80<br/>coach phát test<br/>→ predictions.csv"]
    S --> R["Trình bày<br/>4 nhóm × 5 phút<br/>3 hình mỗi nhóm"]
```

| Thí nghiệm | Bạn đổi gì | Hiện tượng cần tìm trên hình |
|---|---|---|
| **A** | cấu hình khởi điểm | train và val cùng thấp, đường cong còn đang đi xuống |
| **B** | chuẩn hoá đầu vào | thang đo đầu vào ảnh hưởng thế nào tới tốc độ học |
| **C** | momentum | đường loss mượt và dốc hơn |
| **D** | learning rate (thang log) | quá nhỏ: underfit · vùng tốt · quá lớn: **phân kỳ, gradient nổ** |
| **E** | optimizer (SGD, Adam, AdamW, RMSProp), giữ lr khi so sánh đầu tiên | tác động của optimizer, sau đó dò lr riêng cho optimizer đã chọn |
| **F, F-lr** | F đổi batch size, F-lr giữ batch size và dò lr | tác động riêng của batch size và val tốt nhất sau khi dò lr |
| **G** | độ rộng, độ sâu, **hàm kích hoạt** | dung lượng mô hình; sigmoid sâu → **gradient biến mất** |
| **H** | số epoch | **overfit**: train tốt lên, val dừng hoặc xấu đi |
| **I, J** | dropout, weight decay | khoảng cách train–val thu hẹp |
| **K, L** | lịch lr, nhiễu đầu vào, label smoothing | kỹ thuật ngoài bài giảng (bậc Boss) |

## Luật chơi

> [!IMPORTANT]
> - Mỗi thí nghiệm chỉ đổi **một** tham số so với lượt tham chiếu đã chạy. Gọi `L.predict(...)` trước mỗi lần chạy, kể cả `final`, và ghi lượt tham chiếu cùng lý do trong `runs.csv`.
> - Chỉ dùng `val` để chọn cấu hình. Không huấn luyện hay chọn tham số trên ảnh test.
> - **Seed lấy từ mã số + mã phiên.** Coach đưa *mã phiên* ở **đầu buổi lab** (không công bố trước). Không đổi seed ở bản nộp.
> - **Chỉ nộp khi accuracy val > 90%.** `save_submission` từ chối nếu chưa đạt; tiếp tục tinh chỉnh rồi nộp sau.
> - Chỉ dùng MLP (Linear, hàm kích hoạt, Dropout; ≤ 2 triệu tham số) trên đặc trưng của `labkit`. Không CNN, không mô hình tiền huấn luyện.
> - Được dùng agent để hỏi và hiểu. Bài được chấm cả **quá trình** (`runs.csv`), **tái lập**, báo cáo và bảo vệ miệng. Dùng trọng số của bạn khác sẽ bị phát hiện (coach so trọng số và huấn luyện lại từ `config.json`).

## Chấm điểm

100 điểm cơ bản (độ chính xác 35 · dự đoán và quá trình 20 · chẩn đoán và giải thích 20 · bảo vệ miệng 15 · tái lập 10) **cộng tối đa +10** theo bậc accuracy (≥ 91,5% · 92,5% · 93,5% · 95%). Chi tiết, ví dụ tính điểm: **[`Rubric.md`](Rubric.md)**.

## Nộp bài

Xem [hướng dẫn nộp Day 16](SUBMISSION.md) để đặt tên repo theo mẫu `K5-L3-Track4-DAY16-…`, kiểm đủ tệp, đẩy lên GitHub và gửi link trước hạn.

## Bản đồ repo

```text
starter.ipynb      notebook của bạn (trống)         example.ipynb     bản mẫu ĐÃ CHẠY, có đủ hình
labkit/            data · features · model · train · viz · submit   (docstring Google-style)
scripts/prepare_data.py      tải ảnh, chia train/val, tính HOG + màu
check_setup.py     kiểm tra môi trường              data/  nguồn, link, trích dẫn, hướng từng bước
AGENTS.md          dành cho agent đang giúp bạn     REPORT_TEMPLATE.md  mẫu báo cáo
Rubric.md          cách chấm điểm và điểm cộng
docs/ly-thuyet-bo-sung.md    đọc thêm: mạng sâu, khởi tạo, momentum, F1 theo lớp
```

## Dữ liệu

**GTSRB** (German Traffic Sign Recognition Benchmark): 43 loại biển báo giao thông Đức. Repo **không chứa dữ liệu**; `scripts/prepare_data.py` tải ảnh train từ [Hugging Face `tanganke/gtsrb`](https://huggingface.co/datasets/tanganke/gtsrb), resize 32×32, chia **train 22 770 / val 3 870** theo khối 30 ảnh (cùng một biển nằm cùng một phía), tính **1812 đặc trưng** mỗi ảnh (HOG 1764 + lưới màu 48). Nguồn, link, cách chia, cách tính HOG, trích dẫn và tình trạng giấy phép: xem **[`data/README.md`](data/README.md)**.

<details>
<summary><b>Lỗi thường gặp</b></summary>

| Triệu chứng | Nguyên nhân | Cách gỡ |
|---|---|---|
| `Chưa có dữ liệu. Chạy trước: python scripts/prepare_data.py` | chưa chuẩn bị dữ liệu | chạy bước 2 ở trên |
| `CẢNH BÁO: dữ liệu KHÁC manifest` | nguồn dữ liệu đã đổi | dừng, báo coach |
| `ModuleNotFoundError: skimage` | thiếu thư viện | `pip install -r requirements.txt` |
| `Điền GUESS…` hoặc `Chưa điền giá trị cho: [...]` | ô còn chỗ trống | điền giá trị trước khi chạy |
| `save_submission` báo val chưa vượt 90% | cấu hình chưa đủ tốt | tinh chỉnh tiếp; chỉ nộp khi vượt 90% |
| accuracy rất thấp, `diagnose` báo "phân kỳ" | learning rate quá lớn | giảm lr 10 lần, bật `normalize` |
| chạy rất lâu | CPU yếu, batch nhỏ, nhiều epoch | batch 128–512, giảm epoch |

</details>

## Góp ý bài lab (30 giây)

Mở [form góp ý K5](https://docs.google.com/forms/d/e/1FAIpQLSd8Mh7YkGEn-hnaePgbli4KqJ8-rkzCrFOIjr3YyCcrDs1UHA/viewform?usp=publish-editor) và chọn **Day 16** của Level bạn học khi lựa chọn đó xuất hiện. Nếu form chưa có Day 16, đợi Key Coach thông báo đã cập nhật.

## Ghi công

Dữ liệu GTSRB: Stallkamp, Schlipsing, Salmen, Igel, *The German Traffic Sign Recognition Benchmark* (IJCNN 2011) và *Man vs. computer* (Neural Networks 2012). BibTeX trong [`data/README.md`](data/README.md). VinUniversity · AI20K · Track 4.
