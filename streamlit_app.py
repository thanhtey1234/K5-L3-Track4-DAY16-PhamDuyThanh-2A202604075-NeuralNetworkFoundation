"""Local presentation of the saved GTSRB model and recorded lab experiments."""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.feature import hog

from demo_support import CLASS_NAMES_VI, class_scores, decode_upload
from labkit import CLASS_NAMES, extract_features, load_model
from labkit.model import predict_proba
from labkit.viz import load_runs


st.set_page_config(page_title="Sign / Lab · Nhận diện biển báo", page_icon=":material/traffic:", layout="wide")
ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "submission" / "model.pt"
FEATURES = ROOT / "data" / "features.npz"
IMAGES = ROOT / "data" / "images.npz"
LOG = ROOT / "runs.csv"


def revision(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_mtime_ns, info.st_size


@st.cache_resource(max_entries=1)
def saved_model(version):
    return load_model(MODEL)


@st.cache_data(max_entries=1)
def validation_data(version):
    with np.load(FEATURES, allow_pickle=False) as archive:
        return archive["F_val"], archive["y_val"].astype(np.int64)


@st.cache_data(max_entries=1)
def validation_images(version):
    with np.load(IMAGES, allow_pickle=False) as archive:
        return archive["X_val"]


@st.cache_data(max_entries=1)
def validation_results(model_version, feature_version):
    net, mean, std, _ = saved_model(model_version)
    features, labels = validation_data(feature_version)
    probabilities = predict_proba(net, mean, std, features)
    predicted = probabilities.argmax(1)
    return labels, predicted, class_scores(labels, predicted)


@st.cache_data(max_entries=1)
def recorded_runs(version):
    return load_runs(LOG)


with st.sidebar:
    st.markdown("## :material/traffic: Sign / Lab")
    st.caption("NEURAL NETWORK FOUNDATION")
    st.space("small")
    page = st.radio(
        "Khám phá bài lab",
        ["Nhận diện biển báo", "So sánh thí nghiệm", "Hiểu mô hình"],
        key="page",
    )
    st.space("large")
    st.markdown("**Từ một bức ảnh,\nđến một dự đoán.**")
    st.caption("43 loại biển báo Đức · GTSRB\n\nMLP học trên HOG và màu sắc.")
    st.badge("Suy luận trên CPU", icon=":material/memory:", color="blue")
    st.caption("Day 16 · Track 4\n\nPhạm Duy Thành · 2A202604075")

st.caption("AI20K / TRACK 4 / DAY 16")
st.title("Đọc biển báo. Hiểu mạng nơ-ron.")
st.markdown("Thử một bức ảnh, nhìn cách mô hình quyết định, rồi khám phá những lần học đã tạo nên kết quả này.")

if not MODEL.is_file():
    st.error("Chưa có submission/model.pt. Hãy chạy ô final và L.save_submission trong notebook trước khi mở demo.")
    st.stop()

try:
    model_version = revision(MODEL)
    net, mean, std, meta = saved_model(model_version)
except (OSError, RuntimeError, ValueError, KeyError) as exc:
    st.error(f"Không nạp được checkpoint: {exc}")
    st.stop()

scores = None
labels = predicted = None
if FEATURES.is_file():
    try:
        labels, predicted, scores = validation_results(model_version, revision(FEATURES))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        st.warning(f"Chưa đọc được dữ liệu validation; vẫn có thể thử ảnh tải lên. Chi tiết: {exc}")

with st.container(horizontal=True, gap="medium"):
    st.metric("Validation accuracy", f"{scores['accuracy'] if scores else meta['val_acc']:.2f}%", border=True)
    st.metric("Macro-F1", f"{scores['macro_f1']:.2f}%" if scores else "—", border=True,
              help="Trung bình F1 của 43 lớp, mỗi lớp có trọng số ngang nhau.")
    st.metric("Loại biển báo", str(meta["n_classes"]), border=True)
    st.metric("Tham số mô hình", f"{sum(p.numel() for p in net.parameters()):,}".replace(",", "."), border=True)
st.caption("Các chỉ số được đo trên validation, không phải điểm test.")
st.space("small")

if page == "Nhận diện biển báo":
    left, right = st.columns([1, 1.12], gap="large")
    image_rgb = None
    true_label = None
    with left, st.container(border=True):
        st.subheader("01 · Chọn một biển báo")
        source = st.segmented_control("Nguồn ảnh", ["Ảnh mẫu", "Tải ảnh lên"], default="Ảnh mẫu", required=True, key="source")
        if source == "Ảnh mẫu":
            if scores is None or labels is None or not IMAGES.is_file():
                st.info("Chưa có dữ liệu ảnh mẫu. Chọn Tải ảnh lên, hoặc chạy scripts/prepare_data.py để chuẩn bị dữ liệu.")
            else:
                class_id = st.selectbox("Loại biển báo", list(range(43)), index=14,
                                        format_func=lambda i: CLASS_NAMES_VI[i], key="sample_class")
                indices = np.flatnonzero(labels == class_id)
                if len(indices):
                    position = st.number_input("Ảnh trong lớp", min_value=1, max_value=len(indices), value=1, step=1,
                                               key=f"position_{class_id}")
                    index = int(indices[int(position) - 1])
                    images = validation_images(revision(IMAGES))
                    if len(images) != len(labels):
                        st.error("Ảnh mẫu và nhãn validation không khớp. Kiểm tra lại bước chuẩn bị dữ liệu.")
                    else:
                        image_rgb = images[index]
                        true_label = int(labels[index])
                        st.image(image_rgb, width=240, alt=f"Ảnh validation: {CLASS_NAMES_VI[true_label]}")
                        st.caption(f"Nhãn thật: {CLASS_NAMES_VI[true_label]} · Ảnh {index} trong validation")
        else:
            upload = st.file_uploader("Ảnh biển báo", type=["png", "jpg", "jpeg", "webp"], max_upload_size=10, key="upload")
            st.caption("Chọn ảnh đã cắt sát một biển báo. Mô hình học 43 loại biển của Đức, không định vị biển trong ảnh đường phố.")
            if upload is not None:
                try:
                    preview, image_rgb = decode_upload(upload.getvalue())
                    st.image(preview, width=300, alt="Ảnh biển báo vừa tải lên")
                except ValueError as exc:
                    st.error(str(exc))

    with right, st.container(border=True):
        st.subheader("02 · Mô hình nhìn thấy gì?")
        if image_rgb is None:
            st.markdown(":material/image_search: **Kết quả sẽ xuất hiện ở đây**")
            st.caption("Chọn ảnh mẫu hoặc tải một ảnh lên. Mô hình tự dự đoán khi có ảnh hợp lệ.")
        else:
            features = extract_features(image_rgb[None])
            probability = predict_proba(net, mean, std, features)[0]
            order = np.argsort(probability)[::-1][:3]
            winner = int(order[0])
            st.caption("DỰ ĐOÁN CAO NHẤT")
            st.subheader(CLASS_NAMES_VI[winner])
            st.caption(f"{CLASS_NAMES[winner]} · Lớp {winner}")
            st.metric("Điểm softmax", f"{probability[winner] * 100:.1f}%")
            if true_label is not None:
                if winner == true_label:
                    st.badge("Khớp nhãn validation", icon=":material/check_circle:", color="green")
                else:
                    st.badge("Chưa khớp nhãn validation", icon=":material/error:", color="orange")
            else:
                st.caption("Ảnh tải lên chưa có nhãn thật để đối chiếu.")
            top = pd.DataFrame({"Biển báo": [CLASS_NAMES_VI[int(i)] for i in order], "Điểm (%)": probability[order] * 100})
            chart = alt.Chart(top, mark=alt.MarkDef(type="bar", cornerRadiusEnd=5)).encode(
                x=alt.X("Điểm (%):Q", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Biển báo:N", sort=None, title=None),
                tooltip=["Biển báo:N", alt.Tooltip("Điểm (%):Q", format=".2f")],
            ).properties(height=145)
            st.altair_chart(chart, alt="Ba loại biển có điểm dự đoán cao nhất")
            st.caption("Softmax thể hiện mức mô hình ưu tiên nhãn này trong 43 lớp; không bảo đảm ảnh được nhận đúng.")

    if image_rgb is not None:
        st.space("small")
        with st.expander("Theo dõi ảnh → đặc trưng → dự đoán", icon=":material/route:"):
            _, hog_image = hog(image_rgb.astype(np.float32).mean(-1), orientations=9,
                               pixels_per_cell=(4, 4), cells_per_block=(2, 2), visualize=True)
            hog_image = hog_image / max(float(hog_image.max()), 1e-8)
            colors = image_rgb.reshape(4, 8, 4, 8, 3).mean((1, 3)).astype(np.uint8)
            a, b, c = st.columns(3)
            a.image(image_rgb, width=160, alt="Ảnh RGB sau khi resize về 32 nhân 32")
            a.caption("Ảnh đầu vào · 32 × 32 RGB")
            b.image(hog_image, width=160, clamp=True, alt="HOG biểu diễn hướng và độ mạnh cạnh")
            b.caption("Hướng cạnh HOG · 1.764 số")
            c.image(colors, width=160, alt="Lưới màu trung bình 4 nhân 4")
            c.caption("Lưới màu 4 × 4 · 48 số")
            st.markdown("**1.812 đặc trưng** được chuẩn hóa bằng mean/std của train, qua hai lớp ẩn **512 → 256** rồi thành 43 logit. Softmax đổi logit thành phân bố điểm để xếp hạng nhãn.")

elif page == "So sánh thí nghiệm":
    st.subheader("Mỗi thay đổi, một câu hỏi")
    st.caption("Đối chiếu các lượt đã chạy. Giao diện chỉ đọc nhật ký, không huấn luyện thêm.")
    if not LOG.is_file():
        st.info("Chưa có runs.csv. Chạy các thí nghiệm trong starter.ipynb để xem biểu đồ tại đây.")
        st.stop()
    try:
        runs = recorded_runs(revision(LOG))
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Không đọc được nhật ký: {exc}")
        st.stop()
    if not runs:
        st.info("Nhật ký chưa có lượt chạy.")
        st.stop()
    tags = list(dict.fromkeys(row["tag"] for row in runs))
    selected = st.multiselect("Các lượt cần so sánh", tags, default=[t for t in ["A", "B", "C", "final"] if t in tags], key="compare_runs")
    points = []
    for row in runs:
        if row["tag"] not in selected:
            continue
        for split in ("train", "val"):
            history = row["history"]
            for metric, suffix in [("Accuracy (%)", "acc"), ("Loss", "loss")]:
                for epoch, value in enumerate(history.get(f"{split}_{suffix}", []), 1):
                    if np.isfinite(value) and (metric != "Loss" or value > 0):
                        points.append({"Epoch": epoch, "Giá trị": value, "Lượt": row["tag"], "Tập": split, "Chỉ số": metric})
    if points:
        chart_data = pd.DataFrame(points)
        accuracy_col, loss_col = st.columns(2)
        for target, metric in [(accuracy_col, "Accuracy (%)"), (loss_col, "Loss")]:
            with target, st.container(border=True):
                st.markdown(f"**{metric} theo epoch**")
                scale = alt.Scale(domain=[0, 100]) if metric == "Accuracy (%)" else alt.Scale(type="log")
                chart = alt.Chart(chart_data[chart_data["Chỉ số"] == metric], mark=alt.MarkDef(type="line", point=True)).encode(
                    x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("Giá trị:Q", title=metric, scale=scale),
                    color="Lượt:N", strokeDash="Tập:N",
                    tooltip=["Lượt", "Tập", "Epoch", alt.Tooltip("Giá trị:Q", format=".3f")],
                ).properties(height=310)
                st.altair_chart(chart, alt=f"So sánh {metric} trên train và validation theo epoch")
    else:
        st.info("Chọn ít nhất một lượt có lịch sử hữu hạn để xem đường cong.")
    if any(int(r["diverged"]) for r in runs if r["tag"] in selected):
        st.warning("Có lượt đã phân kỳ: biểu đồ chỉ hiển thị epoch hữu hạn, không gồm bước loss NaN/vô cực. Accuracy được ghi trước phân kỳ không phản ánh model đã hỏng.")
    st.caption("Train accuracy đo trên mẫu cố định 3.000 ảnh. Loss train có thể chịu dropout, nhiễu hoặc label smoothing; hãy đọc cùng cấu hình.")
    focus_tag = st.selectbox("Đọc sâu một lượt", tags, index=tags.index("M-sigmoid") if "M-sigmoid" in tags else 0, key="focus_run")
    focus = next(r for r in reversed(runs) if r["tag"] == focus_tag)
    grad_rows = [{"Epoch": ep, "Gradient": value, "Lớp": layer}
                 for layer, values in focus["grad_norms"].items()
                 for ep, value in enumerate(values, 1) if np.isfinite(value) and value > 0]
    if grad_rows:
        st.altair_chart(alt.Chart(pd.DataFrame(grad_rows), mark="line").encode(
            x="Epoch:Q", y=alt.Y("Gradient:Q", scale=alt.Scale(type="log")), color="Lớp:N",
            tooltip=["Lớp", "Epoch", alt.Tooltip("Gradient:Q", format=".3g")],
        ).properties(height=240), alt=f"Gradient trung bình từng lớp theo epoch của lượt {focus_tag}")
        st.caption("Gradient trung bình từng epoch, trục log. L1 gần đầu vào; các lớp đầu nhỏ hơn nhiều lớp cuối là dấu hiệu cần kiểm tra gradient biến mất.")
    with st.expander("Cấu hình và dự đoán trước khi chạy"):
        st.caption(focus["pred_note"])
        st.json(focus["config"])
    table = pd.DataFrame([{"Lượt": r["tag"], "Dự đoán val (%)": float(r["pred_val"]) if r["pred_val"] else None,
                           "Train (%)": r["train_acc"], "Val (%)": r["val_acc"],
                           "Thời gian (s)": float(r["seconds"]), "Phân kỳ": bool(int(r["diverged"]))} for r in runs])
    st.dataframe(table, hide_index=True, alt="Kết quả tất cả các thí nghiệm đã ghi trong runs.csv")

else:
    st.subheader("Một mạng nhỏ. Một quá trình có thể giải thích.")
    st.mermaid_chart('''flowchart LR
        A["Ảnh RGB<br/>32 × 32"] --> B["HOG + màu<br/>1812 đặc trưng"]
        B --> C["Chuẩn hóa<br/>mean/std từ train"]
        C --> D["MLP<br/>512 → 256 → 43"]
        D --> E["Softmax<br/>Xếp hạng 43 nhãn"]
    ''', alt="Luồng xử lý từ ảnh RGB qua HOG và màu, chuẩn hóa, MLP đến dự đoán")
    with st.container(horizontal=True, gap="medium"):
        st.metric("Đặc trưng HOG", "1.764", border=True)
        st.metric("Đặc trưng màu", "48", border=True)
        st.metric("Ảnh train", "22.770", border=True)
        st.metric("Ảnh validation", "3.870", border=True)
    st.markdown("**HOG** tóm tắt hướng cạnh: viền tròn, tam giác, nét chữ số. **Lưới màu** bổ sung tín hiệu đỏ, xanh, vàng. MLP học cách kết hợp chúng để phân biệt biển báo; mô hình không tự tìm vị trí biển trong toàn cảnh.")
    if scores is not None and labels is not None:
        st.subheader("Accuracy chưa kể hết câu chuyện")
        st.caption("Mỗi lớp có số mẫu khác nhau. Macro-F1 cho các lớp tiếng nói ngang nhau; recall cho biết có bao nhiêu ảnh thật của một lớp được nhận ra.")
        classes = pd.DataFrame({"Biển báo": CLASS_NAMES_VI, "Mẫu val": np.bincount(labels, minlength=43),
                                "Precision (%)": scores["precision"] * 100,
                                "Recall (%)": scores["recall"] * 100, "F1 (%)": scores["f1"] * 100})
        st.dataframe(classes.sort_values("F1 (%)").round(2), hide_index=True,
                     column_config={"Recall (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%")},
                     alt="Precision, recall và F1 của 43 lớp, xếp từ F1 thấp đến cao")
    with st.expander("Cấu hình model đang chạy", icon=":material/tune:"):
        st.caption(f"Seed {meta['seed']} · seed_offset {meta['seed_offset']} · {meta['student_id']}")
        st.json(meta["config"])
    report = ROOT / "REPORT.md"
    if report.is_file():
        with st.expander("Đọc báo cáo bài lab", icon=":material/description:"):
            st.markdown(report.read_text(encoding="utf-8"))
    st.caption("Bài thực hành có trợ lý hỗ trợ; nguồn gốc các giả thuyết được ghi trong notebook và báo cáo. Ảnh demo được đọc từ dữ liệu tại máy.")

st.space("medium")
st.caption("SIGN / LAB · Neural Network Foundation · PyTorch + HOG · Chạy cục bộ")
