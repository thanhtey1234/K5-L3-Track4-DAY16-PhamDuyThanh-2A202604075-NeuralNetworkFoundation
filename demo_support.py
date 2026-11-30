"""Image preparation and evaluation for the local, read-only web demo."""
from __future__ import annotations

from io import BytesIO
from typing import TypedDict

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from labkit.data import CLASS_NAMES


CLASS_NAMES_VI = (
    "Giới hạn 20 km/h", "Giới hạn 30 km/h", "Giới hạn 50 km/h",
    "Giới hạn 60 km/h", "Giới hạn 70 km/h", "Giới hạn 80 km/h",
    "Hết giới hạn 80 km/h", "Giới hạn 100 km/h", "Giới hạn 120 km/h",
    "Cấm vượt", "Cấm xe trên 3,5 tấn vượt", "Ưu tiên tại giao lộ kế tiếp",
    "Đường ưu tiên", "Nhường đường", "Dừng lại (STOP)", "Cấm xe",
    "Cấm xe trên 3,5 tấn", "Cấm đi ngược chiều", "Cảnh báo nguy hiểm",
    "Ngoặt nguy hiểm bên trái", "Ngoặt nguy hiểm bên phải", "Đường nhiều khúc cua",
    "Đường gồ ghề", "Đường trơn", "Đường hẹp bên phải", "Công trường",
    "Đèn tín hiệu", "Người đi bộ", "Trẻ em qua đường", "Xe đạp qua đường",
    "Băng tuyết", "Động vật hoang dã", "Hết mọi hạn chế tốc độ và vượt",
    "Rẽ phải phía trước", "Rẽ trái phía trước", "Chỉ đi thẳng",
    "Đi thẳng hoặc rẽ phải", "Đi thẳng hoặc rẽ trái", "Đi bên phải",
    "Đi bên trái", "Vòng xuyến", "Hết cấm vượt", "Hết cấm xe trên 3,5 tấn vượt",
)
assert len(CLASS_NAMES_VI) == len(CLASS_NAMES) == 43


def decode_upload(content: bytes) -> tuple[Image.Image, np.ndarray]:
    """Decode one image; match the lab's RGB, 32px bilinear preprocessing."""
    if not content or len(content) > 10 * 1024 * 1024:
        raise ValueError("Chọn một ảnh có dung lượng từ 1 byte đến 10 MB.")
    try:
        with Image.open(BytesIO(content)) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("Ảnh quá lớn. Hãy giảm xuống dưới 16 triệu điểm ảnh.")
            image = ImageOps.exif_transpose(image)
            # Composite transparency rather than silently turning transparent areas black.
            rgba = image.convert("RGBA")
            preview = Image.new("RGBA", rgba.size, "white")
            preview.alpha_composite(rgba)
            preview = preview.convert("RGB")
        resized = preview.resize((32, 32), Image.Resampling.BILINEAR)
        return preview, np.asarray(resized, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Không đọc được ảnh. Hãy chọn tệp PNG, JPG hoặc WEBP hợp lệ.") from exc


class ClassScores(TypedDict):
    accuracy: float
    macro_f1: float
    precision: np.ndarray
    recall: np.ndarray
    f1: np.ndarray


def class_scores(labels: np.ndarray, predicted: np.ndarray) -> ClassScores:
    """Compute per-class scores with all 43 classes, including absent predictions."""
    true_positive = np.bincount(labels[labels == predicted], minlength=43)
    precision = true_positive / np.maximum(np.bincount(predicted, minlength=43), 1)
    recall = true_positive / np.maximum(np.bincount(labels, minlength=43), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "accuracy": float((labels == predicted).mean() * 100),
        "macro_f1": float(f1.mean() * 100),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
