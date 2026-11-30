import hashlib
import json
from io import BytesIO
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from demo_support import class_scores, decode_upload


ROOT = Path(__file__).resolve().parent.parent


class ImagePreparationTest(unittest.TestCase):
    def test_rgb_resize_matches_lab_preprocessing(self):
        pixels = np.random.default_rng(2026).integers(0, 256, (70, 40, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        content = BytesIO()
        image.save(content, format="PNG")
        preview, actual = decode_upload(content.getvalue())
        expected = np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR))
        self.assertEqual(preview.size, (40, 70))
        self.assertEqual(actual.dtype, np.uint8)
        np.testing.assert_array_equal(actual, expected)

    def test_transparency_and_exif_are_handled(self):
        transparent = BytesIO()
        Image.new("RGBA", (20, 40), (255, 0, 0, 0)).save(transparent, format="PNG")
        _, actual = decode_upload(transparent.getvalue())
        self.assertTrue(np.all(actual == 255))
        image = Image.new("RGB", (20, 40), "red")
        exif = Image.Exif()
        exif[274] = 6
        content = BytesIO()
        image.save(content, format="JPEG", exif=exif)
        preview, _ = decode_upload(content.getvalue())
        self.assertEqual(preview.size, (40, 20))

    def test_invalid_and_oversized_uploads_have_clear_errors(self):
        for content in (b"", b"not an image", b"x" * (10 * 1024 * 1024 + 1)):
            with self.subTest(length=len(content)), self.assertRaises(ValueError):
                decode_upload(content)

    def test_macro_f1_includes_classes_with_no_predictions(self):
        scores = class_scores(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 1]))
        self.assertEqual(scores["accuracy"], 75)
        self.assertAlmostEqual(scores["recall"][1], 0.5)
        self.assertAlmostEqual(scores["precision"][1], 1.0)
        self.assertEqual(scores["f1"][42], 0)
        self.assertAlmostEqual(scores["macro_f1"], (0.8 + 2 / 3) / 43 * 100)


@unittest.skipUnless((ROOT / "submission/model.pt").is_file() and (ROOT / "data/images.npz").is_file(),
                     "Requires the local checkpoint and validation data")
class WebDemoTest(unittest.TestCase):
    def test_views_upload_and_invalid_image_preserve_submission(self):
        protected = [ROOT / f for f in ["starter.ipynb", "runs.csv", "REPORT.md", "submission/model.pt",
                                        "submission/config.json", "submission/predictions.csv"]]
        before = {p: hashlib.sha256(p.read_bytes()).digest() for p in protected if p.exists()}
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        metadata = json.loads((ROOT / "submission/config.json").read_text(encoding="utf-8"))
        self.assertEqual(app.metric[0].value, f"{metadata['val_acc']:.2f}%")
        app.selectbox(key="sample_class").select(40).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Chưa khớp" in text.value for text in app.markdown))
        app.radio(key="page").set_value("So sánh thí nghiệm").run()
        self.assertFalse(app.exception)
        app.multiselect(key="compare_runs").set_value([]).run()
        self.assertTrue(any("Chọn ít nhất" in msg.value for msg in app.info))
        app.multiselect(key="compare_runs").set_value(["D-large"]).run()
        self.assertTrue(any("phân kỳ" in msg.value for msg in app.warning))
        app.radio(key="page").set_value("Hiểu mô hình").run()
        self.assertFalse(app.exception)
        self.assertGreater(len(app.dataframe), 0)
        app.radio(key="page").set_value("Nhận diện biển báo").run()
        app.segmented_control(key="source").set_value("Tải ảnh lên").run()
        with np.load(ROOT / "data/images.npz") as archive:
            image = Image.fromarray(archive["X_val"][0])
        content = BytesIO()
        image.save(content, format="PNG")
        app.file_uploader(key="upload").upload("sample.png", content.getvalue()).run()
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label == "Điểm softmax" for m in app.metric))
        app.file_uploader(key="upload").clear().upload("broken.png", b"not a png").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Không đọc được ảnh" in e.value for e in app.error))
        self.assertFalse(any(m.label == "Điểm softmax" for m in app.metric))
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).digest() for p in before})


if __name__ == "__main__":
    unittest.main()
