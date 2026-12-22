from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ONNX_PATH = Path(__file__).resolve().parent / "feature_extractor.onnx"


class ConvNeXtONNXExtractor:
    def __init__(self, model_path: Path = ONNX_PATH):
        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image: Image.Image) -> np.ndarray:
        img = image.convert("RGB")
        w, h = img.size
        if w < h:
            new_w, new_h = 232, int(round(h * 232 / w))
        else:
            new_h, new_w = 232, int(round(w * 232 / h))
        img = img.resize((new_w, new_h), Image.BILINEAR)

        left = (new_w - 224) // 2
        top = (new_h - 224) // 2
        img = img.crop((left, top, left + 224, top + 224))

        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - MEAN) / STD
        arr = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(arr, axis=0)

    def extract(self, image: Image.Image) -> np.ndarray:
        x = self.preprocess(image)
        feats = self.session.run(None, {self.input_name: x})[0]
        return feats.squeeze(0)
