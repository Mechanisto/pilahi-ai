from __future__ import annotations

import logging
import os
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from app.waste_info import DEFAULT_CLASSES, WASTE_INFO

logger = logging.getLogger("pilahi.model")


def param_layout(layer_dims: tuple[int, ...]):
    """Exact DCBP flat parameter layout: W1, b1, W2, b2, ..., WL, bL."""
    slices = []
    offset = 0
    for l in range(len(layer_dims) - 1):
        n_in, n_out = layer_dims[l], layer_dims[l + 1]
        w_size = n_in * n_out
        slices.append((
            (offset, offset + w_size, (n_in, n_out)),
            (offset + w_size, offset + w_size + n_out, (1, n_out)),
        ))
        offset += w_size + n_out
    return slices, offset


def unpack_flat(flat: np.ndarray, layout: list):
    weights, biases = [], []
    for (ws, we, wshape), (bs, be, bshape) in layout:
        weights.append(flat[ws:we].reshape(wshape))
        biases.append(flat[bs:be].reshape(bshape))
    return weights, biases


def _softmax(z: np.ndarray) -> np.ndarray:
    z_shift = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z_shift)
    return e / np.sum(e, axis=1, keepdims=True)


class PilahiModelService:
    def __init__(
        self,
        model_path: str = "models/best_dcbp.pkl",
        onnx_path: str = "models/feature_extractor.onnx",
        scaler_path: str | None = "models/scaler_convnext_base_224_aug4x.joblib",
        use_tta: bool = True,
        load_backbone: bool = True,
    ) -> None:
        self.model_path = model_path
        self.onnx_path = onnx_path
        self.scaler_path = scaler_path
        self.use_tta = use_tta
        self.load_backbone = load_backbone

        self.layer_dims: tuple[int, ...] = (1024, 512, 256, 9)
        self.classes: list[str] = list(DEFAULT_CLASSES)
        self.accuracy: float = 0.9169
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.scaler: Any = None
        self.extractor: Any = None
        self.device: str = "cpu (onnxruntime)"
        self.is_ready: bool = False

    def _resolve_onnx_path(self) -> Path:
        candidates = [
            Path(self.onnx_path),
            Path(__file__).resolve().parent / "feature_extractor.onnx",
            Path("models/feature_extractor.onnx"),
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            "File feature_extractor.onnx tidak ditemukan. "
            "Salin feature_extractor.onnx ke models/feature_extractor.onnx atau app/feature_extractor.onnx."
        )

    def load(self) -> None:
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(
                f"Model file tidak ditemukan di '{self.model_path}'. "
                "Salin best_dcbp.pkl ke folder models/."
            )

        with open(self.model_path, "rb") as f:
            payload = pickle.load(f)

        self.layer_dims = tuple(int(d) for d in payload["layer_dims"])
        self.classes = [str(c) for c in payload.get("classes", DEFAULT_CLASSES)]
        self.accuracy = float(payload.get("accuracy", 0.9169))

        flat_params = np.asarray(payload["flat_params"], dtype=np.float32)
        layout, expected_size = param_layout(self.layer_dims)
        if flat_params.ndim != 1 or flat_params.shape[0] != expected_size:
            raise ValueError(
                f"Shape flat_params tidak sesuai: dapat {flat_params.shape}, harap ({expected_size},)"
            )
        self.weights, self.biases = unpack_flat(flat_params, layout)
        logger.info(
            "Loaded best_dcbp.pkl | layer_dims=%s | params=%d | acc=%.4f",
            self.layer_dims, expected_size, self.accuracy
        )

        if self.scaler_path and os.path.isfile(self.scaler_path):
            import joblib
            self.scaler = joblib.load(self.scaler_path)
            logger.info("Loaded StandardScaler from %s", self.scaler_path)
        else:
            logger.warning(
                "Scaler tidak ditemukan di '%s'. Prediksi berjalan tanpa StandardScaler.",
                self.scaler_path,
            )

        if self.load_backbone:
            from app.feature_extractor import ConvNeXtONNXExtractor
            resolved_onnx = self._resolve_onnx_path()
            self.extractor = ConvNeXtONNXExtractor(model_path=resolved_onnx)
            logger.info("Loaded ConvNeXtONNXExtractor from %s", resolved_onnx)

        self.is_ready = True

    def extract_features(self, image: Image.Image) -> np.ndarray:
        if self.extractor is None:
            raise RuntimeError("ConvNeXtONNXExtractor belum dimuat.")

        img_rgb = ImageOps.exif_transpose(image).convert("RGB")
        feat = self.extractor.extract(img_rgb).astype(np.float32)
        if self.use_tta:
            feat_flip = self.extractor.extract(ImageOps.mirror(img_rgb)).astype(np.float32)
            feat = 0.5 * (feat + feat_flip)

        feat = feat[None, :]  # (1, 1024)
        if self.scaler is not None:
            feat = self.scaler.transform(feat).astype(np.float32)
        return feat

    def forward_mlp(self, feat: np.ndarray) -> np.ndarray:
        A = np.asarray(feat, dtype=np.float32)
        if A.ndim == 1:
            A = A[None, :]
        for l in range(len(self.weights) - 1):
            A = np.maximum(np.float32(0.0), A @ self.weights[l] + self.biases[l])
        logits = A @ self.weights[-1] + self.biases[-1]
        return _softmax(logits)[0]

    def predict_image(self, image: Image.Image) -> dict[str, Any]:
        t0 = time.perf_counter()
        feat = self.extract_features(image)
        probs = self.forward_mlp(feat)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._format_prediction(probs, elapsed_ms)

    def _format_prediction(self, probs: np.ndarray, elapsed_ms: float) -> dict[str, Any]:
        top_idx = np.argsort(probs)[::-1]
        best_idx = int(top_idx[0])
        best_class = self.classes[best_idx]
        best_conf = float(probs[best_idx]) * 100.0
        info = WASTE_INFO.get(best_class, WASTE_INFO["Miscellaneous Trash"])

        top_predictions = []
        for idx in top_idx[:3]:
            cls_name = self.classes[int(idx)]
            cls_info = WASTE_INFO.get(cls_name, WASTE_INFO["Miscellaneous Trash"])
            top_predictions.append({
                "class_name": cls_name,
                "label_id": cls_info["label_id"],
                "bin_category": cls_info["bin_category"],
                "bin_hex": cls_info["bin_hex"],
                "confidence": round(float(probs[int(idx)]) * 100.0, 2),
            })

        return {
            "predicted_class": best_class,
            "label_id": info["label_id"],
            "bin_category": info["bin_category"],
            "bin_color": info["bin_color"],
            "bin_hex": info["bin_hex"],
            "bin_bg": info["bin_bg"],
            "confidence": round(best_conf, 2),
            "low_confidence": best_conf < 60.0,
            "top_predictions": top_predictions,
            "disposal_tips": info["disposal_tips"],
            "inference_time_ms": round(elapsed_ms, 2),
        }
