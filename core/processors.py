from pathlib import Path
import shutil
import tempfile
import cv2
import numpy as np

_CACHED_CASCADE: cv2.CascadeClassifier | None = None


def rgb_to_yuv_channels(img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yuv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YUV)
    return yuv[:, :, 0], yuv[:, :, 1], yuv[:, :, 2]


def apply_convolution(img_rgb: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    filtered = cv2.filter2D(img_rgb, -1, kernel)
    return np.clip(filtered, 0, 255).astype(np.uint8)


def calc_psnr(original: np.ndarray, processed: np.ndarray) -> float:
    mse = np.mean((original.astype(np.float64) - processed.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(20 * np.log10(255.0 / np.sqrt(mse)))


def _load_face_cascade() -> cv2.CascadeClassifier:
    global _CACHED_CASCADE
    if _CACHED_CASCADE is not None and not _CACHED_CASCADE.empty():
        return _CACHED_CASCADE

    candidates = [
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml",
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml",
    ]
    for src in candidates:
        if not src.exists():
            continue
        cascade = cv2.CascadeClassifier(str(src))
        if not cascade.empty():
            _CACHED_CASCADE = cascade
            return cascade

        tmp_path = Path(tempfile.gettempdir()) / f"cv2_{src.name}"
        shutil.copyfile(src, tmp_path)
        cascade = cv2.CascadeClassifier(str(tmp_path))
        if not cascade.empty():
            _CACHED_CASCADE = cascade
            return cascade

    raise RuntimeError("無法載入 Haar 人臉偵測模型（CascadeClassifier 為空）。")


def detect_faces(
    img_rgb: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 5
) -> tuple[np.ndarray, int]:
    cascade = _load_face_cascade()
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(
        gray, scaleFactor=scale_factor, minNeighbors=min_neighbors
    )
    out = img_rgb.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return out, len(faces)
