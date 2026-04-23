"""DeepFace-based face verification service.

Must be imported ONLY inside the face worker process (see app/pools.py).
Importing this module in the FastAPI parent loads TensorFlow, which collides
with Paddle's native runtime on Windows.

Memory strategy (chosen for low-RAM Windows dev boxes):
- Default model is SFace (~36 MB) instead of VGG-Face (~580 MB). 16x lighter
  and well-suited to phone selfies.
- Default detector is opencv (Haar cascade), not MTCNN/RetinaFace, so no
  extra DNN weights get loaded.
- TF threading is pinned to 1 inter/intra-op, which both caps RAM pressure
  and avoids oversubscription with the other worker.
- GPU memory growth is enabled defensively — no-op on CPU-only machines but
  prevents TF from pre-grabbing all VRAM if a GPU appears later.
"""

# -----------------------------------------------------------------------------
# Native-runtime tuning — MUST precede TensorFlow/DeepFace imports. These vars
# are read by TF during dlopen; setting them after import is silently ignored.
# -----------------------------------------------------------------------------
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")        # mute TF INFO/WARN
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")  # if GPU ever shows up
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")       # force CPU on this box
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import tempfile
from typing import Union

import cv2
import numpy as np

# Import and configure TF *before* DeepFace so DeepFace inherits the settings.
try:
    import tensorflow as tf
    # Memory growth — GPU-only in effect, safe no-op on CPU.
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # already initialized
    # Single-threaded TF — the real RAM lever on CPU-only.
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
except Exception as e:  # pragma: no cover — diagnostic only
    print(f"[face_service] TF config skipped: {e}", file=sys.stderr, flush=True)

from deepface import DeepFace


# SFace is the smallest DeepFace embedding model (~36 MB) with strong
# accuracy on upright selfies. Switch to "Facenet" (~90 MB) for slightly
# better accuracy or "VGG-Face" (~580 MB) only if RAM is plentiful.
_MODEL_NAME = "SFace"
_DETECTOR_BACKEND = "opencv"  # lightest detector available

# Cap image resolution before writing to disk so DeepFace's internal resize
# pipeline never has to materialize a 12 MP tensor.
_MAX_FACE_SIDE = 1024


class FaceService:
    """Face verification using DeepFace (SFace backend for low-RAM hosts)."""

    @staticmethod
    def _is_live(image: np.ndarray) -> bool:
        """Variance-of-Laplacian blur check — rejects obviously static frames."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        return variance > 100.0

    @staticmethod
    def _load_image(image_data: Union[bytes, str]) -> np.ndarray:
        """Decode bytes or path into a BGR ndarray, raising on failure."""
        if isinstance(image_data, bytes):
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            image = cv2.imread(image_data)
        if image is None:
            raise ValueError("Invalid image data")
        return image

    @staticmethod
    def _cap_size(image: np.ndarray, max_side: int = _MAX_FACE_SIDE) -> np.ndarray:
        """Downscale so the longest side ≤ max_side. Keeps aspect ratio."""
        h, w = image.shape[:2]
        longest = max(h, w)
        if longest <= max_side:
            return image
        scale = max_side / longest
        new_size = (int(round(w * scale)), int(round(h * scale)))
        return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def verify_faces(
        reference_image: Union[bytes, str],
        selfie_image: Union[bytes, str],
    ) -> dict:
        """Return dict with match / similarity_score / message / error."""
        try:
            ref_img = FaceService._cap_size(FaceService._load_image(reference_image))
            selfie_img = FaceService._cap_size(FaceService._load_image(selfie_image))

            if not FaceService._is_live(ref_img):
                return {"match": False, "similarity_score": 0.0,
                        "message": "Reference image appears blurry or static",
                        "error": True}
            if not FaceService._is_live(selfie_img):
                return {"match": False, "similarity_score": 0.0,
                        "message": "Selfie image appears blurry or static",
                        "error": True}

            # DeepFace expects file paths for img1_path / img2_path across
            # the versions we care about. Temp files are cheap and deleted
            # unconditionally in the finally block.
            ref_path = selfie_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                    cv2.imwrite(f.name, ref_img)
                    ref_path = f.name
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                    cv2.imwrite(f.name, selfie_img)
                    selfie_path = f.name

                result = DeepFace.verify(
                    img1_path=ref_path,
                    img2_path=selfie_path,
                    model_name=_MODEL_NAME,
                    detector_backend=_DETECTOR_BACKEND,
                    enforce_detection=False,
                )
            finally:
                for p in (ref_path, selfie_path):
                    if p:
                        try:
                            os.unlink(p)
                        except OSError:
                            pass

            if not result.get("face_found_in_image", True):
                return {"match": False, "similarity_score": 0.0,
                        "message": "No face detected in one or both images",
                        "error": True}

            match = bool(result["verified"])
            similarity = 1 - float(result["distance"])
            return {
                "match": match,
                "similarity_score": similarity,
                "message": "Faces match" if match else "Faces do not match",
                "error": False,
            }

        except Exception as e:
            return {"match": False, "similarity_score": 0.0,
                    "message": f"Verification failed: {e}", "error": True}
