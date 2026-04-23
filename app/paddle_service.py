"""PaddleOCR-based OCR service for Indonesian KTP.

Must be imported ONLY inside the paddle worker process (see app/pools.py).
Importing this module in the FastAPI parent loads PaddlePaddle's native
runtime, which collides with TensorFlow's OpenMP DLL on Windows and silently
aborts the process. Process isolation keeps them apart.

Responsibilities:
- Image decoding
- Running PaddleOCR inference (serialized via lock for future-proofing)
- Delegates text → structured fields to KtpParser
- Adds engine-specific ``average_ocr_confidence`` to confidence_score
"""

# -----------------------------------------------------------------------------
# Native-runtime tuning — MUST come before any import that could pull in
# paddle, numpy-MKL, or onnxruntime. Python env vars are read by those native
# libs during dlopen/LoadLibrary, so setting them after the import is silently
# ignored. setdefault() means the pool initializer's values (app/pools.py)
# still take precedence if they were set first — this is a safety net.
# -----------------------------------------------------------------------------
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # prevent OpenMP from spawning N threads
os.environ.setdefault("MKL_NUM_THREADS", "1")       # same for Intel MKL
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # same for OpenBLAS
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")   # NumExpr path
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # Windows libiomp5md.dll safety valve
os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")  # don't pre-grab all RAM
os.environ.setdefault("FLAGS_use_mkldnn", "false")  # oneDNN off — PIR executor bug on Win
os.environ.setdefault("GLOG_minloglevel", "2")      # mute Paddle C++ INFO spam

import sys
import traceback
import cv2
import numpy as np
from threading import Lock
from typing import Dict, Any, Optional, List, Tuple

from app.ktp_parser import KtpParser

# Engine is lazy: built on first use inside the worker process. NEVER built at
# import time — the fallback loop below can leak partial native state between
# attempts, and a C-level crash there bypasses Python's except clauses.
#
# Compatibility across PaddleOCR versions:
# - 2.x: accepts use_angle_cls / use_gpu / show_log
# - 2.7+: deprecated use_gpu, show_log
# - 3.x: renamed use_angle_cls → use_textline_orientation
#
# On 3.x + Windows, MKL-DNN's PIR executor hits "Unimplemented
# ConvertPirAttribute2RuntimeAttribute" for certain ops (especially in the
# text-line orientation classifier). Disabling MKL-DNN falls back to the
# legacy stable kernels. The orientation classifier is disabled since KTP
# text is already horizontal — removes a failure surface and saves RAM.
_ocr_engine: Optional[Any] = None

# Kept even though the pool has max_workers=1 today — cheap insurance if
# someone bumps worker count later and assumes the engine is reentrant.
_ocr_lock = Lock()


def _build_engine() -> Any:
    """Construct PaddleOCR with a single-threaded, no-multiprocessing config.

    ``cpu_threads=1`` caps the native inference thread pool — this is the
    valid knob on the ``PaddleOCR()`` constructor. (``use_mp`` /
    ``total_process_num`` are not constructor kwargs; they belong to
    Paddle's training/serving CLIs, so passing them here raises TypeError
    on every version and is silently skipped below.)

    ``enable_mkldnn=False`` dodges the 3.x PIR executor crash on Windows.

    The fallback loop exists because PaddleOCR's kwarg signature changed
    repeatedly between 2.x → 2.7 → 3.x. Each variant is logged so a
    future silent-crash debug session can see which one died.
    """
    from paddleocr import PaddleOCR  # imported lazily so module import is safe

    variants: List[Dict[str, Any]] = [
        # 3.x: no orientation model, oneDNN off, single-threaded
        {"lang": "en", "use_textline_orientation": False,
         "enable_mkldnn": False, "cpu_threads": 1},
        # 2.7: use_gpu still accepted, single-threaded
        {"lang": "en", "use_angle_cls": False, "use_gpu": False,
         "show_log": False, "enable_mkldnn": False, "cpu_threads": 1},
        # 2.x generic
        {"lang": "en", "use_angle_cls": False,
         "enable_mkldnn": False, "cpu_threads": 1},
        # Fallbacks if cpu_threads or enable_mkldnn are rejected
        {"lang": "en", "use_textline_orientation": False},
        {"lang": "en", "use_angle_cls": False},
        {"lang": "en"},
    ]

    first_error: Optional[BaseException] = None
    for i, kwargs in enumerate(variants):
        try:
            print(f"[paddle_service] trying PaddleOCR init variant {i}: "
                  f"{list(kwargs.keys())}", file=sys.stderr, flush=True)
            engine = PaddleOCR(**kwargs)
            print(f"[paddle_service] variant {i} succeeded", file=sys.stderr, flush=True)
            return engine
        except TypeError as e:
            # Bad kwarg name for this Paddle version — try the next.
            print(f"[paddle_service] variant {i} rejected kwargs: {e}",
                  file=sys.stderr, flush=True)
            continue
        except Exception as e:
            # Real init failure (model download, MKL, CUDA probe, etc.).
            # Remember the first one; keep trying simpler variants in case
            # the failure is specific to a flag this version doesn't like.
            if first_error is None:
                first_error = e
            print(f"[paddle_service] variant {i} failed: {type(e).__name__}: {e}",
                  file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            continue

    raise RuntimeError(
        f"PaddleOCR failed to initialize after {len(variants)} attempts. "
        f"First error: {type(first_error).__name__ if first_error else 'None'}: "
        f"{first_error}"
    ) from first_error


def _engine() -> Any:
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = _build_engine()
    return _ocr_engine


# Cap the longest side of incoming images so Paddle's DB detection stage
# never materializes a multi-megapixel intermediate tensor. 1600 px keeps
# KTP text legible (the card normally fills the frame) while fitting
# comfortably in a low-RAM worker.
_MAX_IMAGE_SIDE = 1600


class PaddleService:
    """OCR service for Indonesian KTP using PaddleOCR (deep learning)."""

    @staticmethod
    def warmup() -> None:
        """Build the engine now (called from the worker initializer)."""
        _engine()

    @staticmethod
    def _decode(image_bytes: bytes) -> np.ndarray:
        """Decode bytes → BGR ndarray and downscale to ≤ _MAX_IMAGE_SIDE.

        Phone cameras produce 3000–4000 px images that Paddle's detector
        expands internally, hitting cv::OutOfMemoryError on tight RAM.
        Resizing here once is much cheaper than letting Paddle do it.
        """
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Data gambar tidak valid")

        h, w = image.shape[:2]
        longest = max(h, w)
        if longest > _MAX_IMAGE_SIDE:
            scale = _MAX_IMAGE_SIDE / longest
            new_size = (int(round(w * scale)), int(round(h * scale)))
            image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
        return image

    @staticmethod
    def _run_ocr(img: np.ndarray) -> Optional[List[Any]]:
        """Run inference under a lock to serialize concurrent access.

        Orientation classification is configured at init time, so we don't
        pass ``cls`` here — 3.x rejects it and 2.x defaults are fine.
        """
        with _ocr_lock:
            return _engine().ocr(img)

    @staticmethod
    def _parse_result(result: Any) -> Tuple[List[str], List[float]]:
        """Normalize PaddleOCR output across versions.

        2.x per-image shape: ``[[box, (text, conf)], ...]``
        3.x per-image shape: dict/OCRResult with ``rec_texts`` + ``rec_scores``.
        """
        texts: List[str] = []
        confidences: List[float] = []

        if not result:
            return texts, confidences

        for page in result:
            if page is None:
                continue

            # PaddleOCR 3.x: OCRResult object
            if hasattr(page, "rec_texts"):
                rec_texts = list(getattr(page, "rec_texts", []) or [])
                rec_scores = list(getattr(page, "rec_scores", []) or [])
            # PaddleOCR 3.x: dict payload
            elif isinstance(page, dict):
                rec_texts = list(page.get("rec_texts") or [])
                rec_scores = list(page.get("rec_scores") or [])
            # PaddleOCR 2.x: list of [box, (text, conf)]
            elif isinstance(page, list):
                rec_texts, rec_scores = [], []
                for line in page:
                    try:
                        rec_texts.append(line[1][0])
                        rec_scores.append(line[1][1])
                    except (IndexError, TypeError):
                        continue
            else:
                continue

            for t, s in zip(rec_texts, rec_scores):
                texts.append(str(t))
                try:
                    confidences.append(float(s))
                except (TypeError, ValueError):
                    continue

        return texts, confidences

    @staticmethod
    def extract_ktp_data(image_bytes: bytes) -> Dict[str, Any]:
        try:
            img = PaddleService._decode(image_bytes)
            result = PaddleService._run_ocr(img)

            texts, confidences = PaddleService._parse_result(result)
            if not texts:
                return PaddleService._error_result("Tidak ada teks yang terdeteksi")

            combined_text = "\n".join(texts)
            data = KtpParser.parse(combined_text)

            data["confidence_score"]["average_ocr_confidence"] = (
                round(sum(confidences) / len(confidences), 4) if confidences else 0.0
            )
            data["raw_text"] = combined_text
            return data

        except Exception as e:
            return PaddleService._error_result(str(e))

    @staticmethod
    def _error_result(error: str) -> Dict[str, Any]:
        result = KtpParser.empty_result()
        result["confidence_score"]["average_ocr_confidence"] = 0.0
        result["raw_text"] = ""
        result["error"] = error
        return result
