"""Tesseract-based OCR service for Indonesian KTP.

Responsibilities:
- Image decoding and preprocessing variants
- Multi-pass OCR via Tesseract
- Delegates text → structured fields to KtpParser
"""

import cv2
import numpy as np
import pytesseract
from typing import Dict, Any, List

from app.ktp_parser import KtpParser

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


class OCRService:
    """OCR service for Indonesian KTP using Tesseract."""

    # ------------- preprocessing variants -------------

    @staticmethod
    def _decode(image_bytes: bytes) -> np.ndarray:
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid image data")
        return image

    @staticmethod
    def _preprocess_aggressive(gray: np.ndarray) -> np.ndarray:
        denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
        upscaled = cv2.resize(denoised, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        denoised2 = cv2.fastNlMeansDenoising(upscaled, h=10, templateWindowSize=7, searchWindowSize=21)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised2)
        _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        return cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    @staticmethod
    def _preprocess_adaptive(gray: np.ndarray) -> np.ndarray:
        upscaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        blurred = cv2.bilateralFilter(upscaled, 9, 75, 75)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        return cv2.adaptiveThreshold(
            enhanced, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            blockSize=31, C=15,
        )

    @staticmethod
    def _preprocess_clahe_only(gray: np.ndarray) -> np.ndarray:
        upscaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        return clahe.apply(upscaled)

    @staticmethod
    def _ocr_variants(image_bytes: bytes) -> List[str]:
        """Run OCR through multiple preprocessing + PSM combinations."""
        gray = cv2.cvtColor(OCRService._decode(image_bytes), cv2.COLOR_BGR2GRAY)
        pipelines = [
            OCRService._preprocess_aggressive(gray),
            OCRService._preprocess_adaptive(gray),
            OCRService._preprocess_clahe_only(gray),
        ]
        configs = ["--oem 3 --psm 6", "--oem 3 --psm 4"]
        texts: List[str] = []
        for img in pipelines:
            for cfg in configs:
                try:
                    txt = pytesseract.image_to_string(img, config=cfg)
                    if txt and txt.strip():
                        texts.append(txt)
                except pytesseract.TesseractError:
                    continue
        return texts

    # ------------- entry point -------------

    @staticmethod
    def extract_ktp_data(image_bytes: bytes) -> Dict[str, Any]:
        """Run OCR multi-pass and parse into structured KTP fields."""
        try:
            texts = OCRService._ocr_variants(image_bytes)
            if not texts:
                result = KtpParser.empty_result()
                result["raw_text"] = ""
                return result

            combined = "\n".join(texts)
            result = KtpParser.parse(combined)
            result["raw_text"] = combined
            return result
        except Exception as e:
            result = KtpParser.empty_result()
            result["raw_text"] = ""
            result["error"] = str(e)
            return result
