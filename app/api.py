import asyncio
import logging
from concurrent.futures.process import BrokenProcessPool
from concurrent.futures import ProcessPoolExecutor
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import Any, Callable, Dict, Optional

# NOTE: face_service and paddle_service are intentionally NOT imported here.
# They live only inside their respective worker processes (app/pools.py).
# Tesseract (pure-Python shell-out) stays in-process.
from app.ocr_service import OCRService
from app.pools import (
    paddle_pool, face_pool, run_paddle, run_face,
    restart_paddle_pool, restart_face_pool,
)

logger = logging.getLogger(__name__)

router = APIRouter()


async def _run_on_pool(
    get_pool: Callable[[], ProcessPoolExecutor],
    restart: Callable[[], None],
    name: str,
    fn: Callable[..., Any],
    *args: Any,
) -> Any:
    """Run ``fn(*args)`` on a process pool with self-healing.

    On ``BrokenProcessPool`` (child segfaulted / was OOM-killed), respawn
    the pool so the next request is clean and re-raise so the caller can
    translate to an HTTP response. We deliberately do NOT auto-retry: if
    the crash was caused by this specific input (e.g. OOM on a huge
    image), retrying would crash the fresh worker too.
    """
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(get_pool(), fn, *args)
    except BrokenProcessPool as e:
        logger.warning("%s pool broken (%s) — restarting", name, e)
        try:
            restart()
            logger.info("%s pool restarted", name)
        except Exception:
            logger.exception("%s pool restart failed", name)
        raise


@router.post("/api/v1/verify-face")
async def verify_face(
    reference_image: UploadFile = File(...),
    selfie_image: UploadFile = File(...)
) -> Dict[str, Any]:
    """
    Endpoint to verify if two uploaded images match.

    Args:
        reference_image: The reference face image.
        selfie_image: The selfie image to compare.

    Returns:
        Dict with status, match result, similarity score, and message.
    """
    try:
        ref_data = await reference_image.read()
        selfie_data = await selfie_image.read()

        try:
            # Run DeepFace in its isolated child process — keeps TensorFlow
            # out of the FastAPI parent, which is what kept killing the worker.
            result = await _run_on_pool(
                face_pool, restart_face_pool, "face",
                run_face, ref_data, selfie_data,
            )
        except BrokenProcessPool:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Face worker crashed (likely OOM) and has been restarted. "
                    "Please retry your request."
                ),
            )

        status = "error" if result.get("error", False) else "success"
        response = {
            "status": status,
            "match": result["match"],
            "similarity_score": result["similarity_score"],
            "message": result["message"]
        }

        return response

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/api/v1/extract-ktp/tesseract")
async def extract_ktp_tesseract(
    ktp_image: UploadFile = File(...),
    debug: bool = False,
) -> Dict[str, Any]:
    """Extract data using Tesseract OCR."""
    try:
        image_data = await ktp_image.read()
        # Offload CPU-heavy OCR to a thread so we don't block the event loop
        extracted_data = await asyncio.to_thread(
            OCRService.extract_ktp_data, image_data
        )

        if not debug:
            extracted_data.pop("raw_text", None)

        return {
            "status": "success",
            "data": extracted_data,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/v1/extract-ktp/paddle")
async def extract_ktp_paddle(
    ktp_image: UploadFile = File(...),
    debug: bool = False,
) -> Dict[str, Any]:
    """Extract data using PaddleOCR (Deep Learning)."""
    try:
        image_data = await ktp_image.read()
        try:
            # Dispatch to the paddle worker. First call per worker downloads
            # the model into .paddleocr/ — subsequent calls are fast.
            extracted_data = await _run_on_pool(
                paddle_pool, restart_paddle_pool, "paddle",
                run_paddle, image_data,
            )
        except BrokenProcessPool:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Paddle worker crashed (likely OOM) and has been restarted. "
                    "Please retry, or use /extract-ktp/tesseract which runs "
                    "in-process and is unaffected."
                ),
            )

        if not debug:
            extracted_data.pop("raw_text", None)

        return {
            "status": "success",
            "data": extracted_data,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


_PADDLE_COMPLETENESS_THRESHOLD: float = 70.0


def _pick_winner(
    paddle_data: Dict[str, Any],
    tesseract_data: Dict[str, Any],
) -> str:
    """Decide which engine's result to return.

    Rules (highest priority first):
    1. Prefer the result whose NIK cross-validates against its DOB.
    2. Otherwise prefer the result with higher data_completeness.
    3. Tie → prefer Paddle (usually higher raw OCR quality).
    """
    p_conf = paddle_data.get("confidence_score", {})
    t_conf = tesseract_data.get("confidence_score", {})

    p_valid = bool(p_conf.get("is_nik_valid", False))
    t_valid = bool(t_conf.get("is_nik_valid", False))
    p_comp = float(p_conf.get("data_completeness", 0.0))
    t_comp = float(t_conf.get("data_completeness", 0.0))

    if p_valid and not t_valid:
        return "paddle"
    if t_valid and not p_valid:
        return "tesseract"
    if t_comp > p_comp:
        return "tesseract"
    return "paddle"


@router.post("/api/v1/extract-ktp/smart")
async def extract_ktp_smart(
    ktp_image: UploadFile = File(...),
    debug: bool = False,
) -> Dict[str, Any]:
    """Smart ensemble: run PaddleOCR first, fall back to Tesseract when
    Paddle's result is not confident enough, then return whichever engine
    produced the best structured output.

    Fallback triggers if Paddle either fails NIK cross-validation OR the
    field completeness drops below 70%.
    """
    try:
        image_data = await ktp_image.read()

        # Step 1 — Paddle first (usually higher raw OCR quality). If the
        # Paddle worker crashed, treat it as a "Paddle lost" result and
        # fall through to the Tesseract fallback path — the caller still
        # gets structured data, just from the surviving engine.
        paddle_crashed = False
        paddle_data: Dict[str, Any]
        try:
            paddle_data = await _run_on_pool(
                paddle_pool, restart_paddle_pool, "paddle",
                run_paddle, image_data,
            )
        except BrokenProcessPool:
            paddle_crashed = True
            paddle_data = {
                "confidence_score": {
                    "is_nik_valid": False, "data_completeness": 0.0,
                    "average_ocr_confidence": 0.0,
                },
                "raw_text": "",
                "error": "paddle worker crashed; pool restarted",
            }

        p_conf = paddle_data.get("confidence_score", {})
        p_valid = bool(p_conf.get("is_nik_valid", False))
        p_comp = float(p_conf.get("data_completeness", 0.0))

        tesseract_data: Optional[Dict[str, Any]] = None
        fallback_triggered = (
            paddle_crashed
            or not p_valid
            or p_comp < _PADDLE_COMPLETENESS_THRESHOLD
        )

        if fallback_triggered:
            # Step 2 — Tesseract as a second opinion (stays in-process,
            # pytesseract shells out so no DLL conflict).
            tesseract_data = await asyncio.to_thread(
                OCRService.extract_ktp_data, image_data
            )
            engine_used = (
                "tesseract" if paddle_crashed
                else _pick_winner(paddle_data, tesseract_data)
            )
        else:
            engine_used = "paddle"

        winner_data = paddle_data if engine_used == "paddle" else tesseract_data
        # Guaranteed non-None: if fallback didn't run, winner is Paddle;
        # if it did, _pick_winner returned one of the two.
        assert winner_data is not None

        if not debug:
            winner_data.pop("raw_text", None)

        t_conf = (tesseract_data or {}).get("confidence_score", {}) if tesseract_data else {}
        metadata: Dict[str, Any] = {
            "engine_used": engine_used,
            "fallback_triggered": fallback_triggered,
            "paddle_crashed": paddle_crashed,
            "paddle": {
                "is_nik_valid": p_valid,
                "data_completeness": p_comp,
            },
            "tesseract": (
                {
                    "is_nik_valid": bool(t_conf.get("is_nik_valid", False)),
                    "data_completeness": float(t_conf.get("data_completeness", 0.0)),
                }
                if tesseract_data is not None
                else None
            ),
        }

        return {
            "status": "success",
            "data": winner_data,
            "metadata": metadata,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))