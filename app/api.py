import asyncio
import logging
from concurrent.futures.process import BrokenProcessPool
from concurrent.futures import ProcessPoolExecutor
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import Any, Callable, Dict, Optional

import os
from pydantic import BaseModel
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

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

class HRChatRequest(BaseModel):
    question: str


async def _run_on_pool(
    get_pool: Callable[[], ProcessPoolExecutor],
    restart: Callable[[], None],
    name: str,
    fn: Callable[..., Any],
    *args: Any,
) -> Any:
    """Run ``fn(*args)`` on a process pool with self-healing."""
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
    try:
        ref_data = await reference_image.read()
        selfie_data = await selfie_image.read()

        try:
            result = await _run_on_pool(
                face_pool, restart_face_pool, "face",
                run_face, ref_data, selfie_data,
            )
        except BrokenProcessPool:
            raise HTTPException(
                status_code=503,
                detail="Face worker crashed (likely OOM) and has been restarted. Please retry your request.",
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
    try:
        image_data = await ktp_image.read()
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
    try:
        image_data = await ktp_image.read()
        try:
            extracted_data = await _run_on_pool(
                paddle_pool, restart_paddle_pool, "paddle",
                run_paddle, image_data,
            )
        except BrokenProcessPool:
            raise HTTPException(
                status_code=503,
                detail="Paddle worker crashed (likely OOM) and has been restarted. Please retry.",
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


def _pick_winner(paddle_data: Dict[str, Any], tesseract_data: Dict[str, Any]) -> str:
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
    try:
        image_data = await ktp_image.read()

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
    

# --- HR RAG chain ---
_HR_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HR_DB_DIR = os.path.join(_HR_BASE_DIR, "chroma_db")

# PROMPT DIPERBARUI: Dibuat sangat sederhana agar model Qwen 3B tidak bingung
_HR_SYSTEM_PROMPT = (
    "Kamu adalah asisten HRD PT CoreSpace Teknologi Indonesia.\n"
    "Jawab pertanyaan pengguna HANYA berdasarkan teks pada bagian 'Konteks' di bawah.\n\n"
    "Aturan:\n"
    "1. Jika jawaban ADA di Konteks, jawablah dengan singkat, ramah, dan pastikan angka/durasi akurat.\n"
    "2. Jika jawaban TIDAK ADA di Konteks, kamu HANYA BOLEH menjawab dengan kalimat ini: 'Maaf, saya tidak menemukan informasi tersebut di kebijakan perusahaan.' (Jangan tambahkan kalimat lain).\n\n"
    "Konteks:\n{context}"
)

_hr_chain: Any = None


def _build_hr_chain() -> Any:
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = Chroma(persist_directory=_HR_DB_DIR, embedding_function=embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    llm = ChatOllama(
        model="qwen2.5:3b",
        temperature=0.0,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", _HR_SYSTEM_PROMPT),
        ("human", "{input}"),
    ])
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, question_answer_chain)


def get_hr_chain() -> Any:
    global _hr_chain
    if _hr_chain is None:
        logger.info("Building HR RAG chain (embeddings + Chroma + Ollama)...")
        _hr_chain = _build_hr_chain()
        logger.info("HR RAG chain ready.")
    return _hr_chain


@router.post("/hr-chat")
async def hr_chat(request: HRChatRequest) -> Dict[str, Any]:
    question = (request.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    try:
        rag_chain = get_hr_chain()

        if not hasattr(rag_chain, "ainvoke"):
            raise RuntimeError(
                "HR RAG chain does not expose ainvoke; refusing to fall back "
                "to sync invoke (would block the event loop)."
            )
        response = await rag_chain.ainvoke({"input": question})

        references: list[str] = []
        seen: set[str] = set()
        for doc in response.get("context", []) or []:
            metadata = getattr(doc, "metadata", {}) or {}
            bab = str(metadata.get("bab", "")).strip()
            pasal = str(metadata.get("pasal", "")).strip()

            if not bab and not pasal:
                continue

            parts: list[str] = []
            if bab:
                parts.append(f"BAB {bab}")
            if pasal:
                parts.append(f"Pasal {pasal}")
            citation = " ".join(parts)

            if citation not in seen:
                seen.add(citation)
                references.append(citation)

        return {
            "status": "success",
            "answer": response["answer"],
            "references": references,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("HR chat failed")
        raise HTTPException(status_code=500, detail=str(e))