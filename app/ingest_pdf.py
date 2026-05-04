import logging
import os
import re
import shutil
from hashlib import sha256
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MIN_CHARS_PER_PAGE = 100
PASAL_RE = re.compile(r"\bPasal\s+(\d+[A-Za-z]?)", re.IGNORECASE)
BAB_RE = re.compile(r"\bBAB\s+([IVXLCDM]+|\d+)", re.IGNORECASE)

_embeddings: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Lazy module-level singleton — model load (~120MB) is not free per call."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )
    return _embeddings


def _load_pdf(pdf_path: str) -> list[Document]:
    try:
        return PyPDFLoader(pdf_path).load()
    except Exception as e:
        raise RuntimeError(f"Gagal membaca PDF '{pdf_path}': {e}") from e


def _looks_scanned(documents: list[Document]) -> bool:
    if not documents:
        return True
    total_chars = sum(len(d.page_content.strip()) for d in documents)
    return total_chars < MIN_CHARS_PER_PAGE * len(documents)


def _ocr_fallback(pdf_path: str) -> list[Document]:
    """Render each PDF page and OCR it via the existing PaddleOCR engine.

    Imports paddle_service lazily because importing it pulls in PaddlePaddle's
    native runtime, which clashes with TensorFlow's OpenMP DLL on Windows
    (see paddle_service.py docstring). Safe here only because this ingest
    runs as a CLI one-shot — do not call from inside the FastAPI parent.
    """
    try:
        import fitz
    except ImportError as e:
        raise RuntimeError(
            "PDF tampaknya hasil scan/gambar. Install PyMuPDF untuk OCR fallback: "
            "pip install pymupdf"
        ) from e

    import cv2
    import numpy as np

    try:
        from app.paddle_service import PaddleService
    except ImportError:
        from paddle_service import PaddleService

    docs: list[Document] = []
    with fitz.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img = cv2.imdecode(
                np.frombuffer(pix.tobytes("png"), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            result = PaddleService._run_ocr(img)
            texts, _ = PaddleService._parse_result(result)
            text = "\n".join(texts).strip()
            if text:
                docs.append(Document(
                    page_content=text,
                    metadata={"source": pdf_path, "page": page_num, "extracted_via": "ocr"},
                ))
    return docs


def _split(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        length_function=len,
        separators=["\n\nBAB ", "\n\nPasal ", "\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def _carry_section_metadata(chunks: list[Document]) -> None:
    """Propagate the active BAB/Pasal forward — a chunk may belong to a section
    whose heading was emitted in a previous chunk."""
    current_bab: str | None = None
    current_pasal: str | None = None
    for chunk in chunks:
        if m := BAB_RE.search(chunk.page_content):
            current_bab = m.group(1)
        if m := PASAL_RE.search(chunk.page_content):
            current_pasal = m.group(1)
        if current_bab:
            chunk.metadata["bab"] = current_bab
        if current_pasal:
            chunk.metadata["pasal"] = current_pasal


def _deterministic_ids(chunks: list[Document]) -> list[str]:
    ids = []
    for chunk in chunks:
        src = Path(chunk.metadata.get("source", "doc")).stem
        page = chunk.metadata.get("page", "?")
        digest = sha256(chunk.page_content.encode("utf-8")).hexdigest()[:16]
        ids.append(f"{src}-p{page}-{digest}")
    return ids


def process_pdf_to_vector_db(
    pdf_path: str,
    db_dir: str = "./chroma_db",
    reset_db: bool = True,
) -> int:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"File PDF tidak ditemukan: {pdf_path}")

    logger.info("1. Membaca dokumen: %s", pdf_path)
    documents = _load_pdf(pdf_path)
    logger.info("   Terbaca %d halaman.", len(documents))

    if _looks_scanned(documents):
        logger.warning(
            "   PDF terdeteksi sebagai scan/image (teks <%d char/halaman). "
            "Beralih ke OCR fallback (PaddleOCR)...",
            MIN_CHARS_PER_PAGE,
        )
        documents = _ocr_fallback(pdf_path)
        logger.info("   OCR menghasilkan %d halaman dengan teks.", len(documents))
        if not documents:
            raise ValueError(
                f"Tidak ada teks yang berhasil diekstrak dari '{pdf_path}' "
                "(baik via PyPDF maupun OCR)."
            )

    logger.info("2. Memotong teks dengan separator BAB/Pasal-aware...")
    chunks = _split(documents)
    _carry_section_metadata(chunks)
    logger.info("   Dokumen dipecah menjadi %d potongan teks.", len(chunks))

    logger.info("3. Memuat model embedding multilingual: %s", EMBED_MODEL)
    embeddings = get_embeddings()

    if reset_db and os.path.isdir(db_dir):
        logger.info("   Menghapus DB lama di %s untuk re-ingest yang idempoten.", db_dir)
        shutil.rmtree(db_dir)

    logger.info("4. Menyimpan ke ChromaDB lokal di %s...", db_dir)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        ids=_deterministic_ids(chunks),
        persist_directory=db_dir,
    )

    logger.info("Sukses! %d chunks tersimpan di: %s", len(chunks), db_dir)
    return len(chunks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    TARGET_PDF = os.path.join(BASE_DIR, "data", "raw", "buku_saku_hrd.pdf")
    DB_DIR = os.path.join(BASE_DIR, "chroma_db")
    process_pdf_to_vector_db(TARGET_PDF, DB_DIR)
