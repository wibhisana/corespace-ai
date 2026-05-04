"""Pre-download the multilingual embedding model used by app/ingest_pdf.py.

Run this once after a fresh checkout, after clearing a corrupted cache, or
any time the embedding model in app/ingest_pdf.py is changed.

    python download_model.py

Why a separate script: huggingface_hub's snapshot_download has built-in
chunked downloads with hash-verified resume. Triggering it explicitly (instead
of letting the implicit download fire on first ingest) gives you a clean
retry loop, visible progress bars, and a verification step — so a flaky
network can't leave you with a half-baked cache that only fails at query time.
"""

import logging
import sys
import time

from huggingface_hub import snapshot_download
from huggingface_hub.utils import HfHubHTTPError

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_RETRIES = 5
INITIAL_BACKOFF_SEC = 5
MAX_BACKOFF_SEC = 60

# Skip artifacts the PyTorch path doesn't need — saves ~200MB and avoids
# pulling weights you'll never load.
IGNORE_PATTERNS = [
    "*.onnx",
    "*.onnx_data",
    "openvino*",
    "rust_model.ot",
    "tf_model.h5",
    "flax_model.msgpack",
]

logger = logging.getLogger("download_model")


def download_with_retry(repo_id: str) -> str:
    """Download the full model snapshot with exponential backoff.

    snapshot_download already resumes interrupted blobs by hash, so each retry
    continues where the previous attempt died — no wasted bandwidth on retry.
    """
    backoff = INITIAL_BACKOFF_SEC
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(
                "Attempt %d/%d — downloading %s (resume-on-retry enabled)...",
                attempt, MAX_RETRIES, repo_id,
            )
            local_dir = snapshot_download(
                repo_id=repo_id,
                ignore_patterns=IGNORE_PATTERNS,
            )
            logger.info("Snapshot ready at: %s", local_dir)
            return local_dir

        except HfHubHTTPError as e:
            status = getattr(e.response, "status_code", None)
            # 4xx (except 429 rate-limit) means the request itself is wrong —
            # repo gone, gated, no auth. Retrying won't help.
            if status and 400 <= status < 500 and status != 429:
                logger.error("Non-retryable HTTP %s: %s", status, e)
                raise
            logger.warning(
                "HTTP error on attempt %d: %s — retrying in %ds", attempt, e, backoff,
            )

        except (ConnectionError, TimeoutError, OSError) as e:
            logger.warning(
                "Network/IO error on attempt %d: %s — retrying in %ds",
                attempt, e, backoff,
            )

        if attempt < MAX_RETRIES:
            time.sleep(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF_SEC)

    raise RuntimeError(
        f"Failed to download {repo_id} after {MAX_RETRIES} attempts. "
        "Check your internet connection or HF_HUB_OFFLINE / proxy settings."
    )


def verify(local_dir: str) -> None:
    """Round-trip an embedding so we catch silent corruption now, not at ingest."""
    from sentence_transformers import SentenceTransformer

    logger.info("Memverifikasi model dengan inferensi dummy...")
    model = SentenceTransformer(local_dir)
    vec = model.encode(["uji coba embedding HRD"])
    dim = len(vec[0])
    logger.info("Verifikasi OK — dimensi embedding = %d", dim)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    try:
        local_dir = download_with_retry(MODEL_ID)
        verify(local_dir)
    except KeyboardInterrupt:
        logger.warning(
            "Dibatalkan oleh user. Jalankan ulang skrip ini untuk melanjutkan "
            "dari titik terhenti — blob yang sudah selesai tidak akan diunduh ulang."
        )
        return 130
    except Exception as e:
        logger.error("Gagal mengunduh model: %s", e, exc_info=True)
        return 1

    logger.info("Sukses! Model '%s' siap dipakai oleh app/ingest_pdf.py", MODEL_ID)
    return 0


if __name__ == "__main__":
    sys.exit(main())
