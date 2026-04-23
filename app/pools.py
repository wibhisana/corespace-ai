"""Process pools that isolate heavy ML engines from the FastAPI parent.

Why processes, not threads: DeepFace (TensorFlow) and PaddleOCR (PaddlePaddle)
each bring their own copy of OpenMP / oneDNN / MKL. On Windows those DLLs
collide in-process and abort at the C level with no Python traceback. Running
each engine in its own spawned child isolates the native runtimes completely.

Pools are created in FastAPI's lifespan (see app/main.py) and shut down on
exit. Each pool has max_workers=1 because the engines are single-instance and
cheap to queue — raise this only if you measure contention.
"""

import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, Optional

# Windows has no fork; spawn is the only portable context.
_ctx = mp.get_context("spawn")

_paddle_pool: Optional[ProcessPoolExecutor] = None
_face_pool: Optional[ProcessPoolExecutor] = None


# --------- worker-side initializers (run once per child process) ---------

def _paddle_init() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
    # Build the engine eagerly so the first request doesn't pay the cost.
    from app.paddle_service import PaddleService
    PaddleService.warmup()


def _face_init() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    # Force CPU unless the user explicitly wants GPU; avoids CUDA probe crashes.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    # DeepFace lazy-loads on first verify(); no eager warmup here keeps startup
    # fast. Swap to a dummy verify() if you want zero first-request latency.


# --------- worker-side task functions (must be top-level for pickling) ---------

def run_paddle(image_bytes: bytes) -> Dict[str, Any]:
    from app.paddle_service import PaddleService
    return PaddleService.extract_ktp_data(image_bytes)


def run_face(ref_bytes: bytes, selfie_bytes: bytes) -> Dict[str, Any]:
    from app.face_service import FaceService
    return FaceService.verify_faces(ref_bytes, selfie_bytes)


# --------- lifecycle (called from FastAPI lifespan) ---------

def start_pools() -> None:
    global _paddle_pool, _face_pool
    if _paddle_pool is None:
        _paddle_pool = ProcessPoolExecutor(
            max_workers=1, mp_context=_ctx, initializer=_paddle_init
        )
    if _face_pool is None:
        _face_pool = ProcessPoolExecutor(
            max_workers=1, mp_context=_ctx, initializer=_face_init
        )


def shutdown_pools() -> None:
    global _paddle_pool, _face_pool
    if _paddle_pool is not None:
        _paddle_pool.shutdown(wait=False, cancel_futures=True)
        _paddle_pool = None
    if _face_pool is not None:
        _face_pool.shutdown(wait=False, cancel_futures=True)
        _face_pool = None


def paddle_pool() -> ProcessPoolExecutor:
    if _paddle_pool is None:
        raise RuntimeError("Paddle pool not started — did the lifespan run?")
    return _paddle_pool


def face_pool() -> ProcessPoolExecutor:
    if _face_pool is None:
        raise RuntimeError("Face pool not started — did the lifespan run?")
    return _face_pool


# --------- self-healing: respawn a dead pool ---------
# Called by the API layer when run_in_executor() raises BrokenProcessPool.
# The old executor is shut down non-blockingly and a fresh one takes its
# place, so the next request arrives on a clean worker process.

def restart_paddle_pool() -> None:
    global _paddle_pool
    old = _paddle_pool
    _paddle_pool = ProcessPoolExecutor(
        max_workers=1, mp_context=_ctx, initializer=_paddle_init
    )
    if old is not None:
        try:
            old.shutdown(wait=False, cancel_futures=True)
        except Exception:
            # Old pool is already broken; nothing useful to do here.
            pass


def restart_face_pool() -> None:
    global _face_pool
    old = _face_pool
    _face_pool = ProcessPoolExecutor(
        max_workers=1, mp_context=_ctx, initializer=_face_init
    )
    if old is not None:
        try:
            old.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
