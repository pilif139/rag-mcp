import asyncio
import gc
import os
import time
from contextlib import asynccontextmanager

import mlx.core as mx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from mlx_embeddings import generate, load
from pydantic import BaseModel, Field

load_dotenv()

EMBED_MODEL = os.environ.get("EMBED_MODEL", "mlx-community/Qwen3-Embedding-0.6B-8bit")
IDLE_TIMEOUT_SECONDS = float(os.environ.get("IDLE_TIMEOUT_SECONDS", "300"))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "512"))
CHECK_INTERVAL_SECONDS = min(15.0, max(1.0, IDLE_TIMEOUT_SECONDS / 4))

_lock = asyncio.Lock()
_model = None
_tokenizer = None
_last_used: float | None = None


def _unload_sync() -> bool:
    global _model, _tokenizer, _last_used
    if _model is None:
        return False
    _model = None
    _tokenizer = None
    _last_used = None
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()
    print(f"[mlx-embed] unloaded {EMBED_MODEL} (idle)", flush=True)
    return True


def _load_sync() -> None:
    global _model, _tokenizer
    if _model is not None:
        return
    t0 = time.monotonic()
    print(f"[mlx-embed] loading {EMBED_MODEL} ...", flush=True)
    _model, _tokenizer = load(EMBED_MODEL)
    print(f"[mlx-embed] loaded {EMBED_MODEL} in {time.monotonic() - t0:.2f}s", flush=True)


def _embed_sync(texts: list[str]) -> list[list[float]]:
    outputs = generate(_model, _tokenizer, texts=texts, max_length=MAX_LENGTH)
    embeds = outputs.text_embeds if hasattr(outputs, "text_embeds") else outputs
    # Ensure L2 normalization for cosine similarity (<=> in pgvector).
    norms = mx.linalg.norm(embeds, axis=-1, keepdims=True)
    norms = mx.maximum(norms, mx.array(1e-12, dtype=embeds.dtype))
    normalized = embeds / norms
    mx.eval(normalized)
    return normalized.tolist()


async def _idle_watchdog() -> None:
    while True:
        await asyncio.sleep(CHECK_INTERVAL_SECONDS)
        if IDLE_TIMEOUT_SECONDS <= 0:
            continue
        async with _lock:
            if _model is not None and _last_used is not None:
                idle_for = time.monotonic() - _last_used
                if idle_for >= IDLE_TIMEOUT_SECONDS:
                    await asyncio.to_thread(_unload_sync)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_idle_watchdog())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        _unload_sync()


app = FastAPI(title="mlx-embed", lifespan=lifespan)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1)


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    dim: int
    model: str


@app.get("/health")
async def health():
    idle_seconds = (
        round(time.monotonic() - _last_used, 2)
        if _model is not None and _last_used is not None
        else None
    )
    return {
        "status": "ok",
        "model": EMBED_MODEL,
        "loaded": _model is not None,
        "idle_seconds": idle_seconds,
        "idle_timeout_seconds": IDLE_TIMEOUT_SECONDS,
    }


@app.post("/embed", response_model=EmbedResponse)
async def embed(req: EmbedRequest):
    global _last_used
    if not req.texts:
        raise HTTPException(status_code=400, detail="texts must not be empty")

    async with _lock:
        try:
            if _model is None:
                await asyncio.to_thread(_load_sync)
            embeddings = await asyncio.to_thread(_embed_sync, req.texts)
            _last_used = time.monotonic()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    dim = len(embeddings[0]) if embeddings else 0
    return EmbedResponse(embeddings=embeddings, dim=dim, model=EMBED_MODEL)


@app.post("/unload")
async def unload():
    async with _lock:
        unloaded = await asyncio.to_thread(_unload_sync)
    return {"unloaded": unloaded, "model": EMBED_MODEL}


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8090"))
    uvicorn.run(app, host=host, port=port)
