"""FastAPI backend for Voice Agent."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import base64
import time
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.services.llm_base import strip_markdown
from app.services.rag_pipeline import get_rag_pipeline
from app.services.text_to_speech import AVAILABLE_VOICES, get_tts_service
from app.utils.config import Config

app = FastAPI(title="Voice Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str


class TTSRequest(BaseModel):
    text: str
    voice: Optional[str] = None


def _llm_response_to_dict(r):
    if r is None:
        return None
    text = (r.response_text or "").strip()
    text = strip_markdown(text)
    return {
        "model_name": r.model_name,
        "response_text": text,
        "response_time": r.response_time,
        "error": r.error,
    }


def _quality_score(text: str) -> float:
    """Content-based quality score 0-100 (no speed)."""
    if not text or not text.strip():
        return 0
    t = text.strip()
    words = len(t.split())
    score = 0
    # Substance: length (up to 35 pts)
    if words >= 40:
        score += 35
    elif words >= 25:
        score += 28
    elif words >= 15:
        score += 20
    elif words >= 8:
        score += 12
    # Specificity: numbers, currency (up to 20 pts)
    if any(c.isdigit() for c in t):
        score += 10
    if "AED" in t or "aed" in t.lower() or "$" in t or "£" in t:
        score += 10
    # Contact/completeness (up to 15 pts)
    if "contact" in t.lower() or "phone" in t.lower() or "+" in t:
        score += 10
    # Not a refusal (up to 20 pts)
    if "I don't have" not in t and "I don't know" not in t and "not in my knowledge" not in t.lower():
        score += 20
    elif "I don't have" in t or "I don't know" in t:
        score += 5  # polite refusal still gets some credit
    # Structure: lists, paragraphs (up to 10 pts)
    if "\n" in t or "•" in t or "- " in t:
        score += 5
    return min(score, 100)


def _speed_score(response_time: float) -> float:
    """Speed score 0-100 (faster = higher). 0s=100, 12s=0."""
    if response_time <= 0:
        return 100
    return max(0, 100 * (1 - response_time / 12))


def _score_response(r) -> dict | None:
    """Quality + speed -> overall score (0-100). 60% quality, 40% speed."""
    if r is None or r.error:
        return None
    text = r.response_text or ""
    quality = _quality_score(text)
    speed = _speed_score(r.response_time)
    overall = round(0.6 * quality + 0.4 * speed, 1)
    return {
        "quality": round(quality, 1),
        "speed": round(speed, 1),
        "overall": overall,
        "word_count": len(text.split()),
        "response_time": r.response_time,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def config_status():
    c = Config()
    return c.validate()


@app.get("/voices")
def voices():
    return AVAILABLE_VOICES


def _stream_query(query: str):
    """Generator that yields SSE events as each LLM responds."""
    pipeline = get_rag_pipeline()
    if not pipeline._initialized:
        pipeline.initialize()

    retrieval_start = time.time()
    chunks, metadata = pipeline.retrieval_service.retrieve_with_context(
        query=query, top_k=5, min_score=0.25
    )
    retrieval_time = time.time() - retrieval_start

    yield f"data: {json.dumps({'type': 'retrieval', 'retrieval_time': round(retrieval_time, 3), 'chunks': len(chunks)})}\n\n"

    conversation_history = pipeline.conversation_memory.get_history()

    import concurrent.futures
    start_time = time.time()
    results = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = {}
        for name in ["gemini", "kimi", "deepseek"]:
            if name in pipeline.llm_orchestrator.services:
                futures[name] = executor.submit(
                    pipeline.llm_orchestrator._run_single_llm,
                    name, query, chunks, conversation_history
                )

        for future in concurrent.futures.as_completed(futures.values()):
            model = None
            for n, f in futures.items():
                if f == future:
                    model = n
                    break
            try:
                resp = future.result()
            except Exception as e:
                from app.services.llm_base import LLMResponse
                resp = LLMResponse(model_name=model or "unknown", response_text="", response_time=0, error=str(e))
            results[model] = resp
            d = _llm_response_to_dict(resp)
            d["scoring"] = _score_response(resp)
            yield f"data: {json.dumps({'type': 'llm_response', 'model': model, 'response': d})}\n\n"

    total_time = time.time() - start_time + retrieval_time

    best = None
    for r in results.values():
        if r and not r.error:
            best = r
            break
    if best:
        pipeline.conversation_memory.add_turn(query, best.response_text)

    all_scores = {}
    for name, resp in results.items():
        sc = _score_response(resp)
        if sc:
            all_scores[name] = sc
    ranked = sorted(all_scores.keys(), key=lambda k: all_scores[k]["overall"], reverse=True)
    ranking = {name: i + 1 for i, name in enumerate(ranked)}

    # Pre-generate TTS in parallel for instant Listen playback
    tts_svc = get_tts_service()

    def _gen_tts(model: str, text: str):
        if not text or not text.strip():
            return model, None
        r = tts_svc.synthesize_to_bytes(strip_markdown(text).strip())
        return model, base64.b64encode(r.audio_data).decode() if r.audio_data and not r.error else None

    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as tts_exec:
        tts_futures = {
            m: tts_exec.submit(_gen_tts, m, results.get(m) and results[m].response_text or "")
            for m in ["gemini", "kimi", "deepseek"] if results.get(m) and not results[m].error
        }
        for fut in concurrent.futures.as_completed(tts_futures.values()):
            model, audio_b64 = fut.result()
            if audio_b64:
                yield f"data: {json.dumps({'type': 'tts_ready', 'model': model, 'audio_base64': audio_b64})}\n\n"

    yield f"data: {json.dumps({'type': 'done', 'total_time': round(total_time, 3), 'ranking': ranking, 'scores': {k: v for k, v in all_scores.items()}})}\n\n"


@app.post("/query")
def query_endpoint(req: QueryRequest):
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        pipeline = get_rag_pipeline()
        result = pipeline.query(req.query.strip())
        responses = {
            "gemini": _llm_response_to_dict(result.llm_responses.gemini),
            "kimi": _llm_response_to_dict(result.llm_responses.kimi),
            "deepseek": _llm_response_to_dict(result.llm_responses.deepseek),
        }
        scores = {}
        for name in ["gemini", "kimi", "deepseek"]:
            r = getattr(result.llm_responses, name, None)
            sc = _score_response(r)
            if sc:
                scores[name] = sc
            if responses[name]:
                responses[name]["scoring"] = sc
        ranked = sorted(scores.keys(), key=lambda k: scores[k]["overall"], reverse=True)
        ranking = {name: i + 1 for i, name in enumerate(ranked)}

        # Pre-generate TTS in parallel for instant Listen playback
        import concurrent.futures
        tts_svc = get_tts_service()

        def _tts_one(m):
            r = getattr(result.llm_responses, m, None)
            if not r or r.error or not r.response_text:
                return m, None
            tts_r = tts_svc.synthesize_to_bytes(strip_markdown(r.response_text).strip())
            if tts_r.audio_data and not tts_r.error:
                return m, base64.b64encode(tts_r.audio_data).decode()
            return m, None

        tts_audio = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            for m, b64 in ex.map(_tts_one, ["gemini", "kimi", "deepseek"]):
                if b64:
                    tts_audio[m] = b64

        return {
            "query": result.query,
            "retrieval_time": result.retrieval_time,
            "total_time": result.total_time,
            "llm_responses": responses,
            "ranking": ranking,
            "scores": scores,
            "tts_audio": tts_audio,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    """SSE streaming endpoint: sends each LLM response as it arrives."""
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    return StreamingResponse(
        _stream_query(req.query.strip()),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/tts")
def tts(req: TTSRequest):
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    try:
        tts_svc = get_tts_service()
        if req.voice:
            tts_svc.set_voice(req.voice)
        r = tts_svc.synthesize_to_bytes(req.text.strip())
        if r.error:
            raise HTTPException(status_code=500, detail=r.error)
        return {"audio_base64": base64.b64encode(r.audio_data).decode(), "format": "mp3"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
