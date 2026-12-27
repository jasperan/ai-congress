"""Runs one chat request through the council.

HTTP and WebSocket clients share this path, so a mode, a validation rule or a
context source behaves the same whichever way the question arrives.
"""
import asyncio
import logging
import time
from typing import Awaitable, Callable, Dict, List, Optional

from fastapi import HTTPException

from .schemas import ChatRequest
from .state import config, default_models, event_logger, replays, swarm
from ..core.rag_engine import get_rag_engine
from ..integrations.web_search import get_web_search_engine

logger = logging.getLogger(__name__)

# Lazily created; module attributes so tests can substitute them.
rag_engine = None
web_search_engine = None


async def _web_context(question: str) -> List[dict]:
    global web_search_engine
    if web_search_engine is None:
        settings = config.web_search
        web_search_engine = get_web_search_engine(
            max_results=settings.max_results,
            timeout=settings.timeout,
            default_engine=settings.default_engine,
            searxng_url=settings.searxng_url or None,
            yacy_url=settings.yacy_url or None,
        )
    return await web_search_engine.search(question) or []


async def _document_context(question: str, document_ids: Optional[List[str]]) -> List[dict]:
    global rag_engine
    if rag_engine is None:
        rag_engine = get_rag_engine()
    if not document_ids:
        return await rag_engine.retrieve_context(question)
    per_document = max(1, config.rag.top_k // len(document_ids))
    chunks: List[dict] = []
    for document_id in document_ids:
        chunks += await rag_engine.retrieve_context(question, top_k=per_document, document_id=document_id)
    return chunks


async def _with_context(request: ChatRequest) -> tuple:
    """``(prompt, extra result fields)`` after web search and document retrieval."""
    blocks, extra = [], {}
    if request.search_web:
        results = await _web_context(request.prompt)
        if results:
            blocks.append(web_search_engine.format_results_for_context(results))
            extra["web_search_results"] = results
    if request.use_rag or request.document_ids:
        chunks = await _document_context(request.prompt, request.document_ids)
        if chunks:
            passages = "\n".join(
                f"[{i}] {c['content']}\n   (Source: {c['document_id']}, Similarity: {c['similarity']:.2f})\n"
                for i, c in enumerate(chunks, 1)
            )
            blocks.append(f"Relevant Context from Documents:\n\n{passages}")
            extra["sources"] = [
                {
                    "document_id": c.get("document_id", ""),
                    "similarity": round(float(c.get("similarity", 0.0)), 3),
                    "snippet": (c.get("content") or "")[:240],
                }
                for c in chunks[:8]
            ]
    if not blocks:
        return request.prompt, extra
    extra["context_sources"] = [
        {"type": kind, "count": len(extra[key])}
        for kind, key in (("web_search", "web_search_results"), ("rag", "sources")) if key in extra
    ]
    return "\n\n".join([*blocks, f"User Question: {request.prompt}"]), extra


async def _dispatch(request: ChatRequest, prompt: str, emit) -> Dict:
    try:
        council = swarm.using(request.inference_backend)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    models = request.models or default_models()

    if request.mode == "multi_model":
        return await council.multi_model_swarm(
            models=models, prompt=prompt, system_prompt=request.system_prompt,
            temperature=request.temperature, voting_mode=request.voting_mode, emit=emit,
        )
    if request.mode == "multi_request":
        return await council.multi_request_swarm(
            model=models[0], prompt=prompt,
            temperatures=request.temperatures or config.swarm.multi_request["temperatures"],
            system_prompt=request.system_prompt, emit=emit,
        )
    if request.mode == "hybrid":
        return await council.hybrid_swarm(
            models=models, prompt=prompt, temperatures=request.temperatures,
            system_prompt=request.system_prompt, emit=emit,
        )
    if request.mode == "deliberation":
        from .routes.deliberation import build_agents

        return await council.deliberation_swarm(
            agents=await build_agents(request.triad, models), prompt=prompt,
            temperature=request.temperature, evidence=request.evidence, emit=emit,
        )
    if request.mode == "personality":
        if not request.personalities:
            raise HTTPException(status_code=400, detail="Personalities required for personality mode")
        return await council.personality_swarm(
            personalities=[p.model_dump() for p in request.personalities], prompt=prompt,
            base_model=models[0],
            temperature=request.temperature, history=request.history, emit=emit,
        )
    raise HTTPException(status_code=400, detail=f"Unknown mode '{request.mode}'")


async def run_council(request: ChatRequest, emit: Optional[Callable[[dict], None]] = None) -> Dict:
    """Answer one request and put it on the record."""
    session = event_logger.new_session()
    started = time.monotonic()
    await event_logger.log_session(
        session, request.prompt, request.mode, request.voting_mode, request.models or [],
    )
    event_logger.log(
        "chat_request", session, mode=request.mode, voting_mode=request.voting_mode,
        model_count=len(request.models or []), use_rag=request.use_rag,
        search_web=request.search_web, stream=emit is not None,
    )
    try:
        prompt, extra = await _with_context(request)
        result = {**await _dispatch(request, prompt, emit), **extra}
    except HTTPException:
        raise
    except Exception as exc:
        event_logger.log("chat_error", session, error=str(exc))
        raise

    event_logger.log(
        "chat_response", session, latency_ms=int((time.monotonic() - started) * 1000),
        confidence=result.get("confidence", 0), models_used=result.get("models_used", []),
    )
    semantic = result.get("semantic_vote")
    if semantic:
        await event_logger.log_vote(
            session, request.voting_mode, semantic.get("winning_model", ""),
            semantic.get("consensus", 0), len(semantic.get("clusters", [])), semantic,
        )
    elif result.get("vote_breakdown"):
        await event_logger.log_vote(
            session, "classic", "", result.get("confidence", 0),
            len(result["vote_breakdown"]), result["vote_breakdown"],
        )
    result["session_id"] = session
    if result.get("outcome", "no_vote") != "no_vote":
        replays.save_debate(session, {"query": request.prompt, "models": request.models or [], **result})
    return result


async def stream_council(
    send: Callable[[dict], Awaitable[None]],
    run: Callable[[Callable[[dict], None]], Awaitable[Dict]],
) -> Dict:
    """Run a council while forwarding its frames in order.

    When ``send`` fails because the client left, the models are stopped too.
    """
    frames: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(run(frames.put_nowait))
    task.add_done_callback(lambda _: frames.put_nowait(None))
    try:
        while (frame := await frames.get()) is not None:
            await send(frame)
        return await task
    finally:
        task.cancel()
