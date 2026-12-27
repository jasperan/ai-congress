"""Chat / enhanced chat / feedback / runs routes."""
import logging
import time

from fastapi import APIRouter, Depends, HTTPException
from typing import Optional

from ..schemas import ChatRequest, EnhancedChatRequest, FeedbackRequest
from .. import council
from ..state import config, event_logger, get_enhanced_orchestrator, security_ctx
from ...integrations.web_search import get_web_search_engine
from ...core.rag_engine import get_rag_engine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat")
async def chat(request: ChatRequest):
    """Put a question to the council and return the count."""
    try:
        return await council.run_council(request)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/enhanced")
async def enhanced_chat(request: EnhancedChatRequest):
    """Process chat through the Enhanced Orchestrator with all 35 AI improvements."""
    dl_session = event_logger.new_session()
    chat_start = time.time()

    try:
        orch = get_enhanced_orchestrator()
        orch.inference_backend = request.inference_backend

        # Wire RAG engine if requested
        if request.use_rag or request.document_ids:
            orch.rag_engine = get_rag_engine()

        # Wire web search if requested
        if request.search_web:
            orch.web_search_engine = get_web_search_engine(
                max_results=config.web_search.max_results,
                timeout=config.web_search.timeout,
                default_engine=config.web_search.default_engine,
            )

        result = await orch.enhanced_swarm(
            prompt=request.prompt,
            models=request.models,
            temperature=request.temperature,
            enable_decomposition=request.enable_decomposition,
            enable_debate=request.enable_debate,
        )

        # Log to data lake
        await event_logger.log_session(
            dl_session, request.prompt, "enhanced",
            "ensemble", request.models,
        )
        latency_ms = int((time.time() - chat_start) * 1000)
        event_logger.log("enhanced_chat_response", dl_session,
            latency_ms=latency_ms,
            confidence=result.get("confidence", 0),
            run_id=result.get("run_id", ""),
        )

        # Log precedent citation if applicable
        precedent = result.get("precedent")
        if precedent and precedent.get("cited"):
            await event_logger.log_precedent_cited(
                dl_session,
                precedent["cited"].get("id", ""),
                precedent.get("action", ""),
                precedent["cited"].get("similarity", 0),
                precedent.get("disposition", ""),
            )

        return result
    except Exception as e:
        logger.error(f"Enhanced chat error: {e}")
        event_logger.log("enhanced_chat_error", dl_session, error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/feedback", dependencies=[Depends(security_ctx.require_api_key)])
async def submit_feedback(request: FeedbackRequest):
    """Submit user feedback on a model response (4.9.4: optional API key)."""
    try:
        orch = get_enhanced_orchestrator()
        orch.record_feedback(
            request.session_id, request.model, request.feedback,
            response_text=request.response_text or "",
            domain=request.domain or "",
        )
        # 4.9.6: audit trail for learning-state mutation
        event_logger.log("audit.feedback",
            session_id=request.session_id,
            model=request.model,
            feedback=request.feedback,
            action="weight_update",
        )
        return {"success": True, "message": "Feedback recorded"}
    except Exception as e:
        logger.error(f"Feedback error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/enhanced/stats")
async def enhanced_stats():
    """Get Enhanced Orchestrator performance statistics."""
    try:
        orch = get_enhanced_orchestrator()
        return orch.get_performance_stats()
    except Exception as e:
        logger.error(f"Stats error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/enhanced/runs/{run_id}")
async def get_run(run_id: str):
    """Get details of a specific Enhanced Orchestrator run."""
    try:
        orch = get_enhanced_orchestrator()
        run = orch.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return run.to_dict()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get run error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
