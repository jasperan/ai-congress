"""
FastAPI Main Application (composition root)
-------------------------------------------
Owns the app object, middleware, startup/shutdown lifecycle, and WebSocket
endpoints. HTTP route handlers live in api/routes/*.py; shared singletons
live in api/state.py.
"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

import time

from ..datalake.schema import init_schema
from ..datalake.middleware import DataLakeMiddleware
from ..utils.paths import resource
from .. import __version__
from . import council
from .schemas import ChatRequest
from .state import (
    config,
    event_logger,
    model_registry,
    oracle_pool,
    security_ctx,
    default_models,
)
from .routes import chat as chat_routes
from .routes import deliberation as deliberation_routes
from .routes import documents as documents_routes
from .routes import images as images_routes
from .routes import models as models_routes
from .routes import observability as observability_routes
from .routes import personalities as personalities_routes
from .routes import precedents as precedents_routes
from .routes import search as search_routes
from .routes import voice as voice_routes
from .routes import bargaining as bargaining_routes

logger = logging.getLogger(__name__)

async def _start_data_lake() -> None:
    """Oracle is optional: the API answers questions without it."""
    if config.datalake.password:
        try:
            await oracle_pool.start()
            await init_schema(oracle_pool)
            logger.info("data lake connected")
        except Exception as e:
            logger.warning("data lake unavailable, events go to local files: %s", e)
    event_logger.start()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    models = await model_registry.list_available_models()
    await model_registry.load_benchmark_weights(resource("models_benchmark.json"))
    logger.info("%d local models at %s", len(models), config.ollama.base_url)
    data_lake = asyncio.create_task(_start_data_lake())
    yield
    data_lake.cancel()
    for stop in (event_logger.stop, oracle_pool.stop):
        try:
            await stop()
        except Exception as e:
            logger.warning("shutdown: %s", e)


app = FastAPI(
    title="AI Congress API",
    description="Put one question to several models and count their votes.",
    version=__version__,
    lifespan=lifespan,
)

# ── Middleware ──────────────────────────────────────────────────────────

_SENSITIVE_HEADERS = {"x-api-key", "authorization", "cookie", "proxy-authorization"}


_SENSITIVE_PARAMS = ("api_key", "apikey", "token", "key", "password", "secret", "auth")


def _redact_params(params) -> dict:
    """Query params safe for logging: credential-like keys are masked."""
    return {
        k: ("***" if any(m in k.lower() for m in _SENSITIVE_PARAMS) else v)
        for k, v in dict(params).items()
    }


def _redact_headers(headers) -> dict:
    """Header dict safe for logging: credential values are masked."""
    return {
        k: ("***" if k.lower() in _SENSITIVE_HEADERS else v)
        for k, v in dict(headers).items()
    }


# Multipart framing (boundaries, part headers) on top of the audio payload cap.
_MULTIPART_SLACK_BYTES = 64 * 1024

# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all HTTP requests with timing and details"""
    start_time = time.time()

    # 4.9.6: rate limiting — sliding window per client IP, loopback exempt.
    # Compute-heavy endpoints get the stricter budget via path prefix.
    from .state import security_ctx
    path = request.url.path
    if path.startswith("/api/") and not path.startswith("/api/observability"):
        from .security import check_rate_limit
        limiter = (
            security_ctx.high_rate_limiter
            if path.startswith("/api/chat") or path.startswith("/api/deliberation")
            else security_ctx.rate_limiter
        )
        try:
            check_rate_limit(limiter, request)
        except HTTPException as exc:
            # HTTPException raised inside http middleware bypasses FastAPI's
            # exception handlers and surfaces as a 500, so respond directly.
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
                headers=exc.headers,
            )

    # Refuse an oversized audio upload from its declared length, before the
    # multipart parser spools the body to disk (the handler also caps while
    # streaming, which covers bodies sent without a Content-Length).
    if path == "/api/audio/transcribe":
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > voice_routes.MAX_AUDIO_BYTES + _MULTIPART_SLACK_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Audio file too large"})

    # Log request
    logger.info(f"→ {request.method} {request.url.path}")
    logger.debug(f"  Headers: {_redact_headers(request.headers)}")
    logger.debug(f"  Query params: {_redact_params(request.query_params)}")

    try:
        response = await call_next(request)

        # Calculate duration
        duration = time.time() - start_time

        # Log response
        logger.info(f"← {request.method} {request.url.path} - Status: {response.status_code} - Duration: {duration:.3f}s")

        return response
    except Exception as e:
        duration = time.time() - start_time
        logger.error(f"✗ {request.method} {request.url.path} - Error: {str(e)} - Duration: {duration:.3f}s")
        raise


# CORS — env-overridable (comma-separated origins)
_cors_env = os.getenv("CORS_ORIGINS")
if _cors_env:
    _cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip()]
else:
    _cors_origins = config.api.cors_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for generated images
os.makedirs(config.image_gen.output_dir, exist_ok=True)
app.mount("/static/generated_images", StaticFiles(directory=config.image_gen.output_dir), name="static")

# Data lake middleware (batched event logging)
app.add_middleware(DataLakeMiddleware, event_logger=event_logger)

# ── Routers ─────────────────────────────────────────────────────────────

app.include_router(models_routes.router)
app.include_router(observability_routes.router)
app.include_router(chat_routes.router)
app.include_router(deliberation_routes.router)
app.include_router(personalities_routes.router)
app.include_router(documents_routes.router)
app.include_router(search_routes.router)
app.include_router(images_routes.router)
app.include_router(precedents_routes.router)
app.include_router(voice_routes.router)
app.include_router(bargaining_routes.router)

# ── Base endpoints ──────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {"status": "healthy"}


async def _ws_throttled(websocket: WebSocket) -> bool:
    """Charge one inference-starting WebSocket message to the HTTP rate budget.

    The ``http`` middleware never runs for websocket scopes, so each handler
    calls this before it starts model work. Same limiter and client-identity
    rules as ``/api/chat`` (loopback exempt). On refusal the client is told why
    and the socket is closed.
    """
    from .security import check_rate_limit
    try:
        check_rate_limit(security_ctx.high_rate_limiter, websocket)
    except HTTPException as exc:
        await websocket.send_json({"type": "error", "message": exc.detail})
        await websocket.close(code=1008)
        return True
    return False


# Each tick costs real inference, so one message must have a bounded cost.
MAX_WS_SIM_TICKS = 500


# ── WebSockets ──────────────────────────────────────────────────────────

@app.websocket("/ws/simulation")
async def websocket_simulation(websocket: WebSocket):
    """WebSocket endpoint for real-time congressional simulation"""
    await websocket.accept()
    logger.info("Simulation WebSocket connected")

    try:
        # Receive simulation config
        data = await websocket.receive_json()
        if await _ws_throttled(websocket):
            return
        topic = data.get("topic", "Should AI systems be regulated by federal law?")
        num_agents = min(data.get("num_agents", 10), 10)
        num_ticks = max(1, min(int(data.get("num_ticks", 100)), MAX_WS_SIM_TICKS))
        model = data.get("model") or default_models()[0]

        # Import and run simulation
        from ..core.simulation import CongressSimulation
        sim = CongressSimulation(
            topic=topic,
            num_agents=num_agents,
            num_ticks=num_ticks,
            model=model,
        )

        async for event in sim.run():
            await websocket.send_json(event)

    except WebSocketDisconnect:
        logger.info("Simulation WebSocket disconnected")
    except Exception as e:
        logger.error(f"Simulation error: {e}")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


def _refusal(exc: Exception) -> str:
    """A one-line reason a client can show."""
    if isinstance(exc, ValidationError):
        first = exc.errors()[0]
        return f"{'.'.join(map(str, first['loc']))}: {first['msg']}"
    return str(exc.detail if isinstance(exc, HTTPException) else exc)


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """Put questions to the council and watch it work.

    Frames, in order: ``start``, then any mix of ``round``, ``status_init``,
    ``status_update``, ``chunk`` and ``ballot`` while models answer, then one
    ``model_response`` per seat, ``final_answer`` and ``end``. A refused request
    gets one ``error`` frame and the socket stays open for the next.
    """
    await websocket.accept()
    event_logger.log("ws_connect")
    listen = None
    try:
        while True:
            data = await (listen or websocket.receive_json())
            listen = None
            if await _ws_throttled(websocket):
                return
            try:
                request = ChatRequest(**{k: v for k, v in data.items() if v is not None})
                seats = len(request.models or [])
                await websocket.send_json({
                    "type": "start",
                    "message": f"Asking {seats} models..." if seats else "Convening the council...",
                })
                # Listening while the models work is how a closed tab is noticed at
                # once, even when a model is loading and has nothing to send.
                listen = asyncio.create_task(websocket.receive_json())
                run = asyncio.create_task(council.stream_council(
                    websocket.send_json, lambda emit: council.run_council(request, emit),
                ))
                await asyncio.wait({run, listen}, return_when=asyncio.FIRST_COMPLETED)
                if not run.done() and listen.exception():
                    run.cancel()
                    await asyncio.wait({run})
                    raise listen.exception()
                result = await run
            except (WebSocketDisconnect, RuntimeError):
                raise
            except Exception as exc:
                logger.warning("chat request failed: %s", exc)
                await websocket.send_json({"type": "error", "message": _refusal(exc)})
                continue

            for reply in result.get("responses", []):
                if reply.get("success"):
                    await websocket.send_json({
                        "type": "model_response",
                        "model": reply.get("voter") or reply.get("agent") or reply["model"],
                        "content": reply["response"],
                    })
            await websocket.send_json(_final_frame(result))
            await websocket.send_json({"type": "end"})
    except WebSocketDisconnect:
        event_logger.log("ws_disconnect")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass  # the client is gone
    finally:
        if listen:
            listen.cancel()


_DELIBERATION_FIELDS = (
    "rounds", "restate", "dissent_report", "steelman", "agents_used",
    "engagement_compliance", "metadata", "ballots",
)


def _final_frame(result: dict) -> dict:
    return {
        **result,
        "type": "final_answer",
        "content": result["final_answer"],
        "data": {
            **{k: result.get(k) for k in _DELIBERATION_FIELDS},
            "final_positions": result.get("responses"),
        },
    }


@app.websocket("/ws/chat/enhanced")
async def websocket_chat_enhanced(websocket: WebSocket):
    """Streaming endpoint for the Enhanced Orchestrator (4.2.4).

    Emits per-stage events (wave1 -> debate -> vote) as the 35-improvement
    pipeline runs, then the full result payload on ``final_answer``.
    """
    from .state import get_enhanced_orchestrator

    await websocket.accept()
    logger.info("Enhanced WebSocket connection established")

    async def status_callback(event_type, entity_name, content=None, full_response=None):
        if event_type == "stage":
            await websocket.send_json({
                'type': 'stage',
                'stage': entity_name,
                'message': content,
            })

    try:
        data = await websocket.receive_json()
        if await _ws_throttled(websocket):
            return
        prompt = data.get('prompt', '')
        try:
            models = ChatRequest(prompt=prompt, models=data.get('models')).models or default_models()
        except ValidationError as exc:
            await websocket.send_json({'type': 'error', 'message': _refusal(exc)})
            return
        inference_backend = data.get('inference_backend', 'ollama')

        orch = get_enhanced_orchestrator()
        orch.inference_backend = inference_backend

        # Wire RAG / web search when requested.
        if data.get('use_rag'):
            from ...core.rag_engine import get_rag_engine
            orch.rag_engine = get_rag_engine()
        if data.get('search_web'):
            from ...integrations.web_search import get_web_search_engine
            orch.web_search_engine = get_web_search_engine(
                max_results=getattr(config.web_search, 'max_results', 5),
                timeout=getattr(config.web_search, 'timeout', 10),
                default_engine=getattr(config.web_search, 'default_engine', 'duckduckgo'),
            )

        await websocket.send_json({
            'type': 'start',
            'message': f'Enhanced pipeline on {len(models)} models...',
        })

        result = await orch.enhanced_swarm(
            prompt=prompt,
            models=models,
            temperature=data.get('temperature', 0.7),
            enable_decomposition=data.get('enable_decomposition', True),
            enable_debate=data.get('enable_debate', True),
            status_callback=status_callback,
        )

        # Individual model responses
        for r in result.get('responses', []):
            if r.get('success'):
                await websocket.send_json({
                    'type': 'model_response',
                    'model': r.get('model', 'model'),
                    'content': r.get('response', ''),
                })

        await websocket.send_json({
            'type': 'final_answer',
            'content': result.get('final_answer', ''),
            'confidence': result.get('confidence', 0),
            'vote_breakdown': result.get('vote_breakdown', {}),
            'data': {
                'run_id': result.get('run_id'),
                'minority_report': result.get('minority_report'),
                'decision_explanation': result.get('decision_explanation'),
                'performance_profile': result.get('performance_profile'),
                'event_log': result.get('event_log'),
                'role_assignments': result.get('role_assignments'),
                'reasoning_mode': result.get('reasoning_mode'),
                'duration_seconds': result.get('duration_seconds'),
                'precedent': result.get('precedent'),
            },
        })
        await websocket.send_json({'type': 'end'})

    except WebSocketDisconnect:
        logger.info("Enhanced WebSocket disconnected")
    except Exception as e:
        logger.error(f"Enhanced WebSocket error: {e}")
        try:
            await websocket.send_json({'type': 'error', 'message': str(e)})
        except Exception:
            pass


# ── Web interface ───────────────────────────────────────────────────────

_UI = Path(os.getenv("AI_CONGRESS_UI", Path(__file__).resolve().parents[1] / "web"))
if (_UI / "index.html").is_file():
    # Mounted last so it only answers what no API route claimed.
    app.mount("/", StaticFiles(directory=_UI, html=True), name="ui")
else:
    @app.get("/")
    async def root():
        return {"message": "AI Congress API", "docs": "/docs", "ui": "run `npm run build` in frontend/"}
