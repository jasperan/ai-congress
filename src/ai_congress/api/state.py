"""
API state (composition root).

All long-lived singletons live here so route modules and the main app can
import them without circular dependencies. Route handlers only read/write
these objects; startup/shutdown wiring stays in api.main.
"""
from __future__ import annotations

import os
import logging
from typing import List, Optional

from ..core.model_registry import ModelRegistry
from ..core.voting_engine import VotingEngine
from ..core.swarm_orchestrator import SwarmOrchestrator
from ..core.enhanced_orchestrator import EnhancedOrchestrator
from ..core.personality.profile import ModelPersonalityLoader
from ..datalake.connection import OraclePoolManager
from ..datalake.logger import EventLogger
from ..integrations.embeddings import get_embedding_generator
from ..core.precedent.precedent_store import PrecedentStore
from ..core.observability.debate_replay import DebateReplayManager
from ..utils.config_loader import load_config
from ..utils.paths import data_dir, resource
from .security import SecurityContext

logger = logging.getLogger(__name__)

config = load_config()

# Core components
model_registry = ModelRegistry(config.ollama)
voting_engine = VotingEngine()
swarm = SwarmOrchestrator(
    model_registry, voting_engine, config.ollama,
    openai_config=config.openai,
    pi_config=config.pi,
    muse_config=config.muse,
)

# Security hardening (4.9): shared-key auth, rate limiting, spend guard
security_ctx = SecurityContext(config)
oracle_pool = OraclePoolManager(
    host=config.datalake.host,
    port=config.datalake.port,
    service=config.datalake.service,
    user=config.datalake.user,
    password=config.datalake.password,
    pool_min=config.datalake.pool_min,
    pool_max=config.datalake.pool_max,
)
event_logger = EventLogger(oracle_pool)
replays = DebateReplayManager()

# 4.9.5: every call to a metered backend is budgeted from the first request on.
for _client in (swarm.pi_client, swarm.openai_client):
    if _client is not None:
        _client.spend_governor = security_ctx.governor

# Lazy singletons for optional integrations
rag_engine = None
web_search_engine = None
voice_transcriber = None
web_browser = None
image_generator = None

# Enhanced orchestrator (lazy init)
enhanced_orchestrator: Optional[EnhancedOrchestrator] = None


def get_enhanced_orchestrator() -> EnhancedOrchestrator:
    global enhanced_orchestrator
    if enhanced_orchestrator is None:
        personality_loader = ModelPersonalityLoader(resource("models_personality.json"))
        enhanced_orchestrator = EnhancedOrchestrator(
            model_registry=model_registry,
            voting_engine=voting_engine,
            ollama_client=swarm.ollama_client,
            personality_loader=personality_loader,
            pi_client=swarm.pi_client,
            muse_client=swarm.muse_client,
            inference_backend=swarm.inference_backend,
            intelligence_config=getattr(config, "intelligence", None),
            learning_config=getattr(config, "learning", None),
        )

        # Wire precedent store if Oracle is available
        if oracle_pool.is_available:
            try:
                embedder = get_embedding_generator()
                enhanced_orchestrator.precedent_store = PrecedentStore(oracle_pool, embedder)
                # 3.1.9: memory's semantic long-term recall pages through it
                if enhanced_orchestrator.agent_memory is not None:
                    enhanced_orchestrator.agent_memory.precedent_store = enhanced_orchestrator.precedent_store
                logger.info("Precedent store initialized (stare decisis enabled)")
            except Exception as e:
                logger.warning("Precedent store init failed (stare decisis disabled): %s", e)
    return enhanced_orchestrator


# ELO tracker (lazy init)
_elo_tracker = None


def get_elo_tracker():
    global _elo_tracker
    if _elo_tracker is None:
        from ..core.learning.elo_tracker import ELOTracker
        _elo_tracker = ELOTracker()
    return _elo_tracker


def default_models() -> List[str]:
    """The council for a request that names no models: whatever is installed."""
    return model_registry.suggest_council() or list(config.models.preferred)


def pi_models() -> List[dict]:
    """Models exposed by the pi backend (deepseek-v4-flash via opencode-go).

    Returns [{name, size, weight, backend: "pi"}] when the pi backend is
    enabled (API key present). Sizes are unknown for remote models (0).
    """
    if not config.pi.enabled:
        return []
    return [
        {
            "name": m,
            "size": 0,
            "weight": model_registry.get_model_weight(m),
            "backend": "pi",
        }
        for m in config.pi.preferred_models
    ]


def muse_models() -> List[dict]:
    """Muse-Glimmer, served locally by its own OpenAI-compatible server.

    Listed even when the server is down so it is a ready-made choice in the
    picker; it is never an Ollama model.
    """
    if not config.muse.base_url:
        return []
    return [{
        "name": config.muse.model,
        "size": 0,
        "weight": model_registry.get_model_weight(config.muse.model),
        "backend": "muse",
    }]


async def load_personalities() -> List[dict]:
    """Load predefined and custom personalities"""
    import json

    personalities = []

    # Load predefined
    predefined_file = resource("personalities.json")
    if os.path.exists(predefined_file):
        try:
            with open(predefined_file, 'r') as f:
                personalities.extend(json.load(f))
        except Exception as e:
            logger.error(f"Error loading predefined personalities: {e}")

    # Load custom
    custom_file = data_dir() / "personalities.json"
    if os.path.exists(custom_file):
        try:
            with open(custom_file, 'r') as f:
                personalities.extend(json.load(f))
        except Exception as e:
            logger.error(f"Error loading custom personalities: {e}")

    return personalities
