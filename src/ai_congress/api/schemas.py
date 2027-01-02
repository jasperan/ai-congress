"""
API request/response schemas (pydantic models).
"""
from typing import Any, List, Optional, Dict
from pydantic import BaseModel, Field

from ..utils.config_loader import load_config

config = load_config()


class Personality(BaseModel):
    name: str
    system_prompt: str


class PersonalityCreate(BaseModel):
    name: str
    system_prompt: str


# Each listed model costs real inference, so one request has a bounded cost.
MAX_MODELS = 20


class ChatRequest(BaseModel):
    prompt: str
    models: Optional[List[str]] = Field(default=None, max_length=MAX_MODELS)  # None: pick from installed
    mode: str = config.swarm.default_mode
    temperature: float = 0.7
    temperatures: Optional[List[float]] = None
    system_prompt: Optional[str] = None
    personalities: Optional[List[Personality]] = None  # For personality mode
    history: Optional[List[Dict[str, str]]] = None  # Conversation history for context
    use_rag: bool = False  # Enable RAG
    search_web: bool = False  # Enable web search
    document_ids: Optional[List[str]] = None  # Specific documents for RAG
    voting_mode: str = "classic"  # classic | semantic
    inference_backend: str = "ollama"  # ollama | pi | openai | muse
    triad: Optional[str] = None  # deliberation mode: named triad
    evidence: Optional[bool] = None  # deliberation mode: web-search evidence rounds


class DeliberationRequest(BaseModel):
    """POST /api/deliberation (4.2.3): run the 3-round council protocol."""
    question: str
    triad: Optional[str] = None          # named triad from config/triads.json
    models: Optional[List[str]] = Field(default=None, max_length=MAX_MODELS)   # alternative: build a council from raw models
    temperature: float = 0.7
    evidence: Optional[bool] = None      # None -> config.deliberation.evidence_grounded
    inference_backend: str = "ollama"    # ollama | pi | openai | muse
    config: Optional[Dict[str, Any]] = None  # per-request DeliberationConfig overrides


class EnhancedChatRequest(BaseModel):
    prompt: str
    models: List[str]
    temperature: float = 0.7
    enable_decomposition: bool = True
    enable_debate: bool = True
    use_rag: bool = False
    document_ids: Optional[List[str]] = None
    search_web: bool = False
    inference_backend: str = "ollama"  # ollama | pi | openai | muse


class FeedbackRequest(BaseModel):
    session_id: str
    model: str
    feedback: str  # "positive" or "negative"
    response_text: Optional[str] = None
    domain: Optional[str] = None  # query domain tag (3.5.4)


class ModelInfo(BaseModel):
    name: str
    size: int
    weight: float
    backend: str = "ollama"


class WebSearchRequest(BaseModel):
    query: str
    max_results: Optional[int] = None
    search_type: str = "web"  # web or news


class BrowseRequest(BaseModel):
    url: str
    extract_clean_text: bool = True


class ImageGenRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = None
    # Bounded: pixel count and step count set the GPU/VRAM cost of one request.
    steps: Optional[int] = Field(default=None, ge=1, le=150)
    width: Optional[int] = Field(default=None, ge=64, le=2048)
    height: Optional[int] = Field(default=None, ge=64, le=2048)
    seed: Optional[int] = None


class PrecedentSearchRequest(BaseModel):
    query: str
    domain: Optional[str] = None
    top_k: int = 5
    min_similarity: float = 0.75
