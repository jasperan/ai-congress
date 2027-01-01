"""
Configuration Loader - Loads YAML/JSON configuration files
"""
import os
from typing import Dict, Any, Optional
import yaml
from dotenv import load_dotenv

from .paths import data_dir
from pydantic import BaseModel, Field
import logging

logger = logging.getLogger(__name__)


class OllamaConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    timeout: int = 600  # a cold model on a busy CPU can take minutes to load
    max_retries: int = 3


class OpenAIConfig(BaseModel):
    """Config for OpenAI-compatible API backends (e.g. OCA via LiteLLM)."""
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout: int = 120
    max_retries: int = 3


class PiBackendConfig(BaseModel):
    """Config for the pi backend (deepseek-v4-flash via opencode-go).

    The pi backend is an OpenAI-compatible endpoint that hosts DeepSeek
    V4 Flash / Pro (and other cloud models). It runs alongside local
    Ollama — pick per request via ``inference_backend: pi | ollama``.
    """
    base_url: str = "https://opencode.ai/zen/go/v1"
    api_key: str = ""
    model: str = "deepseek-v4-flash"
    preferred_models: list = Field(
        default_factory=lambda: ["deepseek-v4-flash", "deepseek-v4-pro"]
    )
    timeout: int = 120
    max_retries: int = 3

    @property
    def enabled(self) -> bool:
        """The pi backend is usable when we have an API key."""
        return bool(self.api_key)


class MuseConfig(BaseModel):
    """Config for a local Muse-Glimmer server (ExLlamaV3 through TabbyAPI).

    Opt-in with ``inference_backend: muse`` (``-b muse``) or by seating
    ``muse-glimmer`` by name. It is not the default and never an Ollama
    model. The server ignores the model name sent, so the Hugging Face id
    works too.
    """
    base_url: str = "http://127.0.0.1:8020/v1"
    model: str = "muse-glimmer"
    timeout: int = 600
    max_retries: int = 3
    max_tokens: int = 4096
    reasoning_effort: str = "low"


class SwarmConfig(BaseModel):
    default_mode: str = "multi_model"
    multi_request: Dict[str, Any] = Field(default_factory=lambda: {"temperatures": [0.3, 0.7, 1.0, 1.2]})
    hybrid: Dict[str, Any] = Field(default_factory=lambda: {"temperatures": [0.5, 0.9], "top_models": 8, "streaming": False})
    max_concurrent_requests: int = 10
    request_timeout: int = 60


class DebateVotingConfig(BaseModel):
    enabled: bool = True
    max_rounds: int = 3
    temp_schedule: list = Field(default_factory=lambda: [0.9, 0.5, 0.2])
    conviction_bonus: float = 1.2


class VotingConfig(BaseModel):
    default_algorithm: str = "weighted_majority"
    consensus_threshold: float = 0.6
    enable_clustering: bool = True
    mode: str = "classic"
    debate: DebateVotingConfig = Field(default_factory=DebateVotingConfig)


class DeliberationConfigModel(BaseModel):
    """3-round deliberation mode (problem restate gate + dissent quota)."""
    consensus_threshold: float = 0.7
    pairwise_threshold: float = 0.7
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    restate_gate_enabled: bool = False
    restate_divergence_min: int = 3
    dissent_quota_enabled: bool = True
    dissent_steelman_count: int = 2
    round1_word_limit: int = 400
    round2_word_limit: int = 300
    round3_word_limit: int = 100
    evidence_grounded: bool = False
    evidence_top_results: int = 3
    # 3.3.1: enforce the protocol's Round-2 "engage >= 2 peers by name" rule
    engagement_required: bool = True
    engagement_min_peers: int = 2
    engagement_re_prompt: bool = True


class SelfConsistencyConfig(BaseModel):
    """Cost-gated self-consistency: resample only on low-agreement votes."""
    enabled: bool = True
    samples: int = 2          # extra samples per model at high temperature
    min_agreement: float = 0.5  # trigger below this agreement_ratio
    temperature: float = 0.9


class IntelligenceConfig(BaseModel):
    """Dormant-intelligence wiring flags for the enhanced pipeline."""
    memory_enabled: bool = True          # AgentMemory recall/inject (3.1.4)
    memory_top_k: int = 3
    self_consistency: SelfConsistencyConfig = Field(default_factory=SelfConsistencyConfig)
    evidence_debate: bool = False        # evidence-grounded deliberation rounds (3.3.3)
    prompt_evolution: bool = True        # A/B debate templates (3.5.5)


class ModelWeights(BaseModel):
    preferred: list = Field(default_factory=lambda: ["qwen3.5:9b", "gemma3:4b", "qwen2.5:1.5b"])
    weights: Dict[str, float] = Field(default_factory=dict)


class APIConfig(BaseModel):
    cors_origins: list = Field(default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"])


class AgentsConfig(BaseModel):
    base_model: str = "qwen3.5:9b"


class OracleDBConfig(BaseModel):
    user: str = "admin"
    password: str = "your_password_here"
    dsn: str = "localhost:1521/FREEPDB1"
    use_tls: bool = True
    vector_table: str = "document_vectors"
    embedding_dimension: int = 384
    enable_cache: bool = True
    cache_size: int = 1000
    cache_ttl: int = 3600  # seconds
    batch_size: int = 100


class RAGConfig(BaseModel):
    enabled: bool = True
    auto_on_upload: bool = True
    top_k: int = 10
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 512
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    adaptive_chunking: bool = True  # Use semantic-aware chunking


class VoiceConfig(BaseModel):
    model: str = "base"
    language: str = "en"
    device: str = "cpu"
    compute_type: str = "int8"


class WebSearchConfig(BaseModel):
    default_engine: str = "duckduckgo"  # duckduckgo, searxng, yacy
    max_results: int = 5
    timeout: int = 10
    # Optional SearXNG instance URL (self-hosted)
    searxng_url: str = ""  # e.g., "http://localhost:8080"
    # Optional Yacy instance URL (self-hosted)
    yacy_url: str = ""  # e.g., "http://localhost:8090"


class DocumentExtractionConfig(BaseModel):
    use_advanced_extractors: bool = False
    # Apache Tika server URL (optional, docker: apache/tika)
    tika_url: str = ""  # e.g., "http://localhost:9998"
    # Docling server URL (optional, docker: quay.io/docling-project/docling-serve)
    docling_url: str = ""  # e.g., "http://localhost:5001"
    prefer: str = "docling"  # preferred extractor: docling or tika


class DataLakeConfig(BaseModel):
    user: str = "AI_CONGRESS"
    # No built-in credential: leave empty so OraclePoolManager falls back to the
    # ORACLE_PASSWORD environment variable (or set it in config.yaml).
    password: str = ""
    host: str = "localhost"
    port: int = 1521
    service: str = "FREEPDB1"
    pool_min: int = 2
    pool_max: int = 5


class ImageGenConfig(BaseModel):
    model: str = "stable-diffusion"
    default_steps: int = 30
    width: int = 512
    height: int = 512
    output_dir: str = Field(default_factory=lambda: str(data_dir() / "images"))


class LearningConfig(BaseModel):
    """Where the learned/persistent state lives (3.5.2, 3.4.3)."""
    data_dir: str = Field(default_factory=lambda: str(data_dir()))
    weights_file: str = "learning_state_weights.json"
    calibration_file: str = "learning_state_calibration.json"
    feedback_file: str = "feedback_log.json"
    circuit_breaker_file: str = "circuit_breaker.json"
    feedback_learning_rate_scale: float = 0.25


class SecurityConfig(BaseModel):
    """API hardening (4.9): optional shared-key auth, rate limiting, and a
    cloud spend guard so metered backends can't be drained by a runaway run.
    """
    api_key_enabled: bool = False
    api_key: str = ""
    # 4.9.6: sliding-window limit per client IP. 0 disables.
    rate_limit_per_minute: int = 60
    rate_limit_high: int = 120  # stricter for compute-heavy endpoints
    # 4.9.5: cap cloud-backend (pi/openai) calls per run and per session.
    max_cloud_calls_per_run: int = 60  # a 5-member deliberation makes about 25 calls
    max_cloud_calls_per_session: int = 600


class Config(BaseModel):
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    pi: PiBackendConfig = Field(default_factory=PiBackendConfig)
    muse: MuseConfig = Field(default_factory=MuseConfig)
    swarm: SwarmConfig = Field(default_factory=SwarmConfig)
    voting: VotingConfig = Field(default_factory=VotingConfig)
    deliberation: DeliberationConfigModel = Field(default_factory=DeliberationConfigModel)
    intelligence: IntelligenceConfig = Field(default_factory=IntelligenceConfig)
    learning: LearningConfig = Field(default_factory=LearningConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    models: ModelWeights = Field(default_factory=ModelWeights)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    oracle_db: OracleDBConfig = Field(default_factory=OracleDBConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    web_search: WebSearchConfig = Field(default_factory=WebSearchConfig)
    image_gen: ImageGenConfig = Field(default_factory=ImageGenConfig)
    document_extraction: DocumentExtractionConfig = Field(default_factory=DocumentExtractionConfig)
    datalake: DataLakeConfig = Field(default_factory=DataLakeConfig)


def _apply_codex_config(config: Config) -> None:
    """Read ~/.codex/config.toml and populate config.openai from it."""
    codex_path = os.path.expanduser("~/.codex/config.toml")
    if not os.path.exists(codex_path):
        return

    try:
        import tomllib
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # Python <3.11 fallback
        except ModuleNotFoundError:
            logger.debug("No TOML parser available; skipping codex config")
            return

    try:
        with open(codex_path, "rb") as f:
            codex = tomllib.load(f)

        # Find the active provider
        provider_name = codex.get("model_provider", "")
        providers = codex.get("model_providers", {})
        provider = providers.get(provider_name, {})

        if provider.get("base_url"):
            # The OpenAI SDK appends /chat/completions to base_url,
            # so for LiteLLM proxies we need the URL to end with /v1.
            base = provider["base_url"].rstrip("/")
            if not base.endswith("/v1"):
                base += "/v1"
            config.openai.base_url = base

        # Model: use top-level model (the active profile's model)
        if codex.get("model"):
            config.openai.model = codex["model"]
        elif provider.get("model"):
            config.openai.model = provider["model"]

        # API key: check env vars that codex CLI typically uses
        for env_key in ("OPENAI_API_KEY", "OCA_API_KEY", "CODEX_API_KEY"):
            val = os.getenv(env_key, "")
            if val:
                config.openai.api_key = val
                break

        if config.openai.base_url:
            logger.info(f"Loaded OpenAI config from codex: {config.openai.base_url} / {config.openai.model}")

    except Exception as e:
        logger.debug(f"Could not read codex config: {e}")


def _apply_env_overrides(config: Config) -> Config:
    """Apply env-var overrides on top of YAML/default config.

    Called in both the config-file and no-config paths so environment
    overrides (Ollama URL, pi/opencode-go key, OpenAI) always take effect.
    """
    if os.getenv("OLLAMA_BASE_URL"):
        config.ollama.base_url = os.getenv("OLLAMA_BASE_URL")
        logger.info(f"OLLAMA_BASE_URL override applied: {config.ollama.base_url}")

    # Auto-populate OpenAI config from ~/.codex/config.toml if not set in YAML
    if not config.openai.base_url:
        _apply_codex_config(config)

    # Env-var overrides for OpenAI
    if os.getenv("OPENAI_BASE_URL"):
        config.openai.base_url = os.getenv("OPENAI_BASE_URL")
    if os.getenv("OPENAI_API_KEY"):
        config.openai.api_key = os.getenv("OPENAI_API_KEY")
    if os.getenv("OPENAI_MODEL"):
        config.openai.model = os.getenv("OPENAI_MODEL")

    # Env-var overrides for the pi backend (opencode-go / deepseek-v4-flash)
    if os.getenv("OPENCODE_GO_API_KEY") or os.getenv("PI_API_KEY"):
        config.pi.api_key = os.getenv("OPENCODE_GO_API_KEY") or os.getenv("PI_API_KEY")
    if os.getenv("PI_BASE_URL"):
        config.pi.base_url = os.getenv("PI_BASE_URL")
    if os.getenv("PI_MODEL"):
        config.pi.model = os.getenv("PI_MODEL")

    # Local Muse-Glimmer server (OpenAI-compatible, no API key)
    if os.getenv("MUSE_BASE_URL"):
        config.muse.base_url = os.getenv("MUSE_BASE_URL")
    if os.getenv("MUSE_MODEL"):
        config.muse.model = os.getenv("MUSE_MODEL")

    # Security hardening (4.9): optional shared API key + rate-limit tuning
    if os.getenv("AICONGRESS_API_KEY"):
        config.security.api_key_enabled = True
        config.security.api_key = os.getenv("AICONGRESS_API_KEY")
    if os.getenv("AICONGRESS_RATE_LIMIT"):
        config.security.rate_limit_per_minute = int(os.getenv("AICONGRESS_RATE_LIMIT"))

    # Oracle data lake: used only when a password is configured
    lake = config.datalake
    for variable, field in (
        ("ORACLE_HOST", "host"), ("ORACLE_PORT", "port"), ("ORACLE_SERVICE", "service"),
        ("ORACLE_USER", "user"), ("ORACLE_PASSWORD", "password"),
    ):
        value = os.getenv(variable)
        if value:
            setattr(lake, field, int(value) if field == "port" else value)

    # Web search
    if os.getenv("WEB_SEARCH_DEFAULT_ENGINE"):
        config.web_search.default_engine = os.getenv("WEB_SEARCH_DEFAULT_ENGINE")
    if os.getenv("SEARXNG_URL"):
        config.web_search.searxng_url = os.getenv("SEARXNG_URL")
    if os.getenv("YACY_URL"):
        config.web_search.yacy_url = os.getenv("YACY_URL")

    return config


def load_config(config_file: str = "config/config.yaml") -> Config:
    """Load configuration from YAML file, then apply env overrides.

    A ``.env`` in the working directory fills in variables that are not set.
    """
    load_dotenv(".env")
    try:
        if not os.path.exists(config_file):
            logger.debug("no %s, using defaults", config_file)
            return _apply_env_overrides(Config())

        with open(config_file, 'r') as f:
            config_data = yaml.safe_load(f)

        config = Config(**config_data)
        config = _apply_env_overrides(config)

        logger.info(f"Loaded configuration from {config_file}")
        return config

    except Exception as e:
        logger.error(f"Error loading config from {config_file}: {e}")
        logger.warning("Using default configuration")
        return Config()


def save_config(config: Config, config_file: str = "config/config.yaml") -> bool:
    """Save configuration to YAML file"""
    try:
        os.makedirs(os.path.dirname(config_file), exist_ok=True)

        config_dict = config.model_dump()
        with open(config_file, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)

        logger.info(f"Saved configuration to {config_file}")
        return True

    except Exception as e:
        logger.error(f"Error saving config to {config_file}: {e}")
        return False
