![Logo](img/logo.jpg)

# AI Congress

![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)
![Reasoning](https://img.shields.io/badge/Reasoning-CoT%20%7C%20ReAct-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Ollama](https://img.shields.io/badge/backend-Ollama-black?style=for-the-badge)

<div align="center">

**[View Interactive Presentation](docs/slides/presentation.html)** | **[Explore the Interactive Article](https://jasperan.github.io/ai-congress/)** | Animated overview of the project

</div>

<table>
<tr>
<td><img src="docs/slides/slide-01.png" alt="Title" width="400"/></td>
<td><img src="docs/slides/slide-02.png" alt="Overview" width="400"/></td>
</tr>
<tr>
<td><img src="docs/slides/slide-03.png" alt="Architecture" width="400"/></td>
<td><img src="docs/slides/slide-04.png" alt="Features" width="400"/></td>
</tr>
<tr>
<td><img src="docs/slides/slide-05.png" alt="Tech Stack" width="400"/></td>
<td><img src="docs/slides/slide-06.png" alt="Getting Started" width="400"/></td>
</tr>
</table>

AI Congress is an autonomous LLM multi-agent system where different LLMs collaboratively vote on responses using weighted ensemble decision-making. Features 35 intelligence improvements including role-based agent specialization, structured debate, evidence-grounded reasoning, adaptive learning, and full observability via Oracle 26ai.

## Screenshots

### The deliberation workspace

A civic, editorial model chamber with an explicit council selection, coordinated light/dark themes, and responsive model controls. Streaming prompts are queued until connected and are never silently replayed after interruption.

![AI Congress model chamber](docs/visuals/desktop.jpg)

<details><summary>Light theme · mobile chamber</summary>

![AI Congress light theme](docs/visuals/light.jpg)
<img src="docs/visuals/mobile.jpg" alt="AI Congress responsive model chamber" width="320">

</details>

Actual browser captures with three fixture model records; no live deliberation or inference is represented. [Visual notes](docs/visuals/README.md).

### Terminal UI (Rust)

| Splash Screen | Model Picker | Mode Select |
|:-:|:-:|:-:|
| ![Splash](img/tui-splash.png) | ![Models](img/tui-models.png) | ![Mode Select](img/tui-mode-select.png) |

| Simulation View | Help Overlay |
|:-:|:-:|
| ![Simulation](img/tui-simulation.png) | ![Help](img/tui-help-overlay.png) |

### Web Interface

| Model Selection | Deliberation | Results |
|:-:|:-:|:-:|
| ![10 Models Selected](img/ai-congress-10-models-selected.png) | ![Deliberating](img/ai-congress-deliberating.png) | ![10 Agents Result](img/ai-congress-10-agents-result.png) |

## Key Capabilities

- **6 Swarm Modes**: Multi-model, multi-request, hybrid, personality, enhanced, and a 3-round `deliberation` mode with Problem Restate Gate, cross-examination, and Dissent Quota (borrowed from [council-of-high-intelligence](https://github.com/0xNyk/council-of-high-intelligence))
- **20 Pre-Defined Triads**: `architecture`, `strategy`, `ethics`, `debugging`, `risk`, `shipping`, `product`, `ai-product`, `blind-spots`, and 11 more, each pairing 3 archetypes with deliberate tension
- **Semantic Voting**: LLM-based clustering groups responses by meaning, not string matching
- **Multi-Round Debate**: Pressure prompts, conviction tracking, devil's advocate protocol
- **Role-Based Agents**: Planner, Worker, Critic, Judge, Synthesizer with personality-driven assignment
- **Advanced Reasoning**: Chain-of-Thought (CoT), ReAct with real tools (web search, calculate)
- **RAG Integration**: Document upload, chunking, vector search augmented into swarm queries
- **Learning & Adaptation**: Dynamic weight adjustment, user feedback loop, confidence calibration
- **Full Observability**: Oracle 26ai data lake, debate replay, decision explanations, performance profiling

## Quick Start

<!-- one-command-install -->
> **One-command install**: clone, configure, and run in a single step:
>
> ```bash
> curl -fsSL https://raw.githubusercontent.com/jasperan/ai-congress/main/install.sh | bash
> ```
>
> <details><summary>Advanced options</summary>
>
> Override install location:
> ```bash
> PROJECT_DIR=/opt/myapp curl -fsSL https://raw.githubusercontent.com/jasperan/ai-congress/main/install.sh | bash
> ```
>
> Or install manually:
> ```bash
> git clone https://github.com/jasperan/ai-congress.git
> cd ai-congress
> # See below for setup instructions
> ```
> </details>


### Prerequisites
- Python 3.10+
- Ollama installed and running (`ollama serve`)
- Node.js 18+ (for frontend)
- Rust toolchain (for TUI, optional)

### Installation

```bash
./startup.sh
```

### Usage

#### CLI

```bash
./run_cli.py                                        # Interactive menu
./run_cli.py chat "What is 2+2?" -m qwen3.5:9b -m gemma3:4b
./run_cli.py chat "Solve this puzzle..." --reasoning cot
./run_cli.py chat "Calculate 25 * 48" --reasoning react
./run_cli.py models                                 # List available models
./run_cli.py triads                                 # List 20 deliberation triads
./run_cli.py chat "monolith or microservices?" --triad architecture
./run_cli.py chat "why is my async code leaking memory?" --triad debugging
```

#### Deliberation Mode (council-style 3-round debate)

Deliberation is a mode inspired by [council-of-high-intelligence](https://github.com/0xNyk/council-of-high-intelligence). Instead of querying several models in parallel and voting, the council actually argues:

1. **Problem Restate Gate** runs first. Every member restates the question and offers one alternative framing. If 3 or more diverge, you get a "question-reframing" warning at the top of the verdict. Usually that means the question itself was the problem.
2. **Round 1: independent analysis** (400 words max, parallel via `asyncio.gather`). Nobody sees anyone else yet.
3. **Round 2: cross-examination** (300 words max). Each member has to engage at least 2 peers by name.
4. **Round 3: final crystallization** (100 words max). Each member states their final position and the single assumption that would make them wrong.
5. **Dissent Quota**: if pairwise agreement after Round 1 exceeds `consensus_threshold` (default 0.7), 2 members are forced to steelman the strongest opposing view. The steelman pass is appended to the verdict, so hidden disagreement surfaces instead of being hidden behind a confident-looking vote.

Verdicts lead with **Unresolved Questions** and **Recommended Next Steps**, not with consensus. The weighted winner is placed last, because what the council can't answer matters more than where it agrees.

```bash
# Use a pre-defined triad (recommended)
./run_cli.py chat "Should we accept the acquisition offer?" --triad strategy

# Or build a custom deliberation from specific models
./run_cli.py chat "How should we migrate?" --mode deliberation -m qwen3.5:9b -m gemma4:latest -m qwen3:4b
```

Triads live in `config/triads.json`. Each one pairs 3 archetypes (Classifier, Empiricist, Formalist, Pragmatist, Reframer, Bias Hunter, Adversary, and more) with tension designed to surface different reasoning paths. The knobs live under `deliberation:` in `config/config.yaml`.

#### Web Interface

```bash
python run_server.py          # Backend at :8000
cd frontend && npm run dev    # Frontend at :3000
```

#### Terminal UI (Rust)

A single Rust binary that handles both interactive chat/swarm sessions and congressional simulation viewing. Built with ratatui.

```bash
# Prerequisites: Rust toolchain (cargo)
cd tui-rs && cargo build --release

# Launch the full TUI (splash -> models -> configure -> session)
./tui-rs/target/release/congress-tui --server http://localhost:8000

# Direct simulation launch (legacy mode, skips splash)
./tui-rs/target/release/congress-tui --simulation \
  --topic "Should AI systems be regulated by federal law?" \
  --agents 5 --ticks 50 --model qwen3.5:9b \
  --server http://localhost:8000
```

**TUI Features:**

- **Splash screen** with animated ASCII banner and backend health check
- **Model picker** with filtering (`/`), multi-select (`Space`), weight/size/backend display
- **Mode select** screen: choose Chat/Swarm or Congressional Simulation, configure all parameters
- **Chat dashboard**: Focus (4 stacked panes) and Grid (5x2) layouts, live token streaming, voting panel with confidence gauge, inline follow-up prompts
- **Simulation viewer**: phase-adaptive layouts that morph across 6 congressional phases, per-agent sentiment sparklines, amendment tracker with bill diff, filibuster alerts, live persuasion network graph (`g` to toggle), vote prediction gauge
- **Agent inspector** (`Enter`): full-screen overlay with sentiment timeline, influence map, and response history
- **Help overlay** (`F1`): context-sensitive keybindings per screen
- **Export** (`e` on results): save transcripts as markdown or JSON

**Key bindings (global):** `F1` help, `Ctrl+C` quit. **Per-screen:** `Tab` toggle layout, `j/k` navigate, `Space` select, `Enter` proceed/inspect, `q/Esc` back.

#### Terminal UI (Go)

A second terminal front-end in the `charm.land` v2 stack (Bubble Tea, Lip Gloss, Bubbles, Huh).
It is a peer client of the same FastAPI service the Python CLI, the Svelte frontend and the Rust TUI
use — it never reimplements orchestration, voting or deliberation, so a Go user and a Python user get
identical results.

Its focus is the live council: per-member status as models generate, the vote tally as it fills in,
round-by-round deliberation, and the full transcript once the run ends.

```bash
cd gotui && go build -o ai-congress-tui ./cmd/ai-congress-tui

# Point it at a running service
./ai-congress-tui --server http://localhost:8000

# Or let it start the service for you
./ai-congress-tui --start-service --port 8000
```

Scripted actions mirror the read endpoints, and `--json` makes them machine-readable:

```bash
./ai-congress-tui --health
./ai-congress-tui --list-models
./ai-congress-tui --list-triads
./ai-congress-tui --standings
./ai-congress-tui --control-room --json
./ai-congress-tui --ask "Should AI systems be regulated by federal law?" \
  --mode deliberation --triad architecture --evidence
```

Screens: connect, menu, convene (question, mode, council, triad, voting, backend, temperature, RAG,
web search, evidence), live run, results (verdict, tally, rounds, transcript), model standings, control
room, triads, and the model list.

**Accessibility:** set `ACCESSIBLE=1` for plain one-question-at-a-time prompts instead of the
full-screen UI. Without a terminal on stdin the binary refuses to start a prompt loop and asks for an
action flag instead, so a pipe or a cron job can never hang on a question.

**Keys:** `Tab`/`Shift+Tab` move between fields, `Enter` submits or confirms, `/` filters a list,
`Space` toggles a selection, `Ctrl+C` quits (and stops any service this front-end started).

#### Enhanced Mode (API)

```bash
curl -X POST http://localhost:8000/api/chat/enhanced \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What caused the 2008 financial crisis?",
    "models": ["qwen3.5:9b", "gemma3:4b"],
    "enable_decomposition": true,
    "enable_debate": true
  }'
```

## Architecture

```
Web UI / CLI / API
    |
    v
FastAPI (:8000)
    |
    +---> SwarmOrchestrator (standard modes)
    |         |
    +---> EnhancedOrchestrator (enhanced mode with 35 improvements)
    |         |
    |         +---> Intelligence Layer (role prompts, reasoning router, MoE routing)
    |         +---> Coordination Layer (circuit breaker, coalitions, adaptive timeouts)
    |         +---> Debate Layer (structured argumentation, devil's advocate, evidence-grounded)
    |         +---> Voting Layer (ensemble voting, confidence calibration, minority report)
    |         +---> Learning Layer (dynamic weights, user feedback, personality persistence)
    |         +---> RAG Layer (document fusion, multi-source, attribution)
    |         +---> Observability Layer (profiler, decision explainer, debate replay)
    |
    +---> ACP (Agent Communication Protocol)
    |         +---> Message Bus (direct, broadcast, room channels)
    |         +---> Agent Registry (role/capability queries)
    |         +---> Supervision (OTP-style retry with backoff)
    |         +---> Role Dispatcher (personality -> role mapping)
    |         +---> Hash Anchoring (deterministic response references)
    |
    +---> Integrations
    |         +---> Web Search (DuckDuckGo, SearXNG, Yacy)
    |         +---> Voice (Whisper transcription)
    |         +---> Image Gen (Stable Diffusion)
    |         +---> Documents (PDF, DOCX, XLSX parsing)
    |         +---> Oracle Vector Store
    |
    +---> Data Lake (Oracle 26ai Free)
              +---> Sessions, Events, Responses, Votes, Debates
```

## The 35 Intelligence Improvements

### Category 1: Agent Intelligence Patterns
| # | Feature | Description |
|---|---------|-------------|
| 1 | Cascading Query Decomposition | Planner breaks complex queries into sub-questions routed to different workers |
| 2 | Role-Differentiated Prompting | Each role (Planner/Worker/Critic/Judge/Synthesizer) gets tailored system prompts |
| 3 | Adaptive Reasoning Mode | Auto-selects CoT, ReAct, or direct based on query type |
| 4 | Tool-Augmented ReAct | ReAct agents use real web search, calculations, and document retrieval |
| 5 | Self-Verification Loop | Extracts claims from answers, web-searches each one for fact-checking |
| 6 | Memory-Augmented Agents | Short-term and long-term memory for coherent multi-turn conversations |
| 7 | Query Domain Classification | Classifies queries (math, coding, science, etc.) for model routing |
| 8 | Chain-of-Agents | Sequential reasoning chains: Researcher -> Analyst -> Synthesizer -> Critic |
| 9 | Hypothesis Explorer | Forces models to generate multiple ranked hypotheses |
| 10 | Meta-Cognitive Monitoring | Models assess their own uncertainty, common blind spots surfaced |
| 11 | Adversarial Robustness Testing | Paraphrase testing to verify answer consistency |
| 12 | Mixture of Experts Routing | Routes queries to the best models per domain |

### Category 2: Voting & Consensus
| # | Feature | Description |
|---|---------|-------------|
| 13 | Multi-Algorithm Ensemble Voting | Runs weighted majority + temperature ensemble + confidence-based, then meta-votes |
| 14 | Confidence Calibration | Tracks predicted vs actual accuracy, applies calibration curves |
| 15 | Minority Report | Surfaces the strongest dissenting view alongside the consensus |
| 16 | Conviction-Weighted Voting | Models holding consistent positions get higher voting weight |
| 17 | Contextual Algorithm Selection | Auto-selects best voting algorithm based on query type |

### Category 3: Debate & Deliberation
| # | Feature | Description |
|---|---------|-------------|
| 18 | Structured Argumentation | Toulmin model: Claim, Evidence, Warrant, Qualifier, Rebuttal |
| 19 | Devil's Advocate Protocol | One model argues against the majority to stress-test consensus |
| 20 | Evidence-Grounded Debate | Web search results injected into debate rounds |
| 21 | Dynamic Debate Depth | 0-4 rounds based on consensus level (skip if >0.8, extend if <0.2) |
| 22 | Cross-Examination Protocol | Models directly question each other using hash anchors |

### Category 4: Agent Coordination
| # | Feature | Description |
|---|---------|-------------|
| 23 | Enhanced Orchestrator API | Full pipeline accessible via `/api/chat/enhanced` |
| 24 | Agent Handoff | Capability-based task delegation between agents |
| 25 | Coalition Formation | Similar responses grouped before voting to prevent vote splitting |
| 26 | Personality-Driven Communication | Communication style (formal/casual) shapes system prompts |
| 27 | Circuit Breaker | Failing models auto-skipped with CLOSED/OPEN/HALF_OPEN states |
| 28 | Graceful Degradation | System adapts mode based on available models (full -> simplified -> single) |
| 29 | Adaptive Timeouts | Per-model timeouts based on historical latency (3x EMA) |

### Category 5: Learning & Adaptation
| # | Feature | Description |
|---|---------|-------------|
| 30 | Dynamic Weight Adjustment | Model weights updated via EMA based on win rate |
| 31 | User Feedback Loop | Thumbs up/down on responses adjusts model weights |
| 32 | Prompt Template Evolution | A/B tests debate prompts, promotes winners |
| 33 | Personality Persistence | Emotional state persists across sessions |
| 34 | Benchmark Auto-Update | Placeholder for periodic self-evaluation |

### Category 6: Observability
| # | Feature | Description |
|---|---------|-------------|
| 35 | Decision Explanation | Auto-generated explanation of why consensus was reached |

Plus: Performance profiling, debate replay, chunk-level attribution, minority reports.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/models` | List available Ollama models with weights |
| `POST` | `/api/chat` | Standard chat (multi_model, multi_request, hybrid, personality) |
| `POST` | `/api/chat/enhanced` | Enhanced chat with all 35 improvements |
| `WS` | `/ws/chat` | WebSocket streaming chat |
| `POST` | `/api/feedback` | Submit user feedback on responses |
| `GET` | `/api/enhanced/stats` | Performance statistics |
| `GET` | `/api/enhanced/runs/{id}` | Get details of a specific run |
| `POST` | `/api/documents/upload` | Upload documents for RAG |
| `GET` | `/api/documents/list` | List uploaded documents |
| `POST` | `/api/audio/transcribe` | Voice transcription |
| `POST` | `/api/search/web` | Web search |
| `POST` | `/api/images/generate` | Image generation |
| `GET` | `/api/personalities` | List personality sets |

**Rate limiting and client IP.** `/api/*` requests are limited per client IP (60/min, 120/min for `/api/chat` and `/api/deliberation`; loopback is exempt). The `X-Forwarded-For` header is trusted only when the direct TCP peer is loopback (a reverse proxy on the same host); from any other peer it is ignored, so remote clients cannot spoof their address. Behind a proxy on a different host, every client shares the proxy's IP bucket.

**`/api/browse`** only fetches public `http(s)` hosts: loopback, private, link-local and other non-global addresses are refused, including on redirects and at connect time (DNS-rebinding safe).

## Configuration

### Inference backends

AI Congress can run against **local Ollama** and/or **cloud backends** — both
are available side by side and selected per request:

| Backend | Models | How to enable |
|---|---|---|
| `ollama` (default) | Local models (qwen3.5:9b, gemma3:4b, ...) | Just run `ollama serve` |
| `pi` | deepseek-v4-flash / deepseek-v4-pro via opencode-go (cloud) | Set `OPENCODE_GO_API_KEY` (and optionally `PI_BASE_URL` / `PI_MODEL`) |
| `openai` | Any OpenAI-compatible endpoint (OCA / LiteLLM / OpenAI) | Set `OPENAI_BASE_URL` + `OPENAI_API_KEY` |

Select the backend via `inference_backend` in API/WS requests, `--backend pi`
in the CLI, or the interactive backend picker:

```bash
./run_cli.py chat "Explain transformers" --backend pi -m deepseek-v4-flash
```

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain transformers", "models": ["deepseek-v4-flash"], "inference_backend": "pi"}'
```

All configuration in `config/config.yaml`:

```yaml
ollama:
  base_url: "http://127.0.0.1:11434"
  timeout: 120
  max_retries: 3

swarm:
  default_mode: multi_model
  max_concurrent_requests: 50

voting:
  default_algorithm: weighted_majority
  semantic_confidence_threshold: 0.6
  debate:
    max_rounds: 3
    temp_schedule: [0.9, 0.5, 0.2]
```

Model weights in `config/models_benchmark.json` (0.0-1.0 accuracy scores).
Personality traits in `config/models_personality.json` (Big Five + emotional state).

## Project Structure

```
src/ai_congress/
  core/
    swarm_orchestrator.py       # Standard orchestration (5 modes)
    enhanced_orchestrator.py    # Enhanced orchestration (35 improvements)
    voting_engine.py            # Voting algorithms
    semantic_voting.py          # LLM-based semantic clustering
    debate_manager.py           # Multi-round debate
    model_registry.py           # Model management
    rag_engine.py               # RAG pipeline
    ollama_client.py            # Async Ollama wrapper
    acp/                        # Agent Communication Protocol (11 modules)
    intelligence/               # Intelligence patterns (11 modules)
    voting/                     # Enhanced voting (4 modules)
    debate/                     # Enhanced debate (5 modules)
    coordination/               # Agent coordination (4 modules)
    learning/                   # Learning & adaptation (4 modules)
    rag/                        # Enhanced RAG (3 modules)
    observability/              # Observability (3 modules)
    personality/                # Personality profiles & emotional voting
    reasoning/                  # CoT & ReAct agents
  api/                          # FastAPI server
  cli/                          # CLI interface
  datalake/                     # Oracle 26ai data lake
  integrations/                 # Web search, voice, image gen, documents
  utils/                        # Config, benchmarks, logging
frontend/                       # Svelte 4.2 + Tailwind
config/                         # YAML config, benchmarks, personalities
tests/                          # Pytest suite
```

## Docker

```bash
docker-compose up -d                          # API + Frontend
docker-compose -f docker-compose.searxng.yml up  # With SearXNG search
```

## Testing

```bash
python -m pytest tests/ -v
```

## Documentation

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for detailed documentation on reasoning strategies, communication protocols, and architecture. (Note: `AGENT_HARNESS_ANNEX.md` has been superseded; the architecture docs are maintained in `docs/`.)

---

<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-jasperan-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/jasperan)&nbsp;
[![LinkedIn](https://img.shields.io/badge/LinkedIn-jasperan-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/jasperan/)&nbsp;
[![Oracle](https://img.shields.io/badge/Oracle_Database-Free-F80000?style=for-the-badge&logo=oracle&logoColor=white)](https://www.oracle.com/database/free/)

</div>
