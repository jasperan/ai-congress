"""
Swarm Orchestrator - puts one question to several models and counts their votes.

Every mode follows the same shape: collect answers, read each answer's ballot,
count the ballots, and report the division with the dissent attached. Modes
differ only in who is asked and how many rounds they get.

Progress is reported through ``emit``, a plain callable that receives the same
frames the WebSocket sends (``status_update``, ``chunk``, ``ballot``, ``round``).
"""
import asyncio
import copy
import logging
import re
import time
import uuid
from typing import Callable, Dict, List, Optional, Sequence

from .ballot import (
    ballot_instruction,
    division,
    extract_decision,
    group_decisions,
    merge_wordings,
    outcome,
)
from .debate_manager import DebateConfig, DebateManager
from .deliberation import (
    DeliberationConfig,
    DeliberationOrchestrator,
    DeliberationResult,
)
from .model_registry import ModelRegistry
from .ollama_client import OllamaClient
from .openai_client import OpenAIClient
from .reasoning import CoTAgent, ReActAgent
from .semantic_voting import ModelResponse, SemanticVotingEngine
from .voting_engine import VotingEngine
from ..utils.config_loader import MuseConfig, OllamaConfig, OpenAIConfig, PiBackendConfig, load_config

logger = logging.getLogger(__name__)
config = load_config()

Emit = Callable[[dict], None]

_AGENT_LABEL = re.compile(r":agent-\d+$")


def _silent(_frame: dict) -> None:
    """Default ``emit``: nobody is watching."""


_MAX_TELLERS = 5  # members who judge whether two wordings are the same answer
_TELLER_TOKENS = 256  # one word is enough, but some models think before they say it


class _RoutedClient:
    """A chat client that sends each model to the backend that serves it."""

    def __init__(self, swarm: "SwarmOrchestrator"):
        self._swarm = swarm

    async def chat(self, model: str, **kwargs):
        client, name, _ = self._swarm._route(model)
        return await client.chat(model=name, **kwargs)


class SwarmOrchestrator:
    """Runs a council of models and counts its votes."""

    def __init__(
        self,
        model_registry: ModelRegistry,
        voting_engine: VotingEngine,
        ollama_config: OllamaConfig,
        openai_config: Optional[OpenAIConfig] = None,
        pi_config: Optional[PiBackendConfig] = None,
        muse_config: Optional[MuseConfig] = None,
        inference_backend: str = "ollama",
    ):
        self.model_registry = model_registry
        self.voting_engine = voting_engine
        self.ollama_client = OllamaClient(
            base_url=ollama_config.base_url,
            timeout=ollama_config.timeout,
            max_retries=ollama_config.max_retries,
        )
        self.openai_client: Optional[OpenAIClient] = None
        if openai_config and openai_config.base_url:
            self.openai_client = OpenAIClient(
                base_url=openai_config.base_url,
                api_key=openai_config.api_key,
                model=openai_config.model,
                timeout=openai_config.timeout,
                max_retries=openai_config.max_retries,
            )
        self.pi_client: Optional[OpenAIClient] = None
        self.pi_models: List[str] = []
        if pi_config and pi_config.enabled:
            self.pi_client = OpenAIClient(
                base_url=pi_config.base_url,
                api_key=pi_config.api_key,
                model=pi_config.model,
                timeout=pi_config.timeout,
                max_retries=pi_config.max_retries,
            )
            self.pi_models = list(pi_config.preferred_models)
        self.muse_client: Optional[OpenAIClient] = None
        if muse_config and muse_config.base_url:
            self.muse_client = OpenAIClient(
                base_url=muse_config.base_url,
                model=muse_config.model,
                timeout=muse_config.timeout,
                max_retries=muse_config.max_retries,
                max_tokens=muse_config.max_tokens,
                reasoning_effort=muse_config.reasoning_effort,
                send_temperature=False,
                min_max_tokens=muse_config.max_tokens,
            )
        self.inference_backend = inference_backend  # "ollama" | "openai" | "pi" | "muse"
        self.max_concurrent = config.swarm.max_concurrent_requests

    # ── Backends ────────────────────────────────────────────────────────

    def using(self, backend: str) -> "SwarmOrchestrator":
        """This orchestrator bound to one backend.

        Requests run concurrently on a shared instance, so the backend of one
        request must never be written onto the object another request reads.
        """
        if backend not in ("ollama", "openai", "pi", "muse"):
            raise ValueError(f"unknown inference backend '{backend}'; use ollama, openai, pi or muse")
        if backend == "openai" and self.openai_client is None:
            raise ValueError("the openai backend needs OPENAI_BASE_URL")
        if backend == "pi" and self.pi_client is None:
            raise ValueError("the pi backend needs OPENCODE_GO_API_KEY")
        if backend == "muse" and self.muse_client is None:
            raise ValueError("the muse backend needs MUSE_BASE_URL")
        bound = copy.copy(self)
        bound.inference_backend = backend
        # Metered calls are budgeted per run, so each run needs its own id.
        for name in ("openai_client", "pi_client"):
            client = copy.copy(getattr(self, name))
            if client is not None:
                client.run_id = uuid.uuid4().hex
                setattr(bound, name, client)
        return bound

    def remote_models(self) -> List[str]:
        """Model names served by configured remote or preset backends."""
        names = list(self.pi_models)
        if self.openai_client is not None and self.openai_client.model:
            names.append(self.openai_client.model)
        if self.muse_client is not None and self.muse_client.model:
            names.append(self.muse_client.model)
        return names

    def _route(self, model_name: str) -> tuple:
        """``(client, model id, backend)`` that serves a seat."""
        requested = _AGENT_LABEL.sub("", model_name or "")
        if self.inference_backend == "pi" and self.pi_client is not None:
            model = requested if requested in self.pi_models else self.pi_client.model
            return self.pi_client, model, "pi"
        if self.inference_backend == "openai" and self.openai_client is not None:
            # A name that is installed locally is a label, not a remote model id.
            local = requested in getattr(self.model_registry, "models_cache", {})
            return self.openai_client, self.openai_client.model if local or not requested else requested, "openai"
        if self.inference_backend == "muse" and self.muse_client is not None:
            return self.muse_client, requested or self.muse_client.model, "muse"
        # A council may mix local and remote members: a name that is not installed
        # but belongs to a configured remote backend is served there.
        if requested not in getattr(self.model_registry, "models_cache", {}):
            if self.pi_client is not None and requested in self.pi_models:
                return self.pi_client, requested, "pi"
            if self.openai_client is not None and requested == self.openai_client.model:
                return self.openai_client, requested, "openai"
            if self.muse_client is not None and requested == self.muse_client.model:
                return self.muse_client, requested, "muse"
        return self.ollama_client, requested, "ollama"

    # ── One model ───────────────────────────────────────────────────────

    async def query_model(
        self,
        model_name: str,
        prompt: str = "",
        temperature: float = 0.7,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        reasoning_mode: Optional[str] = None,
        voter: Optional[str] = None,
        emit: Optional[Emit] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict:
        """Ask one model. Never raises: a failure is a reply with ``success`` False.

        Passing ``emit`` streams the reply as ``chunk`` frames under ``voter``.
        """
        name = voter or model_name
        started = time.monotonic()
        client, model, backend = self._route(model_name)
        reply = {"model": model_name, "temperature": temperature, "backend": backend}
        usage = {"prompt_tokens": 0, "completion_tokens": 0}

        options = {"temperature": temperature}
        if max_tokens:
            options["num_predict"] = max_tokens

        if emit:
            emit({"type": "status_update", "name": name, "status": "Generating..."})
        try:
            agent_type = {"cot": CoTAgent, "react": ReActAgent}.get((reasoning_mode or "").lower())
            if agent_type:
                reply["reasoning_mode"] = reasoning_mode
                content = await agent_type(client, model).run(prompt)
            else:
                if messages is None:
                    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
                    messages.append({"role": "user", "content": prompt})
                response = await client.chat(
                    model=model,
                    messages=messages,
                    options=options,
                    stream=emit is not None,
                )
                if hasattr(response, "__aiter__"):
                    parts = []
                    async for chunk in response:
                        text = (chunk.get("message") or {}).get("content") or ""
                        if text:
                            parts.append(text)
                            emit({"type": "chunk", "name": name, "content": text})
                        _add_usage(usage, chunk)
                    content = "".join(parts)
                else:
                    if response.get("error"):
                        raise RuntimeError(response["error"])
                    content = (response.get("message") or {}).get("content") or ""
                    _add_usage(usage, response)
            if not content.strip():
                raise RuntimeError("empty response")
            reply.update(response=content, success=True)
        except Exception as exc:
            logger.warning("%s did not answer: %s", model_name, exc)
            reply.update(response="", success=False, error=str(exc))

        reply.update(usage, seconds=round(time.monotonic() - started, 2))
        if emit:
            emit({
                "type": "status_update",
                "name": name,
                "status": "Complete" if reply["success"] else "Failed",
                "response": reply["response"],
                "error": reply.get("error"),
                "seconds": reply["seconds"],
            })
        return reply

    async def _ask_seats(self, seats: Sequence[dict], emit: Optional[Emit]) -> List[Dict]:
        """Ask every seat at once, bounded, and read each ballot as it lands.

        A seat is the keyword arguments of :meth:`query_model`; ``voter`` names it.
        """
        gate = asyncio.Semaphore(self.max_concurrent)
        if emit:
            emit({
                "type": "status_init",
                "personalities": [{"name": s["voter"], "status": "Queued"} for s in seats],
            })

        async def ask(seat: dict) -> Dict:
            async with gate:
                reply = await self.query_model(emit=emit, **seat)
            reply["voter"] = seat["voter"]
            reply["decision"] = extract_decision(reply["response"]) if reply["success"] else None
            if emit and reply["success"]:
                emit({"type": "ballot", "name": seat["voter"], "round": "vote", "decision": reply["decision"]})
            return reply

        return list(await asyncio.gather(*(ask(seat) for seat in seats)))

    # ── Counting ────────────────────────────────────────────────────────

    def _describe(self, replies: List[Dict], weights: Sequence[float], groups: List[List[int]]) -> Dict:
        texts = [r["response"] for r in replies]
        voters = [r["voter"] for r in replies]
        winner, share, breakdown = self.voting_engine.weighted_majority_vote(
            texts, list(weights), voters, groups=groups
        )
        blocs = sorted(breakdown.values(), key=lambda b: b["weight"], reverse=True)
        total = sum(b["weight"] for b in blocs) or 1.0
        leading = blocs[0]
        result = outcome(b["weight"] / total for b in blocs)
        return {
            "final_answer": winner,
            "decision": None if result == "tie" else leading["decision"],
            "confidence": share,
            "outcome": result,
            "division": division(blocs),
            "vote_breakdown": breakdown,
            "dissent": [
                {"decision": b["decision"], "voters": b["models"], "response": b["original"]}
                for b in blocs[1:]
            ],
        }

    async def _blocs(self, question: str, replies: List[Dict], emit: Optional[Emit], calls: List[Dict]) -> List[List[int]]:
        """Group replies by decision. The members themselves judge open wordings.

        Every call this takes is appended to ``calls``.
        """
        decisions = [r.get("decision") for r in replies]
        tellers = list(dict.fromkeys(r["model"] for r in replies if r.get("model")))[:_MAX_TELLERS]
        gate = asyncio.Semaphore(self.max_concurrent)
        announced = False

        async def ask(prompt: str) -> List[str]:
            nonlocal announced
            if emit and not announced:
                announced = True
                emit({"type": "round", "name": "count", "title": "Counting the votes"})

            async def one(model: str) -> Dict:
                async with gate:
                    return await self.query_model(model, prompt, 0.0, max_tokens=_TELLER_TOKENS)

            said = await asyncio.gather(*(one(m) for m in tellers))
            calls.extend(said)
            return [r["response"] for r in said]

        return await merge_wordings(question, decisions, group_decisions(decisions), ask)

    @staticmethod
    def _no_quorum(mode: str, replies: List[Dict]) -> Dict:
        """Nobody answered: say why, per seat, instead of a bare failure."""
        reasons = "; ".join(f"{r.get('voter') or r.get('model')}: {r.get('error', 'no answer')}" for r in replies)
        return {
            "mode": mode,
            "responses": replies,
            "final_answer": f"Error: no model answered. {reasons}".strip(),
            "decision": None,
            "confidence": 0.0,
            "outcome": "no_vote",
            "vote_breakdown": {},
            "dissent": [],
        }

    async def _vote(
        self,
        mode: str,
        question: str,
        seats: Sequence[dict],
        weigh: Callable[[List[Dict]], List[float]],
        emit: Optional[Emit],
    ) -> Dict:
        """One round: ask every seat, count what came back."""
        started = time.monotonic()
        if emit:
            emit({"type": "round", "name": "vote", "title": "Voting"})
        replies = await self._ask_seats(seats, emit)
        answered = [r for r in replies if r["success"]]
        if not answered:
            return self._no_quorum(mode, replies)
        weights = weigh(answered)
        calls = list(replies)
        count = self._describe(answered, weights, await self._blocs(question, answered, emit, calls))
        return {
            "mode": mode,
            "responses": replies,
            **count,
            "models_used": [r["voter"] for r in answered],
            "weights": weights,
            "usage": _total_usage(calls, started),
        }

    # ── Modes ───────────────────────────────────────────────────────────

    async def multi_model_swarm(
        self,
        models: List[str],
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        reasoning_mode: Optional[str] = None,
        voting_mode: str = "classic",
        emit: Optional[Emit] = None,
    ) -> Dict:
        """Several models, one blind ballot each."""
        seats = [
            {
                "model_name": m,
                "voter": m,
                "prompt": f"{prompt}\n\n{ballot_instruction(prompt)}",
                "temperature": temperature,
                "system_prompt": system_prompt,
                "reasoning_mode": reasoning_mode,
            }
            for m in models
        ]
        result = await self._vote(
            "multi_model", prompt, seats,
            lambda answered: self.model_registry.council_weights([r["model"] for r in answered]),
            emit,
        )
        if voting_mode == "semantic" and result["outcome"] not in ("no_vote", "unanimous"):
            return await self._debate_until_agreed(prompt, result, temperature)
        return result

    async def _debate_until_agreed(self, prompt: str, first: Dict, temperature: float) -> Dict:
        """Semantic voting: a judge clusters full answers and a split goes to debate."""
        answered = [r for r in first["responses"] if r["success"]]
        ballots = [
            ModelResponse(r["model"], r["response"], w, temperature)
            for r, w in zip(answered, first["weights"])
        ]
        client = _RoutedClient(self)
        engine = SemanticVotingEngine(
            ollama_client=client, consensus_threshold=config.voting.consensus_threshold,
        )
        result = await engine.vote(ballots)
        if result is None:
            clusters, analysis = await engine.judge_group(ballots)
            debate = config.voting.debate
            result = await DebateManager(
                ollama_client=client,
                voting_engine=engine,
                config=DebateConfig(
                    max_rounds=debate.max_rounds,
                    consensus_threshold=config.voting.consensus_threshold,
                    temp_schedule=debate.temp_schedule,
                    conviction_bonus=debate.conviction_bonus,
                ),
            ).run_debate(prompt, ballots, clusters, analysis)
        return {**first, **self._judged_count(answered, first["weights"], result), "semantic_vote": result.to_dict()}

    def _judged_count(self, answered: List[Dict], weights: Sequence[float], judged) -> Dict:
        """The count as the judge grouped it, so every field tells the same story."""
        seats: Dict[str, List[int]] = {}
        for i, r in enumerate(answered):
            seats.setdefault(r["model"], []).append(i)
        groups = [[seats[m].pop(0) for m in c.models if seats.get(m)] for c in judged.clusters]
        groups = [g for g in groups if g] + [[i] for left in seats.values() for i in left]
        count = self._describe(answered, weights, groups)
        return {**count, "final_answer": judged.winner, "confidence": judged.consensus}

    async def multi_request_swarm(
        self,
        model: str,
        prompt: str,
        temperatures: Sequence[float] = (0.3, 0.7, 1.0, 1.2),
        system_prompt: Optional[str] = None,
        emit: Optional[Emit] = None,
    ) -> Dict:
        """Self-consistency: one model sampled at several temperatures."""
        seats = [
            {
                "model_name": model,
                "voter": f"{model}@{t:g}#{i}",
                "prompt": f"{prompt}\n\n{ballot_instruction(prompt)}",
                "temperature": t,
                "system_prompt": system_prompt,
            }
            for i, t in enumerate(temperatures, 1)
        ]
        result = await self._vote(
            "multi_request", prompt, seats, lambda answered: [1.0] * len(answered), emit,
        )
        result["model"] = model
        result["temperatures_used"] = [r["temperature"] for r in result["responses"] if r["success"]]
        return result

    async def hybrid_swarm(
        self,
        models: Optional[List[str]] = None,
        prompt: str = "",
        temperatures: Optional[List[float]] = None,
        system_prompt: Optional[str] = None,
        emit: Optional[Emit] = None,
    ) -> Dict:
        """Several models, each sampled at several temperatures."""
        models = models or self.model_registry.get_top_models(config.swarm.hybrid["top_models"])
        temperatures = temperatures or config.swarm.hybrid["temperatures"]
        seats = [
            {
                "model_name": m,
                "voter": f"{m}@{t:g}#{i}",
                "prompt": f"{prompt}\n\n{ballot_instruction(prompt)}",
                "temperature": t,
                "system_prompt": system_prompt,
            }
            for m in models
            for i, t in enumerate(temperatures, 1)
        ]
        result = await self._vote(
            "hybrid", prompt, seats,
            lambda answered: self.model_registry.council_weights([r["model"] for r in answered]),
            emit,
        )
        for reply in result["responses"]:
            reply["entity_name"] = reply["voter"]
        result["temperatures_used"] = list(temperatures)
        result["total_queries"] = len(seats)
        result["successful_queries"] = sum(1 for r in result["responses"] if r["success"])
        return result

    async def personality_swarm(
        self,
        personalities: List[Dict[str, str]],
        prompt: str,
        base_model: str,
        temperature: float = 0.7,
        history: Optional[List[Dict[str, str]]] = None,
        emit: Optional[Emit] = None,
    ) -> Dict:
        """One model speaking as several characters."""
        seats = [
            {
                "model_name": base_model,
                "voter": p["name"],
                "messages": [
                    {"role": "system", "content": p["system_prompt"]},
                    *(history or []),
                    {"role": "user", "content": f"{prompt}\n\n{ballot_instruction(prompt)}"},
                ],
                "temperature": temperature,
            }
            for p in personalities
        ]
        result = await self._vote(
            "personality", prompt, seats, lambda answered: [1.0] * len(answered), emit,
        )
        for reply in result["responses"]:
            reply["personality_name"] = reply["voter"]
        result["personalities_used"] = [r["voter"] for r in result["responses"] if r["success"]]
        result["base_model"] = base_model
        return result

    async def deliberation_swarm(
        self,
        agents: List[Dict[str, str]],
        prompt: str,
        temperature: float = 0.7,
        deliberation_config: Optional[DeliberationConfig] = None,
        evidence: Optional[bool] = None,
        emit: Optional[Emit] = None,
    ) -> Dict:
        """Opening statements, cross-examination, closing vote.

        Each agent has ``{role, name, model, system_prompt}``. Members vote before
        they hear each other and again at the end, so the result shows who was
        persuaded as well as who won.
        """
        started = time.monotonic()
        if not agents:
            return self._no_quorum("deliberation", [])
        if deliberation_config is None:
            deliberation_config = DeliberationConfig.from_settings(config.deliberation)
        if evidence is None:
            evidence = deliberation_config.evidence_grounded

        calls: List[Dict] = []

        async def query_fn(agent: Dict, messages: List[Dict[str, str]], temp: float) -> Dict:
            reply = await self.query_model(
                agent.get("model") or config.agents.base_model,
                messages=messages,
                temperature=temp,
                voter=agent.get("name") or agent.get("role"),
                emit=emit,
            )
            calls.append(reply)
            return reply

        orchestrator = DeliberationOrchestrator(
            query_fn=query_fn,
            config=deliberation_config,
            evidence_engine=self._evidence_engine(deliberation_config) if evidence else None,
            emit=emit or _silent,
        )
        result: DeliberationResult = await orchestrator.run(
            agents=agents, question=prompt, temperature=temperature,
        )

        closing = [dict(o, voter=o["agent"]) for o in result.final_positions if o.get("success")]
        if not closing:
            failed = [dict(o, voter=o["agent"]) for o in result.final_positions]
            return self._no_quorum("deliberation", failed)

        # Opening and closing votes are grouped together, so "did this
        # member change its mind" and "who won" use the same notion of agreement.
        opening = {o["agent"]: o for o in result.rounds[0].outputs if o.get("success")}
        before = [opening[c["voter"]] for c in closing if c["voter"] in opening]
        weights = self.model_registry.council_weights([c.get("model") or "" for c in closing])
        groups = await self._blocs(prompt, closing + before, emit, calls)
        bloc_of = {i: n for n, group in enumerate(groups) for i in group}
        closing_groups = [g for g in ([i for i in group if i < len(closing)] for group in groups) if g]
        count = self._describe(closing, weights, closing_groups)

        ballots = []
        for i, seat in enumerate(closing):
            first = opening.get(seat["voter"])
            j = next((k for k, b in enumerate(before) if b["agent"] == seat["voter"]), None)
            known = first is not None and first.get("decision") and seat.get("decision")
            ballots.append({
                "voter": seat["voter"],
                "model": seat.get("model"),
                "opening": first.get("decision") if first else None,
                "closing": seat.get("decision"),
                "changed": bool(known) and bloc_of[i] != bloc_of[len(closing) + j],
            })

        restate = result.restate and {
            "divergent_count": result.restate.divergent_count,
            "warning": result.restate.warning,
            "restates": result.restate.restates,
        }
        dissent_report = result.dissent_report.to_dict() if result.dissent_report else None
        steelman = list(result.steelman.outputs) if result.steelman else None
        verdict = self.voting_engine.deliberation_verdict(
            question=prompt,
            final_positions=result.final_positions,
            restate=restate,
            dissent_report=dissent_report,
            steelman=steelman,
            final_answer=count["final_answer"],
        )
        return {
            "mode": "deliberation",
            "responses": [
                {k: o.get(k) for k in ("model", "agent", "response", "success", "error", "decision", "evidence_alignment")}
                for o in result.final_positions
            ],
            "rounds": [{"name": r.name, "outputs": r.outputs} for r in result.rounds],
            "restate": restate,
            "dissent_report": dissent_report,
            "steelman": steelman,
            **count,
            "ballots": ballots,
            "verdict": verdict,
            "agents_used": [a.get("name") or a.get("role") for a in agents],
            "weights": weights,
            "metadata": result.metadata,
            "engagement_compliance": result.metadata.get("engagement_compliance"),
            "usage": _total_usage(calls, started),
        }

    @staticmethod
    def _evidence_engine(settings: DeliberationConfig):
        """Web search for evidence-grounded rounds, or None when unavailable."""
        try:
            from ..integrations.web_search import WebSearchEngine

            return WebSearchEngine(
                max_results=settings.evidence_top_results,
                timeout=config.web_search.timeout,
                default_engine=config.web_search.default_engine,
                searxng_url=config.web_search.searxng_url,
                yacy_url=config.web_search.yacy_url,
            )
        except Exception as exc:
            logger.warning("evidence search unavailable, continuing without it: %s", exc)
            return None


def _add_usage(usage: Dict[str, int], frame) -> None:
    """Accumulate Ollama's token counters; backends that omit them count as 0."""
    for source, target in (("prompt_eval_count", "prompt_tokens"), ("eval_count", "completion_tokens")):
        value = frame.get(source)
        if isinstance(value, int):
            usage[target] += value


def _total_usage(replies: Sequence[Dict], started: float) -> Dict:
    """What an answer cost: every model call it took, not only the last round."""
    return {
        "calls": len(replies),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in replies),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in replies),
        "seconds": round(time.monotonic() - started, 1),
    }
