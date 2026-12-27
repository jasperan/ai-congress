"""
Deliberation Orchestrator - 3-round structured debate with a Problem Restate
Gate and a Dissent Quota, borrowing from 0xNyk/council-of-high-intelligence.

Round 1: blind independent analysis (400 words max).
Round 2: cross-examination, each agent must engage >= 2 peers (300 words max).
Round 3: final crystallization (100 words max).

An optional Problem Restate Gate (off by default) runs before Round 1, asking
every agent to restate the question and offer one alternative framing. When
>= min_divergent agents restate it in different words, the output carries a
'question-reframing' warning. The comparison is lexical, so paraphrases trip it.

An optional Dissent Quota fires after Round 1. A consensus detector scores
pairwise agreement across outputs; when it exceeds a configurable threshold,
two agents are forced to steelman the strongest opposing view. Members read
that case before they cross-examine each other, and it is appended to the
output so hidden disagreement is not buried under a confident-looking vote.

Members vote twice: once in Round 1 before hearing anyone, and again in Round 3.
Peers are shown by role only, never by model name, so nobody defers to a brand.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field, fields
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

from .ballot import (
    ballot_instruction,
    extract_decision,
    group_decisions,
    strip_vote_line,
)
from .consensus_detector import (
    ConsensusReport,
    detect_consensus,
    pick_steelman_targets,
)
from .debate.evidence_grounded import EvidenceGroundedDebate

logger = logging.getLogger(__name__)


AgentSpec = Dict[str, str]
QueryFn = Callable[[AgentSpec, List[Dict[str, str]], float], Awaitable[Dict]]


RESTATE_PROMPT = (
    "Before analyzing, do two things in fewer than 120 words each:\n"
    "1. Restate the user's question in your own words (one sentence).\n"
    "2. Offer ONE alternative framing that might be closer to the real problem.\n\n"
    "Use this exact format:\n"
    "RESTATE: <your restatement>\n"
    "ALT_FRAMING: <your alternative framing>\n\n"
    "User's question:\n{question}"
)

ROUND1_PROMPT = (
    "Provide your independent analysis of the user's question. "
    "You cannot see other council members yet. Keep it under 400 words. "
    "Be concrete, name the trade-offs you see, and flag anything you are unsure about.\n\n"
    "User's question:\n{question}"
)

ROUND2_TEMPLATE = (
    "Round 2: cross-examination. Here are the Round 1 responses from the other "
    "council members:\n\n{others}\n\n"
    "Write your Round 2 response in under 300 words. You MUST engage at least two "
    "other members by name. Quote the specific claim you are responding to, then "
    "agree, disagree, or refine it. Do not repeat your Round 1 points verbatim.\n\n"
    "User's question:\n{question}"
)

ROUND3_TEMPLATE = (
    "Round 3: final position. Given the debate so far:\n\n{others}\n\n"
    "State your final position in under 100 words, without introducing yourself. Lead with a concrete "
    "recommendation. End with the single assumption most likely to make "
    "you wrong. Change your position only if an argument above gave you a "
    "reason to, not because others disagree.\n\n"
    "User's question:\n{question}"
)

STEELMAN_TEMPLATE = (
    "The council is converging too fast. Your assignment is to steelman the "
    "strongest opposing view to the emerging consensus, even if you disagree. "
    "Here is the current majority position:\n\n{majority}\n\n"
    "Here is the response that diverged most from the majority:\n\n{outlier}\n\n"
    "In under 200 words, make the best possible case against the majority. "
    "Stay technical, specific, and in good faith. Do not hedge.\n\n"
    "User's question:\n{question}"
)

STEELMAN_NO_DISSENT_TEMPLATE = (
    "The council is converging too fast and nobody dissented in Round 1. "
    "Your assignment is to invent the strongest counter-position an expert "
    "outside this room would hold. Here is the current majority position:\n\n"
    "{majority}\n\n"
    "In under 200 words, make the best possible case AGAINST the majority. "
    "Invent the missing dissenter. Stay technical, specific, and in good faith. "
    "Do not hedge.\n\n"
    "User's question:\n{question}"
)


@dataclass
class DeliberationConfig:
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
    evidence_grounded: bool = False        # 3.3.3: web-search evidence in R1/R3
    evidence_top_results: int = 3
    engagement_required: bool = True       # 3.3.1: enforce the >=2-peers protocol
    engagement_min_peers: int = 2
    engagement_re_prompt: bool = True      # re-ask non-compliant members once

    @classmethod
    def from_settings(cls, settings) -> "DeliberationConfig":
        """Copy the ``deliberation:`` section of the YAML config."""
        return cls(**{f.name: getattr(settings, f.name, f.default) for f in fields(cls)})


@dataclass
class RoundResult:
    name: str
    outputs: List[Dict]   # [{agent, role, model, response, success, error?}]

    def texts(self) -> List[str]:
        return [o.get("response", "") for o in self.outputs]


@dataclass
class RestateGateResult:
    restates: List[Dict]            # [{agent, restate, alt_framing, raw}]
    divergent_count: int
    warning: Optional[str]


@dataclass
class DeliberationResult:
    agents: List[AgentSpec]
    restate: Optional[RestateGateResult]
    rounds: List[RoundResult]
    dissent_report: Optional[ConsensusReport]
    steelman: Optional[RoundResult]
    final_positions: List[Dict]
    metadata: Dict = field(default_factory=dict)


def _strip_response(text: str) -> str:
    return (text or "").strip()


def _enforce_word_limit(text: str, limit: int) -> str:
    """Shorten an argument well past ``limit`` words, keeping its layout and its vote.

    Half again as long is let through: cutting a closing thought to save a few
    words loses more than it saves. Longer texts end at a whole sentence.
    """
    argument = strip_vote_line(text)
    words = list(re.finditer(r"\S+", argument))
    if len(words) <= limit * 1.5:
        return text
    cut = argument[: words[limit - 1].end()]
    sentence = re.match(r".*[.!?](?=\s|$)", cut, re.S)
    if sentence and len(sentence.group()) > len(cut) / 2:
        cut = sentence.group()
    cut += " [...]"
    decision = extract_decision(text) if argument != (text or "").strip() else None
    return f"{cut}\n\nVOTE: {decision}" if decision else cut


def _alias(agent: AgentSpec) -> str:
    """How peers see a member: its role, never the model behind it."""
    name = agent.get("name") or agent.get("role") or agent.get("model") or "member"
    return name.split("@")[0]


def _key(agent: AgentSpec) -> str:
    return agent.get("name") or agent.get("role") or agent.get("model")


ENGAGEMENT_REPROMPT_TEMPLATE = (
    "Round 2 compliance check: your previous response did not engage the "
    "council by name. The protocol REQUIRES you to address at least "
    "{min_peers} other members by name before giving your position. "
    "Other members are: {peer_names}.\n\n"
    "Quote the specific claim you are responding to, then agree, disagree, "
    "or refine it. Rewrite your Round 2 response now (under {word_limit} words), "
    "mentioning at least {min_peers} of those members by name.\n\n"
    "User's question:\n{question}"
)


def _peer_tokens(agent: AgentSpec) -> List[str]:
    """Return the name/role tokens a peer can be addressed by (lowercased).

    Agent names often carry a model suffix (e.g. ``member_1@qwen3.5:9b``);
    the model name is not a peer token, so we strip the part after '@'.
    """
    tokens: List[str] = []
    name = (agent.get("name") or "").split("@")[0].strip().lower()
    role = (agent.get("role") or "").strip().lower()
    if name:
        tokens.append(name)
    if role and role != name:
        tokens.append(role)
    return [t for t in dict.fromkeys(tokens) if t]


def _check_engagement(
    outputs: List[Dict],
    peers: List[AgentSpec],
    min_peers: int = 2,
) -> Dict[str, List[str]]:
    """Verify Round-2 outputs actually engage peers by name (3.3.1).

    Returns ``{agent_key: [engaged_peer_token, ...]}`` where ``agent_key``
    matches the ``agent`` field of the output dicts. Only peers whose Round-1
    response succeeded are eligible targets (you cannot engage a silent
    member), mirroring how Round 2 builds the ``others`` context.
    """
    engaged: Dict[str, List[str]] = {}
    # An output can only engage peers whose Round-1 response was successful
    # and visible to them; use the same eligibility rule as the template.
    eligible = peers
    for o in outputs:
        agent_key = o.get("agent")
        text = (o.get("response") or "").lower()
        hits: List[str] = []
        for peer in eligible:
            peer_key = _key(peer)
            if peer_key == agent_key:
                continue  # a member cannot engage itself
            for token in _peer_tokens(peer):
                if token and token in text:
                    hits.append(token)
                    break
        engaged[agent_key] = hits
    return engaged


def _count_engagement(
    engaged: Dict[str, List[str]], min_peers: int = 2
) -> Tuple[int, int]:
    """Return (compliant_count, total_count) for a round's engagement map."""
    total = len(engaged)
    compliant = sum(1 for hits in engaged.values() if len(set(hits)) >= min_peers)
    return compliant, total


def _parse_restate(raw: str) -> Tuple[str, str]:
    restate = ""
    alt = ""
    m = re.search(r"RESTATE\s*:\s*(.+?)(?:\n\s*ALT_FRAMING|$)", raw, re.IGNORECASE | re.DOTALL)
    if m:
        restate = m.group(1).strip()
    m2 = re.search(r"ALT_FRAMING\s*:\s*(.+)", raw, re.IGNORECASE | re.DOTALL)
    if m2:
        alt = m2.group(1).strip()
    if not restate and not alt:
        restate = raw.strip().split("\n", 1)[0][:280]
    return restate, alt


def _count_divergent_restates(restates: List[Dict], threshold: float = 0.55) -> int:
    """Count restatements that diverge lexically from the modal phrasing.

    Failed restates (success=False) are ignored. For short restatements
    (<12 tokens combined) we tighten the threshold so a single synonym
    swap doesn't falsely trip the divergence warning.
    """
    from .consensus_detector import _jaccard, _tokens
    usable = [r for r in restates if r.get("success", True)]
    # The alternative framings are asked to differ, so they say nothing here.
    texts = [r.get("restate") or r.get("alt_framing") or "" for r in usable]
    if len(texts) < 2:
        return 0
    divergent = 0
    for i, t in enumerate(texts):
        t_tokens = _tokens(t)
        short = len(t_tokens) < 12
        effective_threshold = threshold * 0.6 if short else threshold
        sims = [_jaccard(t, texts[j]) for j in range(len(texts)) if j != i]
        if sims and (sum(sims) / len(sims)) < effective_threshold:
            divergent += 1
    return divergent


class DeliberationOrchestrator:
    """Runs the 3-round deliberation protocol against an injected query fn."""

    def __init__(
        self,
        query_fn: QueryFn,
        config: Optional[DeliberationConfig] = None,
        evidence_engine=None,
        emit: Callable[[dict], None] = lambda frame: None,
    ):
        self.query_fn = query_fn
        self.config = config or DeliberationConfig()
        self.evidence_engine = evidence_engine
        self.emit = emit
        # A request can ask for evidence even when the config default is off, so
        # the engine, not the flag, decides whether the rounds are grounded.
        self.evidence_grounded = EvidenceGroundedDebate() if evidence_engine else None
        self._evidence: Dict[str, List[Dict]] = {}   # claim -> search results

    async def _gather_evidence(self, question: str) -> Dict[str, List[Dict]]:
        """Search once, cache for the whole deliberation (R1 context + R3 check)."""
        if self._evidence or self.evidence_grounded is None:
            return self._evidence
        try:
            self._evidence = await self.evidence_grounded.search_claims([question], self.evidence_engine)
        except Exception as e:
            logger.warning("Evidence search failed: %s", e)
            self._evidence = {question: []}
        return self._evidence

    def _format_evidence(self, question: str, top_results: Optional[int] = None) -> str:
        """Format cached evidence as constrained context for the rounds."""
        if not self._evidence:
            return ""
        evidence = {
            claim: results[: (top_results or self.config.evidence_top_results)]
            for claim, results in self._evidence.items()
        }
        return self.evidence_grounded.format_evidence_prompt(question, [], evidence)

    async def _ask(
        self,
        agent: AgentSpec,
        user_prompt: str,
        temperature: float,
    ) -> Dict:
        messages = []
        system = agent.get("system_prompt") or agent.get("role_prompt")
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_prompt})
        result = await self.query_fn(agent, messages, temperature)
        text = _strip_response(result.get("response", ""))
        return {
            "agent": _key(agent),
            "role": agent.get("role"),
            "model": agent.get("model"),
            "response": text,
            "success": bool(result.get("success", True)) and bool(text),
            "error": result.get("error"),
        }

    async def _ask_all(
        self,
        agents: List[AgentSpec],
        user_prompt_for: Callable[[AgentSpec], str],
        temperature: float,
        ballot_round: Optional[str] = None,
    ) -> List[Dict]:
        async def ask(agent: AgentSpec) -> Dict:
            output = await self._ask(agent, user_prompt_for(agent), temperature)
            if ballot_round:
                output["decision"] = extract_decision(output["response"]) if output["success"] else None
                if output["success"]:
                    self.emit({
                        "type": "ballot", "name": output["agent"],
                        "round": ballot_round, "decision": output["decision"],
                    })
            return output

        return list(await asyncio.gather(*(ask(a) for a in agents)))

    @staticmethod
    def _transcript(agent: AgentSpec, agents: List[AgentSpec], outputs: List[Dict]) -> str:
        """What the other members said, attributed by role."""
        aliases = {_key(a): _alias(a) for a in agents}
        entries = [
            f"{aliases.get(o['agent'], o['agent'])}: {o['response']}"
            for o in outputs
            if o.get("agent") != _key(agent) and o.get("success")
        ]
        return "\n\n".join(entries) or "(no peers responded)"

    @staticmethod
    def _own_words(agent: AgentSpec, outputs: List[Dict]) -> str:
        own = next((o for o in outputs if o.get("agent") == _key(agent) and o.get("success")), None)
        return f"\n\nYour own opening statement was:\n{own['response']}" if own else ""

    async def run_restate_gate(
        self,
        agents: List[AgentSpec],
        question: str,
        temperature: float,
    ) -> RestateGateResult:
        raw_outputs = await self._ask_all(
            agents,
            lambda _a: RESTATE_PROMPT.format(question=question),
            temperature=min(temperature, 0.5),
        )
        restates: List[Dict] = []
        for o in raw_outputs:
            restate, alt = _parse_restate(o.get("response", ""))
            restates.append({
                "agent": o["agent"],
                "restate": restate,
                "alt_framing": alt,
                "raw": o.get("response", ""),
                "success": o["success"],
            })
        divergent = _count_divergent_restates(restates)
        warning = None
        if divergent >= self.config.restate_divergence_min:
            warning = (
                f"question-reframing warning: {divergent} of {len(restates)} "
                "council members restated or reframed your question differently. "
                "The question itself may be ambiguous; consider tightening it before "
                "acting on the verdict."
            )
        return RestateGateResult(
            restates=restates,
            divergent_count=divergent,
            warning=warning,
        )

    async def run_round1(
        self, agents: List[AgentSpec], question: str, temperature: float
    ) -> RoundResult:
        prompt = ROUND1_PROMPT.format(question=question)
        if self.evidence_grounded is not None:
            await self._gather_evidence(question)
            evidence_block = self._format_evidence(question)
            if evidence_block:
                prompt = (
                    f"{prompt}\n\n"
                    f"{evidence_block}\n\n"
                    "Treat the search evidence above as constrained context: "
                    "use it, but flag where your analysis goes beyond it."
                )
        prompt = f"{prompt}\n\n{ballot_instruction(question)}"
        outputs = await self._ask_all(agents, lambda _a: prompt, temperature, ballot_round="opening")
        for o in outputs:
            o["response"] = _enforce_word_limit(o.get("response", ""), self.config.round1_word_limit)
        return RoundResult(name="round1", outputs=outputs)

    async def run_round2(
        self,
        agents: List[AgentSpec],
        question: str,
        round1: RoundResult,
        temperature: float,
        steelman: Optional[RoundResult] = None,
    ) -> RoundResult:
        opposing = "\n\n".join(o["response"] for o in steelman.outputs if o["success"]) if steelman else ""

        def build(a: AgentSpec) -> str:
            prompt = ROUND2_TEMPLATE.format(
                others=self._transcript(a, agents, round1.outputs), question=question,
            ) + self._own_words(a, round1.outputs)
            if opposing:
                prompt = f"{prompt}\n\nThe strongest case against the emerging consensus:\n{opposing}"
            return prompt
        outputs = await self._ask_all(agents, build, temperature)
        for o in outputs:
            o["response"] = _enforce_word_limit(o.get("response", ""), self.config.round2_word_limit)

        # 3.3.1: enforce the protocol's Round-2 engagement rule (>= min_peers
        # named peers). Non-compliant members are re-prompted once.
        outputs = await self._enforce_engagement(
            agents, question, round1, outputs, temperature,
        )
        return RoundResult(name="round2", outputs=outputs)

    async def _enforce_engagement(
        self,
        agents: List[AgentSpec],
        question: str,
        round1: RoundResult,
        outputs: List[Dict],
        temperature: float,
    ) -> List[Dict]:
        """Round-2 engagement compliance (3.3.1).

        Checks each output mentions >= engagement_min_peers other members by
        name; annotates every output with an ``engagement`` dict and re-prompts
        non-compliant members once when ``engagement_re_prompt`` is on.
        """
        # A member of a two-seat council has one peer to engage, not two.
        min_peers = min(self.config.engagement_min_peers, len(agents) - 1)
        if not self.config.engagement_required:
            for o in outputs:
                o["engagement"] = {
                    "compliant": True,
                    "required": min_peers,
                    "re_prompted": False,
                    "peers_engaged": [],
                }
            return outputs

        # Peers eligible for engagement: members whose Round-1 output succeeded.
        successful_keys = {o.get("agent") for o in round1.outputs if o.get("success")}
        peers = [
            a for a in agents
            if _key(a) in successful_keys
        ]
        if not peers:
            peers = agents

        def annotate(o: Dict, engaged: List[str], re_prompted: bool) -> None:
            o["engagement"] = {
                "compliant": len(set(engaged)) >= min_peers,
                "required": min_peers,
                "re_prompted": re_prompted,
                "peers_engaged": sorted(set(engaged)),
            }

        engaged_map = _check_engagement(outputs, peers, min_peers)
        for o in outputs:
            annotate(o, engaged_map.get(o.get("agent"), []), False)

        if not self.config.engagement_re_prompt:
            return outputs

        def find_agent(agent_key: str) -> Optional[AgentSpec]:
            for a in agents:
                if _key(a) == agent_key:
                    return a
            return None

        for o in outputs:
            if o.get("engagement", {}).get("compliant"):
                continue
            agent = find_agent(o.get("agent"))
            if agent is None:
                continue
            others = [p for p in peers if _key(p) != o.get("agent")]
            peer_names = ", ".join(sorted({tok for p in others for tok in _peer_tokens(p)}))
            if not peer_names:
                continue
            prompt = ENGAGEMENT_REPROMPT_TEMPLATE.format(
                min_peers=min_peers,
                peer_names=peer_names,
                word_limit=self.config.round2_word_limit,
                question=question,
            )
            retry = await self._ask(agent, prompt, temperature)
            retry["response"] = _enforce_word_limit(
                retry.get("response", ""), self.config.round2_word_limit
            )
            retry_engaged = _check_engagement([retry], others, min_peers)
            annotate(retry, retry_engaged.get(retry.get("agent"), []), True)
            logger.info(
                "deliberation: re-prompted %s for Round-2 engagement "
                "(compliant after retry: %s)",
                o.get("agent"), retry["engagement"]["compliant"],
            )
            outputs[outputs.index(o)] = retry
        return outputs

    async def run_round3(
        self,
        agents: List[AgentSpec],
        question: str,
        round2: RoundResult,
        temperature: float,
        round1: Optional[RoundResult] = None,
    ) -> RoundResult:
        evidence_verification = ""
        if self.evidence_grounded is not None and self._evidence:
            evidence_block = self._format_evidence(question)
            if evidence_block:
                evidence_verification = (
                    f"\n\n{evidence_block}\n\n"
                    "Cross-check your final position against the search evidence. "
                    "If the evidence contradicts you, say so and update your answer."
                )

        def build(a: AgentSpec) -> str:
            prompt = ROUND3_TEMPLATE.format(
                others=self._transcript(a, agents, round2.outputs), question=question,
            )
            own = self._own_words(a, round1.outputs) if round1 else ""
            return f"{prompt}{own}{evidence_verification}\n\n{ballot_instruction(question)}"
        outputs = await self._ask_all(agents, build, temperature, ballot_round="closing")
        for o in outputs:
            o["response"] = _enforce_word_limit(o.get("response", ""), self.config.round3_word_limit)

        # Attach how well each final position aligns with the fetched evidence.
        if self.evidence_grounded is not None and self._evidence:
            all_evidence = [item for results in self._evidence.values() for item in results]
            for o in outputs:
                o["evidence_alignment"] = self.evidence_grounded.compute_evidence_alignment(
                    o.get("response", ""), all_evidence
                )
        return RoundResult(name="round3", outputs=outputs)

    def _opening_consensus(self, spoke: List[Dict]) -> ConsensusReport:
        """How far the opening statements already agree.

        Measured on the ballots when everyone cast one. Essays on the same
        question resemble each other whatever they conclude, so text similarity
        is only the fallback.
        """
        decisions = [o.get("decision") for o in spoke]
        if not all(decisions):
            return detect_consensus(
                [o["response"] for o in spoke],
                consensus_threshold=self.config.consensus_threshold,
                pairwise_threshold=self.config.pairwise_threshold,
                embedding_model=self.config.embedding_model,
            )
        blocs = group_decisions(decisions)
        bloc_of = {i: n for n, bloc in enumerate(blocs) for i in bloc}
        pairs = [
            (i, j, float(bloc_of[i] == bloc_of[j]))
            for i in range(len(spoke)) for j in range(i + 1, len(spoke))
        ]
        ratio = sum(same for _, _, same in pairs) / len(pairs)
        return ConsensusReport(
            agreement_ratio=ratio,
            mean_similarity=ratio,
            premature=ratio > self.config.consensus_threshold,
            method="ballots",
            pairwise=pairs,
            outlier_index=min(blocs, key=len)[0],
        )

    async def run_dissent_pass(
        self,
        agents: List[AgentSpec],
        question: str,
        round1: RoundResult,
        report: ConsensusReport,
        temperature: float,
    ) -> Optional[RoundResult]:
        texts = round1.texts()
        if not texts:
            return None
        picks = pick_steelman_targets(report, count=self.config.dissent_steelman_count)
        picks = [p for p in picks if 0 <= p < len(agents)]
        if not picks:
            return None
        # The majority is the largest opening bloc; its first member speaks for it.
        blocs = group_decisions([o.get("decision") for o in round1.outputs])
        majority_idx = max(blocs, key=len)[0]
        outlier_idx = report.outlier_index if report.outlier_index is not None else majority_idx
        majority_txt = texts[majority_idx]
        outlier_txt = texts[outlier_idx]

        # When all outputs collapse to the same text the "outlier" is just the
        # majority in disguise. Swap to a template that asks the picks to
        # invent an outside dissenter instead of restating the majority.
        use_no_dissent = (
            majority_txt.strip() == outlier_txt.strip()
            or report.agreement_ratio >= 0.98
        )

        async def steelman(i: int) -> Dict:
            if use_no_dissent:
                prompt = STEELMAN_NO_DISSENT_TEMPLATE.format(
                    majority=majority_txt,
                    question=question,
                )
            else:
                prompt = STEELMAN_TEMPLATE.format(
                    majority=majority_txt,
                    outlier=outlier_txt,
                    question=question,
                )
            return await self._ask(agents[i], prompt, temperature=min(1.0, temperature + 0.1))

        outputs = await asyncio.gather(*[steelman(i) for i in picks])
        for o in outputs:
            o["response"] = _enforce_word_limit(o.get("response", ""), 200)
        return RoundResult(name="steelman", outputs=outputs)

    async def run(
        self,
        agents: List[AgentSpec],
        question: str,
        temperature: float = 0.7,
    ) -> DeliberationResult:
        if len(agents) < 2:
            raise ValueError("deliberation needs at least 2 agents")

        restate: Optional[RestateGateResult] = None
        if self.config.restate_gate_enabled:
            self.emit({"type": "round", "name": "restate", "title": "Restating the question"})
            restate = await self.run_restate_gate(agents, question, temperature)

        self.emit({"type": "round", "name": "round1", "title": "Opening statements"})
        round1 = await self.run_round1(agents, question, temperature)

        dissent_report: Optional[ConsensusReport] = None
        steelman: Optional[RoundResult] = None
        if self.config.dissent_quota_enabled:
            spoke = [o for o in round1.outputs if o.get("success")]
            if len(spoke) >= 2:
                dissent_report = self._opening_consensus(spoke)
                if dissent_report.premature:
                    self.emit({"type": "round", "name": "steelman", "title": "Arguing the other side"})
                    seats = {_key(a): a for a in agents}
                    steelman = await self.run_dissent_pass(
                        [seats[o["agent"]] for o in spoke], question,
                        RoundResult(name="round1", outputs=spoke), dissent_report, temperature,
                    )

        self.emit({"type": "round", "name": "round2", "title": "Cross-examination"})
        round2 = await self.run_round2(agents, question, round1, temperature, steelman)

        self.emit({"type": "round", "name": "round3", "title": "Closing vote"})
        round3 = await self.run_round3(
            agents, question, round2, temperature=max(0.3, temperature - 0.2), round1=round1,
        )

        # Round-2 engagement compliance summary (3.3.1).
        engagement_compliance = None
        if self.config.engagement_required:
            engaged_map = _check_engagement(
                round2.outputs, agents, self.config.engagement_min_peers
            )
            compliant, total = _count_engagement(
                engaged_map, min(self.config.engagement_min_peers, len(agents) - 1)
            )
            re_prompted = sum(
                1 for o in round2.outputs if o.get("engagement", {}).get("re_prompted")
            )
            engagement_compliance = {
                "compliant": compliant,
                "total": total,
                "re_prompted": re_prompted,
                "min_peers": self.config.engagement_min_peers,
            }

        return DeliberationResult(
            agents=list(agents),
            restate=restate,
            rounds=[round1, round2, round3],
            dissent_report=dissent_report,
            steelman=steelman,
            final_positions=round3.outputs,
            metadata={
                "round1_word_limit": self.config.round1_word_limit,
                "round2_word_limit": self.config.round2_word_limit,
                "round3_word_limit": self.config.round3_word_limit,
                "consensus_threshold": self.config.consensus_threshold,
                "evidence_grounded": bool(self._evidence),
                "engagement_compliance": engagement_compliance,
            },
        )
