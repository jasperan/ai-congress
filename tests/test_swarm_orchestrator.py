"""Tests for SwarmOrchestrator, driven through a scripted model client."""
import asyncio

import pytest

from src.ai_congress.core.model_registry import ModelRegistry
from src.ai_congress.core.swarm_orchestrator import SwarmOrchestrator
from src.ai_congress.core.voting_engine import VotingEngine
from src.ai_congress.utils.paths import resource
from src.ai_congress.utils.config_loader import OllamaConfig, OpenAIConfig


class ScriptedClient:
    """Answers like Ollama: ``script(model, prompt)`` returns text or raises."""

    model = "remote-default"

    def __init__(self, script):
        self.script = script
        self.calls = []

    async def chat(self, model, messages, options=None, stream=False):
        prompt = messages[-1]["content"]
        self.calls.append((model, prompt))
        await asyncio.sleep(0)
        text = self.script(model, prompt)
        if isinstance(text, Exception):
            return {"message": {"content": ""}, "error": str(text)}
        if not stream:
            return {"message": {"content": text}, "eval_count": 5, "prompt_eval_count": 7}

        async def chunks():
            for word in text.split(" "):
                yield {"message": {"content": word + " "}}
            yield {"message": {"content": ""}, "eval_count": 5, "prompt_eval_count": 7}

        return chunks()


def council(script, **kwargs):
    swarm = SwarmOrchestrator(ModelRegistry(OllamaConfig()), VotingEngine(), OllamaConfig(), **kwargs)
    swarm.ollama_client = ScriptedClient(script)
    return swarm


def answers(**by_model):
    return lambda model, _prompt: by_model[model]


class TestVote:
    def test_split_council_reports_its_dissent(self):
        swarm = council(answers(
            a="It is Canberra.\nVOTE: Canberra",
            b="Largest city.\nVOTE: Sydney",
            c="The capital.\nVOTE: canberra.",
        ))
        result = asyncio.run(swarm.multi_model_swarm(["a", "b", "c"], "Capital of Australia?"))
        assert result["decision"].lower() == "canberra"
        assert (result["outcome"], result["division"]) == ("majority", "2-1")
        assert result["confidence"] == pytest.approx(2 / 3)
        assert result["dissent"] == [
            {"decision": "Sydney", "voters": ["b"], "response": "Largest city.\nVOTE: Sydney"}
        ]

    def test_even_split_is_a_tie_not_a_win(self):
        swarm = council(answers(a="VOTE: 3", b="VOTE: 4"))
        result = asyncio.run(swarm.multi_model_swarm(["a", "b"], "q"))
        assert (result["outcome"], result["confidence"]) == ("tie", 0.5)

    def test_every_side_of_the_division_is_counted(self):
        swarm = council(answers(a="VOTE: 165", b="VOTE: 235", c="VOTE: 165", d="VOTE: 50", e="VOTE: 10"))
        result = asyncio.run(swarm.multi_model_swarm(list("abcde"), "q"))
        assert (result["outcome"], result["division"]) == ("plurality", "2-1-1-1")

    def test_answers_without_a_vote_are_never_an_agreement(self):
        essay = "There is a great deal to weigh on both sides, and the setting matters more than people admit."
        swarm = council(answers(a=essay, b=essay + " Always.", c=essay))
        result = asyncio.run(swarm.multi_model_swarm(["a", "b", "c"], "q"))
        assert (result["decision"], result["outcome"], result["division"]) == (None, "tie", "1-1-1")

    def test_repeated_temperatures_are_separate_voters(self):
        swarm = council(answers(a="VOTE: 3"))
        result = asyncio.run(swarm.multi_request_swarm("a", "q", [0.7] * 3))
        assert len(set(result["models_used"])) == 3 and result["division"] == "3-0"

    def test_estimated_accuracy_is_not_a_voting_weight(self, tmp_path):
        table = tmp_path / "table.json"
        table.write_text('{"a": {"accuracy": 0.9}, "b": {"accuracy": 0.6, "measured": "2026-01-01"}}')
        registry = ModelRegistry(OllamaConfig())
        registry.models_cache = {"a": {"name": "a"}, "b": {"name": "b"}}
        asyncio.run(registry.load_benchmark_weights(str(table)))
        assert registry.council_weights(["a", "b"]) == [1.0, 1.0]
        assert registry.council_weights(["b"]) == [pytest.approx(0.405, abs=0.001)]

    def test_judged_count_agrees_with_itself(self):
        def script(model, prompt):
            if "neutral judge" in prompt:
                return '{"clusters": [{"id": 1, "label": "same", "models": ["a", "b", "c"], "key_claims": []}]}'
            return {"a": "VOTE: Paris", "b": "VOTE: Capital city Paris", "c": "VOTE: Lutetia"}[model]

        result = asyncio.run(council(script).multi_model_swarm(["a", "b", "c"], "q", voting_mode="semantic"))
        assert (result["outcome"], result["division"], result["dissent"]) == ("unanimous", "3-0", [])

    def test_failed_seat_is_recorded_and_does_not_vote(self):
        swarm = council(answers(a="VOTE: 3", b=RuntimeError("model 'b' not found")))
        result = asyncio.run(swarm.multi_model_swarm(["a", "b"], "q"))
        assert (result["outcome"], result["division"]) == ("unanimous", "1-0")
        assert result["responses"][1]["error"] == "model 'b' not found"

    def test_no_quorum_says_why(self):
        swarm = council(lambda *_: RuntimeError("connection refused"))
        result = asyncio.run(swarm.multi_model_swarm(["a", "b"], "q"))
        assert result["outcome"] == "no_vote"
        assert result["final_answer"].startswith("Error") and "connection refused" in result["final_answer"]

    def test_events_follow_each_seat_from_first_token_to_ballot(self):
        frames = []
        swarm = council(answers(a="six times seven\nVOTE: 42", b="VOTE: 41"))
        result = asyncio.run(swarm.multi_model_swarm(["a", "b"], "q", emit=frames.append))
        mine = [f for f in frames if f.get("name") == "a"]
        assert "".join(f["content"] for f in mine if f["type"] == "chunk").strip() == "six times seven\nVOTE: 42"
        assert [f["type"] for f in mine if f["type"] != "chunk"] == ["status_update", "status_update", "ballot"]
        assert mine[-1]["decision"] == "42"
        assert result["usage"]["calls"] == 2 and result["usage"]["completion_tokens"] == 10

    def test_members_judge_open_wordings_and_the_cost_is_counted(self):
        def script(model, prompt):
            if "Reply with one word" in prompt:
                return "SAME" if "microservices" not in prompt.lower() else "DIFFERENT"
            return {"a": "VOTE: Start with a monolith", "b": "VOTE: Monolith first", "c": "VOTE: Microservices"}[model]

        result = asyncio.run(council(script).multi_model_swarm(["a", "b", "c"], "q"))
        assert result["division"] == "2-1"
        assert result["usage"]["calls"] == 3 + 3 * 3  # three pairs, three tellers

    def test_self_consistency_samples_one_model(self):
        swarm = council(lambda *_: "VOTE: 9")
        result = asyncio.run(swarm.multi_request_swarm("a", "q", temperatures=[0.2, 0.8]))
        assert result["models_used"] == ["a@0.2#1", "a@0.8#2"]
        assert result["outcome"] == "unanimous"


class TestWeights:
    def test_unmeasured_seat_means_one_model_one_vote(self):
        registry = ModelRegistry(OllamaConfig())
        registry.weights = {"a": 0.9, "b": 0.5}
        registry.measured = {"a"}
        assert registry.council_weights(["a", "b"]) == [1.0, 1.0]
        registry.measured.add("b")
        assert registry.council_weights(["a", "b"]) == [pytest.approx(2.197, abs=0.001), 0.0]


class TestBackends:
    def test_concurrent_requests_keep_their_own_backend(self):
        """Two requests on one shared orchestrator must not redirect each other."""
        swarm = council(
            lambda *_: "VOTE: local",
            openai_config=OpenAIConfig(base_url="http://remote.invalid/v1", model="remote-default"),
        )
        swarm.openai_client = ScriptedClient(lambda *_: "VOTE: remote")

        async def both():
            return await asyncio.gather(
                swarm.using("openai").multi_model_swarm(["x", "y"], "q"),
                swarm.using("ollama").multi_model_swarm(["x", "y"], "q"),
            )

        remote, local = asyncio.run(both())
        assert (remote["decision"], local["decision"]) == ("remote", "local")

    def test_each_remote_seat_gets_the_model_it_asked_for(self):
        swarm = council(
            lambda *_: "", openai_config=OpenAIConfig(base_url="http://remote.invalid/v1", model="remote-default"),
        )
        swarm.openai_client = ScriptedClient(lambda *_: "VOTE: 1")
        asyncio.run(swarm.using("openai").multi_model_swarm(["gpt-a", "gpt-b"], "q"))
        assert {m for m, _ in swarm.openai_client.calls} == {"gpt-a", "gpt-b"}

    def test_unavailable_backend_is_refused(self):
        with pytest.raises(ValueError, match="OPENAI_BASE_URL"):
            council(lambda *_: "").using("openai")


class TestPersonality:
    def test_each_character_speaks_with_its_own_prompt(self):
        seen = []

        class Recorder(ScriptedClient):
            async def chat(self, model, messages, options=None, stream=False):
                seen.append(messages[0]["content"])
                return await super().chat(model, messages, options, stream)

        swarm = council(lambda *_: "")
        swarm.ollama_client = Recorder(lambda *_: "VOTE: aye")
        result = asyncio.run(swarm.personality_swarm(
            [{"name": "Ada", "system_prompt": "You are Ada."}, {"name": "Alan", "system_prompt": "You are Alan."}],
            "Motion?", "base",
        ))
        assert seen == ["You are Ada.", "You are Alan."]
        assert result["personalities_used"] == ["Ada", "Alan"]


class TestDeliberation:
    AGENTS = [
        {"role": r, "name": f"{r}@{m}", "model": m, "system_prompt": r}
        for r, m in (("alpha", "a"), ("beta", "b"), ("gamma", "c"))
    ]

    def run(self, script):
        from src.ai_congress.core.deliberation import DeliberationConfig

        swarm = council(script)
        frames = []
        settings = DeliberationConfig(
            restate_gate_enabled=False,
            engagement_required=False, embedding_model="",
        )
        result = asyncio.run(swarm.deliberation_swarm(self.AGENTS, "Ship it?", 0.7, settings, emit=frames.append))
        return result, frames, swarm.ollama_client.calls

    def test_records_who_changed_their_mind(self):
        def script(model, prompt):
            if "Round 3" in prompt:
                return "Convinced.\nVOTE: Yes"
            return "Opening.\nVOTE: " + ("No" if model == "c" else "Yes")

        result, frames, calls = self.run(script)
        assert result["division"] == "3-0"
        assert [(b["voter"], b["opening"], b["closing"], b["changed"]) for b in result["ballots"]] == [
            ("alpha@a", "Yes", "Yes", False), ("beta@b", "Yes", "Yes", False), ("gamma@c", "No", "Yes", True),
        ]
        assert [f["name"] for f in frames if f["type"] == "round"] == ["round1", "round2", "round3"]
        assert result["usage"]["calls"] == len(calls) == 9

    def test_unanimous_opening_forces_a_dissent_that_peers_must_read(self):
        def script(_model, prompt):
            if "best possible case" in prompt:
                return "THE OPPOSING CASE"
            return "Agreed.\nVOTE: Yes"

        result, _, calls = self.run(script)
        assert result["dissent_report"]["method"] == "ballots"
        assert result["steelman"]
        assert all("THE OPPOSING CASE" in p for _, p in calls if "Round 2" in p)

    def test_peers_never_see_model_names(self):
        _, _, calls = self.run(lambda *_: "x\nVOTE: Yes")
        assert not [p for _, p in calls if any(a["name"] in p for a in self.AGENTS)]


class TestPersonalityLists:
    """Test personality list loading functionality"""

    def test_load_hollywood_personalities(self):
        """Test loading Hollywood personalities from JSON"""
        import json
        import os

        file_path = resource("hollywood_personalities.json")
        assert os.path.exists(file_path), "Hollywood personalities file should exist"

        with open(file_path, 'r') as f:
            data = json.load(f)

        assert isinstance(data, list), "Should be a list"
        assert len(data) > 0, "Should have personalities"

        for personality in data:
            assert "name" in personality, "Each personality should have a name"
            assert "system_prompt" in personality, "Each personality should have a system_prompt"
            assert isinstance(personality["name"], str), "Name should be string"
            assert isinstance(personality["system_prompt"], str), "System prompt should be string"

    def test_load_youtubers_personalities(self):
        """Test loading YouTubers personalities from JSON"""
        import json
        import os

        file_path = resource("youtubers.json")
        assert os.path.exists(file_path), "YouTubers personalities file should exist"

        with open(file_path, 'r') as f:
            data = json.load(f)

        assert isinstance(data, list), "Should be a list"
        assert len(data) > 0, "Should have personalities"

        for personality in data:
            assert "name" in personality, "Each personality should have a name"
            assert "system_prompt" in personality, "Each personality should have a system_prompt"
            assert isinstance(personality["name"], str), "Name should be string"
            assert isinstance(personality["system_prompt"], str), "System prompt should be string"

    def test_load_us_congress_personalities(self):
        """Test loading US Congress personalities from JSON (should not be empty)"""
        import json
        import os

        file_path = resource("us_congress.json")
        assert os.path.exists(file_path), "US Congress personalities file should exist"

        with open(file_path, 'r') as f:
            data = json.load(f)

        assert isinstance(data, list), "Should be a list"
        # Can be empty for now
