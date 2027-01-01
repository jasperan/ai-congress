"""Tests for the Muse-Glimmer preset (local OpenAI-compatible server)."""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from src.ai_congress.core.model_registry import ModelRegistry
from src.ai_congress.core.openai_client import OpenAIClient
from src.ai_congress.core.swarm_orchestrator import SwarmOrchestrator
from src.ai_congress.core.voting_engine import VotingEngine
from src.ai_congress.utils.config_loader import (
    MuseConfig,
    OllamaConfig,
    PiBackendConfig,
    load_config,
)
from tests.test_swarm_orchestrator import ScriptedClient


def _reply(content="42", reasoning="thinking", finish_reason="stop"):
    message = SimpleNamespace(content=content, reasoning_content=reasoning)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=20)
    return SimpleNamespace(choices=[choice], usage=usage)


def _muse_client(monkeypatch, create):
    client = OpenAIClient(
        base_url="http://127.0.0.1:8020/v1",
        model="muse-glimmer",
        timeout=600,
        max_tokens=4096,
        reasoning_effort="low",
        send_temperature=False,
        min_max_tokens=4096,
    )
    monkeypatch.setattr(client.client.chat.completions, "create", create)
    return client


class TestMuseConfig:
    def test_muse_defaults(self, monkeypatch):
        monkeypatch.delenv("MUSE_BASE_URL", raising=False)
        monkeypatch.delenv("MUSE_MODEL", raising=False)
        c = load_config()
        assert c.muse.base_url == "http://127.0.0.1:8020/v1"
        assert c.muse.model == "muse-glimmer"
        assert c.muse.timeout == 600
        assert c.muse.max_tokens == 4096
        assert c.muse.reasoning_effort == "low"

    def test_muse_config_applied_from_env(self, monkeypatch):
        monkeypatch.setenv("MUSE_BASE_URL", "http://127.0.0.1:9000/v1")
        monkeypatch.setenv("MUSE_MODEL", "muse-glimmer-full")
        c = load_config()
        assert c.muse.base_url == "http://127.0.0.1:9000/v1"
        assert c.muse.model == "muse-glimmer-full"


class TestMuseClientRouting:
    def _swarm(self, **kwargs):
        registry = ModelRegistry(OllamaConfig())
        registry.models_cache = {"qwen3.5:4b": {"name": "qwen3.5:4b", "size": 1}}
        return SwarmOrchestrator(
            registry, VotingEngine(), OllamaConfig(),
            muse_config=MuseConfig(),
            **kwargs,
        )

    def test_muse_client_uses_the_preset_settings(self):
        swarm = self._swarm()
        client = swarm.muse_client
        assert client is not None
        assert client.base_url == "http://127.0.0.1:8020/v1"
        assert client.model == "muse-glimmer"
        assert client.timeout == 600
        assert client.max_tokens == 4096
        assert client.min_max_tokens == 4096
        assert client.reasoning_effort == "low"
        assert client.send_temperature is False

    def test_muse_backend_selected_per_run(self):
        swarm = self._swarm()
        assert swarm.using("muse").inference_backend == "muse"
        assert swarm.using("ollama").inference_backend == "ollama"

    def test_unknown_backend_error_names_muse(self):
        with pytest.raises(ValueError, match="muse"):
            self._swarm().using("nonsense")

    def test_vote_mixes_muse_with_an_ollama_member(self, monkeypatch):
        swarm = self._swarm()
        answers = {"muse-glimmer": "42.\nVOTE: 42", "qwen3.5:4b": "Forty-two.\nVOTE: 42"}
        swarm.ollama_client = ScriptedClient(lambda model, _p: answers[model])
        swarm.muse_client = ScriptedClient(lambda model, _p: answers[model])
        swarm.muse_client.model = "muse-glimmer"

        result = asyncio.run(swarm.multi_model_swarm(["muse-glimmer", "qwen3.5:4b"], "13+29?"))

        backends = {r["model"]: r["backend"] for r in result["responses"]}
        assert backends == {"muse-glimmer": "muse", "qwen3.5:4b": "ollama"}
        assert result["outcome"] == "unanimous"
        assert [m for m, _ in swarm.muse_client.calls] == ["muse-glimmer"]
        assert [m for m, _ in swarm.ollama_client.calls] == ["qwen3.5:4b"]

    def test_muse_backend_sends_every_seat_to_muse(self, monkeypatch):
        swarm = self._swarm(inference_backend="muse")
        swarm.ollama_client = ScriptedClient(lambda model, _p: "ollama answer")
        swarm.muse_client = ScriptedClient(lambda model, _p: "muse answer.\nVOTE: yes")
        swarm.muse_client.model = "muse-glimmer"
        result = asyncio.run(swarm.query_model("any-label", "hi"))
        assert result["backend"] == "muse"
        assert result["response"].startswith("muse answer")
        assert swarm.ollama_client.calls == []


class TestMuseRequests:
    def test_request_uses_effort_and_no_sampling(self, monkeypatch):
        calls = []

        async def create(**kwargs):
            calls.append(kwargs)
            return _reply(content="42", reasoning="13+29=42")

        client = _muse_client(monkeypatch, create)
        result = asyncio.run(client.chat(
            "muse-glimmer",
            [{"role": "user", "content": "What is 13+29?"}],
            options={"temperature": 0.2, "num_predict": 256},
        ))
        assert result["message"]["content"] == "42"
        assert result["message"]["reasoning"] == "13+29=42"
        sent = calls[0]
        assert sent["model"] == "muse-glimmer"
        assert sent["reasoning_effort"] == "low"
        assert sent["max_tokens"] == 4096  # floored: thinking counts against it
        assert "temperature" not in sent

    def test_length_without_content_is_a_clear_error(self, monkeypatch):
        async def create(**_kwargs):
            return _reply(content=None, reasoning="thinking forever", finish_reason="length")

        client = _muse_client(monkeypatch, create)
        result = asyncio.run(client.chat("muse-glimmer", [{"role": "user", "content": "q"}]))
        assert result["message"]["content"] == ""
        assert "finish_reason=length" in result["error"]
        assert "4096" in result["error"] and "reasoning_effort" in result["error"]

    def test_stream_uses_effort_and_no_sampling(self, monkeypatch):
        calls = []

        async def chunks():
            for text in ("41", " + 1 = 42"):
                yield SimpleNamespace(
                    choices=[SimpleNamespace(
                        delta=SimpleNamespace(content=text, reasoning_content=None),
                        finish_reason=None,
                    )],
                    usage=None,
                )
            yield SimpleNamespace(
                choices=[SimpleNamespace(
                    delta=SimpleNamespace(content=None, reasoning_content=None),
                    finish_reason="stop",
                )],
                usage=None,
            )

        async def create(**kwargs):
            calls.append(kwargs)
            return chunks()

        client = _muse_client(monkeypatch, create)

        async def consume():
            stream = await client.chat(
                "muse-glimmer", [{"role": "user", "content": "q"}],
                options={"temperature": 0.9}, stream=True,
            )
            return "".join([c["message"]["content"] async for c in stream])

        assert asyncio.run(consume()) == "41 + 1 = 42"
        sent = calls[0]
        assert sent["reasoning_effort"] == "low"
        assert sent["max_tokens"] == 4096
        assert "temperature" not in sent

    def test_stream_length_without_content_raises(self, monkeypatch):
        async def chunks():
            yield SimpleNamespace(
                choices=[SimpleNamespace(
                    delta=SimpleNamespace(content=None, reasoning_content="still thinking"),
                    finish_reason=None,
                )],
                usage=None,
            )
            yield SimpleNamespace(
                choices=[SimpleNamespace(
                    delta=SimpleNamespace(content=None, reasoning_content=None),
                    finish_reason="length",
                )],
                usage=None,
            )

        async def create(**_kwargs):
            return chunks()

        client = _muse_client(monkeypatch, create)

        async def consume():
            stream = await client.chat(
                "muse-glimmer", [{"role": "user", "content": "q"}], stream=True,
            )
            async for _chunk in stream:
                pass

        with pytest.raises(RuntimeError, match="finish_reason=length"):
            asyncio.run(consume())


class TestMuseInTheApp:
    def test_models_list_offers_muse_and_pull_refuses_it(self, monkeypatch):
        from src.ai_congress.api import main as api
        from src.ai_congress.api import state
        from src.ai_congress.api.routes import models as models_routes

        async def no_ollama():
            return []

        monkeypatch.setattr(state.model_registry, "list_available_models", no_ollama)
        monkeypatch.setattr(models_routes, "_models_cache", None)
        client = TestClient(api.app)

        listed = client.get("/api/models").json()
        muse = [m for m in listed if m["name"] == "muse-glimmer"]
        assert muse and muse[0]["backend"] == "muse"

        pulled = client.post("/api/models/pull/muse-glimmer")
        assert pulled.status_code == 400
        assert "not Ollama" in pulled.json()["detail"]

    def test_cli_mixes_muse_with_an_ollama_model(self, monkeypatch):
        from ai_congress.cli import main as cli

        async def installed(self):
            self.registry.models_cache = {"qwen3.5:4b": {"name": "qwen3.5:4b", "size": 1}}
            return ["qwen3.5:4b"]

        build = cli.Bench.__init__

        def scripted(self):
            build(self)
            self.swarm.ollama_client = ScriptedClient(lambda model, _p: "42.\nVOTE: 42")
            self.swarm.muse_client = ScriptedClient(lambda model, _p: "42.\nVOTE: 42")
            self.swarm.muse_client.model = "muse-glimmer"

        monkeypatch.setattr(cli.Bench, "__init__", scripted)
        monkeypatch.setattr(cli.Bench, "installed", installed)
        runner = CliRunner()

        done = runner.invoke(cli.app, ["ask", "13+29?", "-m", "muse-glimmer", "-m", "qwen3.5:4b", "--json"])
        assert done.exit_code == 0, done.output
        assert '"division": "2-0"' in done.stdout

        solo = runner.invoke(cli.app, ["ask", "13+29?", "-b", "muse", "--json"])
        assert solo.exit_code == 0, solo.output
        assert '"models_used": [\n    "muse-glimmer"\n  ]' in solo.stdout

    def test_openai_and_pi_clients_keep_temperature(self, monkeypatch):
        swarm = SwarmOrchestrator(
            ModelRegistry(OllamaConfig()), VotingEngine(), OllamaConfig(),
            pi_config=PiBackendConfig(api_key="sk-test"),
        )
        assert swarm.pi_client.send_temperature is True
        assert swarm.pi_client.reasoning_effort is None
        assert swarm.pi_client.min_max_tokens == 0
