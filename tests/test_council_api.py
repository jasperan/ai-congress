"""The chat API end to end, with scripted models in place of Ollama."""
import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from src.ai_congress.api import council as council_api
from src.ai_congress.api import main as api
from src.ai_congress.api import state
from tests.test_swarm_orchestrator import ScriptedClient


def by_model(model, _prompt):
    return {"a": "Cheaper.\nVOTE: Yes", "b": "Faster.\nVOTE: yes", "c": "Riskier.\nVOTE: No"}[model]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(state.swarm, "ollama_client", ScriptedClient(by_model))
    return TestClient(api.app)


def ask(client, **request):
    frames = []
    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json(request)
        while not frames or frames[-1]["type"] not in ("end", "error"):
            frames.append(ws.receive_json())
    return frames


def test_vote_streams_every_member_then_the_count(client):
    frames = ask(client, prompt="Ship it?", models=["a", "b", "c"])
    kinds = [f["type"] for f in frames]
    assert kinds[0] == "start" and kinds[-2:] == ["final_answer", "end"]
    assert kinds.index("chunk") < kinds.index("ballot") < kinds.index("model_response")
    assert {f["name"]: f["decision"] for f in frames if f["type"] == "ballot"} == {"a": "Yes", "b": "Yes", "c": "No"}
    final = frames[-2]
    assert (final["outcome"], final["division"]) == ("majority", "2-1")
    assert [d["voters"] for d in final["dissent"]] == [["c"]]


@pytest.mark.parametrize("request_", [
    {"mode": "hybrid", "models": ["a", "c"], "temperatures": [0.2, 0.8]},
    {"mode": "multi_request", "models": ["a"], "temperatures": [0.2, 0.8]},
    {"mode": "deliberation", "models": ["a", "b", "c"]},
    {"mode": "personality", "models": ["a"], "personalities": [
        {"name": "Ada", "system_prompt": "Terse."}, {"name": "Bo", "system_prompt": "Kind."}]},
])
def test_every_mode_works_over_the_socket(client, request_):
    frames = ask(client, prompt="Ship it?", **request_)
    assert frames[-1]["type"] == "end", frames[-1]
    assert frames[-2]["decision"] == ("Yes" if frames[-2]["outcome"] != "tie" else None)


def test_finished_session_is_on_the_record(client):
    session = ask(client, prompt="Is it recorded?", models=["a", "b", "c"])[-2]["session_id"]
    listed = {r["session_id"]: r for r in client.get("/api/replays").json()["replays"]}
    assert (listed[session]["query"], listed[session]["division"]) == ("Is it recorded?", "2-1")
    assert client.get(f"/api/replays/{session}").status_code == 200


def test_web_results_reach_the_models(client, monkeypatch):
    class Search:
        async def search(self, _q):
            return [{"title": "T", "url": "http://t", "snippet": "S"}]

        def format_results_for_context(self, _results):
            return "FOUND ON THE WEB"

    monkeypatch.setattr(council_api, "web_search_engine", Search())
    ask(client, prompt="q", models=["a", "b"], search_web=True)
    assert all("FOUND ON THE WEB" in prompt for _m, prompt in state.swarm.ollama_client.calls)


def test_closing_the_socket_stops_a_silent_model(client, monkeypatch):
    stopped = []

    class Loading(ScriptedClient):
        async def chat(self, *args, **kwargs):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                stopped.append(True)
                raise

    monkeypatch.setattr(state.swarm, "ollama_client", Loading(by_model))
    started = time.monotonic()
    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json({"prompt": "q", "models": ["a", "b"]})
        while ws.receive_json()["type"] != "status_update":
            pass
    assert stopped and time.monotonic() - started < 10


def test_refused_request_leaves_the_socket_usable(client):
    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json({"prompt": "q", "mode": "nonsense", "models": ["a"]})
        while (frame := ws.receive_json())["type"] != "error":
            pass
        assert "nonsense" in frame["message"]
        ws.send_json({"prompt": "q", "models": ["a", "b"]})
        while (frame := ws.receive_json())["type"] != "end":
            assert frame["type"] != "error"


def test_default_council_seats_one_model_per_family(monkeypatch):
    sizes = {"llama3.2:3b": 2.0, "llama3.1:8b": 4.9, "qwen2.5:3b": 1.9, "nomic-embed-text:latest": 0.3, "llama3.3:70b": 42}
    registry = state.model_registry
    monkeypatch.setattr(registry, "models_cache", {n: {"name": n, "size": int(gb * 1e9)} for n, gb in sizes.items()})
    assert registry.suggest_council() == ["llama3.1:8b", "qwen2.5:3b"]


class TestCli:
    @pytest.fixture
    def run(self, monkeypatch):
        from ai_congress.cli import main as cli

        async def installed(self):
            self.registry.models_cache = {m: {"name": m, "size": 1} for m in "abc"}
            return list("abc")

        build = cli.Bench.__init__

        def scripted(self):
            build(self)
            self.swarm.ollama_client = ScriptedClient(by_model)

        monkeypatch.setattr(cli.Bench, "__init__", scripted)
        monkeypatch.setattr(cli.Bench, "installed", installed)
        return lambda *args: CliRunner().invoke(cli.app, list(args))

    def test_json_is_the_whole_output(self, run):
        done = run("ask", "Ship it?", "-m", "a", "-m", "b", "-m", "c", "--json")
        assert done.exit_code == 0, done.output
        assert json.loads(done.stdout)["division"] == "2-1"

    def test_dissent_is_printed(self, run):
        done = run("ask", "Ship it?", "-m", "a", "-m", "b", "-m", "c")
        assert "carried 2-1" in done.stdout and "Riskier." in done.stdout

    def test_missing_model_names_the_fix(self, run):
        done = run("ask", "q", "-m", "a", "-m", "zzz")
        assert done.exit_code == 1 and "ollama pull zzz" in done.output

    def test_remote_runs_have_a_budget(self, monkeypatch):
        from ai_congress.cli.main import Bench

        monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        client = Bench().swarm.using("openai").openai_client
        assert client.spend_governor.max_per_run == 60 and client.run_id
