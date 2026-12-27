"""
Auto-classify tests: anything not explicitly marked ``integration`` is
considered a ``unit`` test. The suite degrades gracefully without Oracle
or Ollama, so unmarked tests are safe to run in hermetic CI; an autouse
guard fails an unmarked test that reaches the Oracle or Ollama port.

Also hosts the hermetic mock-Ollama client (4.6.3): a fake async client
that returns canned responses for success / timeout / error shapes so
integration-adjacent code can be exercised without Ollama running.
"""
import asyncio
import os
import socket
import tempfile

# Before anything imports the package: sessions and learned state of a test run
# go to a scratch directory, never to the developer's own data.
os.environ["AI_CONGRESS_DATA"] = tempfile.mkdtemp(prefix="ai-congress-tests-")

import pytest

# Default ports of the live services the suite must not reach from unmarked tests.
LIVE_SERVICE_PORTS = {1521: "Oracle", 11434: "Ollama"}

# Tests that still try the default Ollama port and tolerate it being down. Mock their client or
# mark them @pytest.mark.integration, then drop them from this set; never add to it.
LEGACY_LIVE_CONNECTIONS = {
    "tests/test_battle_hardening.py::TestAPIInputValidation::test_chat_empty_prompt",
    "tests/test_battle_hardening.py::TestAPIInputValidation::test_chat_extremely_long_prompt",
    "tests/test_battle_hardening.py::TestAPIInputValidation::test_get_models",
    "tests/test_phase4_deliberation.py::TestDeliberationAPI::test_deliberation_unknown_triad",
}


class MockOllamaClient:
    """Fake async Ollama client with scriptable behavior (4.6.3).

    ``responses`` maps either a prompt substring (``contains``) or the
    special key ``__default__`` to a canned response dict. For timeout
    simulation, a response value of ``MockOllamaClient.TIMEOUT`` raises
    ``asyncio.TimeoutError``. For failures raise the given exception.
    """

    TIMEOUT = object()

    def __init__(self, responses=None, default_response=None):
        self.responses = dict(responses or {})
        self.default_response = default_response or {"response": "mock answer", "model": "mock"}
        self.calls = []
        self.failures = []
        self.delay = 0.0

    async def generate(self, model=None, prompt=None, options=None, stream=False, temperature=None):
        self.calls.append({"model": model, "prompt": prompt, "options": options or {}, "temperature": temperature})
        if self.delay:
            await asyncio.sleep(self.delay)
        for needle, canned in self.responses.items():
            if needle == "__default__":
                continue
            if needle in (prompt or ""):
                if canned is MockOllamaClient.TIMEOUT:
                    raise asyncio.TimeoutError(f"mock timeout for {model}")
                if isinstance(canned, Exception):
                    raise canned
                if callable(canned):
                    return canned(model=model, prompt=prompt)
                return dict(canned)
        default = self.responses.get("__default__", self.default_response)
        if default is MockOllamaClient.TIMEOUT:
            raise asyncio.TimeoutError(f"mock timeout for {model}")
        if isinstance(default, Exception):
            raise default
        if callable(default):
            return default(model=model, prompt=prompt)
        return dict(default)

    async def list_models(self):
        return [{"name": "mock-model", "size": 1024**3, "modified_at": "2026-01-01T00:00:00"}]

    async def list(self):
        return await self.list_models()

    async def get_model_info(self, model_name):
        return {"name": model_name, "size": 1024**3}

    def fail_next(self, error_message="mock failure"):
        """Make the next call raise an exception (simulates Ollama down)."""
        self.failures.append(Exception(error_message))

    async def generate_wrapper(self, *args, **kwargs):
        if self.failures:
            raise self.failures.pop(0)
        return await self.generate(*args, **kwargs)


@pytest.fixture
def mock_ollama_client():
    """Hermetic async Ollama client for unit tests (4.6.3)."""
    return MockOllamaClient()


@pytest.fixture(autouse=True)
def _unmarked_tests_stay_off_live_services(request, monkeypatch):
    """Unmarked tests are hermetic: reaching the Oracle or Ollama port fails the test.

    The connection is refused as if the service were down, and the test errors at teardown, so a
    client that swallows the failure cannot hide it. Tests that need the live service must be
    marked ``@pytest.mark.integration``.
    """
    if "integration" in request.keywords or request.node.nodeid in LEGACY_LIVE_CONNECTIONS:
        yield
        return
    attempts = []
    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        port = address[1] if isinstance(address, tuple) and len(address) > 1 else None
        if port in LIVE_SERVICE_PORTS:
            attempts.append(f"{LIVE_SERVICE_PORTS[port]} at {address[0]}:{port}")
            raise ConnectionRefusedError(f"unmarked test refused a connection to {attempts[-1]}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    yield
    assert not attempts, (
        "unmarked test reached a live service (" + "; ".join(attempts) + "); "
        "mock the client or mark the test @pytest.mark.integration"
    )


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "integration" not in item.keywords:
            item.add_marker(pytest.mark.unit)
