"""A budget for calls that cost money."""
from collections import defaultdict
from typing import Dict, Optional


class SpendGovernor:
    """Caps calls to metered (cloud) backends per run and per session.

    Backends are metered when they need an API key (pi/opencode-go, OpenAI).
    Local Ollama is free and excluded. Guards live in the orchestration
    routes: before spending a cloud call, ``try_acquire`` must return True.
    """

    def __init__(self, max_per_run: int = 12, max_per_session: int = 100):
        self.max_per_run = max_per_run
        self.max_per_session = max_per_session
        self.session_used = 0
        self._run_used: Dict[str, int] = defaultdict(int)

    def _reset_if_windows_elapsed(self):
        pass  # session counters are process-scoped; runs are keyed by id

    def begin_run(self, run_id: str) -> None:
        self._run_used[run_id] = 0

    def try_acquire(self, run_id: Optional[str], backend: str) -> bool:
        """Return True if a cloud call for this run is within budget."""
        if backend not in ("pi", "openai", "cloud"):
            return True  # local Ollama is free
        if self.session_used >= self.max_per_session:
            return False
        used = self._run_used.get(run_id or "", 0)
        if used >= self.max_per_run:
            return False
        self._run_used[run_id or ""] = used + 1
        self.session_used += 1
        return True

    def run_usage(self, run_id: Optional[str]) -> int:
        return self._run_used.get(run_id or "", 0)

    def session_stats(self) -> Dict[str, int]:
        return {"session_used": self.session_used, "cap": self.max_per_session}

    def reset_session(self) -> None:
        self.session_used = 0
        self._run_used.clear()
