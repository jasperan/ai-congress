"""Where the package finds its files, from a checkout or an installed wheel."""
import os
from pathlib import Path

RESOURCES = Path(__file__).resolve().parent.parent / "resources"


def resource(name: str) -> str:
    """Path of a bundled config file; ``./config/<name>`` overrides it when present."""
    local = Path("config") / name
    return str(local if local.is_file() else RESOURCES / name)


def data_dir() -> Path:
    """Where sessions, events and learned state are kept.

    ``AI_CONGRESS_DATA`` wins, then an existing ``./data`` (a checkout or a
    container volume), then the user's data directory.
    """
    configured = os.getenv("AI_CONGRESS_DATA")
    if configured:
        return Path(configured)
    if Path("data").is_dir():
        return Path("data")
    base = os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "ai-congress"
