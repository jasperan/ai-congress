"""Shape checks for the JSON config the backend loads at startup."""
import json
from dataclasses import fields
from pathlib import Path

from ai_congress.core.acp.message import PersonalityProfile

CONFIG = Path(__file__).resolve().parent.parent / "src" / "ai_congress" / "resources"


def _load(name):
    return json.loads((CONFIG / name).read_text(encoding="utf-8"))


def test_no_accuracy_is_bundled():
    """Voting weights come from the user's own benchmark, never from a guess."""
    assert _load("models_benchmark.json") == {}


def test_personality_profiles_construct_and_stay_in_range():
    profiles = _load("models_personality.json")
    assert profiles
    for model, traits in profiles.items():
        profile = PersonalityProfile(**traits)  # unknown or misspelled keys raise TypeError
        for field in fields(PersonalityProfile):
            value = getattr(profile, field.name)
            if field.name == "confidence":
                assert 0.0 <= value <= 1.0, f"{model}.confidence={value!r}"
            elif isinstance(value, int):
                assert 0 <= value <= 10, f"{model}.{field.name}={value!r}"


def test_triads_each_seat_three_known_archetypes():
    data = _load("triads.json")
    archetypes = data["archetypes"]
    triads = data["triads"]
    assert triads
    for name, triad in triads.items():
        roles = [agent["role"] for agent in triad["agents"]]
        assert len(roles) == 3, f"{name} seats {len(roles)} agents"
        unknown = [role for role in roles if role not in archetypes]
        assert not unknown, f"{name} uses undefined archetypes {unknown}"
