"""Benchmark scoring: protocols replayed over fixed samples."""
import asyncio

import pytest

from src.ai_congress.bench import Question, Samples, collect, report, score

pytestmark = pytest.mark.unit

MODELS = ["a", "b", "c"]
QUESTIONS = [Question(id=f"q{i}", source="toy", question="?", answer="1") for i in range(4)]


class FakeSwarm:
    """Votes by table; from the second look at a question, everyone answers ``debate``."""

    def __init__(self, table, debate="1"):
        self.table, self.debate, self.calls = table, debate, 0

    async def query_model(self, model, prompt, temperature, max_tokens=None):
        self.calls += 1
        vote = self.debate if "council is split" in prompt else self.table[model].pop(0)
        return {
            "success": True, "response": f"VOTE: {vote}", "completion_tokens": 10,
            "prompt_tokens": 5, "seconds": 0.1,
        }


def table():
    # Each model is right on 3 of 4 questions and wrong on a different one, so
    # the majority is always right. "a" also supplies the resampling answers.
    return {"a": ["2", "1", "1", "1"] + ["2"] * 8, "b": ["1", "3", "1", "1"], "c": ["1", "1", "4", "1"]}


def run(swarm, path):
    samples = Samples(path)
    asyncio.run(collect(swarm, QUESTIONS, MODELS, samples, concurrency=1))
    return samples


def test_protocols_are_scored_on_the_same_samples(tmp_path):
    summary = score(QUESTIONS, MODELS, run(FakeSwarm(table()), tmp_path / "s.jsonl"))
    accuracy = {k: v["accuracy"] for k, v in summary["protocols"].items()}
    assert accuracy["single:a"] == accuracy["single:b"] == accuracy["single:c"] == 0.75
    assert accuracy["council"] == 1.0
    assert accuracy["sampled"] == 0.0
    assert summary["protocols"]["council"]["gain"]["mean"] == 0.25
    assert summary["agreement"] == {"3": {"n": 1, "accuracy": 1.0}, "2": {"n": 3, "accuracy": 1.0}}


def test_debate_that_misleads_is_reported_as_harm(tmp_path):
    summary = score(QUESTIONS, MODELS, run(FakeSwarm(table(), debate="9"), tmp_path / "s.jsonl"))
    assert summary["protocols"]["debate"]["accuracy"] == 0.25
    assert summary["debate_moves"] == {"right_to_wrong": 6, "wrong_to_right": 0}
    assert summary["protocols"]["debate"]["calls"] == pytest.approx(3 * (1 + 3 / 4))


def test_finished_run_resumes_without_calling_a_model(tmp_path):
    run(FakeSwarm(table()), tmp_path / "s.jsonl")
    again = FakeSwarm(table())
    run(again, tmp_path / "s.jsonl")
    assert again.calls == 0


def test_choice_text_counts_as_its_letter():
    q = Question(id="x", source="arc", question="?", answer="B", choices={"A": "Lyon", "B": "Paris"})
    assert q.correct("Paris") and q.correct("B) Paris") and q.correct("(b)")
    assert not q.correct("Lyon") and not q.correct(None)


def test_report_names_every_protocol(tmp_path):
    text = report(score(QUESTIONS, MODELS, run(FakeSwarm(table()), tmp_path / "s.jsonl")))
    for name in ("Council vote (3 models)", "a × 3 samples", "Council, debate when split", "3 of 3"):
        assert name in text
