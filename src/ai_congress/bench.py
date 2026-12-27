"""Does a council beat one model? Measure it, at equal cost.

The benchmark records every model's sampled answers once, then replays the same
samples through each protocol. Protocols are therefore compared on identical
inputs, and re-scoring never needs the models again.

    single    one model, one call
    council   every model once, one blind vote each
    weighted  the same votes, weighted by accuracy measured on other questions
    sampled   self-consistency: the best model asked as often as the council has seats
    debate    the council, plus one round of cross-examination when it is split

Runs append to ``samples.jsonl`` and resume where they stopped.
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .core.ballot import BALLOT_INSTRUCTION, extract_decision, group_decisions, same_decision

DEFAULT_QUESTIONS = Path("benchmarks/questions.jsonl")
MAX_TOKENS = 512
_BOOTSTRAP_ROUNDS = 2_000


@dataclass(frozen=True)
class Question:
    id: str
    source: str
    question: str
    answer: str
    choices: Optional[Dict[str, str]] = None

    def prompt(self) -> str:
        text = self.question
        if self.choices:
            text += "\n\n" + "\n".join(f"{k}) {v}" for k, v in self.choices.items())
            text += "\n\nVote with the letter of one option."
        return f"{text}\n\nThink it through in a few short sentences.\n\n{BALLOT_INSTRUCTION}"

    def correct(self, decision: Optional[str]) -> bool:
        if decision is None:
            return False
        if same_decision(decision, self.answer):
            return True
        # "Paris" is a right answer to a question whose key is "B) Paris".
        return bool(self.choices) and same_decision(decision, self.choices[self.answer])


def load_questions(path: Path = DEFAULT_QUESTIONS, limit: Optional[int] = None) -> List[Question]:
    rows = [Question(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]
    return rows[:limit]


class Samples:
    """Append-only store of model answers, keyed by phase, question, model and draw."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.rows: Dict[Tuple[str, str, str, int], dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                # The answer is the evidence; the vote is read from it each time,
                # so a better ballot reader improves old runs too.
                row["decision"] = extract_decision(row["response"])
                self.rows[(row["phase"], row["question"], row["model"], row["draw"])] = row

    def add(self, row: dict) -> None:
        self.rows[(row["phase"], row["question"], row["model"], row["draw"])] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def get(self, phase: str, question: str, model: str, draw: int = 0) -> Optional[dict]:
        return self.rows.get((phase, question, model, draw))


# ── Collecting ──────────────────────────────────────────────────────────────


async def collect(
    swarm,
    questions: Sequence[Question],
    models: Sequence[str],
    samples: Samples,
    temperature: float = 0.7,
    concurrency: int = 5,
    progress: Callable[[str, int, int], None] = lambda *_: None,
) -> None:
    """Fill in every answer the protocols need and do not have yet."""

    async def fill(phase: str, jobs: List[Tuple[Question, str, int, str]]) -> None:
        todo = [j for j in jobs if samples.get(phase, j[0].id, j[1], j[2]) is None]
        done = len(jobs) - len(todo)
        progress(phase, done, len(jobs))
        gate = asyncio.Semaphore(concurrency)

        async def one(q: Question, model: str, draw: int, prompt: str) -> None:
            nonlocal done
            async with gate:
                reply = await swarm.query_model(model, prompt, temperature, max_tokens=MAX_TOKENS)
            # A model that returns nothing has cast a blank ballot, which counts
            # as wrong. Any other failure is the machine's, so stop and resume.
            if not reply["success"] and reply["error"] != "empty response":
                raise RuntimeError(f"{model} failed on {q.id}: {reply['error']}")
            samples.add({
                "phase": phase, "question": q.id, "model": model, "draw": draw,
                "decision": extract_decision(reply["response"]), "response": reply["response"],
                "tokens": reply["completion_tokens"], "prompt_tokens": reply["prompt_tokens"],
                "seconds": reply["seconds"],
            })
            done += 1
            progress(phase, done, len(jobs))

        await asyncio.gather(*(one(*j) for j in todo))

    await fill("solo", [(q, m, 0, q.prompt()) for q in questions for m in models])

    best = best_single(questions, models, samples)
    await fill("resample", [(q, best, d, q.prompt()) for q in questions for d in range(1, len(models))])

    split = [q for q in questions if len(_blocs(_opening(q, models, samples))) > 1]
    await fill("debate", [(q, m, 0, _rebuttal(q, m, models, samples)) for q in split for m in models])


def _opening(q: Question, models: Sequence[str], samples: Samples) -> List[Optional[str]]:
    return [samples.get("solo", q.id, m)["decision"] for m in models]


def _rebuttal(q: Question, model: str, models: Sequence[str], samples: Samples) -> str:
    """Cross-examination: peers are anonymous and the member sees its own answer."""
    peers = "\n\n".join(
        f"Member {chr(65 + i)}: {samples.get('solo', q.id, m)['response']}"
        for i, m in enumerate(models) if m != model
    )
    own = samples.get("solo", q.id, model)["response"]
    return (
        f"The council is split on this question. The other members said:\n\n{peers}\n\n"
        f"You said:\n{own}\n\n"
        "Check every line of reasoning, including your own, for mistakes. Change your answer "
        "only if you find an error in it, not because others disagree.\n\n"
        f"{q.prompt()}"
    )


# ── Scoring ─────────────────────────────────────────────────────────────────


def _blocs(decisions: Sequence[Optional[str]]) -> List[List[int]]:
    return group_decisions(decisions)


def _elect(decisions: Sequence[Optional[str]], weights: Optional[Sequence[float]] = None) -> Tuple[Optional[str], float]:
    """``(winning decision, share of the votes)``. Ties go to the earliest bloc."""
    weights = weights or [1.0] * len(decisions)
    blocs = [b for b in _blocs(decisions) if decisions[b[0]] is not None]
    if not blocs:
        return None, 0.0
    leading = max(blocs, key=lambda b: sum(weights[i] for i in b))
    return decisions[leading[0]], sum(weights[i] for i in leading) / (sum(weights) or 1.0)


def best_single(questions: Sequence[Question], models: Sequence[str], samples: Samples) -> str:
    return max(models, key=lambda m: sum(q.correct(samples.get("solo", q.id, m)["decision"]) for q in questions))


def _log_odds(right: int, total: int) -> float:
    """Optimal vote weight for an independent voter of this accuracy, smoothed."""
    p = (right + 1) / (total + 2)
    return max(0.0, math.log(p / (1 - p)))


def _interval(hits: Sequence[float], rng: random.Random) -> Tuple[float, float]:
    """95% bootstrap interval of a mean, resampling questions."""
    n = len(hits)
    means = sorted(sum(rng.choices(hits, k=n)) / n for _ in range(_BOOTSTRAP_ROUNDS))
    return means[int(0.025 * len(means))], means[int(0.975 * len(means))]


def score(questions: Sequence[Question], models: Sequence[str], samples: Samples) -> dict:
    """Replay the samples through every protocol."""
    questions = [q for q in questions if all(samples.get("solo", q.id, m) for m in models)]
    if not questions:
        raise ValueError("no question has been answered by every model yet")
    rng = random.Random(0)
    best = best_single(questions, models, samples)
    right = {m: [q.correct(samples.get("solo", q.id, m)["decision"]) for q in questions] for m in models}

    hits: Dict[str, List[bool]] = {f"single:{m}": right[m] for m in models}
    cost: Dict[str, List[int]] = {
        f"single:{m}": [samples.get("solo", q.id, m)["tokens"] for q in questions] for m in models
    }
    calls: Dict[str, float] = {f"single:{m}": 1 for m in models}
    agreement: Dict[int, List[bool]] = defaultdict(list)
    council_tokens = [sum(samples.get("solo", q.id, m)["tokens"] for m in models) for q in questions]

    vote, weighted = [], []
    for i, q in enumerate(questions):
        decisions = _opening(q, models, samples)
        winner, share = _elect(decisions)
        vote.append(q.correct(winner))
        agreement[round(share * len(models))].append(vote[-1])
        # Weights come from every question except this one, so nothing is graded
        # with a weight it helped to set.
        weights = [_log_odds(sum(right[m]) - right[m][i], len(questions) - 1) for m in models]
        weighted.append(q.correct(_elect(decisions, weights)[0]))
    hits["council"], cost["council"], calls["council"] = vote, council_tokens, len(models)
    hits["weighted"], cost["weighted"], calls["weighted"] = weighted, council_tokens, len(models)

    draws = range(1, len(models))
    if all(samples.get("resample", q.id, best, d) for q in questions for d in draws):
        sampled, tokens = [], []
        for q in questions:
            rows = [samples.get("solo", q.id, best)] + [samples.get("resample", q.id, best, d) for d in draws]
            sampled.append(q.correct(_elect([r["decision"] for r in rows])[0]))
            tokens.append(sum(r["tokens"] for r in rows))
        hits["sampled"], cost["sampled"], calls["sampled"] = sampled, tokens, len(models)

    split = [q for q in questions if len(_blocs(_opening(q, models, samples))) > 1]
    if split and all(samples.get("debate", q.id, m) for q in split for m in models):
        debated, tokens = [], []
        moved = {"right_to_wrong": 0, "wrong_to_right": 0}
        ids = {q.id for q in split}
        for i, q in enumerate(questions):
            if q.id not in ids:
                debated.append(vote[i])
                tokens.append(council_tokens[i])
                continue
            rows = [samples.get("debate", q.id, m) for m in models]
            debated.append(q.correct(_elect([r["decision"] for r in rows])[0]))
            tokens.append(council_tokens[i] + sum(r["tokens"] for r in rows))
            for m, row in zip(models, rows):
                before, after = right[m][i], q.correct(row["decision"])
                moved["right_to_wrong"] += before and not after
                moved["wrong_to_right"] += after and not before
        hits["debate"], cost["debate"] = debated, tokens
        calls["debate"] = len(models) * (1 + len(split) / len(questions))
    else:
        moved = None

    protocols = {}
    for name, h in hits.items():
        low, high = _interval([float(x) for x in h], rng)
        protocols[name] = {
            "accuracy": sum(h) / len(h),
            "low": low,
            "high": high,
            "calls": round(calls[name], 2),
            "tokens": round(sum(cost[name]) / len(questions)),
        }
        if not name.startswith("single:"):
            # Paired against the best single model: same questions, same samples.
            delta = [float(a) - float(b) for a, b in zip(h, right[best])]
            dlow, dhigh = _interval(delta, rng)
            protocols[name]["gain"] = {"mean": sum(delta) / len(delta), "low": dlow, "high": dhigh}

    by_source = {}
    for source in sorted({q.source for q in questions}):
        rows = [i for i, q in enumerate(questions) if q.source == source]
        by_source[source] = {"n": len(rows), **{n: sum(h[i] for i in rows) / len(rows) for n, h in hits.items()}}

    return {
        "questions": len(questions),
        "models": list(models),
        "best_single": best,
        "oracle": sum(any(right[m][i] for m in models) for i in range(len(questions))) / len(questions),
        "error_overlap": _error_overlap(right, models),
        "protocols": protocols,
        "by_source": by_source,
        "agreement": {
            str(k): {"n": len(v), "accuracy": sum(v) / len(v)} for k, v in sorted(agreement.items(), reverse=True)
        },
        "debate_moves": moved,
    }


def _error_overlap(right: Dict[str, List[bool]], models: Sequence[str]) -> Optional[float]:
    """Of the questions one model gets wrong, how often a second one does too."""
    shares = []
    for a in models:
        wrong = [i for i, ok in enumerate(right[a]) if not ok]
        for b in models:
            if a != b and wrong:
                shares.append(sum(not right[b][i] for i in wrong) / len(wrong))
    return sum(shares) / len(shares) if shares else None


def _label(name: str, summary: dict) -> str:
    return {
        "council": f"Council vote ({len(summary['models'])} models)",
        "weighted": "Council, accuracy-weighted",
        "sampled": f"{summary['best_single']} × {len(summary['models'])} samples",
        "debate": "Council, debate when split",
    }.get(name, name.removeprefix("single:"))


def report(summary: dict) -> str:
    """Markdown report of a scored run."""
    lines = [
        f"{summary['questions']} questions, 95% bootstrap intervals. Gain is paired against "
        f"the best single model ({summary['best_single']}).",
        "",
        "| Protocol | Accuracy | 95% interval | Gain | Model calls | Output tokens |",
        "|---|--:|:-:|--:|--:|--:|",
    ]
    ranked = sorted(summary["protocols"].items(), key=lambda kv: kv[1]["accuracy"], reverse=True)
    for name, row in ranked:
        gain = row.get("gain")
        shown = f"{gain['mean'] * 100:+.1f} [{gain['low'] * 100:+.1f}, {gain['high'] * 100:+.1f}]" if gain else ""
        lines.append(
            f"| {_label(name, summary)} | {row['accuracy']:.1%} | {row['low']:.0%} to {row['high']:.0%} "
            f"| {shown} | {row['calls']:g} | {row['tokens']} |"
        )
    lines += ["", "| Votes for the winner | Questions | Winner was right |", "|---|--:|--:|"]
    for votes, row in summary["agreement"].items():
        lines.append(f"| {votes} of {len(summary['models'])} | {row['n']} | {row['accuracy']:.0%} |")
    return "\n".join(lines)


def weights_from(summary: dict) -> Dict[str, dict]:
    """Benchmark-table entries for the measured models."""
    measured = time.strftime("%Y-%m-%d")
    return {
        m: {
            "accuracy": round(summary["protocols"][f"single:{m}"]["accuracy"], 4),
            "questions": summary["questions"],
            "measured": measured,
        }
        for m in summary["models"]
    }


def write_run(folder: Path, summary: dict, meta: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps({**meta, **summary}, indent=2) + "\n")
    (folder / "report.md").write_text(report(summary) + "\n")
