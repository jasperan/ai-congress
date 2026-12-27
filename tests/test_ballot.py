"""Ballots: reading a decision out of prose, and never pooling opposite ones."""
import asyncio
import itertools

import pytest

from src.ai_congress.core.ballot import (
    ballot_instruction,
    contradicts,
    extract_decision,
    group_decisions,
    merge_wordings,
    outcome,
    same_decision,
    strip_vote_line,
)
from src.ai_congress.core.voting_engine import VotingEngine

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("text, decision", [
    ("Some reasoning.\nVOTE: 42", "42"),
    ("Some reasoning.\n**VOTE: 42**", "42"),
    ("*Final vote:* Start with a monolith.", "Start with a monolith"),
    ("VOTE: 7\nWait, that is wrong.\nVOTE: 9", "9"),
    ("VOTE: <your answer>\nVOTE: B", "B"),
    ("VOTE: $0.05\n\nHope this helps!", "$0.05"),
    ("It is the stable choice. VOTE: MySQL", "MySQL"),
    ("Ginger gave Griffin 10 fries.\n\nVOTE: <answer>10</answer>", "10"),
    ("VOTE: Analyze pros and cons first. A four-day week could boost productivity.", "Analyze pros and cons first"),
    ("VOTE: no.", "No"),
    ("The offspring must be Rr.\n\nVOTE B:", "B:"),
    ("Convert to hours, which gives us VOTE 60 hours.", "60 hours"),
    ("**VOTE**: monolith", "monolith"),
    ("It handles evolving data well.\n\nPostgreSQL", "PostgreSQL"),
    ("It stays liquid, as argued.\n\nHope this helps!", None),
    ("The pH is below 7.\n\nI choose option A) 4-6.", "option A) 4-6"),
    ("VOTE: number\n\nvote is number", None),
    ("VOTE: Yes or VOTE: No", None),
    ("VOTE - Microservices, with caution", "Microservices, with caution"),
    ("VOTE: -5", "-5"),
    ("(To conclude, VOTE: No)", "No"),
    ("VOTE: B)", "B)"),
    ("VOTE: Postgres (managed)", "Postgres (managed)"),
    ("500 km + 360 km = 860 km\n\nVote: : 860", "860"),
    ("Jenny eats the remaining 9 cookies. Therefore, VOTE:\n\n9", "9"),
    ("The vote is C: Carbohydrates.", "C: Carbohydrates"),
    ("Members vote on Tuesday, and the vote happens whatever the weather may bring.", None),
    ("Each friend's share is:\nVOTE: $102 / 3 = $34", "$34"),
    ("We put it to a vote: nobody agreed on anything in the end, sadly.", None),
    ("So we get \\boxed{18}.", "18"),
    ("3 * 6 = 18\n#### 18", "18"),
    ("Adding up, the answer is 3.14 because of pi.", "3.14"),
    ("No. The migration costs more than it saves over any horizon we can plan for.", "No"),
    ("Paris", "Paris"),
    ("The answer is not obvious; it depends on your appetite for risk.", None),
    ("I don't think the answer is clear-cut here, and reasonable people will differ.", None),
    ("There are good arguments on both sides and it depends on the team.", None),
    ("", None),
])
def test_extract_decision(text, decision):
    assert extract_decision(text) == decision


@pytest.mark.parametrize("question, form", [
    ("Should a five-person startup build its first product as microservices?", "Yes"),
    ("We have 40 people. Is a four-day week worth trying?", "Yes"),
    ("Should we use Postgres or DynamoDB?", "eight words"),
    ("Which database should a solo developer choose?", "eight words"),
    ("Explain the trade-offs of event sourcing.", "eight words"),
    ("A train leaves at 14:20 and arrives at 17:05. How many minutes is the trip?", "number"),
    ("What melts first?\n\nA) ice\nB) iron\nC) gold", "letter"),
    ("Notes from the web: is it so? Yes.\n\nUser Question: How much does it cost?", "number"),
])
def test_instruction_describes_only_the_form_that_fits(question, form):
    text = ballot_instruction(question)
    assert form in text
    assert sum(word in text for word in ("Yes", "eight words", "number", "letter")) == 1


@pytest.mark.parametrize("a, b, same", [
    ("42", "42 apples", True),
    ("$1,200", "1200.00", True),
    ("B", "(b) Paris", True),
    ("B) uplifting of a mountain", "Uplifting of a mountain.", True),
    ("A) erosion", "B) erosion", False),
    ("Yes", "yes, with conditions", True),
    ("The monolith", "monolith", True),
    ("PostgreSQL (RDS)", "Use PostgreSQL", True),
    ("Use caching", "Avoid caching", False),
    ("PostgreSQL is the best choice", "PostgreSQL is the best choice always", True),
    ("Monolith", "Start with a monolith", True),
    ("PostgreSQL", "PostgreSQL or MySQL", False),
    ("Use caching", "Use caching and sharding", False),
    ("MySQL", "PostgreSQL over MySQL", False),
    ("Raise prices", "Never raise prices", False),
    ("Monolith", "Monolith then microservices", False),
    ("5 cents", "5 dollars", False),
    ("$5", "5 dollars", True),
    ("$5", "5 cents", False),
    ("$900", "900 hours", False),
    ("$34", "Each friend paid $34", True),
    ("3528", "The boat is worth $3528 after three years", True),
    ("3528", "The boat is worth $3528, down from $9000", False),
    ("50%", "About 50 people would still be on the train", False),
    ("5 cents", "The ball on its own costs exactly 5 dollars", False),
    ("Yes", "No", False),
    ("0.5", "50%", False),
    ("C++", "C#", False),
    ("Sydney", "Canberra", False),
])
def test_same_decision(a, b, same):
    assert same_decision(a, b) is same
    assert same_decision(b, a) is same


@pytest.mark.parametrize("ballots, blocs", [
    (["Paris", "B) Paris", "B"], 1),
    (["5 cents", "5", "5 dollars"], 3),
    (["5 cents", "5", "5"], 1),
    (["Yes", None, "yes", None], 3),
])
def test_blocs_do_not_depend_on_the_order_of_answers(ballots, blocs):
    for order in itertools.permutations(range(len(ballots))):
        shuffled = [ballots[i] for i in order]
        found = {frozenset(order[i] for i in b) for b in group_decisions(shuffled)}
        assert len(found) == blocs
        if ballots[1] is not None:
            assert found == {frozenset(b) for b in group_decisions(ballots)}


OPPOSITES = [
    ("Yes, you should adopt microservices.", "No, you should not adopt microservices."),
    ("The capital of Australia is Sydney.", "The capital of Australia is Canberra."),
    ("Final answer: 42", "Final answer: 24"),
    ("We should accept the acquisition offer now", "We should decline the acquisition offer now"),
]


@pytest.mark.parametrize("a, b", OPPOSITES)
def test_opposite_answers_are_never_a_consensus(a, b, monkeypatch):
    """Embedding models score these pairs up to 0.94; the count must stay split."""
    import src.ai_congress.utils.semantic as semantic

    monkeypatch.setattr(semantic, "embedding_available", lambda: True)
    monkeypatch.setattr(semantic, "text_similarity", lambda *_: 0.94)
    _, share, blocs = VotingEngine().weighted_majority_vote([a, b], [1.0, 1.0], ["m1", "m2"])
    assert share == 0.5
    assert len(blocs) == 2


def test_contradiction_ignores_plain_paraphrase():
    assert not contradicts(
        "Adopt the acquisition offer because of synergies",
        "The acquisition synergies make this offer worth accepting",
    )


def test_unreadable_ballots_stand_alone():
    assert group_decisions(["7", None, "7", None]) == [[0, 2], [1], [3]]


def test_strip_vote_line_keeps_the_argument():
    assert strip_vote_line("Because it is cheaper.\n\nVOTE: monolith") == "Because it is cheaper."


@pytest.mark.parametrize("shares, name", [
    ([1.0], "unanimous"), ([0.6, 0.4], "majority"), ([0.4, 0.3, 0.3], "plurality"),
    ([0.5, 0.5], "tie"), ([], "no_vote"),
])
def test_outcome(shares, name):
    assert outcome(shares) == name


class TestWordings:
    """Different wordings of one answer are pooled on a majority of tellers."""

    SPLIT = [[0], [1], [2]]

    def merge(self, decisions, *tellers, groups=None):
        """Each teller is ``f(prompt) -> reply``."""
        async def ask(prompt):
            return [t(prompt) for t in tellers]

        return asyncio.run(merge_wordings("q", decisions, groups or [[i] for i in range(len(decisions))], ask))

    @staticmethod
    def knows(*pairs):
        def teller(prompt):
            return "SAME" if any(a in prompt and b in prompt for a, b in pairs) else "DIFFERENT"
        return teller

    MONOLITHS = ["Start with a monolith", "Modular monolith first", "Go with microservices"]

    def test_majority_pools_two_wordings(self):
        yes, no = self.knows(self.MONOLITHS[:2]), self.knows()
        assert self.merge(self.MONOLITHS, yes, yes, no) == [[0, 1], [2]]

    @pytest.mark.parametrize("replies", [
        ("SAME", "DIFFERENT"), ("", "", "SAME"), ("I would say so.", "SAME", ""), ("", "", ""),
    ])
    def test_without_a_majority_the_count_stays_split(self, replies):
        assert self.merge(self.MONOLITHS, *(lambda _p, r=r: r for r in replies)) == self.SPLIT

    def test_pool_needs_every_pair_to_match(self):
        a, b, c = decisions = ["Lower the price", "Offer a discount", "Run a holiday promotion"]
        assert self.merge(decisions, self.knows((a, b), (b, c))) == [[0, 1], [2]]

    def test_contradictions_are_never_put_to_the_tellers(self):
        decisions = ["Raise prices in January", "Do not raise prices in January"]
        assert self.merge(decisions, lambda _p: pytest.fail("asked")) == [[0], [1]]
        assert self.merge(["Hire 3 people now", "Hire 5 people now"], lambda _p: pytest.fail("asked")) == [[0], [1]]

    def test_phrase_joins_the_side_it_means(self):
        decisions = ["No", "Stick with a monolith", "Yes", "It depends on the team"]
        teller = lambda p: "NO." if "monolith" in p else "UNCLEAR"
        assert self.merge(decisions, teller) == [[0, 1], [2], [3]]

    def test_exact_answers_are_not_judged(self):
        for decisions in (["Yes", "No"], ["12", "14", "B"], ["Paris", None]):
            assert len(self.merge(decisions, lambda _p: pytest.fail("asked"))) == len(decisions)

