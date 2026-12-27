"""Ballots: turn free-form model answers into votes that can be counted.

Two answers count as the same vote only when they reach the same decision.
Text similarity is not enough: "Yes, adopt it" and "No, do not adopt it" sit at
a cosine similarity of about 0.9, so grouping by similarity reports a split council
as unanimous. Every voter is therefore asked for an explicit ``VOTE:`` line,
and only that line is counted.

The safe error is to split. Failing to pool two paraphrases understates
agreement; pooling two different answers invents a consensus.
"""
from __future__ import annotations

import asyncio
import math
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Awaitable, Callable, Iterable, List, Optional, Sequence

_OPTION_LINE_RE = re.compile(r"^\s*\(?[A-Z][.):]\s+\S", re.M)
_WHETHER_RE = re.compile(
    r"^(?:so |and |but |then )?(?:should|shall|is|are|was|were|will|would|can|could|do|does|did|has|have|had|may|might|must)\b", re.I
)
_HOW_MANY_RE = re.compile(
    r"\b(?:how (?:many|much|long|old|far|tall|often|fast|big|heavy)|what (?:is|was|are) the (?:total|number|sum|cost|price|average|percentage|probability))\b", re.I
)


def ballot_instruction(prompt: str) -> str:
    """How to vote on this question.

    Only the form that fits is described. Given the whole list ("a letter if it
    has options, a number if..."), small models vote "A" or "number" on questions
    that have neither.
    """
    sentences = re.split(r"(?<=[.?!])\s+|\n+", prompt.strip())
    asked = next((s for s in reversed(sentences) if s.endswith("?")), sentences[-1])
    if len(_OPTION_LINE_RE.findall(prompt)) >= 2:
        form = "VOTE: followed by the letter of the one option you choose."
    elif _WHETHER_RE.match(asked) and not re.search(r"\bor\b", asked, re.I):
        form = "either VOTE: Yes or VOTE: No."
    elif _HOW_MANY_RE.search(asked):
        form = "VOTE: followed by the number and nothing else."
    else:
        form = "VOTE: followed by your answer in eight words or fewer."
    return (
        "Give your reasoning first, in one short paragraph. "
        f"Then commit to one answer. Your last line must be {form}"
    )


# "Vote: x" at the start of a line, or VOTE in capitals anywhere. Small models
# often drop the colon after the capitalised word, or put the vote on the next line.
_VOTE_RE = re.compile(
    r"(?:^[^\w\n]*(?i:(?:my\s+|final\s+)?vote)[ \t*_]*[:：]|\bVOTE\b)[\s*_:：]*(?:[-\u2013\u2014]\s+)?(?P<v>[^\s*_:：].*)$", re.M
)
_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}")
_GSM_RE = re.compile(r"^####\s*(.+)$", re.M)
_ANSWER_RE = re.compile(
    r"(?:(?:final answer|the answer|correct answer|answer|the vote)\s*(?:is|:)|\bI (?:choose|pick|vote for))\s*[:*_\s]*(?P<v>[^\n]+)", re.I
)
_REASON_RE = re.compile(r",?\s+(?:because|since|based on|given|as|so)\b", re.I)
_HEDGE_RE = re.compile(
    r"(?:it |that |this )?(?:not|never|un(?:clear|certain|known)|depend\w*|complicated|complex|nuanced"
    r"|debatable|subjective|clear-cut)\b", re.I
)
# The form copied instead of filled in: "<answer>", "number", "Yes or VOTE: No".
_PLACEHOLDER_RE = re.compile(
    r"^(?:<.*>|(?:the |your |a )?(?:number|letter|answer|option|name)|followed by .*|yes or (?:vote[:\s]*)?no)$", re.I
)
_MAX_BALLOT_WORDS = 16

_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?|[-+]?\.\d+")
_OPTION_RE = re.compile(r"^(?:option|choice|answer)?\s*\(?([a-z])\)?(?:\s*[.):]\s*.*|)$", re.I)
_LEADING_FILLER = re.compile(
    r"^(?:(?:choose|use|pick|select|go with|adopt)\s+)?(?:the|a|an|it is|it's|that is)?\s*\b", re.I
)
_ASIDE_RE = re.compile(r"\s*\([^)]*\)")
_CURRENCIES = {"$": "dollar", "€": "euro", "£": "pound", "¥": "yen"}
_NEGATIONS = {"no", "not", "never", "none", "cannot", "dont", "doesnt", "shouldnt", "wont", "isnt", "avoid"}
# Words that make a longer answer a different one: "Postgres or MySQL", "raise prices later".
_TURNS = {
    "and", "or", "over", "than", "instead", "but", "unless", "if", "except", "without", "then", "until", "only",
    "before", "after", "later", "against", "versus", "vs", "plus", "both", "either", "when", "once",
}
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "be", "of", "to", "in", "on", "for", "and",
    "it", "its", "this", "that", "with", "by", "as", "at", "i", "we", "you", "my", "our",
}


@dataclass(frozen=True)
class Ballot:
    """One voter's decision. ``explicit`` is False when no vote could be read."""

    voter: str
    text: str
    decision: Optional[str]
    weight: float = 1.0

    @property
    def explicit(self) -> bool:
        return self.decision is not None


def _clean(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "").replace("\u2019", "'")
    value = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", value)
    value = value.replace("\\$", "$").replace("\\%", "%").replace("\\", "")
    value = re.sub(r"^#+\s*|[*_`]+|</?\w+>", "", value)
    # A sum shown instead of its result: "102 / 3 = $34" is a vote for $34.
    value = re.sub(r"^.*\d.*[=≈]\s*(?=[^=≈]*\d)", "", value)
    value = value.strip().strip("\"'“”").strip().rstrip(".!;,").strip()
    if value.endswith(")") and "(" not in value and len(value) > 2:
        value = value[:-1].rstrip()  # "(My vote is VOTE: No)"
    return value


def extract_decision(text: str) -> Optional[str]:
    """Read the decision out of a model answer, or None when there is none.

    Tried in order: the requested ``VOTE:`` line, ``\\boxed{}`` and ``####``
    math conventions, an "answer is ..." sentence, a reply that opens with yes or
    no, and finally a reply short enough to be a decision by itself.
    """
    text = (text or "").strip()
    if not text:
        return None
    votes = [_clean(m.group("v")) for m in _VOTE_RE.finditer(text)]
    votes = [v for v in votes if v and not _PLACEHOLDER_RE.match(v)]
    if votes:
        return _trim(votes[-1])
    for pattern in (_BOXED_RE, _GSM_RE):
        found = pattern.findall(text)
        if found:
            return _clean(found[-1]) or None
    stated = [m.group("v") for m in _ANSWER_RE.finditer(text)]
    if stated:
        # Stop at the end of the sentence, but not inside "3.14" or "$1,200.50".
        # Hedging about "the answer" is not an answer.
        candidate = _clean(_REASON_RE.split(re.split(r"\.\s|;", stated[-1] + " ")[0])[0])
        if candidate and len(candidate.split()) <= _MAX_BALLOT_WORDS and not _HEDGE_RE.match(candidate):
            return candidate
    opening = re.match(r"(yes|no)\s*[,.:;!\u2014-]", _clean(text), re.I)
    if opening:
        return opening.group(1).capitalize()
    # The answer alone on the last line, without the word VOTE.
    last = text.rsplit("\n", 1)[-1].strip()
    alone = last == text
    is_prose = re.search(r"[!?:,]$" if alone else r"[!?:,.]$|^[-*] ", last) or _HEDGE_RE.match(last)
    if len(last.split()) <= (6 if alone else 4) and not is_prose and not _VOTE_RE.search(text):
        return _clean(last) or None
    return None


def _trim(vote: str) -> str:
    """A ballot without the explanation some models append to it."""
    if vote.lower() in ("yes", "no"):
        return vote.capitalize()
    if len(vote.split()) <= 8:
        return vote
    first = _clean(re.split(r"(?<=[a-z)])[.;](?=\s)|\s[\u2013\u2014]\s", vote)[0])
    words = first.split()
    return first if len(words) <= _MAX_BALLOT_WORDS else " ".join(words[:_MAX_BALLOT_WORDS]) + "..."


def strip_vote_line(text: str) -> str:
    """The argument without its trailing ballot line, for display."""
    return _VOTE_RE.sub("", text or "").strip()


def _number(value: str) -> Optional[tuple[Decimal, frozenset]]:
    """``(amount, unit words)`` when the decision is one number with a short unit."""
    found = _NUMBER_RE.findall(value)
    if len(found) != 1:
        return None
    unit = _unit_words(value.replace(found[0], " ", 1))
    if len(unit) > 3:
        return None
    try:
        return Decimal(found[0].replace(",", "")).normalize(), unit
    except InvalidOperation:
        return None


def _unit_words(text: str) -> frozenset:
    """Unit words in the singular, with currency signs spelled out."""
    for sign, word in _CURRENCIES.items():
        text = text.replace(sign, f" {word} ")
    return frozenset(w.rstrip("s") for w in re.findall(r"[a-z]+|%", text.lower()))


def _yes_no(value: str) -> Optional[str]:
    m = re.match(r"^(yes|no)\b", value, re.I) or re.search(r"\b(yes|no)$", value, re.I)
    return m.group(1).lower() if m else None


def _option(value: str) -> Optional[str]:
    m = _OPTION_RE.match(value)
    return m.group(1).upper() if m else None


def _option_text(value: str) -> Optional[str]:
    """The wording after an option label: ``Paris`` for ``B) Paris``."""
    m = re.match(r"^(?:option|choice|answer)?\s*\(?[a-z]\)?\s*[.):]\s*(\S.*)$", value, re.I)
    return m.group(1) if m else None


def decision_key(decision: str) -> str:
    """Canonical text of a decision, used as the key of its voting bloc."""
    value = _clean(decision)
    option = _option(value)
    if option:
        return option.lower()
    yes_no = _yes_no(value)
    if yes_no:
        return yes_no
    number = _number(value)
    if number:
        amount, unit = number
        return " ".join([f"{amount:f}", *sorted(unit)])
    value = _ASIDE_RE.sub("", value) or value  # "PostgreSQL (RDS)" is a vote for PostgreSQL
    value = re.sub(r"[^\w\s%$.+/#-]", " ", value.lower())
    return re.sub(r"\s+", " ", _LEADING_FILLER.sub("", value)).strip()


def same_decision(a: str, b: str) -> bool:
    """Whether two extracted decisions are the same vote."""
    a, b = _clean(a), _clean(b)
    na, nb = _number(a), _number(b)
    if na and nb:
        # "42" and "42 apples" agree, "$5" and "5 dollars" too; "$5" and "5 cents" do not.
        return na[0] == nb[0] and (na[1] <= nb[1] or nb[1] <= na[1])
    if na or nb:
        # "3528" and "The boat is worth $3528 after three years"
        (amount, unit), phrase = (na, b) if na else (nb, a)
        words = _unit_words(phrase)
        stated = {Decimal(n.replace(",", "")).normalize() for n in _NUMBER_RE.findall(phrase)}
        if stated == {amount} and not words & _NEGATIONS and unit <= words:
            return True
    if decision_key(a) == decision_key(b):
        return True
    # "B) Paris" is the same vote as "Paris".
    ta, tb = _option_text(a), _option_text(b)
    if ta and tb:
        return False  # two labelled options that already differ
    if (ta or tb) and decision_key(ta or a) == decision_key(tb or b):
        return True
    return _elaborates(a, b) or _elaborates(b, a)


def _elaborates(longer: str, shorter: str) -> bool:
    """Whether ``longer`` is ``shorter`` with a few words added, none of which turns it."""
    if any(_is_exact(v) or _yes_no(v) for v in (longer, shorter)):
        return False
    words = [set(re.findall(r"[\w+#.]+", decision_key(v))) - (_STOPWORDS - _TURNS) for v in (longer, shorter)]
    added = words[0] - words[1]
    return bool(words[1]) and words[1] <= words[0] and len(added) <= 3 and not added & (_TURNS | _NEGATIONS)


def _is_exact(decision: str) -> bool:
    """Numbers and option letters either match or do not; nobody has to judge."""
    value = _clean(decision)
    return bool(_option(value) or _number(value))


def contradicts(a: str, b: str) -> bool:
    """Whether two similar texts must not be pooled.

    Catches the three ways near-identical sentences disagree: different
    numbers, opposite polarity, and one word swapped in the same sentence
    ("The capital is Sydney" / "The capital is Canberra").
    """
    numbers = [{n.replace(",", "") for n in _NUMBER_RE.findall(t)} for t in (a, b)]
    if numbers[0] and numbers[1] and not numbers[0] & numbers[1]:
        return True
    words = [set(re.findall(r"[a-z]+", t.lower().replace("'", ""))) for t in (a, b)]
    if bool(words[0] & _NEGATIONS) != bool(words[1] & _NEGATIONS):
        return True
    content = [w - _STOPWORDS for w in words]
    shared = content[0] & content[1]
    only = (content[0] - shared, content[1] - shared)
    union = content[0] | content[1]
    return bool(only[0] and only[1] and union and len(shared) / len(union) >= 0.4)


def group_decisions(decisions: Sequence[Optional[str]]) -> List[List[int]]:
    """Partition ballot indexes into blocs. Unreadable ballots stand alone.

    The most specific wordings found the blocs and shorter ones join them, so the
    count does not depend on who answered first. A ballot that fits two different
    blocs ("5" beside "5 cents" and "5 dollars") stands alone.
    """
    blocs: List[List[int]] = []
    readable = [i for i, d in enumerate(decisions) if d is not None]
    for i in sorted(readable, key=lambda i: (-len(_clean(decisions[i])), decision_key(decisions[i]), i)):
        # An exact repeat goes with its twin, wherever the twin ended up.
        twin = [b for b in blocs if any(decision_key(decisions[i]) == decision_key(decisions[j]) for j in b)]
        fits = twin or [b for b in blocs if any(same_decision(decisions[i], decisions[j]) for j in b)]
        if len(fits) == 1:
            fits[0].append(i)
        else:
            blocs.append([i])
    blocs += [[i] for i, d in enumerate(decisions) if d is None]
    return sorted((sorted(b) for b in blocs), key=lambda b: b[0])


# One narrow question at a time. Small models cannot sort a list of ballots into
# groups (most echo the example back), but a majority of them can judge one pair.
_SIDE_PROMPT = """Yes-or-no question: {question}

Someone answered: "{phrase}"

Is that answer a yes or a no to the question? Reply with one word: YES, NO, or UNCLEAR."""

_SAME_PROMPT = """Question: {question}

Answer A: {a}
Answer B: {b}

Do A and B recommend the same thing? If someone followed A and someone else followed B, \
would they end up doing the same? Small differences in wording or caution do not matter. \
A different choice does.
Reply with one word: SAME or DIFFERENT."""

_MAX_OPEN_WORDINGS = 8  # judged in pairs, so the work grows with the square


async def merge_wordings(
    question: str,
    decisions: Sequence[Optional[str]],
    groups: List[List[int]],
    ask: Callable[[str], Awaitable[List[str]]],
) -> List[List[int]]:
    """Pool blocs that word the same open-ended decision differently.

    ``ask`` puts a one-word question to every teller and returns their replies.
    Wordings are pooled only when more than half of the tellers say they match,
    and never across a contradiction, so tellers who are confused, split or
    unreachable leave the count as written. Tellers see the short decisions, not
    who cast them.
    """
    phrases, sides = [], {}
    for group in groups:
        decision = decisions[group[0]]
        if decision is None or _is_exact(decision):
            continue  # numbers and letters are compared, not judged
        side = _yes_no(_clean(decision))
        if side:
            sides[side] = group
        else:
            phrases.append(group)
    if len(phrases) + len(sides) < 2 or not 0 < len(phrases) <= _MAX_OPEN_WORDINGS:
        return groups

    def wording(group: List[int]) -> str:
        return " ".join(_clean(decisions[group[0]]).split()[:30])

    async def verdict(prompt: str, words: str) -> Optional[str]:
        replies = [re.search(rf"\b(?:{words})\b", r.upper()) for r in await ask(prompt)]
        said = [m.group() for m in replies if m]
        return next((w for w in words.split("|") if said.count(w) * 2 > len(replies)), None)

    merged = [list(g) for g in groups if g not in phrases]
    if sides:
        # "Stick with the monolith" is a no when others simply voted no.
        read = await asyncio.gather(*(
            verdict(_SIDE_PROMPT.format(question=question, phrase=wording(g)), "UNCLEAR|YES|NO") for g in phrases
        ))
        unread = []
        for group, side in zip(phrases, read):
            home = sides.get((side or "").lower())
            if home:
                next(m for m in merged if home[0] in m).extend(group)
            else:
                unread.append(group)
        phrases = unread

    pairs = [
        (i, j) for i in range(len(phrases)) for j in range(i)
        if not _opposed(decisions[phrases[i][0]], decisions[phrases[j][0]])
    ]
    same = {
        pair for pair, said in zip(pairs, await asyncio.gather(*(
            verdict(_SAME_PROMPT.format(question=question, a=wording(phrases[j]), b=wording(phrases[i])), "SAME|DIFFERENT")
            for i, j in pairs
        ))) if said == "SAME"
    }
    pooled: List[List[int]] = []
    for i in range(len(phrases)):
        # A wording joins a pool only if it matches every member of it.
        home = next((pool for pool in pooled if all((i, j) in same for j in pool)), None)
        if home is None:
            pooled.append([i])
        else:
            home.append(i)
    merged += [[b for i in pool for b in phrases[i]] for pool in pooled]
    return sorted((sorted(g) for g in merged), key=lambda g: g[0])


def _opposed(a: str, b: str) -> bool:
    """Contradictions between two phrases strong enough to overrule the tellers."""
    na, nb = set(_NUMBER_RE.findall(a)), set(_NUMBER_RE.findall(b))
    if na and nb and na != nb:
        return True
    wa = set(re.findall(r"[a-z]+", a.lower().replace("'", "")))
    wb = set(re.findall(r"[a-z]+", b.lower().replace("'", "")))
    return bool(wa & _NEGATIONS) != bool(wb & _NEGATIONS)


def outcome(shares: Iterable[float]) -> str:
    """Name the result of a count from the blocs' shares of the vote."""
    ranked = sorted(shares, reverse=True)
    if not ranked:
        return "no_vote"
    if len(ranked) == 1:
        return "unanimous"
    if abs(ranked[0] - ranked[1]) < 1e-9:
        return "tie"
    return "majority" if ranked[0] > 0.5 else "plurality"


def vote_weight(accuracy: float) -> float:
    """What a voter of this accuracy is worth beside others: its log-odds.

    For independent voters this is the optimal weight. A voter that is right 78%
    of the time counts twice as much as one that is right 65% of the time, and
    one no better than a coin counts for nothing.
    """
    p = min(max(accuracy, 0.01), 0.99)
    return max(0.0, math.log(p / (1 - p)))


def division(blocs: Sequence[dict]) -> str:
    """The count as a legislature records it, leading side first: ``4-1``, ``2-1-1-1``."""
    voters = [len(b["models"]) for b in blocs]
    return "-".join(map(str, voters)) if len(voters) > 1 else f"{voters[0]}-0"


def seat_title(name: str) -> str:
    """How to show a seat to a person: ``qwen2.5:3b`` for ``member_2@qwen2.5:3b``."""
    sample = re.match(r"^(.+)@[\d.]+#(\d+)$", name)
    if sample:
        return f"{sample.group(1)} #{sample.group(2)}"
    return re.sub(r"^member_\d+@", "", name)
