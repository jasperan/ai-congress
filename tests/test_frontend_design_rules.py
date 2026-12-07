"""Design-system rules for the Svelte frontend.

Components take colour, depth and motion from the tokens in ``styles/app.css`` and
``tailwind.config.js``; these scans keep one-off styling out of them. They only
read text, so no Node toolchain is needed.
"""
import re
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
SRC = FRONTEND / "src"

COMMENT = re.compile(r"<!--.*?-->|/\*.*?\*/|^[ \t]*//[^\n]*", re.S | re.M)
SVELTE_EVENT = re.compile(r"\bon:\w+")  # on:blur is an event directive, not a utility
TOKEN_START = r"(?<![\w:./-])"
TOKEN_END = r"(?![\w-])"

# One emoji: astral pictographs, default-emoji BMP symbols, variation selector, keycap.
EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\u231A\u231B\u23E9-\u23F3\u25FD\u25FE\u2614\u2615\u2648-\u2653\u267F\u2693"
    "\u26A1\u26AA\u26AB\u26BD\u26BE\u26C4\u26C5\u26CE\u26D4\u26EA\u26F2\u26F3\u26F5\u26FA\u26FD\u2705"
    "\u270A\u270B\u2728\u274C\u274E\u2753-\u2755\u2757\u2795-\u2797\u27B0\u27BF\u2B1B\u2B1C\u2B50\u2B55"
    "\uFE0F\u20E3]"
)

# rule -> (pattern, scope). "components" skips src/styles (where the tokens live).
RULES = {
    "dark: colour variants (dark mode comes from the CSS variables)": (
        re.compile(rf"{TOKEN_START}dark:"), "components"),
    "bold weights (700 and up)": (
        re.compile(r"\bfont-(?:bold|extrabold|black)\b|font-weight:\s*(?:[789]00|bold|bolder)\b"), "all"),
    "uppercase text": (re.compile(r"\buppercase\b|text-transform:\s*uppercase"), "all"),
    "wide letter-spacing utilities": (re.compile(r"\btracking-(?:wide|wider|widest)\b"), "all"),
    "shadows, glows and blur": (
        re.compile(
            r"box-shadow\s*:|text-shadow\s*:|backdrop-filter\s*:|filter\s*:[^;]*(?:blur|drop-shadow)"
            rf"|{TOKEN_START}(?:[a-z0-9-]+:)?(?:backdrop-blur|drop-shadow|shadow|blur)(?:-[\w\[\]./#%,-]+)?{TOKEN_END}"
            r"|\bglow\b"
        ), "all"),
    "gradients": (re.compile(r"gradient"), "all"),
    "hard-coded colours (use the colour tokens)": (
        re.compile(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgb|rgba|hsl|hsla)\("), "components"),
    "looping animations other than the spinner": (
        re.compile(r"animate-(?:pulse|bounce|ping)\b|animation-iteration-count:\s*infinite"), "all"),
}


def _sources(scope):
    for path in sorted(SRC.rglob("*")):
        rel = path.relative_to(SRC)
        if path.suffix not in {".svelte", ".js", ".css"} or (scope == "components" and rel.parts[0] == "styles"):
            continue
        text = COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), path.read_text(encoding="utf-8"))
        yield rel.as_posix(), SVELTE_EVENT.sub(lambda m: " " * len(m.group()), text)


def _hits(pattern, sources):
    for rel, text in sources:
        for match in pattern.finditer(text):
            yield f"{rel}:{text.count(chr(10), 0, match.start()) + 1}: {match.group().strip()}"


@pytest.mark.parametrize("rule", RULES)
def test_design_rule(rule):
    pattern, scope = RULES[rule]
    found = list(_hits(pattern, _sources(scope)))
    assert not found, f"design rule broken - no {rule}:\n" + "\n".join(found)


def test_no_emoji_in_the_interface():
    files = [*_sources("all"), ("index.html", (FRONTEND / "index.html").read_text(encoding="utf-8"))]
    found = list(_hits(EMOJI, files))
    assert not found, "no emoji in copy, headings or icons:\n" + "\n".join(found)


def test_letter_spacing_stays_within_two_hundredths_of_an_em():
    declaration = re.compile(r"letter-spacing:\s*([+-]?\d*\.?\d+)([a-z%]*)")
    found = [
        f"{rel}:{text.count(chr(10), 0, m.start()) + 1}: {m.group()}"
        for rel, text in _sources("all")
        for m in declaration.finditer(text)
        if float(m.group(1)) > 0 and (m.group(2) != "em" or float(m.group(1)) > 0.02)
    ]
    assert not found, "letter-spacing above 0.02em (or in another unit):\n" + "\n".join(found)


def test_the_only_infinite_animation_is_the_spinner():
    infinite = re.compile(r"animation:\s*([\w-]+)[^;]*\binfinite\b")
    names = {m.group(1) for _, text in _sources("all") for m in infinite.finditer(text)}
    assert names <= {"spin"}, names
