"""Terminal rendering of a council: live while it runs, then the count.

The live view and the final report are built from the same frames the web
interface receives, so the terminal never shows a state the record lacks.
"""
from __future__ import annotations

import re
import time
from typing import Dict, List, Optional

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from ..core.ballot import seat_title, strip_vote_line

BRASS = "#c3a874"
MUTED = "grey58"
BAR_WIDTH = 28


def plural(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


class Seat:
    def __init__(self, name: str):
        self.name = name
        self.state = "waiting"
        self.words = 0
        self.votes: List[Optional[str]] = []
        self.error = ""


class LiveCouncil:
    """Folds frames into seats and redraws them in place."""

    def __init__(self, console: Console, names: List[str]):
        self.console = console
        self.seats: Dict[str, Seat] = {n: Seat(n) for n in names}
        self.stage = ""
        self.started = time.monotonic()
        # On a pipe there is nothing to redraw; the report is all that is printed.
        self.live = Live(
            get_renderable=self.render, console=console, refresh_per_second=8, transient=True,
        ) if console.is_terminal else None

    def __enter__(self) -> "LiveCouncil":
        if self.live:
            self.live.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        if self.live:
            self.live.__exit__(*exc)

    def __call__(self, frame: dict) -> None:
        kind = frame["type"]
        if kind == "round":
            self.stage = frame["title"]
            if frame["name"] != "count":
                for seat in self.seats.values():
                    seat.state, seat.words = "waiting", 0
            return
        name = frame.get("name")
        if not name:
            return
        seat = self.seats.setdefault(name, Seat(name))
        if kind == "chunk":
            seat.state = "writing"
            seat.words += len(frame["content"].split())
        elif kind == "status_update":
            seat.state = {"Generating...": "reading", "Complete": "done"}.get(frame["status"], "failed")
            seat.error = frame.get("error") or ""
        elif kind == "ballot":
            seat.votes.append(frame["decision"])

    def render(self) -> RenderableType:
        rows = Table.grid(padding=(0, 2))
        rows.add_column(width=1)
        rows.add_column(no_wrap=True)
        rows.add_column(overflow="ellipsis", no_wrap=True)
        for seat in self.seats.values():
            mark, style = {
                "waiting": ("·", MUTED), "reading": ("·", BRASS), "writing": ("▪", BRASS),
                "done": ("■", BRASS), "failed": ("×", "red"),
            }[seat.state]
            if seat.state == "failed":
                note = Text(seat.error or "did not answer", style="red")
            elif seat.votes and seat.state in ("done", "waiting"):
                note = Text(" → ".join(v or "no clear vote" for v in seat.votes), style="bold")
            elif seat.state == "writing":
                note = Text(plural(seat.words, "word"), style=MUTED)
            else:
                note = Text(seat.state, style=MUTED)
            rows.add_row(Text(mark, style=style), seat_title(seat.name), note)
        elapsed = f"{time.monotonic() - self.started:.0f}s"
        head = Text.assemble((self.stage or "Convening", "bold"), "  ", (elapsed, MUTED))
        return Padding(Group(head, Text(), rows), (1, 2))


def _headline(result: dict) -> Text:
    decision = result.get("decision")
    outcome, count = result["outcome"], result["division"]
    if outcome == "tie":
        return Text(f"No majority. The council is tied, {count}.", style="bold")
    if decision is None:
        return Text("No clear decision.", style="bold")
    text = Text(decision, style=f"bold {BRASS}")
    detail = {"unanimous": f"unanimous, {count}", "majority": f"carried {count}"}.get(
        outcome, f"leads with {count}, short of a majority"
    )
    if len(set(result.get("weights") or [])) > 1:
        detail += ", weighted by measured accuracy"
    return text.append(f"  {detail}", style="default not bold")


def _tally(result: dict) -> Table:
    blocs = sorted(result["vote_breakdown"].values(), key=lambda b: b["weight"], reverse=True)
    total = sum(b["weight"] for b in blocs) or 1
    table = Table.grid(padding=(0, 2))
    table.add_column(max_width=36, overflow="ellipsis", no_wrap=True)
    table.add_column(width=BAR_WIDTH, no_wrap=True)
    table.add_column(justify="right", no_wrap=True)
    table.add_column(style=MUTED, overflow="fold")
    for i, bloc in enumerate(blocs):
        filled = max(1, round(BAR_WIDTH * bloc["weight"] / total))
        bar = Text("█" * filled, style=BRASS if i == 0 else MUTED).append("░" * (BAR_WIDTH - filled), style="grey30")
        table.add_row(
            Text(bloc["decision"] or "no clear vote", style="bold" if i == 0 else ""),
            bar, str(len(bloc["models"])), _names(bloc["models"]),
        )
    return table


def _changes(ballots: List[dict]) -> Optional[RenderableType]:
    moved = [b for b in ballots if b["changed"]]
    if not ballots:
        return None
    if not moved:
        return Text("Nobody changed their vote after the debate.", style=MUTED)
    lines = Text("Changed their vote\n", style="bold")
    for b in moved:
        lines.append(f"{seat_title(b['voter'])}  ", style="default not bold")
        lines.append(f"{b['opening']} → {b['closing']}\n", style=f"{BRASS} not bold")
    lines.rstrip()
    return lines


def _names(voters: List[str]) -> str:
    return ", ".join(seat_title(v) for v in voters)


def _excerpt(text: str, words: int = 60) -> str:
    argument = " ".join(re.sub(r"[*`#]+", "", strip_vote_line(text)).split())
    parts = argument.split(" ")
    return argument if len(parts) <= words else " ".join(parts[:words]) + " ..."


def _seat(reply: dict) -> str:
    return reply.get("voter") or reply.get("agent") or reply["model"]


def print_result(console: Console, result: dict, full: bool = False) -> None:
    """The report: decision, tally, winning argument, dissent, cost."""
    if result["outcome"] == "no_vote":
        console.print(f"[red]{result['final_answer']}[/red]", highlight=False)
        return

    blocks: List[RenderableType] = [_headline(result), Text(), _tally(result)]
    changes = _changes(result.get("ballots") or [])
    if changes:
        blocks += [Text(), changes]
    warning = (result.get("restate") or {}).get("warning")
    if warning:
        blocks += [Text(), Text(warning, style="yellow")]

    argument = strip_vote_line(result["final_answer"])
    if argument:
        blocks += [Text(), Markdown(argument)]

    for bloc in result["dissent"]:
        reason = _excerpt(bloc["response"])
        title = Text.assemble(
            ("Dissent  ", "bold"), bloc["decision"] or "no clear vote", ("  " + _names(bloc["voters"]), MUTED),
        )
        blocks += [Text(), title]
        if reason:
            blocks.append(Text(reason, style=MUTED))

    absent = [r for r in result["responses"] if not r["success"]]
    if absent:
        blocks += [Text(), Text("Did not answer", style="bold red")]
        blocks += [Text(f"{seat_title(_seat(r))}  {r.get('error') or 'no reply'}", style=MUTED) for r in absent]

    if full:
        for reply in result["responses"]:
            body = Markdown(reply["response"]) if reply["success"] else Text(reply.get("error") or "failed", style="red")
            blocks += [Text(), Text(seat_title(_seat(reply)), style="bold"), body]

    usage = result.get("usage")
    if usage:
        cost = [plural(usage["calls"], "model call")]
        if usage["completion_tokens"]:
            cost.append(f"{usage['completion_tokens']:,} tokens written")
        seconds = usage["seconds"]
        cost.append(f"{max(1, round(seconds))}s" if seconds < 90 else f"{seconds / 60:.0f} min")
        blocks += [Text(), Text(", ".join(cost), style=MUTED)]
    console.print(Padding(Group(*blocks), (1, 2)))
