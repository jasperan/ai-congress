"""AI Congress command line."""
import asyncio
import json
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import List, Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table

from .. import __version__
from ..core.model_registry import ModelRegistry
from ..core.observability.debate_replay import DebateReplayManager
from ..core.negotiation import BargainingSession, GenerateAdapter
from ..core.spend import SpendGovernor
from ..core.swarm_orchestrator import SwarmOrchestrator
from ..core.triads import TriadError, describe_triad, list_triads, resolve_triad
from ..core.voting_engine import VotingEngine
from ..utils.config_loader import load_config
from ..utils.paths import resource
from .view import BRASS, MUTED, LiveCouncil, print_result

load_dotenv(".env")  # before the option defaults below read the environment

app = typer.Typer(
    help="Put one question to several language models and count their votes.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
)
console = Console(highlight=False)
errors = Console(stderr=True, highlight=False)

STARTER_MODELS = ("llama3.2:3b", "qwen2.5:3b", "gemma3:4b")


class Bench:
    """The objects every command needs, built once per invocation."""

    def __init__(self):
        self.config = load_config()
        self.registry = ModelRegistry(self.config.ollama)
        self.swarm = SwarmOrchestrator(
            self.registry, VotingEngine(), self.config.ollama,
            openai_config=self.config.openai, pi_config=self.config.pi,
            muse_config=self.config.muse,
        )
        budget = SpendGovernor(
            self.config.security.max_cloud_calls_per_run, self.config.security.max_cloud_calls_per_session,
        )
        for client in (self.swarm.openai_client, self.swarm.pi_client):
            if client is not None:
                client.spend_governor = budget

    async def installed(self) -> List[str]:
        """Installed model names; exits with the fix when Ollama is unreachable."""
        if not await self.registry.ollama_client.health_check():
            fail(
                f"Ollama is not answering at {self.config.ollama.base_url}.\n"
                "Start it with `ollama serve`, or set OLLAMA_BASE_URL."
            )
        models = [m["name"] for m in await self.registry.list_available_models()]
        await self.registry.load_benchmark_weights(resource("models_benchmark.json"))
        return models

    async def council(self, requested: List[str], backend: str) -> List[str]:
        """The models to seat: those asked for, or a sensible set of what is installed."""
        if backend != "ollama":
            if requested:
                return requested
            if backend == "pi":
                return self.swarm.pi_models
            if backend == "muse":
                return [self.config.muse.model]
            fail("Name the remote models to seat, for example -m gpt-5-mini -m gpt-5.")
        installed = await self.installed()
        if requested:
            remote = set(self.swarm.remote_models())
            missing = [
                m for m in requested
                if m not in installed and f"{m}:latest" not in installed and m not in remote
            ]
            if missing:
                fail(
                    f"Not installed: {', '.join(missing)}\n"
                    + "\n".join(f"  ollama pull {m}" for m in missing)
                )
            return requested
        seats = self.registry.suggest_council()
        if len(seats) < 2:
            fail(
                "A council needs at least two models. Pull a few small ones from different families:\n"
                + "\n".join(f"  ollama pull {m}" for m in STARTER_MODELS)
            )
        return seats


def fail(message: str) -> None:
    errors.print(f"[red]{message}[/red]")
    raise typer.Exit(1)


def _show_version(value: bool) -> None:
    if value:
        print(f"ai-congress {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show log output."),
    version: bool = typer.Option(False, "--version", callback=_show_version, is_eager=True, help="Show the version."),
):
    logging.basicConfig(level=logging.INFO if verbose else logging.CRITICAL, stream=sys.stderr)


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question. Use - to read it from stdin."),
    model: List[str] = typer.Option([], "--model", "-m", help="A model to seat. Repeat it. Default: one per installed family."),
    debate: bool = typer.Option(False, "--debate", "-d", help="Let the models argue before the final vote."),
    triad: Optional[str] = typer.Option(None, "--triad", help="Debate between three contrasting roles. See `triads`."),
    samples: int = typer.Option(0, "--samples", help="Ask one model this many times instead of several models once."),
    evidence: bool = typer.Option(False, "--evidence", help="Ground the debate in web search results."),
    temperature: float = typer.Option(0.7, "--temperature", "-t", min=0.0, max=2.0),
    backend: str = typer.Option("ollama", "--backend", "-b", help="ollama, openai, pi, or muse."),
    full: bool = typer.Option(False, "--full", "-f", help="Print every model's complete answer."),
    as_json: bool = typer.Option(False, "--json", help="Print the full record as JSON."),
):
    """Ask the council a question."""
    if question == "-":
        question = sys.stdin.read()
    question = question.strip()
    if not question:
        fail("The question is empty.")

    async def run() -> dict:
        bench = Bench()
        try:
            swarm = bench.swarm.using(backend)
        except ValueError as exc:
            fail(str(exc))
        if triad:
            installed = await bench.installed() if backend == "ollama" else []
            seats = list(model) or bench.registry.suggest_council() or await bench.council([], backend)
            try:
                agents = resolve_triad(triad, available_models=installed or None, council=seats)
            except TriadError as exc:
                fail(str(exc))
        else:
            seats = await bench.council(list(model), backend)
            agents = [
                {
                    "role": f"member_{i}", "name": f"member_{i}@{m}", "model": m,
                    "system_prompt": f"You are council member {i}. Give your own analysis and say what you are unsure about.",
                }
                for i, m in enumerate(seats, 1)
            ]
        if (debate or triad) and len(agents) < 2:
            fail("A debate needs at least two models.")

        names = [a["name"] for a in agents] if debate or triad else seats
        view = LiveCouncil(Console(quiet=True) if as_json else console, [] if samples else names)
        emit = view if view.live else None
        with view:
            if samples:
                temperatures = [temperature] * samples
                return await swarm.multi_request_swarm(seats[0], question, temperatures, emit=emit)
            if debate or triad:
                return await swarm.deliberation_swarm(agents, question, temperature, evidence=evidence or None, emit=emit)
            return await swarm.multi_model_swarm(seats, question, temperature=temperature, emit=emit)

    try:
        result = asyncio.run(run())
    except KeyboardInterrupt:
        errors.print("Adjourned.")
        raise typer.Exit(130)
    if result["outcome"] != "no_vote":
        # The same record the web page lists.
        DebateReplayManager().save_debate(str(uuid.uuid4()), {"query": question, **result})
    if as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print_result(console, result, full=full)
    if result["outcome"] == "no_vote":
        raise typer.Exit(1)


@app.command()
def models():
    """List installed models and who would be seated by default."""

    async def run() -> None:
        bench = Bench()
        installed = await bench.installed()
        if not installed:
            fail("No models installed. Try:\n" + "\n".join(f"  ollama pull {m}" for m in STARTER_MODELS))
        seated = bench.registry.suggest_council()
        table = Table(box=None, padding=(0, 2, 0, 0), header_style=MUTED)
        table.add_column("")
        table.add_column("Model")
        table.add_column("Size", justify="right")
        table.add_column("Measured accuracy", justify="right")
        for name in installed:
            size = (bench.registry.models_cache[name].get("size") or 0) / 1e9
            measured = name in bench.registry.measured
            table.add_row(
                f"[{BRASS}]■[/]" if name in seated else "", name, f"{size:.1f} GB" if size else "",
                f"{bench.registry.get_model_weight(name):.0%}" if measured else f"[{MUTED}]not measured[/]",
            )
        console.print(table)
        console.print(f"\n[{BRASS}]■[/] seated when you do not pass -m", style=MUTED)

    asyncio.run(run())


@app.command()
def triads():
    """List the three-role panels for `ask --triad`."""
    table = Table(box=None, padding=(0, 2, 0, 0), header_style=MUTED)
    table.add_column("Triad", style=BRASS, no_wrap=True)
    table.add_column("Roles")
    table.add_column("For", style=MUTED)
    for name in list_triads():
        info = describe_triad(name)
        table.add_row(name, ", ".join(info["roles"]), info["description"])
    console.print(table)


@app.command()
def bench(
    model: List[str] = typer.Option([], "--model", "-m", help="A model to measure. Default: the default council."),
    questions: Path = typer.Option(Path("benchmarks/questions.jsonl"), "--questions", help="JSONL question file."),
    limit: Optional[int] = typer.Option(None, "--limit", "-n", help="Use only the first N questions."),
    out: Path = typer.Option(Path("benchmarks/runs/latest"), "--out", "-o", help="Folder for samples and report."),
    concurrency: int = typer.Option(4, "--concurrency", "-c", min=1),
    score_only: bool = typer.Option(False, "--score-only", help="Re-score saved samples without calling a model."),
    save_weights: bool = typer.Option(False, "--save-weights", help="Use the measured accuracies as voting weights."),
):
    """Measure whether your council beats its best member at equal cost.

    Interrupt it at any time; the same command resumes where it stopped.
    """
    from ..bench import Samples, collect, load_questions, report, score, weights_from, write_run

    if not questions.is_file():
        fail(f"No question file at {questions}. Run from a checkout, or pass --questions.")
    items = load_questions(questions, limit)
    samples = Samples(out / "samples.jsonl")

    async def run() -> List[str]:
        setup = Bench()
        seats = await setup.council(list(model), "ollama")
        with Progress(
            TextColumn("{task.description}"), BarColumn(complete_style=BRASS), MofNCompleteColumn(),
            TimeRemainingColumn(), console=errors,
        ) as progress:
            tasks: dict = {}

            def advance(phase: str, done: int, total: int) -> None:
                if phase not in tasks:
                    tasks[phase] = progress.add_task(phase, total=total)
                progress.update(tasks[phase], completed=done)

            await collect(setup.swarm, items, seats, samples, concurrency=concurrency, progress=advance)
        return seats

    if score_only:
        seats = list(model) or list(dict.fromkeys(m for phase, _, m, _ in samples.rows if phase == "solo"))
    else:
        try:
            seats = asyncio.run(run())
        except KeyboardInterrupt:
            fail(f"Stopped. {len(samples.rows)} answers are saved in {samples.path}; run the same command to resume.")
        except RuntimeError as exc:
            fail(f"{exc}\n{len(samples.rows)} answers are saved in {samples.path}; run the same command to resume.")
    try:
        summary = score(items, seats, samples)
    except ValueError as exc:
        fail(str(exc))
    write_run(out, summary, {})
    print(report(summary))
    if save_weights:
        table = Path("config/models_benchmark.json")
        table.parent.mkdir(exist_ok=True)
        current = json.loads(Path(resource("models_benchmark.json")).read_text())
        table.write_text(json.dumps({**current, **weights_from(summary)}, indent=2) + "\n")
        console.print(f"\nVoting weights saved to {table}.", style=MUTED)


@app.command()
def negotiate(
    question: str = typer.Argument(..., help="The question to negotiate."),
    model: List[str] = typer.Option([], "--model", "-m", help="A model to seat. Repeat it."),
    rounds: int = typer.Option(3, "--rounds", min=1, max=5),
    priority: Optional[str] = typer.Option(None, "--priority", help="What matters, most important first: cost,safety,speed"),
):
    """Look for a compromise instead of a winner."""

    async def run() -> dict:
        setup = Bench()
        seats = await setup.council(list(model), "ollama")
        labels = [p.strip() for p in (priority or "").split(",") if p.strip()]
        session = BargainingSession(
            client=GenerateAdapter(setup.swarm.ollama_client),
            priority_weights={label: max(0.1, 1.0 - i * 0.2) for i, label in enumerate(labels)},
            max_rounds=rounds,
        )
        with errors.status("Negotiating"):
            return await session.negotiate([{"name": f"member_{i}", "model": m} for i, m in enumerate(seats, 1)], question)

    result = asyncio.run(run())
    compromise = result["consensus"] or {}
    if not compromise.get("text"):
        fail("The members did not reach a position.")
    console.print(compromise["text"])
    settled = "settled" if result["settled"] else "round limit reached"
    console.print(f"\n{settled} after {len(result['rounds'])} rounds, {result['duration_s']}s", style=MUTED)


@app.command()
def serve(
    host: str = typer.Option(os.environ.get("AI_CONGRESS_HOST", "127.0.0.1"), "--host"),
    port: int = typer.Option(int(os.environ.get("AI_CONGRESS_PORT", "8000")), "--port", "-p"),
    reload: bool = typer.Option(False, "--reload", help="Restart on code changes."),
):
    """Run the API and the web interface."""
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("AICONGRESS_API_KEY"):
        errors.print("[yellow]Anyone who can reach this address can run your models. Set AICONGRESS_API_KEY to protect write routes.[/yellow]")
    console.print(f"AI Congress on http://{host}:{port}")
    verbose = logging.getLogger().level <= logging.INFO
    if not verbose:
        logging.getLogger().setLevel(logging.WARNING)
    uvicorn.run(
        "ai_congress.api.main:app", host=host, port=port, reload=reload,
        log_level="info" if verbose else "warning", access_log=verbose,
    )


@app.command()
def pull(model: str = typer.Argument(..., help="Name in the Ollama library.")):
    """Install a model."""

    async def run() -> bool:
        setup = Bench()
        await setup.installed()
        with errors.status(f"Pulling {model}"):
            return await setup.registry.pull_model(model)

    if not asyncio.run(run()):
        fail(f"Could not pull {model}.")
    console.print(f"{model} is installed.")


if __name__ == "__main__":
    app()
