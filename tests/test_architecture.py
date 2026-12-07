"""Architecture invariants for the backend package.

Static scans over ``src/ai_congress``; nothing is imported, so they run without
Oracle, Ollama or the optional ML extras.
"""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "ai_congress"

# The only modules allowed to talk to the Oracle driver directly. Everything
# else reaches the database through the datalake pool or the vector store.
ORACLE_DRIVER_USERS = {
    "datalake/connection.py",
    "integrations/oracle_vector_store.py",
}

# Calls that block the event loop when made directly inside ``async def``.
BLOCKING_ATTR_CALLS = {
    ("time", "sleep"),
    *(("requests", verb) for verb in ("get", "post", "put", "patch", "delete", "head", "request")),
}
BLOCKING_NAME_CALLS = {"urlopen"}


def _parsed_modules():
    for path in sorted(SRC.rglob("*.py")):
        yield path.relative_to(SRC).as_posix(), ast.parse(path.read_text(encoding="utf-8"), str(path))


def _imported_names(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def test_oracle_driver_is_confined_to_the_datalake_and_vector_store():
    offenders = [
        rel
        for rel, tree in _parsed_modules()
        if rel not in ORACLE_DRIVER_USERS
        and any(name == "oracledb" or name.startswith("oracledb.") for name in _imported_names(tree))
    ]
    assert not offenders, f"import oracledb only in {sorted(ORACLE_DRIVER_USERS)}; found in {offenders}"


def test_oracle_driver_users_still_exist():
    # Keeps the allowlist honest: a renamed module must be renamed here too.
    missing = [rel for rel in ORACLE_DRIVER_USERS if not (SRC / rel).is_file()]
    assert not missing, missing


class _InlineCalls(ast.NodeVisitor):
    """Calls executed inline by one coroutine (nested defs and lambdas are skipped)."""

    def __init__(self):
        self.calls = []

    def visit_Call(self, node):
        self.calls.append(node)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        pass

    def visit_AsyncFunctionDef(self, node):
        pass

    def visit_Lambda(self, node):
        pass

    def visit_ClassDef(self, node):
        pass


def _is_blocking(call):
    func = call.func
    if isinstance(func, ast.Attribute):
        if isinstance(func.value, ast.Name) and (func.value.id, func.attr) in BLOCKING_ATTR_CALLS:
            return True
        return func.attr in BLOCKING_NAME_CALLS
    return isinstance(func, ast.Name) and func.id in BLOCKING_NAME_CALLS


def test_coroutines_never_block_the_event_loop():
    offenders = []
    for rel, tree in _parsed_modules():
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef)):
            visitor = _InlineCalls()
            for stmt in fn.body:
                visitor.visit(stmt)
            offenders += [
                f"{rel}:{call.lineno} in {fn.name}" for call in visitor.calls if _is_blocking(call)
            ]
    assert not offenders, "blocking call inside async def (use asyncio.sleep / asyncio.to_thread): " + ", ".join(offenders)


def test_swarm_entrypoints_are_coroutines():
    offenders = []
    for rel, tree in _parsed_modules():
        for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name.endswith("Orchestrator")):
            offenders += [
                f"{rel}:{cls.name}.{fn.name}"
                for fn in cls.body
                if isinstance(fn, ast.FunctionDef) and fn.name.endswith("_swarm")
            ]
    assert not offenders, f"orchestration entrypoints must be async def: {offenders}"
