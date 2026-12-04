"""Code hygiene as a test: no unused imports or dead locals in shipped code (stdlib AST, no linter dependency)."""
import ast
import pathlib

SRC = pathlib.Path(__file__).resolve().parent.parent / "src"


def _problems(path: pathlib.Path):
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                imported[(a.asname or a.name).split(".")[0]] = n.lineno
        elif isinstance(n, ast.ImportFrom) and n.module != "__future__":
            for a in n.names:
                imported[a.asname or a.name] = n.lineno
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    for name, ln in imported.items():
        if name not in used and f'"{name}"' not in src:
            yield f"{path.name}:{ln} unused import {name}"
    for f in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        stores = {n.id: n.lineno for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        loads = {n.id for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        for v, ln in stores.items():
            if v not in loads and not v.startswith("_"):
                yield f"{path.name}:{ln} dead local {v} in {f.name}()"


def test_no_unused_imports_or_dead_locals():
    problems = [p for f in sorted(SRC.rglob("*.py")) for p in _problems(f)]
    assert not problems, "\n".join(problems)


def test_every_public_module_has_a_docstring():
    for f in SRC.rglob("*.py"):
        if f.name not in ("__init__.py", "__main__.py"):
            assert ast.get_docstring(ast.parse(f.read_text(encoding="utf-8"))), f.name


def test_every_module_imports_and_cli_parses_every_command():
    import importlib
    import pkgutil

    import yubi_mm
    for m in pkgutil.iter_modules(yubi_mm.__path__):
        if m.name != "__main__":
            importlib.import_module(f"yubi_mm.{m.name}")
    from yubi_mm import cli
    for cmd in ("run", "evaluate", "arena", "redteam", "explain", "report", "bench"):
        try:
            cli.main([cmd, "--help"])
        except SystemExit as e:
            assert e.code == 0, cmd
