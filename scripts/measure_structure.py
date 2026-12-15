"""Measure Rigo's existing architecture without importing simulator runtimes."""

import ast
from argparse import ArgumentParser
from collections import defaultdict
from importlib.util import resolve_name
import json
from pathlib import Path
import subprocess

import grimp


ROOT = Path(__file__).resolve().parents[1]


def _package(module):
    parts = module.split(".")
    if parts[:2] != ["alpha_agent", "rigo"]:
        return ".".join(parts[:3] if parts[:3] == ["alpha_agent", "integrations", "rpent"] else parts[:2])
    subgroup = parts[3:4]
    if parts[2:3] in (["interfaces"], ["experiments"]) or (
        parts[2:3] == ["runtime"] and subgroup in (["tools"], ["verify"], ["belief"])
    ):
        return ".".join(parts[:4])
    return ".".join(parts[:3])


def _cycles(graph):
    dependencies = defaultdict(set)
    for importer in graph.modules:
        source = _package(importer)
        for imported in graph.find_modules_directly_imported_by(importer):
            target = _package(imported)
            if source != target:
                dependencies[source].add(target)
    reachable = {}
    for source in list(dependencies):
        seen, pending = set(), list(dependencies[source])
        while pending:
            target = pending.pop()
            if target not in seen:
                seen.add(target)
                pending.extend(dependencies[target] - seen)
        reachable[source] = seen
    return sorted(
        {
            tuple(sorted(node for node in reachable[source] if source in reachable.get(node, ())))
            for source in reachable
            if source in reachable[source]
        }
    )


def _module(path):
    parts = path.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _private_imports(path, tree):
    module = _module(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            source = node.module or ""
            if node.level:
                source = resolve_name("." * node.level + source, package)
            if source.startswith("alpha_agent.") and _package(source) != _package(module):
                for alias in node.names:
                    if alias.name.startswith("_") and not alias.name.startswith("__"):
                        yield (path.relative_to(ROOT).as_posix(), node.lineno, f"{source}.{alias.name}")


def _annotated(function):
    args = function.args
    positional = args.posonlyargs + args.args
    if positional and positional[0].arg in {"self", "cls"}:
        positional = positional[1:]
    arguments = positional + args.kwonlyargs + [argument for argument in (args.vararg, args.kwarg) if argument]
    return function.returns is not None and all(argument.annotation is not None for argument in arguments)


def _backend_probe(node):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or not node.args:
        return False
    if node.func.id not in {"getattr", "hasattr"}:
        return False
    value = node.args[0]
    name = value.id if isinstance(value, ast.Name) else value.attr if isinstance(value, ast.Attribute) else ""
    return name.lstrip("_") in {"backend", "adapter", "instance"}


def _json_tool(*argv):
    process = subprocess.run(argv, cwd=ROOT, check=False, text=True, capture_output=True)
    if process.returncode not in {0, 1} or not process.stdout:
        raise RuntimeError(f"{' '.join(argv)} failed: {process.stderr.strip()}")
    return json.loads(process.stdout)


def _fakes():
    count = 0
    for path in (ROOT / "tests").rglob("*.py"):
        for cls in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(cls, ast.ClassDef):
                continue
            methods = {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}
            if {"observe", "score"} <= methods and ("reset" in methods or "Backend" in cls.name):
                count += 1
    return count


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fail-private", action="store_true", help="Fail if one package imports another's private name"
    )
    args = parser.parse_args()
    trees = {
        path: ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for path in sorted((ROOT / "alpha_agent").rglob("*.py"))
    }
    functions = [
        (path, function)
        for path, tree in trees.items()
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    long_functions = [
        (path, function) for path, function in functions if function.end_lineno - function.lineno + 1 > 100
    ]
    private = sorted(entry for path, tree in trees.items() for entry in _private_imports(path, tree))
    cycles = _cycles(grimp.build_graph("alpha_agent"))
    runtime = ROOT / "alpha_agent" / "rigo" / "runtime"
    probes = sum(
        _backend_probe(node) for path, tree in trees.items() if path.is_relative_to(runtime) for node in ast.walk(tree)
    )
    compatibility = sum(path.parent == ROOT / "alpha_agent" / "agent" and path.name != "__init__.py" for path in trees)
    c901 = _json_tool(
        "ruff",
        "check",
        "--select",
        "C901",
        "--config",
        "lint.mccabe.max-complexity=10",
        "--config",
        "lint.per-file-ignores={}",
        "--output-format",
        "json",
        "alpha_agent",
    )
    types = _json_tool("pyright", "--outputjson")["summary"]
    defined = {
        name: sorted(
            path.relative_to(ROOT).as_posix()
            for path, tree in trees.items()
            if any(getattr(node, "name", None) == name for node in tree.body)
        )
        for name in ("EpisodeSession", "ToolSpec", "serve_stdio", "_load_config")
    }
    annotation = sum(_annotated(function) for _, function in functions)
    lower_roots = ("core", "contracts", "runtime", "runtime.tools", "runtime.verify", "runtime.belief", "recording")
    lower = [
        function
        for path, function in functions
        if _package(_module(path)).removeprefix("alpha_agent.rigo.") in lower_roots
    ]
    lower_annotation = sum(_annotated(function) for function in lower)
    rows = (
        ("Import cycles between packages", len(cycles), "0"),
        ("Private names imported across packages", len(private), "0"),
        ("Functions over 100 lines", len(long_functions), "0"),
        ("Functions above Ruff complexity 10", len(c901), "None in L0–L3; at most 10 elsewhere"),
        (
            "Fully annotated functions",
            f"{annotation}/{len(functions)} total, {lower_annotation}/{len(lower)} in L0–L3",
            "At least 80% in L0–L3",
        ),
        ("Backend probes with `getattr`/`hasattr` in `runtime/`", probes, "0"),
        ("Compatibility modules in `agent/`", compatibility, "Compatibility forwards only"),
        (
            "Parallel implementation counts",
            ", ".join(f"`{name}`: {len(paths)}" for name, paths in defined.items()),
            "One each",
        ),
        ("Fake backends in tests", _fakes(), "1 shared"),
    )
    print("# Rigo structure measurements\n\n| Measure | Current | Target |\n| --- | --- | --- |")
    for name, value, target in rows:
        print(f"| {name} | {value} | {target} |")
    print(
        f"\nPyright analyzed {types['filesAnalyzed']} files with {types['errorCount']} errors and "
        f"{types['warningCount']} warnings."
    )
    if cycles:
        print("\n## Cyclic packages\n")
        for cycle in cycles:
            print("- " + ", ".join(f"`{name}`" for name in cycle))
    if private:
        print("\n## Private imports across packages\n")
        for path, line, name in private:
            print(f"- `{path}:{line}` imports `{name}`")
    return bool(args.fail_private and private)


if __name__ == "__main__":
    raise SystemExit(main())
