"""Run Ruff and grandfather only the recorded RF0 diagnostics and format hunks."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("style_baseline.json")


def _run(*argv):
    process = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, check=False)
    if process.returncode not in {0, 1}:
        raise RuntimeError(f"{' '.join(argv)} failed: {process.stderr.strip()}")
    return process.stdout


def _hash(parts):
    return sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:24]


def lint_issues():
    # Enforce new C901 offenders even inside files with an existing C901 allowance.
    data = _run("ruff", "check", "--config", "lint.per-file-ignores={}", "--output-format", "json", ".")
    lines = {}
    for item in json.loads(data):
        file = Path(item["filename"])
        if file not in lines:
            lines[file] = file.read_text(encoding="utf-8").splitlines()
        start, end = item["location"], item["end_location"]
        excerpt = lines[file][start["row"] - 1 : end["row"]]
        if len(excerpt) == 1:
            excerpt = [excerpt[0][start["column"] - 1 : end["column"] - 1]]
        content = [line.strip() for line in excerpt]
        signature = _hash([item["code"], item["message"], content])
        yield signature, f"{file.relative_to(ROOT)}:{start['row']}:{start['column']} {item['code']} {item['message']}"


def format_issues():
    data = _run("ruff", "format", "--diff", ".")
    path, start, changes = "", "", []
    for line in [*data.splitlines(), "@@"]:
        if line.startswith(("@@", "--- ")):
            if changes:
                yield _hash(changes), f"{path} {start} needs Ruff formatting"
                changes = []
            if line.startswith("--- "):
                path = line[4:]
            else:
                start = line
        elif line.startswith(("-", "+")) and not line.startswith("+++ "):
            changes.append(line)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prune", action="store_true", help="Remove grandfathered issues that no longer occur")
    args = parser.parse_args()
    allow = json.loads(BASELINE.read_text(encoding="utf-8"))
    updated, failures = {}, []
    for kind, issues in (("lint", lint_issues()), ("format", format_issues())):
        seen = Counter()
        for signature, message in issues:
            seen[signature] += 1
            if seen[signature] > allow[kind].get(signature, 0):
                failures.append(message)
        updated[kind] = dict(seen & Counter(allow[kind]))
        print(f"Ruff {kind} matched {sum(updated[kind].values())} pre-existing issues")
    for failure in failures:
        print(failure)
    if args.prune and not failures:
        BASELINE.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
