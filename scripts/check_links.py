"""Check repository-local Markdown paths and GitHub heading fragments."""

from collections import Counter
from functools import cache
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt


ROOT = Path(__file__).resolve().parents[1]
MARKDOWN = MarkdownIt()
BASELINE_LINKS = frozenset(
    {
        # The research cache is shared locally and is intentionally absent on hosted CI.
        ("docs/literature/README.md", "../../.cache/robot-learn/literature/manifest.json"),
        ("docs/literature/robot-tool-policy-rl.md", "../../.cache/robot-learn/literature/manifest.json"),
        ("docs/roadmap.md", "../.cache/robot-learn/literature/manifest.json"),
    }
)


@cache
def _read(path):
    return MARKDOWN.parse(path.read_text(encoding="utf-8"))


@cache
def _headings(path):
    tokens = _read(path)
    counts = Counter()
    used = set()
    for index, token in enumerate(tokens[:-1]):
        if token.type != "heading_open":
            continue
        title = "".join(child.content for child in tokens[index + 1].children or ())
        slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        slug = slug.replace("\u200d", "")
        heading = slug
        while heading in used:
            counts[slug] += 1
            heading = f"{slug}-{counts[slug]}"
        used.add(heading)
    return used


def broken_links(path):
    for token in _read(path):
        for child in token.children or ():
            if child.type not in {"link_open", "image"}:
                continue
            target = child.attrGet("href" if child.type == "link_open" else "src")
            if target is None:
                continue
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue
            relative = unquote(url.path)
            if relative.startswith("/"):
                destination = ROOT / relative.lstrip("/")
            elif relative:
                destination = path.parent / relative
            else:
                destination = path
            destination = destination.resolve()
            if not destination.is_relative_to(ROOT):
                # The simulator and historical references also point to sibling checkouts.
                continue
            if not destination.exists():
                yield target
            elif destination.suffix.lower() == ".md" and url.fragment:
                fragment = unquote(url.fragment)
                if not re.fullmatch(r"L[0-9]+(?:-L[0-9]+)?", fragment) and fragment not in _headings(destination):
                    yield target


def main():
    sources = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    failures = sorted(
        {(source.relative_to(ROOT).as_posix(), target) for source in sources for target in broken_links(source)}
    )
    for source, target in failures:
        if (source, target) not in BASELINE_LINKS:
            print(f"{source}: broken local link {target}")
    new_failures = set(failures) - BASELINE_LINKS
    print(
        f"Checked {len(sources)} Markdown files. {len(new_failures)} broken links, {len(failures) - len(new_failures)} baseline links."
    )
    return bool(new_failures)


if __name__ == "__main__":
    raise SystemExit(main())
