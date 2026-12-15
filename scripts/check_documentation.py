"""Validate both built locales, generated inventories, snippets, links and offline assets."""

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "build/docs"
STABILITY = {"Stable", "Experimental", "Integration", "Internal", "Deprecated"}
LABS = {"architecture", "configure", "tools", "episode", "policy"}


def links(path, page):
    for node in page.select("[href],[src]"):
        ref = node.get("src") or node.get("href")
        if not ref or ref == "#":
            continue
        url = urlsplit(ref)
        if url.scheme or url.netloc or url.path.startswith("/"):
            raise ValueError(f"Nonlocal asset or link in {path}: {ref}")
        target = (path.parent / unquote(url.path)).resolve() if url.path else path
        if not target.is_relative_to(SITE) or not target.is_file():
            raise ValueError(f"Missing link in {path}: {ref}")
        if url.fragment:
            yield target, unquote(url.fragment), path


def snippets(path):
    source = (ROOT / "build/docs-source" / path.relative_to(SITE)).with_suffix(".md")
    for lang, code in re.findall(r"^```(python|json)\n(.*?)\n```", source.read_text(), re.MULTILINE | re.DOTALL):
        if lang == "python":
            ast.parse(code, filename=str(source))
        else:
            json.loads(code)


def check_page(path, page, lang):
    if len(page.select("article h1")) != 1:
        raise ValueError(f"Expected a single article heading in {path}")
    tag = page.select_one("[data-stability]")
    if tag is None or tag["data-stability"] not in STABILITY:
        raise ValueError(f"Missing stability tag in {path}")
    sibling = SITE / ("zh" if lang == "en" else "en") / path.relative_to(SITE / lang)
    if (path.parent / page.select_one("#language")["href"]).resolve() != sibling:
        raise ValueError(f"Wrong language switch in {path}")
    if lang == "zh" and not re.search("[一-龥]", page.select_one("article").get_text()):
        raise ValueError(f"No Chinese explanation in {path}")
    snippets(path)


def check():
    locales = [{p.relative_to(SITE / lang) for p in (SITE / lang).rglob("*.html")} for lang in ("en", "zh")]
    if not locales[0] or locales[0] != locales[1]:
        raise ValueError(f"Language coverage differs: {locales[0] ^ locales[1]}")
    ids, anchored, labs = {}, [], {"en": set(), "zh": set()}
    for path in sorted(SITE.rglob("*.html")):
        page = BeautifulSoup(path.read_text(), "html.parser")
        ids[path] = {element["id"] for element in page.select("[id]")}
        anchored.extend(links(path, page))
        if path.parent == SITE:
            continue
        lang = path.relative_to(SITE).parts[0]
        check_page(path, page, lang)
        labs[lang].update(lab["data-lab"] for lab in page.select("[data-lab]"))
    for target, fragment, path in anchored:
        if fragment not in ids.get(target, set()):
            raise ValueError(f"Missing #{fragment} in {target}, linked by {path}")
    if any(found != LABS for found in labs.values()):
        raise ValueError(f"Missing interactive page: {labs}")
    print(f"Verified {len(ids)} pages, both locales and {len(anchored)} fragment references")


def check_catalog():
    data = SITE / "data"
    api = json.loads((data / "api.json").read_text())
    tools = json.loads((data / "tools.json").read_text())
    pages = {Path(item["page"]).with_suffix(".html") for item in api}
    pages.update(Path("reference/tools") / (item["name"] + ".html") for item in tools)
    for name in pages:
        if not (SITE / "en" / name).is_file():
            raise ValueError(f"Missing API or tool page: {name}")
    for schema in (data / "schemas").glob("*.json"):
        json.loads(schema.read_text())
    print(f"Verified references for {len(api)} SDK exports and {len(tools)} tools")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true", help="Also run local Chromium tests")
    args = parser.parse_args()
    check()
    check_catalog()
    if args.browser:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/documentation/browser.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
