"""Assemble both languages and an offline search index. No model or simulator access."""

import argparse
from base64 import b64encode
import hashlib
import json
from importlib.metadata import distribution
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from urllib.request import urlopen

from bs4 import BeautifulSoup
from mkdocs.commands.build import build
from mkdocs.config import load_config
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/site"
BUILD = ROOT / "build"
SITE = BUILD / "docs"
REFERENCE = BUILD / "docs-reference"
MATERIAL = SOURCE / "overrides"


def prepare_diagrams(*, offline):
    """Lock and verify the official browser bundle, including its license."""
    pin = json.loads((SOURCE / "mermaid.lock.json").read_text())
    local = BUILD / "docs-assets" / pin["url"].rsplit("/", 1)[1]
    local.parent.mkdir(exist_ok=True, parents=True)
    if not local.exists():
        if offline:
            raise FileNotFoundError(f"Stage {local} with one online build before using --offline")
        with urlopen(pin["url"], timeout=60) as response:
            local.write_bytes(response.read(32 << 20))
    digest = b64encode(hashlib.sha512(local.read_bytes()).digest()).decode("ascii")
    if pin["integrity"] != "sha512-" + digest:
        raise ValueError(f"Unexpected Mermaid archive digest, remove {local} and retry")
    with tarfile.open(local) as archive:
        for member, name in [("dist/mermaid.min.js", "mermaid.min.js"), ("LICENSE", "mermaid-LICENSE.txt")]:
            with archive.extractfile("package/" + member) as stream:
                (local.parent / name).write_bytes(stream.read())


def generate_reference():
    python = ROOT / ".venv/bin/python"
    subprocess.run(
        [
            str(python if python.is_file() else sys.executable),
            "scripts/generate_reference.py",
            "--output",
            str(REFERENCE),
        ],
        cwd=ROOT,
        check=True,
    )


def navigation(language):
    groups = yaml.safe_load((SOURCE / "navigation.yml").read_text())
    labels = int(language == "zh")
    menu, statuses = [], {}
    for group in groups:
        pages = []
        for slug, status, *titles in group[2]:
            pages.append({titles[labels]: f"{slug}.md"})
            statuses[slug + ".md"] = status
        menu.append({group[labels]: pages})
    for item in json.loads((REFERENCE / "data/api.json").read_text()):
        statuses[item["page"]] = item["stability"]
    for tool in (REFERENCE / language / "reference/tools").glob("*.md"):
        statuses["reference/tools/" + tool.name] = "Integration"
    return menu, statuses


def stage_source(lang, source):
    shutil.copytree(SOURCE / lang, source, dirs_exist_ok=True)
    shutil.copytree(REFERENCE / lang, source, dirs_exist_ok=True)
    shutil.copytree(SOURCE / "assets", source / "assets", dirs_exist_ok=True)
    # A local script works with file://, where fetch and workers are restricted.
    for name in ("mermaid.min.js", "mermaid-LICENSE.txt"):
        shutil.copyfile(BUILD / "docs-assets" / name, source / "assets" / name)
    for package in ("mkdocs-material", "mkdocs"):
        dist = distribution(package)
        license_file = next(path for path in dist.files or [] if str(path).endswith(".dist-info/licenses/LICENSE"))
        shutil.copyfile(dist.locate_file(license_file), source / "assets" / (package + "-LICENSE.txt"))
    icon_license = distribution("mkdocs-material").locate_file("material/templates/.icons/material/LICENSE")
    shutil.copyfile(icon_license, source / "assets/material-icons-LICENSE.txt")
    data = json.loads((REFERENCE / "data/tools.json").read_text())
    (source / "assets/tools.js").write_text("window.rigoTools=" + json.dumps(data, ensure_ascii=False) + ";\n")


def search_index(destination):
    pages = []
    for path in sorted(destination.rglob("*.html")):
        if path.name == "404.html":
            continue
        page = BeautifulSoup(path.read_text(), "html.parser")
        article = page.select_one("article")
        if article is None:
            raise ValueError(f"Missing article in {path}")
        title = article.find("h1").get_text(" ", strip=True).rstrip("¶").strip()
        for node in article.select("script, style, .headerlink, .page-meta"):
            node.decompose()
        pages.append([path.relative_to(destination).as_posix(), title, article.get_text(" ", strip=True)])
    (destination / "assets/search.js").write_text("window.rigoSearch=" + json.dumps(pages, ensure_ascii=False) + ";\n")
    return len(pages)


def language_build(language):
    source = BUILD / "docs-source" / language
    destination = SITE / language
    stage_source(language, source)
    menu, statuses = navigation(language)
    config = load_config(
        config_file=str(ROOT / "mkdocs.yml"),
        docs_dir=str(source),
        site_dir=str(destination),
        theme={
            "name": "material",
            "custom_dir": str(MATERIAL),
            "font": False,
            "language": language,
            "favicon": "assets/mark.svg",
        },
        nav=menu,
        extra={"maturity": statuses, "other": "zh" if language == "en" else "en"},
    )
    build(config)
    (destination / "404.html").unlink(missing_ok=True)
    return search_index(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Disallow Mermaid downloads")
    parser.add_argument("--reuse-reference", action="store_true", help="Use an existing generated reference tree")
    args = parser.parse_args()
    prepare_diagrams(offline=args.offline)
    if not args.reuse_reference:
        generate_reference()
    for owned in (BUILD / "docs-source", SITE):
        if owned.exists():
            shutil.rmtree(owned)
    counts = {lang: language_build(lang) for lang in ("en", "zh")}
    shutil.copytree(REFERENCE / "data", SITE / "data")
    shutil.copyfile(SOURCE / "landing.html", SITE / "index.html")
    print(f"Documentation: {SITE / 'index.html'}  {counts}")


if __name__ == "__main__":
    main()
