"""Explicit docs job. Never launches a simulator, server or inference endpoint."""

import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
import pytest

SITE = Path(__file__).resolve().parents[2] / "build/docs"


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as manager:
        instance = manager.chromium.launch()
        yield instance
        instance.close()


@pytest.fixture
def page(browser):
    result = browser.new_page(viewport={"width": 1366, "height": 840}, color_scheme="light")
    errors = []
    result.on("pageerror", lambda error: errors.append(str(error)))
    result.on("requestfailed", lambda request: errors.append(request.url))
    result.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)

    def blocked(route):
        errors.append(route.request.url)
        route.abort()

    result.route(
        "**/*",
        lambda route: blocked(route) if route.request.url.startswith(("http:", "https:")) else route.continue_(),
    )
    yield result
    result.close()
    assert not errors


def visit(page, route):
    page.goto((SITE / route).as_uri())
    expect(page.locator("article h1")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), route


def test_local_navigation(page):
    visit(page, "index.html")
    page.locator("#language").click()
    expect(page).to_have_url((SITE / "zh/index.html").as_uri())
    page.locator("#theme").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    page.keyboard.press("/")
    page.locator("#query").fill("工具目录")
    expect(page.locator("#matches a").first).to_contain_text("工具目录")
    page.keyboard.press("Enter")
    expect(page).to_have_url((SITE / "zh/tools.html").as_uri())
    page.locator("#language").click()
    expect(page).to_have_url((SITE / "en/tools.html").as_uri())
    page.locator("#open-search").click()
    page.locator("#query").fill("project_target")
    expect(page.locator("#matches a").first).to_contain_text("project_target")
    visit(page, "zh/components.html")
    expect(page.locator(".mermaid svg")).to_be_visible()


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_interactive_guides(page, lang):
    visit(page, f"{lang}/architecture.html")
    page.locator(".graph button").filter(has_text="Policy").click()
    expect(page.locator(".lab .box")).to_contain_text("alpha_policy")
    visit(page, f"{lang}/configure.html")
    config = json.loads(page.locator(".code-area code").text_content())
    assert config["simulator"]["env_id"] == "dual_franka"
    page.locator("#harness").select_option("capx")
    page.locator("#model").select_option("text-only")
    expect(page.locator(".lab .caution")).to_be_visible()
    page.locator("#env").select_option("real.yam")
    expect(page.locator(".lab .row button").first).to_be_disabled()
    visit(page, f"{lang}/tools.html")
    page.locator("#environment").select_option("libero_classic")
    page.locator("#group").select_option("learned")
    expect(page.locator(".lab .list button")).to_have_count(1)
    expect(page.locator(".lab .box h3").first).to_have_text("vla_act")
    page.locator(".lab .box a").click()
    page.wait_for_load_state()
    expect(page.locator("[data-stability]")).to_have_attribute("data-stability", "Integration")
    visit(page, f"{lang}/episode.html")
    page.locator(".lab .row button").nth(1).click()
    expect(page.locator(".lab .box")).to_contain_text("obs-02")
    with page.expect_download() as downloaded:
        page.locator(".lab .row button").nth(2).click()
    example = json.loads(downloaded.value.path().read_text())
    example["turns"][0]["tool"] = "<b>redacted</b>"
    upload = page.locator("input[type=file]")
    upload.set_input_files(
        {"name": "local.json", "mimeType": "application/json", "buffer": json.dumps(example).encode()}
    )
    expect(page.locator(".lab .box h3")).to_contain_text("<b>redacted</b>")
    expect(page.locator(".lab .box h3 b")).to_have_count(0)
    upload.set_input_files({"name": "bad.json", "mimeType": "application/json", "buffer": b"{}"})
    expect(page.locator(".lab .caution")).to_be_visible()
    visit(page, f"{lang}/policy.html")
    expect(page.locator(".tick.executed")).to_have_count(5)
    page.locator("#risk").press("End")
    expect(page.locator(".tick.executed")).to_have_count(0)
    expect(page.locator(".lab .caution")).to_be_visible()


def test_phone(page):
    page.set_viewport_size({"width": 375, "height": 812})
    for route in (
        "en/index.html",
        "zh/index.html",
        "en/architecture.html",
        "zh/configure.html",
        "en/tools.html",
        "zh/episode.html",
        "en/policy.html",
        "en/reference/api/Rigo.html",
        "zh/reference/cli.html",
    ):
        visit(page, route)
    expect(page.locator("pre button.copy").first).to_be_visible()
    page.locator("#menu").click()
    expect(page.locator("#sections")).to_be_visible()


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_v2_configuration_and_experiment_import(page, lang):
    visit(page, f"{lang}/configure.html")
    page.locator("#workflow").select_option("v2")
    page.locator("#eval-method").select_option("aspire")
    page.locator("#eval-env").select_option("libero-pro")
    config = json.loads(page.locator(".code-area code").text_content())
    assert config["backend"] == "studio" and config["revision_limits"] == [0]
    expect(page.locator('option[value="agentic_libero"]')).to_have_count(0)
    page.locator("#eval-method").select_option("capx")
    assert json.loads(page.locator(".code-area code").text_content())["revision_limits"] == [0, 2]
    visit(page, f"{lang}/episode.html")
    page.locator("#evidence-format").select_option("experiment")
    page.locator("#exp-episode").select_option("1")
    page.locator("#exp-trial").select_option("1")
    expect(page.locator(".experiment h3")).to_have_text("case-2 / second")
    expect(page.locator(".experiment details").nth(2)).to_contain_text("recovered")
    with page.expect_download() as downloaded:
        page.locator(".lab .row").last.locator("button").first.click()
    example = json.loads(downloaded.value.path().read_text())
    example["episodes"][0]["id"] = "<em>Imported</em>"
    page.locator("input[type=file]").set_input_files(
        {"name": "report.json", "mimeType": "application/json", "buffer": json.dumps(example).encode()}
    )
    expect(page.locator(".experiment h3")).to_contain_text("<em>Imported</em>")
    expect(page.locator(".experiment h3 em")).to_have_count(0)
    visit(page, f"{lang}/experiments.html")
    expect(page.locator(".mermaid svg")).to_be_visible()
