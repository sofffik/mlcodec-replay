"""Exercise the installed Replay Studio with Playwright Chromium on a CPU demo.

Run python checks/browser.py screenshots after installing Playwright's
Chromium binary. Screenshots contain synthetic data from a disposable history.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import expect, sync_playwright

from mlcodec_replay import Replay, load_base, studio_demo
from mlcodec_replay._server import make_server


def check_layout(page, output):
    page.screenshot(path=output, full_page=True, animations="disabled")
    widths = page.evaluate("() => [document.documentElement.scrollWidth, innerWidth]")
    assert widths[0] <= widths[1] + 1, (output.name, widths)
    assert page.locator("#chart path[stroke='#007c65']").get_attribute("d").startswith("M")
    assert page.locator("#tree svg").bounding_box()["width"] > 100


def check_offline(page, report, output, winner):
    page.goto(report.as_uri())
    expect(page.locator("#mode")).to_have_text("Автономный отчёт")
    expect(page.locator("#fork")).to_be_hidden()
    expect(page.locator("#trials tbody tr")).to_have_count(6)
    expect(page.locator("#tree button")).to_have_count(9)
    expect(page.locator("#eventRows tr")).to_have_count(1)
    expect(page.locator("#branch")).to_have_value(winner)
    expect(page.locator("#health")).to_have_text("Проверен")
    check_layout(page, output)
    page.locator("#prev").click()
    expect(page.locator("#step")).to_have_text("Шаг 51")
    page.locator("#number").fill("40")
    page.locator("#number").press("Tab")
    page.locator("#compare").select_option(label="main")
    expect(page.locator("#pairReadout")).to_contain_text("Разница")
    page.locator("#metric").select_option("size")
    expect(page.locator("#point")).to_contain_text("Б")
    page.locator("#part").select_option("m")
    page.locator("#layerFilter").fill("0.weight")
    expect(page.locator("#heat tbody tr")).to_have_count(1)
    expect(page.locator("#heat tbody tr")).to_contain_text("0.weight")
    page.locator("#eventRows button").click()
    expect(page.locator("#number")).to_have_value("32")
    page.locator("#tree").get_by_role("button", name="main", exact=True).click()
    expect(page.locator("#branch")).to_have_value("main")
    page.locator("#restore").click()
    expect(page.locator("#code")).to_contain_text("run.restore(step=40)")
    page.locator("#close").click()
    page.locator("#trials button").first.click()
    expect(page.locator("#branch")).to_have_value(winner)


def check_live(page, url, output, root, run):
    cursor = (run.name, run.step)
    page.goto(url)
    expect(page.locator("#mode")).to_have_text("Локальная сессия")
    page.locator("#verify").click()
    expect(page.locator("#health")).to_have_text("Проверен", timeout=30000)
    page.locator("#branch").select_option("main")
    page.locator("#diff").click()
    page.locator("#target").fill("39")
    page.locator("#check").click()
    page.locator("#toHeat").click()
    expect(page.locator("#heatName")).to_contain_text("40 → 39")
    expect(page.locator("#heat tbody tr").first).to_be_visible()
    check_layout(page, output)
    page.locator("#prev").click()
    page.locator("#fork").click()
    page.locator("#name").fill("browser-test")
    page.locator("#create").click()
    expect(page.locator("#branch")).to_have_value("browser-test")
    assert run.branches()["browser-test"] == 39
    with page.expect_download() as pending:
        page.locator("#export").click()
    path = root / "download.npz"
    pending.value.save_as(path)
    tensors = load_base(path)
    expected = Replay.open(root / "history").restore(39)
    assert tensors.keys() == expected.keys()
    for name, parts in expected.items():
        assert tensors[name].keys() == parts.keys()
        for key, value in parts.items():
            actual = tensors[name][key]
            assert (actual.shape, actual.dtype) == (value.shape, value.dtype)
            assert actual.tobytes() == value.tobytes()
    assert (run.name, run.step) == cursor


def check_digits(page, report, output):
    page.goto(report.as_uri())
    expect(page.locator("#dg-keys button")).to_have_count(10)
    expect(page.locator("#dg-step")).to_have_text("Шаг 130")
    expect(page.locator("#dg-test")).to_contain_text("из 360")
    expect(page.locator("#health")).to_have_text("Проверен")
    if "Адаптивное сжатие" in page.locator("#model").inner_text():
        expect(page.locator("#fields")).to_contain_text("градиенты")
    check_layout(page, output)
    page.locator("#dg-init").click()
    expect(page.locator("#number")).to_have_value("0")
    initial = page.locator("#dg-prob").inner_text()
    page.locator("#dg-fault").click()
    expect(page.locator("#step")).to_have_text("Шаг 40")
    page.locator("#dg-tune").click()
    expect(page.locator("#dg-step")).to_have_text("Шаг 90")
    page.locator("#branch").select_option("main")
    expect(page.locator("#dg-tune")).to_be_disabled()
    expect(page.locator("#dg-seek")).to_have_attribute("max", "40")
    page.locator("#dg-best").click()
    expect(page.locator("#dg-step")).to_have_text("Шаг 130")
    assert page.locator("#dg-prob").inner_text() != initial
    page.locator("#dg-seek").press("ArrowLeft")
    expect(page.locator("#number")).to_have_value("129")
    page.locator("#prev").click()
    expect(page.locator("#dg-step")).to_have_text("Шаг 128")
    for digit in range(10):
        page.locator("#dg-keys button").nth(digit).click()
        expect(page.locator("#dg-label")).to_contain_text("цифры " + str(digit))


def exercise(browser, output, root, run, report, url=None, mobile=False, digits=False):
    label = "live" if url else "mobile" if mobile else "desktop"
    if digits:
        label = "digits-" + label
    context = browser.new_context(
        viewport=dict(width=390, height=844) if mobile else dict(width=1440, height=960),
        locale="ru-RU", is_mobile=mobile, has_touch=mobile, service_workers="block",
    )
    errors = []

    allowed = {url, url + "action"} if url else {report.as_uri()}

    def intercept(route):
        target = route.request.url
        if target in allowed or target.startswith("blob:"):
            route.continue_()
        else:
            errors.append("Unexpected request outside the dashboard")
            route.abort()

    context.route("**/*", intercept)
    page = context.new_page()
    page.set_default_timeout(12000)
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        screenshot = output / (label + ".png")
        if digits:
            check_digits(page, report, screenshot)
        elif url:
            check_live(page, url, screenshot, root, run)
        else:
            check_offline(page, report, screenshot, run.name)
        assert not errors, errors
        print("PASS", label)
    except Exception:
        page.screenshot(path=output / (label + "-failure.png"), full_page=True)
        print("Page errors", errors)
        raise
    finally:
        context.close()


def main(output, digits):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, sync_playwright() as playwright:
        root = Path(tmp).resolve()
        run = studio_demo.run(root / "history", advanced=True)
        report = run.dashboard(root / "offline.html", verify=True)
        browser = playwright.chromium.launch(executable_path=os.environ.get("REPLAY_CHROMIUM"))
        try:
            for mobile in (False, True):
                exercise(browser, output, root, run, report, mobile=mobile)
                if digits:
                    exercise(browser, output, root, run, digits.resolve(), mobile=mobile, digits=True)
            with make_server(run) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    exercise(browser, output, root, run, report, url=server.url)
                finally:
                    server.shutdown()
                    thread.join()
        finally:
            browser.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run these checks without Python optimization flags")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--digits", type=Path, help="also check the HTML report from digits.py")
    args = parser.parse_args()
    main(args.output, args.digits)
