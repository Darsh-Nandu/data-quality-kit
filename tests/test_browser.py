"""The web app in a real browser. Runs only where Playwright and a browser are installed.

Set DQK_TEST_CHROME to use a Chrome that Playwright did not install itself."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from dqk import DQKDataset

playwright = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")


class _Stopped(datetime):
    @classmethod
    def now(cls, tz: object = None) -> datetime:
        return datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def page() -> Iterator[playwright.Page]:
    with playwright.sync_playwright() as p:
        try:
            browser = p.chromium.launch(executable_path=os.environ.get("DQK_TEST_CHROME"))
        except playwright.Error as e:
            pytest.skip(f"no browser: {str(e).splitlines()[0]}")
        page = browser.new_page()
        page.problems = []
        page.on("pageerror", lambda e: page.problems.append(str(e)))
        yield page
        browser.close()


@pytest.fixture
def app_url(tmp_path: Path) -> Iterator[str]:
    from dqk.history import History
    from dqk.server import create_app

    app = create_app(History(tmp_path / "h.db"))
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join(5)


def test_saved_report_opens_offline(
    page: playwright.Page, faulty: pd.DataFrame, tmp_path: Path
) -> None:
    file = tmp_path / "r.html"
    DQKDataset.from_dataframe(faulty, source="train.csv").run_checks().save(file)
    page.context.set_offline(True)
    try:
        page.goto(file.as_uri())
        assert "Not ready" in page.locator("h1").inner_text()
        page.locator(".lane-row", has_text="satisfaction").click()
        assert "Problems in satisfaction" in page.locator(".findings").inner_text()
    finally:
        page.context.set_offline(False)
    assert page.problems == []


def test_a_first_visit(page: playwright.Page, app_url: str) -> None:
    page.goto(app_url)
    page.get_by_role("button", name="Online shop orders").click()
    page.get_by_role("heading", name="Not ready to use").wait_for()
    assert page.url.endswith("#/sample/orders")
    page.go_back()
    page.get_by_role("button", name="Bike trips").click()
    page.get_by_role("heading", name="Ready to use").wait_for()
    page.get_by_role("link", name="Compare two files").click()
    page.get_by_role("button", name="Office air").click()
    page.get_by_role("heading", name="The new data looks different").wait_for()
    assert page.problems == []


def test_rules_and_history(
    page: playwright.Page,
    app_url: str,
    customers: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two checks within one second have the same time, and still have to count as two reports.
    monkeypatch.setattr("dqk.scoring.scorer.datetime", _Stopped)
    file = tmp_path / "customers.csv"
    customers.to_csv(file, index=False)
    page.goto(app_url)
    page.locator("input[type=file]").set_input_files(file)
    page.get_by_role("heading", name="Ready to use").wait_for()

    page.get_by_role("tab", name="Rules").click()
    page.get_by_label("Highest age").fill("30")
    page.get_by_role("button", name="Check again with these rules").click()
    page.get_by_role("heading", name="Not ready to use").wait_for()

    # Accepting the finding makes the file pass again.
    page.get_by_role("button", name="This is fine").first.click()
    page.get_by_role("heading", name="Ready to use").wait_for()
    page.get_by_text("Accepted by you (1)").wait_for()

    page.get_by_role("tab", name="Rules").click()
    page.get_by_role("button", name="Show as text").click()
    rules = page.get_by_label("Rules as text")
    assert "age.out_of_range" in rules.input_value()
    rules.fill("columns: {age: {maximum: 30}}")
    page.get_by_role("button", name="Check again with these rules").click()
    assert "unknown setting" in page.get_by_role("alert").inner_text()

    with page.expect_download() as saved:
        page.get_by_role("button", name="Save this report").click()
    assert '"dataset_source":"customers.csv"' in Path(saved.value.path()).read_text("utf-8")

    page.get_by_role("link", name="Past checks").click()
    page.locator(".history tbody tr").first.wait_for()
    assert page.locator(".history tbody tr").count() == 3
    assert page.problems == []
