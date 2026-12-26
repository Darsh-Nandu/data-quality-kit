"""The local web app. Files stay on this machine: they are checked in memory and not stored."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response

from dqk import __version__, api
from dqk.core.contract import ContractError
from dqk.core.loader import LoadError
from dqk.history import History
from dqk.report import render_html
from dqk.samples import PAIRS, SAMPLES, catalogue, files, result

MAX_UPLOAD = 500 * 1024 * 1024


def create_app(history: History | None = None, allowed_hosts: set[str] | None = None) -> FastAPI:
    """Build the app. ``allowed_hosts`` lists the names a browser may use to reach it."""
    app = FastAPI(title="DataQualityKit", version=__version__)
    runs = history or History()
    hosts = {"127.0.0.1", "localhost", "[::1]"} | (allowed_hosts or set())

    @app.middleware("http")
    async def same_site_only(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Stop other websites from using this server through the visitor's browser."""
        host = request.headers.get("host", "")
        if _hostname(f"//{host}") not in hosts:
            return JSONResponse({"detail": "Unknown host."}, status_code=403)
        origin = request.headers.get("origin")
        if origin is not None and urlsplit(origin).netloc != host:
            return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(LoadError)
    @app.exception_handler(ContractError)
    async def unusable_input(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return render_html(mode="server", version=__version__, **catalogue())

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/samples/{name}.csv", response_class=PlainTextResponse)
    def sample_file(name: str) -> str:
        make = files().get(f"{name}.csv")
        if make is None:
            raise HTTPException(404, "No such sample.")
        return str(make().to_csv(index=False))

    @app.get("/samples/{name}.json")
    def sample_result(name: str) -> dict[str, Any]:
        if name not in SAMPLES and name not in PAIRS:
            raise HTTPException(404, "No such sample.")
        return result(name)

    @app.post("/api/check")
    def check(
        file: Annotated[UploadFile, File()],
        contract: Annotated[str, Form()] = "",
        label: Annotated[str, Form()] = "",
    ) -> dict[str, Any]:
        try:
            report = api.check(_name(file), _read(file), contract, label)
        except KeyError as e:
            raise HTTPException(422, str(e.args[0])) from e
        report["metadata"]["run_id"] = runs.add(report)
        return report

    @app.post("/api/compare")
    def compare(
        reference: Annotated[UploadFile, File()],
        current: Annotated[UploadFile, File()],
        contract: Annotated[str, Form()] = "",
    ) -> dict[str, Any]:
        return api.compare(
            _name(reference), _read(reference), _name(current), _read(current), contract
        )

    @app.post("/api/contract", response_class=PlainTextResponse)
    def contract(file: Annotated[UploadFile, File()]) -> str:
        return api.draft_contract(_name(file), _read(file))

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        return runs.list()

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: int) -> dict[str, Any]:
        report = runs.get(run_id)
        if report is None:
            raise HTTPException(404, "No such run.")
        return report

    @app.delete("/api/runs/{run_id}", status_code=204)
    def delete_run(run_id: int) -> None:
        if not runs.delete(run_id):
            raise HTTPException(404, "No such run.")

    return app


def _hostname(url: str) -> str:
    try:
        name = urlsplit(url).hostname or ""
    except ValueError:
        return ""
    return f"[{name}]" if ":" in name else name


def _name(file: UploadFile) -> str:
    return file.filename or "upload.csv"


def _read(file: UploadFile) -> bytes:
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(
            413, f"Files over {MAX_UPLOAD >> 20} MB are too big for the web app. Use 'dqk check'."
        )
    return data
