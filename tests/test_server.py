from __future__ import annotations

import io

import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from dqk import api, server


@pytest.fixture
def client() -> TestClient:
    return TestClient(server.create_app(), base_url="http://localhost:8787")


def upload(df: pd.DataFrame, name: str = "data.csv") -> tuple[str, io.BytesIO]:
    return name, io.BytesIO(df.to_csv(index=False).encode())


def test_page_and_health(client: TestClient) -> None:
    assert client.get("/api/health").json()["status"] == "ok"
    assert '"mode": "server"' in client.get("/").text


def test_check_is_kept_in_history(client: TestClient, faulty: pd.DataFrame) -> None:
    report = client.post("/api/check", files={"file": upload(faulty)}).json()
    assert report["gate"]["passed"] is False
    runs = client.get("/api/runs").json()
    assert [r["dataset"] for r in runs] == ["data.csv"]
    url = f"/api/runs/{runs[0]['id']}"
    assert client.get(url).json()["score"] == report["score"]
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    assert client.delete(url).status_code == 404


def test_contract_and_label(client: TestClient, customers: pd.DataFrame) -> None:
    def check(**data: str) -> dict:
        return client.post("/api/check", files={"file": upload(customers)}, data=data).json()

    assert check(contract="columns: {age: {max: 30}}")["gate"]["passed"] is False
    assert check(label="nope")["detail"].startswith("No column named 'nope'")
    draft = client.post("/api/contract", files={"file": upload(customers)}).text
    assert check(contract=draft)["gate"]["passed"] is True


def test_compare(client: TestClient, customers: pd.DataFrame, production: pd.DataFrame) -> None:
    files = {"reference": upload(customers, "a.csv"), "current": upload(production, "b.csv")}
    assert client.post("/api/compare", files=files).json()["overall_severity"] == "severe"


def test_bad_input_is_explained(client: TestClient) -> None:
    for name, data in (("a.exe", b"x"), ("a.csv", b""), ("a.csv", b"\xff\xfe\x00")):
        reply = client.post("/api/check", files={"file": (name, data)})
        assert reply.status_code == 422, name
        assert isinstance(reply.json()["detail"], str)


def test_uploaded_contracts_cannot_run_code(client: TestClient, customers: pd.DataFrame) -> None:
    reply = client.post(
        "/api/check", files={"file": upload(customers)}, data={"contract": "plugins: [os]"}
    )
    assert reply.status_code == 422
    assert "plugins" in reply.json()["detail"]
    tag = "columns: !!python/object/apply:os.system ['true']"
    with pytest.raises(ValueError, match="YAML"):
        api.check("a.csv", b"x\n1\n", tag)


def test_names_cannot_reach_files(client: TestClient) -> None:
    for name in ("sqlite:///etc/x.db", "hf://a/b", "/etc/passwd"):
        reply = client.post("/api/check", files={"file": (name, b"x\n1\n")})
        assert reply.status_code == 422, name


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 200),
        ({"origin": "http://localhost:8787"}, 200),
        ({"origin": "https://evil.example"}, 403),
        ({"origin": "http://localhost:3000"}, 403),
        ({"origin": "null"}, 403),
        ({"host": "evil.example"}, 403),
        ({"host": "127.0.0.1:8787"}, 200),
    ],
)
def test_other_sites_are_refused(client: TestClient, headers: dict[str, str], status: int) -> None:
    assert client.get("/api/runs", headers=headers).status_code == status


def test_upload_limit(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "MAX_UPLOAD", 10)
    reply = client.post("/api/check", files={"file": ("a.csv", b"x\n" + b"1\n" * 20)})
    assert reply.status_code == 413


def test_samples(client: TestClient) -> None:
    csv = client.get("/samples/bikes.csv")
    assert csv.text.startswith("trip_id,")
    assert client.get("/samples/bikes.json").json()["gate"]["passed"] is True
    assert client.get("/samples/bikes-again.json").json()["overall_severity"] == "none"
    assert client.get("/samples/nope.csv").status_code == 404
    assert client.get("/samples/nope.json").status_code == 404
    assert client.get("/api/runs").json() == []  # looking at samples is not a check of your own
