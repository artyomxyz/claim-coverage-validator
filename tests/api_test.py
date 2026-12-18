from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from claim_validator.api import app
from claim_validator.deps import get_decision_client, get_document_store, get_llm_client
from claim_validator.llm import ChoiceAnswer, LLMError
from claim_validator.storage import SQLiteDocumentStore
from claim_validator.validator import ExtractedEvidence

POLICY = (
    "Article 3.2 - Damage to own vehicle.\n"
    "Article 5.3 - Driving under the influence.\n"
    "Deductible: EUR 250.00"
)
COV_CLAUSE = "Article 3.2 - Damage to own vehicle"


class StubLLM:
    def generate_structured(self, **_kw) -> ExtractedEvidence:
        return ExtractedEvidence(
            applicable_coverage=[COV_CLAUSE],
            applicable_exclusions=[],
            deductible=["Deductible: EUR 250.00"],
            evidence=[COV_CLAUSE],
            notes=[],
        )


class StubDecider:
    def __init__(self, choice: str = "COVERED", confidence: float = 0.95) -> None:
        self._choice = choice
        self._confidence = confidence

    def choose(self, **_kw) -> ChoiceAnswer:
        return ChoiceAnswer(
            self._choice, self._confidence, {self._choice: self._confidence}
        )


@pytest.fixture()
def client(tmp_path: Path):
    store = SQLiteDocumentStore(tmp_path / "api_test.db")
    app.dependency_overrides[get_document_store] = lambda: store
    app.dependency_overrides[get_llm_client] = StubLLM
    app.dependency_overrides[get_decision_client] = StubDecider
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("choice", "expect_deductible"),
    [
        ("COVERED", True),
        ("NOT_COVERED", False),
        ("UNCERTAIN", False),
    ],
)
def test_ingest_and_validate_flow(
    client: TestClient, choice: str, expect_deductible: bool
) -> None:
    app.dependency_overrides[get_decision_client] = lambda: StubDecider(choice, 0.95)

    pol_resp = client.post("/policies", json={"content": POLICY})
    clm_resp = client.post("/claims", json={"content": "Rear-end collision claim."})
    assert pol_resp.status_code == 201
    assert clm_resp.status_code == 201

    resp = client.post(
        "/validate",
        json={
            "policy_id": pol_resp.json()["policy_id"],
            "claim_id": clm_resp.json()["claim_id"],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == choice
    assert bool(body["deductible"]) is expect_deductible
    cite = body["evidence"][0]
    assert POLICY[cite["start"] : cite["end"]] == COV_CLAUSE


def test_validation_and_not_found_errors(client: TestClient) -> None:
    assert client.post("/policies", json={"content": "   "}).status_code == 422
    assert client.post("/claims", json={"content": ""}).status_code == 422

    pol_id = client.post("/policies", json={"content": POLICY}).json()["policy_id"]
    clm_id = client.post("/claims", json={"content": "Claim"}).json()["claim_id"]
    assert (
        client.post(
            "/validate", json={"policy_id": "missing", "claim_id": clm_id}
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/validate", json={"policy_id": pol_id, "claim_id": "missing"}
        ).status_code
        == 404
    )


def test_upstream_llm_error_returns_502(client: TestClient) -> None:
    class BrokenLLM:
        def generate_structured(self, **_kw):
            raise LLMError("Upstream error")

    app.dependency_overrides[get_llm_client] = BrokenLLM
    pol_id = client.post("/policies", json={"content": POLICY}).json()["policy_id"]
    clm_id = client.post("/claims", json={"content": "Claim"}).json()["claim_id"]
    assert (
        client.post(
            "/validate", json={"policy_id": pol_id, "claim_id": clm_id}
        ).status_code
        == 502
    )
