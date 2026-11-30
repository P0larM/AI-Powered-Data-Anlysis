from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app.api import server

client = TestClient(server.app)


def bearer(user_id="tester", minutes=5):
    token = server.create_access_token({"sub": user_id}, timedelta(minutes=minutes))
    return {"Authorization": f"Bearer {token}"}


HEADERS = bearer()
CSV = ("people.csv", b"Name, Age\nAna, 39\nBo, ?\n", "text/csv")


class FakeConn:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture(autouse=True)
def fake_users(monkeypatch):
    """current_user() looks users up in the database; serve them from a dict instead."""
    users = {"tester": {"id": "tester", "is_verified": True, "cohere_api_key": "test-key-123"}}
    monkeypatch.setattr(server, "get_user_by_id", lambda user_id: users.get(user_id))
    return users


@pytest.fixture
def fake_db(monkeypatch):
    seen = {"datasets": []}
    monkeypatch.setattr(server, "get_ingest_connection", lambda: FakeConn())
    monkeypatch.setattr(server, "get_query_connection", lambda: FakeConn())
    monkeypatch.setattr(server, "get_user_datasets", lambda conn, uid: seen["datasets"])

    def fake_ingest(conn, df, user_id, table, original_filename=None, if_exists="fail"):
        seen.update(df=df, user_id=user_id, table=table, if_exists=if_exists)
        return {"schema": f"user_{user_id}", "table": table, "rows": len(df), "columns": []}

    monkeypatch.setattr(server, "ingest_dataframe", fake_ingest)
    return seen


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_auth_is_required_and_validated(fake_db, fake_users):
    assert client.get("/datasets").status_code == 401
    assert client.get("/datasets", headers={"Authorization": "Bearer not-a-jwt"}).status_code == 401
    assert client.get("/datasets", headers=bearer("nobody")).status_code == 401
    assert client.get("/datasets", headers=bearer(minutes=-1)).status_code == 401  # expired
    assert client.get("/datasets", headers=HEADERS).status_code == 200


def test_unverified_or_keyless_users_are_refused(fake_db, fake_users):
    fake_users["tester"]["is_verified"] = False
    assert client.get("/datasets", headers=HEADERS).status_code == 403
    fake_users["tester"].update(is_verified=True, cohere_api_key=None)
    assert client.get("/datasets", headers=HEADERS).status_code == 403


def test_malformed_user_id_is_rejected(fake_users):
    fake_users["Bad User!"] = {"id": "Bad User!", "is_verified": True, "cohere_api_key": "k" * 12}
    assert client.get("/datasets", headers=bearer("Bad User!")).status_code == 400


def test_upload_cleans_and_names_the_table(fake_db):
    response = client.post("/datasets", headers=HEADERS, files={"file": CSV})
    assert response.status_code == 201
    assert fake_db["table"] == "people" and fake_db["user_id"] == "tester"
    assert list(fake_db["df"].columns) == ["name", "age"]
    assert fake_db["df"]["age"].isna().sum() == 1


def test_duplicate_upload_needs_replace(fake_db):
    fake_db["datasets"] = [{"table_name": "people"}]
    assert client.post("/datasets", headers=HEADERS, files={"file": CSV}).status_code == 409
    response = client.post("/datasets", headers=HEADERS, files={"file": CSV}, data={"replace": "true"})
    assert response.status_code == 201 and fake_db["if_exists"] == "replace"


def test_bad_uploads(fake_db, monkeypatch):
    empty = {"file": ("x.csv", b"", "text/csv")}
    assert client.post("/datasets", headers=HEADERS, files=empty).status_code == 400
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 10)
    assert client.post("/datasets", headers=HEADERS, files={"file": CSV}).status_code == 413


def test_ask_requires_datasets(fake_db):
    body = {"question": "how many rows?"}
    assert client.post("/ask", headers=HEADERS, json=body).status_code == 404
    assert client.post("/ask", headers=HEADERS, json={"question": ""}).status_code == 422
    assert client.post("/ask", headers=HEADERS, json={"question": "   "}).status_code == 422


def test_ask_returns_the_assistant_result(fake_db, monkeypatch):
    fake_db["datasets"] = [{"table_name": "people"}]
    monkeypatch.setattr(server, "answer_question",
                        lambda q, uid, ds, conn, client=None, history=None: {"answer": f"echo: {q}", "queries": [], "analyses": [], "api_calls": 1})
    response = client.post("/ask", headers=HEADERS, json={"question": " hi "})
    assert response.status_code == 200 and response.json()["answer"] == "echo: hi"

def test_ask_passes_history_and_scopes_to_a_table(fake_db, monkeypatch):
    fake_db["datasets"] = [{"table_name": "people"}, {"table_name": "other"}]
    seen = {}

    def fake_answer(q, uid, ds, conn, client=None, history=None):
        seen.update(tables=[d["table_name"] for d in ds], history=history)
        return {"answer": "ok", "queries": [], "analyses": [], "api_calls": 1}

    monkeypatch.setattr(server, "answer_question", fake_answer)
    body = {"question": "and by sex?", "table": "people",
            "history": [{"question": "q1", "answer": "a1", "sql": ["SELECT 1"], "analyses": []}]}
    assert client.post("/ask", headers=HEADERS, json=body).status_code == 200
    assert seen["tables"] == ["people"] and seen["history"][0]["question"] == "q1"
    assert client.post("/ask", headers=HEADERS, json={**body, "table": "nope"}).status_code == 404

def test_home_page_is_served():
    response = client.get("/")
    assert response.status_code == 200 and "AI Data Analyst" in response.text