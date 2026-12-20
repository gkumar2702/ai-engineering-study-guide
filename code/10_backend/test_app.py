"""Tests for the notes API: pytest -q test_app.py"""
import base64
import json
import time

import jwt as pyjwt
import pytest
from fastapi.testclient import TestClient

import app as notes
from app import create_app, make_jwt, verify_jwt


@pytest.fixture
def client():
    return TestClient(create_app(rate=100, burst=100))


def login(c, email="a@example.com", password="correct-horse") -> dict:
    c.post("/auth/register", json={"email": email, "password": password})
    token = c.post("/auth/login", json={"email": email, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_short_jwt_secret_is_refused():
    with pytest.raises(ValueError, match="at least 32"):
        notes.load_secret("too-short-secret")
    assert len(notes.load_secret(None)) >= 32


def test_our_jwt_is_valid_for_pyjwt_and_rejects_tampering_and_expiry():
    token = make_jwt("42")
    assert pyjwt.decode(token, notes.SECRET, algorithms=["HS256"])["sub"] == "42"
    h, p, s = token.split(".")
    forged = base64.urlsafe_b64encode(json.dumps({"sub": "1", "iat": 0, "exp": 9e9}).encode()).rstrip(b"=").decode()
    with pytest.raises(Exception, match="bad signature"):
        verify_jwt(f"{h}.{forged}.{s}")
    with pytest.raises(Exception, match="expired"):
        verify_jwt(make_jwt("42", now=time.time() - 3600, ttl=60))


def test_alg_none_token_is_rejected():
    header = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b"=").decode()
    payload = base64.urlsafe_b64encode(b'{"sub":"1","exp":9999999999}').rstrip(b"=").decode()
    with pytest.raises(Exception, match="unsupported algorithm"):
        verify_jwt(f"{header}.{payload}.")


def test_malformed_input_gets_4xx_not_500(client):
    h = login(client)
    for bad in ["Bearer abc", "Bearer a.b.c", "Bearer e30.e30.!!!", f"Bearer {make_jwt('x')}"]:
        assert client.get("/notes", headers={"Authorization": bad}).status_code == 401
    assert client.get("/notes", params={"cursor": "nope"}, headers=h).status_code == 400
    nid = client.post("/notes", json={"title": "t"}, headers=h).json()["id"]
    assert client.patch(f"/notes/{nid}", json={"title": "x"}, headers={**h, "If-Match": "*"}).status_code == 400


def test_login_attempts_are_rate_limited():
    c = TestClient(create_app(rate=0.1, burst=3))
    c.post("/auth/register", json={"email": "a@example.com", "password": "correct-horse"})
    codes = [c.post("/auth/login", json={"email": "a@example.com", "password": "wrong-pass"}).status_code
             for _ in range(5)]
    assert codes == [401, 401, 401, 429, 429]


def test_auth_required_and_login_errors_do_not_reveal_which_part_was_wrong(client):
    assert client.get("/notes").status_code == 401
    login(client)
    wrong_pw = client.post("/auth/login", json={"email": "a@example.com", "password": "wrong-pass"})
    no_user = client.post("/auth/login", json={"email": "nobody@example.com", "password": "whatever1"})
    assert wrong_pw.status_code == no_user.status_code == 401
    assert wrong_pw.json() == no_user.json()


def test_users_cannot_see_each_others_notes(client):
    a, b = login(client, "a@example.com"), login(client, "b@example.com")
    nid = client.post("/notes", json={"title": "secret"}, headers=a).json()["id"]
    assert client.get(f"/notes/{nid}", headers=b).status_code == 404
    assert client.get("/notes", headers=b).json()["items"] == []


def test_idempotency_key_replays_and_rejects_a_different_body(client):
    h = {**login(client), "Idempotency-Key": "abc"}
    first = client.post("/notes", json={"title": "t"}, headers=h)
    again = client.post("/notes", json={"title": "t"}, headers=h)
    assert again.json()["id"] == first.json()["id"] and again.headers["Idempotent-Replayed"] == "true"
    assert client.post("/notes", json={"title": "other"}, headers=h).status_code == 422
    assert len(client.get("/notes", headers=h).json()["items"]) == 1


def test_concurrent_retries_with_one_key_create_one_note(client):
    from concurrent.futures import ThreadPoolExecutor
    h = {**login(client), "Idempotency-Key": "same"}
    with ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(lambda _: client.post("/notes", json={"title": "t"}, headers=h).json()["id"], range(8)))
    assert len(set(ids)) == 1
    assert len(client.get("/notes", headers=h).json()["items"]) == 1


def test_cache_is_invalidated_on_update(client):
    h = login(client)
    nid = client.post("/notes", json={"title": "v1"}, headers=h).json()["id"]
    client.get(f"/notes/{nid}", headers=h)
    client.get(f"/notes/{nid}", headers=h)
    assert client.app.state.cache.hits >= 1
    client.patch(f"/notes/{nid}", json={"title": "v2"}, headers={**h, "If-Match": '"1"'})
    assert client.get(f"/notes/{nid}", headers=h).json()["title"] == "v2"


def test_stale_if_match_is_rejected(client):
    h = login(client)
    nid = client.post("/notes", json={"title": "v1"}, headers=h).json()["id"]
    assert client.patch(f"/notes/{nid}", json={"title": "x"}, headers=h).status_code == 428
    assert client.patch(f"/notes/{nid}", json={"title": "v2"}, headers={**h, "If-Match": '"1"'}).status_code == 200
    assert client.patch(f"/notes/{nid}", json={"title": "v3"}, headers={**h, "If-Match": '"1"'}).status_code == 412


def test_keyset_pagination_returns_every_note_once(client):
    h = login(client)
    for i in range(7):
        client.post("/notes", json={"title": f"n{i}"}, headers=h)
    seen, cursor = [], None
    while True:
        page = client.get("/notes", params={"limit": 3, **({"cursor": cursor} if cursor else {})}, headers=h).json()
        seen += [n["title"] for n in page["items"]]
        if not (cursor := page["next_cursor"]):
            break
    assert sorted(seen) == [f"n{i}" for i in range(7)] and len(seen) == 7


def test_rate_limit_returns_429_with_retry_after():
    c = TestClient(create_app(rate=0.5, burst=3))
    h = login(c)
    codes = [c.get("/notes", headers=h) for _ in range(5)]
    assert [r.status_code for r in codes] == [200, 200, 200, 429, 429]
    assert int(codes[-1].headers["Retry-After"]) >= 1


def test_sse_stream_and_metrics(client):
    h = login(client)
    nid = client.post("/notes", json={"title": "t", "body": "one two three"}, headers=h).json()["id"]
    with client.stream("GET", f"/notes/{nid}/summary/stream", headers=h) as s:
        lines = [l for l in s.iter_lines() if l]
    assert s.headers["content-type"].startswith("text/event-stream")
    assert lines[-2] == "event: done" and json.loads(lines[-1][5:]) == {"tokens": 3}
    assert 'http_requests_total{route="/notes",status="201"} 1' in client.get("/metrics").text
