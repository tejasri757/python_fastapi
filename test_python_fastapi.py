"""
QA test suite for the python_fastapi project.

Covers every one of the 12 endpoints (happy path, negative path, auth-required,
wrong credentials) plus targeted regression tests for the Critical/High gaps
surfaced during QA:

  * IDOR       - a user must not be able to read/modify another user's posts
  * update_post- a missing post must return 404 (currently returns 200)
  * validation - POST /api/posts/ must reject missing/empty fields with 422
  * invalid id - a malformed UUID path param must return 400 (currently 500)
  * rate limit - login has no brute-force protection (documented placeholder)

Known application bugs are asserted at their *correct* expected behaviour and
marked xfail so the suite stays green while still documenting the defect. When a
bug is fixed the xfail turns into an XPASS and flags that the marker should be
removed.

Run with:  pytest test_python_fastapi.py -v
Requires a reachable PostgreSQL instance (see .env / docker-compose.yml).
"""
import hashlib
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app import models, utils
from app.routers import auth as auth_router

DEFAULT_PASSWORD = "password123"


# --------------------------------------------------------------------------- #
# Test database setup (isolated "<db>_test" database on the same server)
# --------------------------------------------------------------------------- #
_BASE_URL = (
    f"postgresql://{settings.POSTGRES_USER}:{settings.POSTGRES_PASSWORD}"
    f"@{settings.POSTGRES_HOSTNAME}:{settings.DATABASE_PORT}"
)
TEST_DB_NAME = f"{settings.POSTGRES_DB}_test"
TEST_DATABASE_URL = f"{_BASE_URL}/{TEST_DB_NAME}"


def _ensure_test_database() -> None:
    admin_engine = create_engine(f"{_BASE_URL}/{settings.POSTGRES_DB}",
                                 isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :n"),
            {"n": TEST_DB_NAME},
        ).scalar()
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{TEST_DB_NAME}"'))
    admin_engine.dispose()


_ensure_test_database()
engine = create_engine(TEST_DATABASE_URL)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session", autouse=True)
def _create_schema():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def db():
    session = TestingSessionLocal()
    # clean slate for every test
    session.execute(text("TRUNCATE TABLE posts, users RESTART IDENTITY CASCADE"))
    session.commit()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture(autouse=True)
def _no_smtp(monkeypatch):
    """Stop the register endpoint from making a real SMTP connection."""

    class _FakeEmail:
        def __init__(self, *args, **kwargs):
            pass

        async def sendVerificationCode(self):
            return None

    monkeypatch.setattr(auth_router, "Email", _FakeEmail)


@pytest.fixture()
def client(db):
    def _override_get_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[get_db] = _override_get_db
    # raise_server_exceptions=False so a buggy 500 is returned as a response
    # instead of bubbling up as an exception (lets us assert on status code).
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
    app.dependency_overrides.clear()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_user(db, email="user@example.com", name="Test User",
              password=DEFAULT_PASSWORD, verified=True, role="user"):
    user = models.User(
        name=name,
        email=email,
        password=utils.hash_password(password),
        photo="default.png",
        verified=verified,
        role=role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def auth_headers(client, email="user@example.com", password=DEFAULT_PASSWORD):
    resp = client.post("/api/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def valid_register_payload(email="new@example.com"):
    return {
        "name": "New User",
        "email": email,
        "photo": "avatar.png",
        "password": DEFAULT_PASSWORD,
        "passwordConfirm": DEFAULT_PASSWORD,
    }


def valid_post_payload():
    return {
        "title": "My Title",
        "content": "Some content",
        "category": "news",
        "image": "image.png",
    }


def make_post(client, headers, **overrides):
    payload = valid_post_payload()
    payload.update(overrides)
    resp = client.post("/api/posts/", json=payload, headers=headers)
    assert resp.status_code == 201, resp.text
    return resp.json()


# --------------------------------------------------------------------------- #
# 1. GET /api/healthchecker
# --------------------------------------------------------------------------- #
class TestHealthChecker:
    def test_happy_path(self, client):
        resp = client.get("/api/healthchecker")
        assert resp.status_code == 200
        assert resp.json() == {"message": "Hello World"}


# --------------------------------------------------------------------------- #
# 2. POST /api/auth/register
# --------------------------------------------------------------------------- #
class TestRegister:
    def test_happy_path(self, client):
        resp = client.post("/api/auth/register", json=valid_register_payload())
        assert resp.status_code == 201
        assert resp.json()["status"] == "success"

    def test_duplicate_email_conflict(self, client, db):
        make_user(db, email="dup@example.com")
        payload = valid_register_payload(email="dup@example.com")
        resp = client.post("/api/auth/register", json=payload)
        assert resp.status_code == 409

    def test_password_mismatch(self, client):
        payload = valid_register_payload()
        payload["passwordConfirm"] = "different1"
        resp = client.post("/api/auth/register", json=payload)
        assert resp.status_code == 400

    def test_weak_password_rejected(self, client):
        payload = valid_register_payload()
        payload["password"] = "short"
        payload["passwordConfirm"] = "short"
        resp = client.post("/api/auth/register", json=payload)
        assert resp.status_code == 422

    def test_missing_fields(self, client):
        resp = client.post("/api/auth/register", json={"email": "x@example.com"})
        assert resp.status_code == 422


# --------------------------------------------------------------------------- #
# 3. POST /api/auth/login
# --------------------------------------------------------------------------- #
class TestLogin:
    def test_happy_path(self, client, db):
        make_user(db, email="login@example.com")
        resp = client.post("/api/auth/login",
                           json={"email": "login@example.com", "password": DEFAULT_PASSWORD})
        assert resp.status_code == 200
        assert resp.json()["access_token"]

    def test_wrong_password(self, client, db):
        make_user(db, email="login@example.com")
        resp = client.post("/api/auth/login",
                           json={"email": "login@example.com", "password": "wrongpass1"})
        assert resp.status_code == 400

    def test_unknown_email(self, client):
        resp = client.post("/api/auth/login",
                           json={"email": "nobody@example.com", "password": DEFAULT_PASSWORD})
        assert resp.status_code == 400

    def test_unverified_user(self, client, db):
        make_user(db, email="unv@example.com", verified=False)
        resp = client.post("/api/auth/login",
                           json={"email": "unv@example.com", "password": DEFAULT_PASSWORD})
        assert resp.status_code == 401

    def test_missing_fields(self, client):
        resp = client.post("/api/auth/login", json={"email": "x@example.com"})
        assert resp.status_code == 422

    @pytest.mark.skip(reason="GAP (High): no rate limiting / lockout on login. "
                             "Brute-force protection requires an infrastructure "
                             "change (e.g. slowapi / Redis counter) before it can "
                             "be tested. Placeholder documenting the untested gap.")
    def test_login_rate_limit_enforced(self, client, db):
        make_user(db, email="brute@example.com")
        # Desired behaviour: after N failed attempts the endpoint should return
        # 429 Too Many Requests. No such limiter exists today.
        last = None
        for _ in range(20):
            last = client.post("/api/auth/login",
                               json={"email": "brute@example.com", "password": "bad"})
        assert last.status_code == 429


# --------------------------------------------------------------------------- #
# 4. GET /api/auth/refresh
# --------------------------------------------------------------------------- #
class TestRefresh:
    def test_happy_path_with_cookie(self, client, db):
        make_user(db, email="refresh@example.com")
        login = client.post("/api/auth/login",
                            json={"email": "refresh@example.com", "password": DEFAULT_PASSWORD})
        assert login.status_code == 200
        # login set the refresh_token cookie on the client's cookie jar
        resp = client.get("/api/auth/refresh")
        assert resp.status_code == 200
        assert resp.json()["access_token"]

    def test_missing_refresh_token(self, client):
        resp = client.get("/api/auth/refresh")
        assert resp.status_code == 400


# --------------------------------------------------------------------------- #
# 5. GET /api/auth/logout
# --------------------------------------------------------------------------- #
class TestLogout:
    def test_happy_path(self, client, db):
        make_user(db, email="logout@example.com")
        headers = auth_headers(client, "logout@example.com")
        resp = client.get("/api/auth/logout", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["status"] == "success"

    def test_requires_auth(self, client):
        resp = client.get("/api/auth/logout")
        assert resp.status_code == 401


# --------------------------------------------------------------------------- #
# 6. GET /api/auth/verifyemail/{token}
# --------------------------------------------------------------------------- #
class TestVerifyEmail:
    def test_happy_path(self, client, db):
        token_hex = "aa" * 10
        code = hashlib.sha256()
        code.update(bytes.fromhex(token_hex))
        user = make_user(db, email="verify@example.com", verified=False)
        user.verification_code = code.hexdigest()
        db.commit()
        resp = client.get(f"/api/auth/verifyemail/{token_hex}")
        assert resp.status_code == 200
        assert resp.json()["status"] == "success"

    def test_unknown_token_forbidden(self, client):
        token_hex = "bb" * 10  # valid hex, but no user has this code
        resp = client.get(f"/api/auth/verifyemail/{token_hex}")
        assert resp.status_code == 403


# --------------------------------------------------------------------------- #
# 7. GET /api/users/me
# --------------------------------------------------------------------------- #
class TestGetMe:
    def test_happy_path(self, client, db):
        make_user(db, email="me@example.com")
        headers = auth_headers(client, "me@example.com")
        resp = client.get("/api/users/me", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["email"] == "me@example.com"

    def test_requires_auth(self, client):
        resp = client.get("/api/users/me")
        assert resp.status_code == 401


# --------------------------------------------------------------------------- #
# 8. GET /api/posts/
# --------------------------------------------------------------------------- #
class TestListPosts:
    def test_happy_path(self, client, db):
        make_user(db, email="lister@example.com")
        headers = auth_headers(client, "lister@example.com")
        make_post(client, headers)
        resp = client.get("/api/posts/", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["results"] == 1

    def test_requires_auth(self, client):
        resp = client.get("/api/posts/")
        assert resp.status_code == 401


# --------------------------------------------------------------------------- #
# 9. POST /api/posts/
# --------------------------------------------------------------------------- #
class TestCreatePost:
    def test_happy_path(self, client, db):
        make_user(db, email="creator@example.com")
        headers = auth_headers(client, "creator@example.com")
        resp = client.post("/api/posts/", json=valid_post_payload(), headers=headers)
        assert resp.status_code == 201
        assert resp.json()["title"] == "My Title"

    def test_requires_auth(self, client):
        resp = client.post("/api/posts/", json=valid_post_payload())
        assert resp.status_code == 401

    def test_missing_fields_returns_422(self, client, db):
        make_user(db, email="creator@example.com")
        headers = auth_headers(client, "creator@example.com")
        resp = client.post("/api/posts/", json={"title": "only title"}, headers=headers)
        assert resp.status_code == 422

    def test_empty_fields_returns_422(self, client, db):
        """Empty strings should be rejected. Currently the schema has no
        min_length constraint, so empty values are accepted -> documents the
        missing-input-validation gap."""
        make_user(db, email="creator@example.com")
        headers = auth_headers(client, "creator@example.com")
        payload = {"title": "", "content": "", "category": "", "image": ""}
        resp = client.post("/api/posts/", json=payload, headers=headers)
        if resp.status_code == 201:
            pytest.xfail("GAP (Medium): schema accepts empty strings for post "
                         "fields (no min_length validation).")
        assert resp.status_code == 422


# --------------------------------------------------------------------------- #
# 10. PUT /api/posts/{id}
# --------------------------------------------------------------------------- #
class TestUpdatePost:
    def test_happy_path(self, client, db):
        make_user(db, email="owner@example.com")
        headers = auth_headers(client, "owner@example.com")
        post = make_post(client, headers)
        resp = client.put(f"/api/posts/{post['id']}",
                          json={"title": "Updated"}, headers=headers)
        assert resp.status_code == 200

    def test_requires_auth(self, client):
        resp = client.put(f"/api/posts/{uuid.uuid4()}", json={"title": "x"})
        assert resp.status_code == 401

    @pytest.mark.xfail(reason="BUG (High): update_post raises HTTPException with "
                              "status_code=200 for a missing post; should be 404.",
                       strict=True)
    def test_not_found_returns_404(self, client, db):
        make_user(db, email="owner@example.com")
        headers = auth_headers(client, "owner@example.com")
        resp = client.put(f"/api/posts/{uuid.uuid4()}",
                          json={"title": "x"}, headers=headers)
        assert resp.status_code == 404


# --------------------------------------------------------------------------- #
# 11. GET /api/posts/{id}
# --------------------------------------------------------------------------- #
class TestGetPost:
    def test_happy_path(self, client, db):
        make_user(db, email="owner@example.com")
        headers = auth_headers(client, "owner@example.com")
        post = make_post(client, headers)
        resp = client.get(f"/api/posts/{post['id']}", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["id"] == post["id"]

    def test_not_found(self, client, db):
        make_user(db, email="owner@example.com")
        headers = auth_headers(client, "owner@example.com")
        resp = client.get(f"/api/posts/{uuid.uuid4()}", headers=headers)
        assert resp.status_code == 404

    def test_requires_auth(self, client):
        resp = client.get(f"/api/posts/{uuid.uuid4()}")
        assert resp.status_code == 401

    @pytest.mark.xfail(reason="BUG (Medium): a malformed UUID path param triggers a "
                              "DB DataError -> 500; should be a 400/422 client error.",
                       strict=True)
    def test_invalid_uuid_returns_400(self, client, db):
        make_user(db, email="owner@example.com")
        headers = auth_headers(client, "owner@example.com")
        resp = client.get("/api/posts/not-a-uuid", headers=headers)
        assert resp.status_code == 400


# --------------------------------------------------------------------------- #
# 12. DELETE /api/posts/{id}
# --------------------------------------------------------------------------- #
class TestDeletePost:
    def test_happy_path(self, client, db):
        make_user(db, email="owner@example.com")
        headers = auth_headers(client, "owner@example.com")
        post = make_post(client, headers)
        resp = client.delete(f"/api/posts/{post['id']}", headers=headers)
        assert resp.status_code == 204

    def test_not_found(self, client, db):
        make_user(db, email="owner@example.com")
        headers = auth_headers(client, "owner@example.com")
        resp = client.delete(f"/api/posts/{uuid.uuid4()}", headers=headers)
        assert resp.status_code == 404

    def test_requires_auth(self, client):
        resp = client.delete(f"/api/posts/{uuid.uuid4()}")
        assert resp.status_code == 401


# --------------------------------------------------------------------------- #
# IDOR — a user must not read/modify another user's posts
# --------------------------------------------------------------------------- #
class TestIDOR:
    def _two_users_and_post(self, client, db):
        make_user(db, email="alice@example.com", name="Alice")
        make_user(db, email="bob@example.com", name="Bob")
        alice = auth_headers(client, "alice@example.com")
        bob = auth_headers(client, "bob@example.com")
        post = make_post(client, alice, title="Alice secret")
        return alice, bob, post

    def test_update_other_users_post_forbidden(self, client, db):
        _, bob, post = self._two_users_and_post(client, db)
        resp = client.put(f"/api/posts/{post['id']}",
                          json={"title": "hacked"}, headers=bob)
        assert resp.status_code == 403

    def test_delete_other_users_post_forbidden(self, client, db):
        _, bob, post = self._two_users_and_post(client, db)
        resp = client.delete(f"/api/posts/{post['id']}", headers=bob)
        assert resp.status_code == 403

    @pytest.mark.xfail(reason="BUG (High/IDOR): GET /api/posts/{id} performs no "
                              "ownership check; user B can read user A's post.",
                       strict=True)
    def test_read_other_users_post_forbidden(self, client, db):
        _, bob, post = self._two_users_and_post(client, db)
        resp = client.get(f"/api/posts/{post['id']}", headers=bob)
        assert resp.status_code in (403, 404)

    @pytest.mark.xfail(reason="BUG (High/IDOR): GET /api/posts/ returns every "
                              "user's posts; the list is not scoped to the caller.",
                       strict=True)
    def test_list_scoped_to_caller(self, client, db):
        _, bob, _post = self._two_users_and_post(client, db)
        resp = client.get("/api/posts/", headers=bob)
        assert resp.status_code == 200
        assert resp.json()["results"] == 0
