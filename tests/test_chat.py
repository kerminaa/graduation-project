"""Doctor chat: run with  pytest  (no model files needed)."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lungcare import chat
from lungcare.chat import ChatError, ChatStore
from lungcare.chat_routes import COOKIE, make_router


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "PBKDF2_ROUNDS", 1000)          # keep the tests fast
    s = ChatStore(tmp_path / "chat.db")
    s.add_doctor("sara", "Dr. Sara Ali", "correct horse")
    return s


@pytest.fixture
def web(store):
    app = FastAPI()
    app.include_router(make_router(store))
    return TestClient(app)


def doctor_client(web):
    r = web.post("/api/doctor/login", json={"username": "sara", "password": "correct horse"})
    assert r.status_code == 200 and r.json()["name"] == "Dr. Sara Ali"
    return web


def test_passwords_and_codes_are_not_stored_in_plain_text(store, tmp_path):
    code = store.start()
    token = store.login("sara", "correct horse")
    raw = (tmp_path / "chat.db").read_bytes()
    for secret in (b"correct horse", code.encode(), token.encode()):
        assert secret not in raw


def test_wrong_password_and_disabled_doctor_cannot_sign_in(store):
    assert store.login("sara", "wrong password") is None
    assert store.login("nobody", "correct horse") is None
    store.set_active("sara", False)
    assert store.login("sara", "correct horse") is None


def test_no_duplicate_or_weak_doctor_accounts(store):
    with pytest.raises(ChatError):
        store.add_doctor("Sara", "Someone else", "another password")
    with pytest.raises(ChatError):
        store.add_doctor("omar", "Dr. Omar", "short")


def test_anonymous_user_and_doctor_can_talk(web):
    code = web.post("/api/chat/start").json()["code"]
    me = {"X-Chat-Code": code}
    assert web.post("/api/chat/send", json={"text": "Is my result serious?"}, headers=me).status_code == 200

    doc = doctor_client(web)
    chats = doc.get("/api/doctor/chats").json()["chats"]
    assert len(chats) == 1 and chats[0]["waiting"]
    cid = chats[0]["id"]
    assert doc.post(f"/api/doctor/chats/{cid}/reply", json={"text": "Please see a doctor today."}).status_code == 200
    assert not doc.get("/api/doctor/chats").json()["chats"][0]["waiting"]

    doc.cookies.clear()
    msgs = web.get("/api/chat/messages", headers=me).json()["messages"]
    assert [(m["sender"], m["text"]) for m in msgs] == [("user", "Is my result serious?"),
                                                       ("doctor", "Please see a doctor today.")]
    assert msgs[1]["doctor"] == "Dr. Sara Ali"
    assert len(web.get(f"/api/chat/messages?after={msgs[0]['id']}", headers=me).json()["messages"]) == 1


def test_user_can_share_their_result(web):
    me = {"X-Chat-Code": web.post("/api/chat/start").json()["code"]}
    img = "data:image/jpeg;base64,AAAA"
    r = web.post("/api/chat/share", json={"label": "Pneumonia", "confidence": 0.91, "report": "CHEST X-RAY REPORT",
                                         "image": img}, headers=me)
    assert r.status_code == 200
    m = web.get("/api/chat/messages", headers=me).json()["messages"][0]
    assert m["kind"] == "result" and "Pneumonia (91% confidence)" in m["text"] and m["image"] == img
    bad = web.post("/api/chat/share", json={"label": "Pneumonia", "confidence": 0.9, "report": "x",
                                           "image": "javascript:alert(1)"}, headers=me)
    assert bad.status_code == 200
    assert web.get("/api/chat/messages", headers=me).json()["messages"][1]["image"] is None


def test_chats_are_private(web):
    a = {"X-Chat-Code": web.post("/api/chat/start").json()["code"]}
    web.post("/api/chat/send", json={"text": "secret"}, headers=a)
    assert web.get("/api/chat/messages", headers={"X-Chat-Code": "guess"}).status_code == 404
    assert web.get("/api/chat/messages").status_code == 404
    # without signing in, nobody can see the list or answer
    assert web.get("/api/doctor/chats").status_code == 401
    assert web.post("/api/doctor/chats/1/reply", json={"text": "hi"}).status_code == 401
    web.cookies.set(COOKIE, "made-up-token")
    assert web.get("/api/doctor/chats").status_code == 401


def test_sign_out_ends_the_session(web):
    doc = doctor_client(web)
    token = doc.cookies.get(COOKIE)
    doc.post("/api/doctor/logout")
    doc.cookies.set(COOKIE, token)
    assert doc.get("/api/doctor/me").status_code == 401


def test_repeated_wrong_passwords_lock_the_account_for_a_while(web):
    for _ in range(5):
        assert web.post("/api/doctor/login", json={"username": "sara", "password": "nope"}).status_code == 401
    assert web.post("/api/doctor/login", json={"username": "sara", "password": "correct horse"}).status_code == 429


def test_empty_or_long_messages_are_refused(web):
    me = {"X-Chat-Code": web.post("/api/chat/start").json()["code"]}
    assert web.post("/api/chat/send", json={"text": "   "}, headers=me).status_code == 400
    assert web.post("/api/chat/send", json={"text": "x" * 2001}, headers=me).status_code == 400


def test_closing_and_reopening_a_chat(web, store):
    me = {"X-Chat-Code": web.post("/api/chat/start").json()["code"]}
    web.post("/api/chat/send", json={"text": "hello"}, headers=me)
    doc = doctor_client(web)
    cid = doc.get("/api/doctor/chats").json()["chats"][0]["id"]
    doc.post(f"/api/doctor/chats/{cid}/close")
    doc.cookies.clear()
    assert web.get("/api/chat/messages", headers=me).json()["status"] == "closed"
    web.post("/api/chat/send", json={"text": "one more question"}, headers=me)
    assert web.get("/api/chat/messages", headers=me).json()["status"] == "open"


def test_first_account_only_from_this_computer_and_only_once(store, web, monkeypatch, tmp_path):
    empty = FastAPI()
    empty.include_router(make_router(ChatStore(tmp_path / "empty.db")))
    c = TestClient(empty)
    new = {"username": "admin", "name": "Dr. Admin", "password": "long enough"}
    assert c.get("/api/doctor/setup").json() == {"needed": True}
    assert c.post("/api/doctor/setup", json=new).status_code == 403          # the test client is not "local"
    import lungcare.chat_routes as routes
    monkeypatch.setattr(routes, "LOCAL", ("testclient",))
    assert c.post("/api/doctor/setup", json=new).status_code == 200
    assert c.get("/api/doctor/me").json()["admin"] is True                     # and signed in
    assert c.get("/api/doctor/setup").json() == {"needed": False}
    assert c.post("/api/doctor/setup", json={**new, "username": "second"}).status_code == 400
    assert web.post("/api/doctor/setup", json=new).status_code == 400          # store already has a doctor


def test_only_admins_manage_doctor_accounts(store, web):
    doc = doctor_client(web)                                                   # sara is the first, so an admin
    assert doc.post("/api/doctor/accounts", json={"username": "omar", "name": "Dr. Omar",
                                                  "password": "password 2"}).status_code == 200
    names = [d["username"] for d in doc.get("/api/doctor/accounts").json()["doctors"]]
    assert names == ["omar", "sara"]
    assert doc.post("/api/doctor/accounts/sara/active", json={"active": False}).status_code == 400   # not yourself

    doc.post("/api/doctor/logout")
    assert web.post("/api/doctor/login", json={"username": "omar", "password": "password 2"}).status_code == 200
    assert web.get("/api/doctor/me").json()["admin"] is False
    assert web.get("/api/doctor/accounts").status_code == 403
    assert web.post("/api/doctor/accounts", json={"username": "x", "name": "X", "password": "password 3"}).status_code == 403

    store.set_active("omar", False)                                            # disabled: signed out
    assert web.get("/api/doctor/me").status_code == 401


def test_older_database_gets_an_admin(tmp_path, monkeypatch):
    import sqlite3
    monkeypatch.setattr(chat, "PBKDF2_ROUNDS", 1000)
    db = sqlite3.connect(tmp_path / "old.db")
    db.executescript("""CREATE TABLE doctors (id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
        salt BLOB NOT NULL, pw_hash BLOB NOT NULL, active INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL);
        INSERT INTO doctors (username, name, salt, pw_hash, created) VALUES ('a', 'A', x'00', x'00', 1), ('b', 'B', x'00', x'00', 2);""")
    db.commit(); db.close()
    doctors = {d["username"]: d["admin"] for d in ChatStore(tmp_path / "old.db").list_doctors()}
    assert doctors == {"a": 1, "b": 0}


def test_unreadable_xray_can_be_sent_to_a_doctor_without_a_result(store):
    code = store.start()
    web_app = FastAPI(); web_app.include_router(make_router(store)); web = TestClient(web_app)
    me = {"X-Chat-Code": code}
    pic = "data:image/jpeg;base64,/9j/AAAA"
    r = web.post("/api/chat/share", json={"label": "Not readable", "confidence": 0, "report": "", "image": pic}, headers=me)
    assert r.status_code == 200
    msgs = web.get("/api/chat/messages?after=0", headers=me).json()["messages"]
    assert msgs[-1]["image"] == pic and "could not read" in msgs[-1]["text"] and "%" not in msgs[-1]["text"]
    r = web.post("/api/chat/share", json={"label": "Not readable", "confidence": 0, "report": ""}, headers=me)
    assert r.status_code == 400                                   # nothing to share without the picture
