"""Web API for the doctor chat. app.py adds these routes with app.include_router(make_router(store)).

Users send their chat code in the X-Chat-Code header (never in the address, so it does not end up in logs).
Doctors sign in once and get an HttpOnly cookie. The first doctor account can be made on the doctors'
page, but only from this computer and only while there are no accounts. Admins add the other accounts.
Doctor routes accept JSON only, and the cookie is SameSite=Strict, so another website cannot send
messages in a doctor's name.
"""
import time
from collections import defaultdict, deque
from threading import Lock
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Request, Response
from pydantic import BaseModel

from .chat import SESSION_HOURS, ChatError, ChatStore

COOKIE = "lungcare_doctor"
MAX_NEW_CHATS_PER_HOUR = 10
MAX_USER_MESSAGES_PER_MINUTE = 10
MAX_LOGIN_FAILS = 5
LOGIN_LOCK = 300
LOCAL = ("127.0.0.1", "::1", "localhost")


# ---------- what each request must contain ----------
class Text(BaseModel):
    text: str


class Shared(BaseModel):
    label: str
    confidence: float
    report: str
    image: Optional[str] = None


class Login(BaseModel):
    username: str
    password: str


class NewDoctor(BaseModel):
    username: str
    name: str
    password: str
    admin: bool = False


class Active(BaseModel):
    active: bool


class _Limiter:
    """Counts events per key in a sliding time window (kept in memory)."""

    def __init__(self):
        self.events, self.lock = defaultdict(deque), Lock()

    def hit(self, key, limit, seconds, record=True):
        """False if key already had 'limit' events in the last 'seconds'; otherwise counts one (if record)."""
        now = time.time()
        with self.lock:
            q = self.events[key]
            while q and q[0] < now - seconds:
                q.popleft()
            if len(q) >= limit:
                return False
            if record:
                q.append(now)
            return True

    def clear(self, key):
        """Forget all events for key."""
        with self.lock:
            self.events.pop(key, None)


def make_router(store: ChatStore):
    """All chat routes, using this store."""
    r = APIRouter()
    limits = _Limiter()

    def bad(e, status=400):
        """ChatError -> web error with the same message."""
        return HTTPException(status, str(e))

    # ---------- anonymous user ----------
    def user_chat(code, sending=False):
        """Chat number for the user's code; when sending, also checks the message rate."""
        chat = store.chat_id(code)
        if chat is None:
            raise HTTPException(404, "We could not find a chat with that code.")
        if sending and store.recent_user_messages(chat, 60) >= MAX_USER_MESSAGES_PER_MINUTE:
            raise HTTPException(429, "You are sending messages very fast. Please wait a moment.")
        return chat

    @r.post("/api/chat/start")
    def start(request: Request):
        """Start a new anonymous chat and return its code."""
        ip = request.client.host if request.client else "?"
        if not limits.hit("new:" + ip, MAX_NEW_CHATS_PER_HOUR, 3600):
            raise HTTPException(429, "Too many new chats from this connection. Please try again later.")
        return {"code": store.start()}

    @r.get("/api/chat/messages")
    def user_messages(after: int = 0, x_chat_code: str = Header("")):
        """The user reads their chat."""
        return store.messages(user_chat(x_chat_code), after)

    @r.post("/api/chat/send")
    def user_send(body: Text, x_chat_code: str = Header("")):
        """The user sends a message."""
        chat = user_chat(x_chat_code, sending=True)
        try:
            return {"id": store.user_says(chat, body.text)}
        except ChatError as e:
            raise bad(e)

    @r.post("/api/chat/share")
    def user_share(body: Shared, x_chat_code: str = Header("")):
        """The user shares an X-ray result with the doctors."""
        chat = user_chat(x_chat_code, sending=True)
        try:
            return {"id": store.user_shares_result(chat, body.label, body.confidence, body.report, body.image)}
        except ChatError as e:
            raise bad(e)

    # ---------- doctors ----------
    def doctor(request):
        """The signed-in doctor, or a 401 error."""
        d = store.doctor_for(request.cookies.get(COOKIE))
        if not d:
            raise HTTPException(401, "Please sign in again.")
        return d

    def admin(request):
        """The signed-in admin, or an error."""
        d = doctor(request)
        if not d["admin"]:
            raise HTTPException(403, "Only an admin can manage doctor accounts.")
        return d

    def sign_in(token, request, response):
        """Put the sign-in token in a safe cookie."""
        response.set_cookie(COOKIE, token, max_age=SESSION_HOURS * 3600, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https", path="/")
        return {"name": store.doctor_for(token)["name"]}

    @r.post("/api/doctor/login")
    def login(body: Login, request: Request, response: Response):
        """A doctor signs in. Wrong passwords are counted, and 5 lock the username for 5 minutes."""
        key = "login:" + body.username.strip().lower()
        if not limits.hit(key, MAX_LOGIN_FAILS, LOGIN_LOCK, record=False):
            raise HTTPException(429, "Too many wrong attempts. Wait 5 minutes and try again.")
        token = store.login(body.username, body.password)
        if not token:
            limits.hit(key, MAX_LOGIN_FAILS, LOGIN_LOCK)
            raise HTTPException(401, "Wrong username or password.")
        limits.clear(key)
        return sign_in(token, request, response)

    @r.get("/api/doctor/setup")
    def setup_needed():
        """Does the first doctor account still need to be made?"""
        return {"needed": not store.has_doctors()}

    @r.post("/api/doctor/setup")
    def setup(body: NewDoctor, request: Request, response: Response):
        """The very first account (an admin). Only from this computer, so nobody can make it over the network."""
        if not request.client or request.client.host not in LOCAL:
            raise HTTPException(403, "The first doctor account can only be made on the computer running the app.")
        try:
            store.add_doctor(body.username, body.name, body.password, admin=True, only_if_first=True)
        except ChatError as e:
            raise bad(e)
        return sign_in(store.login(body.username, body.password), request, response)

    @r.post("/api/doctor/logout")
    def logout(request: Request, response: Response):
        """A doctor signs out."""
        store.logout(request.cookies.get(COOKIE))
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @r.get("/api/doctor/me")
    def me(request: Request):
        """Who is signed in."""
        d = doctor(request)
        return {"name": d["name"], "username": d["username"], "admin": bool(d["admin"])}

    # ---------- doctor accounts (admins only) ----------
    @r.get("/api/doctor/accounts")
    def accounts(request: Request):
        """Admins: list the doctor accounts."""
        admin(request)
        return {"doctors": store.list_doctors()}

    @r.post("/api/doctor/accounts")
    def add_account(body: NewDoctor, request: Request):
        """Admins: add a doctor account."""
        admin(request)
        try:
            store.add_doctor(body.username, body.name, body.password, admin=body.admin)
        except ChatError as e:
            raise bad(e)
        return {"ok": True}

    @r.post("/api/doctor/accounts/{username}/active")
    def set_active(username: str, body: Active, request: Request):
        """Admins: enable or disable a doctor account (not their own)."""
        if username.strip().lower() == admin(request)["username"] and not body.active:
            raise HTTPException(400, "You cannot disable your own account.")
        try:
            store.set_active(username, body.active)
        except ChatError as e:
            raise bad(e, 404)
        return {"ok": True}

    # ---------- chats ----------
    @r.get("/api/doctor/chats")
    def chats(request: Request):
        """Doctors: all chats, the ones waiting for a reply first."""
        doctor(request)
        return {"chats": store.conversations()}

    @r.get("/api/doctor/chats/{chat}/messages")
    def doctor_messages(chat: int, request: Request, after: int = 0):
        """Doctors: read one chat."""
        doctor(request)
        try:
            return store.messages(chat, after)
        except ChatError as e:
            raise bad(e, 404)

    @r.post("/api/doctor/chats/{chat}/reply")
    def reply(chat: int, body: Text, request: Request):
        """Doctors: reply in a chat."""
        d = doctor(request)
        try:
            return {"id": store.doctor_says(chat, d, body.text)}
        except ChatError as e:
            raise bad(e)

    @r.post("/api/doctor/chats/{chat}/close")
    def close(chat: int, request: Request):
        """Doctors: close a chat."""
        doctor(request)
        store.close(chat)
        return {"ok": True}

    return r
