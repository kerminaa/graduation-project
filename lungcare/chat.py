"""Chat between an anonymous user and a real, logged-in doctor.

Everything is kept in one SQLite file (Python's built-in sqlite3, nothing to install).
- There is no public sign-up. The first doctor account (an admin) is made on this computer, on the doctors'
  page or with manage_doctors.py. After that, only signed-in admins can add or disable doctor accounts.
- Passwords are stored as salted PBKDF2 hashes, never as plain text.
- A user is known only by a random chat code. A doctor's sign-in is a random token in a cookie.
  The database keeps only SHA-256 hashes of codes and tokens, so a copied database cannot be used
  to read someone's chat or to sign in as a doctor.
"""
import hashlib
import hmac
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

MAX_TEXT = 2000
MAX_REPORT = 10000
MAX_IMAGE = 3_000_000
SESSION_HOURS = 12
PBKDF2_ROUNDS = 600_000
JPEG_PREFIX = "data:image/jpeg;base64,"

SCHEMA = """
CREATE TABLE IF NOT EXISTS doctors (
    id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
    salt BLOB NOT NULL, pw_hash BLOB NOT NULL, active INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL,
    admin INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY, doctor_id INTEGER NOT NULL REFERENCES doctors(id) ON DELETE CASCADE,
    expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY, code_hash TEXT UNIQUE NOT NULL, status TEXT NOT NULL DEFAULT 'open',
    created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    sender TEXT NOT NULL, doctor_id INTEGER REFERENCES doctors(id), kind TEXT NOT NULL DEFAULT 'text',
    text TEXT NOT NULL, image TEXT, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS messages_by_chat ON messages(conversation_id, id);
"""


class ChatError(Exception):
    """A request the chat cannot accept. The message is safe to show to the user."""


def _sha(value):
    """SHA-256 hash of a code or token (only the hash is stored)."""
    return hashlib.sha256(value.encode()).hexdigest()


def _hash_password(password, salt):
    """Slow salted hash of a password."""
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ROUNDS)


def _check_password(password):
    """Stop if the password is too short."""
    if len(password or "") < 8:
        raise ChatError("Use a password of at least 8 characters.")


def _clean_text(text, limit=MAX_TEXT):
    """Trimmed message text; stops if it is empty or too long."""
    text = (text or "").strip()
    if not text:
        raise ChatError("Write a message first.")
    if len(text) > limit:
        raise ChatError(f"Messages can be at most {limit} characters.")
    return text


def _is_jpeg(image):
    """True if image is a JPEG data URL that is not too big."""
    return isinstance(image, str) and image.startswith(JPEG_PREFIX) and len(image) <= MAX_IMAGE


class ChatStore:
    """All chat data, kept in one SQLite file."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(SCHEMA)
            if "admin" not in [r["name"] for r in db.execute("PRAGMA table_info(doctors)")]:
                db.execute("ALTER TABLE doctors ADD COLUMN admin INTEGER NOT NULL DEFAULT 0")
            if not db.execute("SELECT 1 FROM doctors WHERE admin = 1").fetchone():
                db.execute("UPDATE doctors SET admin = 1 WHERE id = (SELECT MIN(id) FROM doctors)")

    @contextmanager
    def _db(self):
        """Open the database, save the changes when done, and close it."""
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _doctor_id(self, db, username):
        """id of the doctor with this username; stops if there is none."""
        row = db.execute("SELECT id FROM doctors WHERE username = ?", ((username or "").strip().lower(),)).fetchone()
        if not row:
            raise ChatError("No doctor has that username.")
        return row["id"]

    # ---------- doctor accounts ----------
    def has_doctors(self):
        """True once any doctor account exists."""
        with self._db() as db:
            return db.execute("SELECT 1 FROM doctors").fetchone() is not None

    def add_doctor(self, username, name, password, admin=False, only_if_first=False):
        """Make a doctor account. The first account is always an admin."""
        username, name = (username or "").strip().lower(), (name or "").strip()
        if not username or not name:
            raise ChatError("A doctor needs a username and a name.")
        _check_password(password)
        salt = secrets.token_bytes(16)
        try:
            with self._db() as db:
                first = not db.execute("SELECT 1 FROM doctors").fetchone()
                if only_if_first and not first:
                    raise ChatError("The first doctor account already exists. Please sign in.")
                db.execute("INSERT INTO doctors (username, name, salt, pw_hash, created, admin) VALUES (?, ?, ?, ?, ?, ?)",
                           (username, name, salt, _hash_password(password, salt), time.time(), int(bool(admin or first))))
        except sqlite3.IntegrityError:
            raise ChatError(f"The username '{username}' is already taken.")

    def set_password(self, username, password):
        """New password; the doctor is signed out everywhere."""
        _check_password(password)
        salt = secrets.token_bytes(16)
        with self._db() as db:
            doctor_id = self._doctor_id(db, username)
            db.execute("UPDATE doctors SET salt = ?, pw_hash = ? WHERE id = ?",
                       (salt, _hash_password(password, salt), doctor_id))
            db.execute("DELETE FROM sessions WHERE doctor_id = ?", (doctor_id,))

    def set_active(self, username, active):
        """Allow or stop a doctor's sign-in."""
        with self._db() as db:
            doctor_id = self._doctor_id(db, username)
            db.execute("UPDATE doctors SET active = ? WHERE id = ?", (int(bool(active)), doctor_id))
            if not active:
                db.execute("DELETE FROM sessions WHERE doctor_id = ?", (doctor_id,))

    def list_doctors(self):
        """All doctor accounts, by username."""
        with self._db() as db:
            return [dict(r) for r in db.execute("SELECT username, name, active, admin FROM doctors ORDER BY username")]

    def login(self, username, password):
        """Returns a new sign-in token, or None if the username or password is wrong."""
        with self._db() as db:
            row = db.execute("SELECT * FROM doctors WHERE username = ?", ((username or "").strip().lower(),)).fetchone()
            salt = row["salt"] if row else b"0" * 16
            ok = hmac.compare_digest(_hash_password(password or "", salt), row["pw_hash"] if row else b"")
            if not (row and ok and row["active"]):
                return None
            token = secrets.token_urlsafe(32)
            db.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
            db.execute("INSERT INTO sessions VALUES (?, ?, ?)",
                       (_sha(token), row["id"], time.time() + SESSION_HOURS * 3600))
            return token

    def doctor_for(self, token):
        """The signed-in doctor for a token, or None."""
        if not token:
            return None
        with self._db() as db:
            row = db.execute("""SELECT d.id, d.username, d.name, d.admin FROM sessions s JOIN doctors d ON d.id = s.doctor_id
                                WHERE s.token_hash = ? AND s.expires > ? AND d.active = 1""",
                             (_sha(token), time.time())).fetchone()
            return dict(row) if row else None

    def logout(self, token):
        """Forget this sign-in."""
        with self._db() as db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (_sha(token or ""),))

    # ---------- conversations ----------
    def start(self):
        """A new anonymous chat. The code is shown to the user once and only its hash is kept."""
        code = secrets.token_urlsafe(18)
        now = time.time()
        with self._db() as db:
            db.execute("INSERT INTO conversations (code_hash, created, updated) VALUES (?, ?, ?)", (_sha(code), now, now))
        return code

    def chat_id(self, code):
        """Chat number for a chat code, or None."""
        if not code:
            return None
        with self._db() as db:
            row = db.execute("SELECT id FROM conversations WHERE code_hash = ?", (_sha(code.strip()),)).fetchone()
            return row["id"] if row else None

    def _add(self, chat_id, sender, text, kind="text", image=None, doctor_id=None):
        """Save one message. A new message from the user reopens a closed chat."""
        now = time.time()
        with self._db() as db:
            if not db.execute("SELECT 1 FROM conversations WHERE id = ?", (chat_id,)).fetchone():
                raise ChatError("This chat does not exist.")
            cur = db.execute("""INSERT INTO messages (conversation_id, sender, doctor_id, kind, text, image, created)
                                VALUES (?, ?, ?, ?, ?, ?, ?)""", (chat_id, sender, doctor_id, kind, text, image, now))
            db.execute("UPDATE conversations SET updated = ?, status = COALESCE(?, status) WHERE id = ?",
                       (now, "open" if sender == "user" else None, chat_id))
            return cur.lastrowid

    def user_says(self, chat_id, text):
        """A message from the user."""
        return self._add(chat_id, "user", _clean_text(text))

    def user_shares_result(self, chat_id, label, confidence, report, image=None):
        """The user shares an X-ray result (or an unreadable X-ray) with the doctors."""
        if label == "Not readable":
            if not _is_jpeg(image):
                raise ChatError("There is no X-ray to share.")
            return self._add(chat_id, "user", "Shared X-ray: the app could not read this picture, so it gave "
                             "no result. Please look at it.", kind="result", image=image)
        if label not in ("Pneumonia", "Normal"):
            raise ChatError("There is no result to share.")
        try:
            pct = round(float(confidence) * 100)
        except (TypeError, ValueError):
            raise ChatError("There is no result to share.")
        report = _clean_text(report, MAX_REPORT)
        image = image if image is None or _is_jpeg(image) else None
        return self._add(chat_id, "user", f"Shared X-ray result: {label} ({pct}% confidence)\n\n{report}",
                         kind="result", image=image)

    def doctor_says(self, chat_id, doctor, text):
        """A reply from a doctor."""
        return self._add(chat_id, "doctor", _clean_text(text), doctor_id=doctor["id"])

    def close(self, chat_id):
        """Mark a chat as finished."""
        with self._db() as db:
            db.execute("UPDATE conversations SET status = 'closed' WHERE id = ?", (chat_id,))

    def messages(self, chat_id, after=0):
        """Chat status and the messages after message number 'after'."""
        with self._db() as db:
            conv = db.execute("SELECT status FROM conversations WHERE id = ?", (chat_id,)).fetchone()
            if not conv:
                raise ChatError("This chat does not exist.")
            rows = db.execute("""SELECT m.id, m.sender, m.kind, m.text, m.image, m.created, d.name AS doctor
                                 FROM messages m LEFT JOIN doctors d ON d.id = m.doctor_id
                                 WHERE m.conversation_id = ? AND m.id > ? ORDER BY m.id""", (chat_id, after))
            return {"status": conv["status"], "messages": [dict(r) for r in rows]}

    def recent_user_messages(self, chat_id, seconds):
        """How many messages the user sent in the last 'seconds' (to stop flooding)."""
        with self._db() as db:
            return db.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ? AND sender = 'user' "
                              "AND created > ?", (chat_id, time.time() - seconds)).fetchone()[0]

    def conversations(self):
        """For the doctors' page: chats waiting for a doctor's reply first, then the newest."""
        with self._db() as db:
            rows = db.execute("""
                SELECT c.id, c.status, c.created, c.updated,
                       (SELECT sender FROM messages WHERE conversation_id = c.id ORDER BY id DESC LIMIT 1) AS last_sender,
                       (SELECT text FROM messages WHERE conversation_id = c.id ORDER BY id DESC LIMIT 1) AS last_text,
                       (SELECT COUNT(*) FROM messages WHERE conversation_id = c.id) AS count
                FROM conversations c""").fetchall()
        out = []
        for r in rows:
            if not r["count"]:
                continue
            r = dict(r)
            r["waiting"] = r["status"] == "open" and r["last_sender"] == "user"
            r["last_text"] = (r["last_text"] or "")[:120]
            out.append(r)
        out.sort(key=lambda c: (not c["waiting"], c["status"] != "open", -c["updated"]))
        return out
