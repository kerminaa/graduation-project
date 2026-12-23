"""Add and manage the doctors who can answer chats from the terminal. There is no public sign-up page.
(The same can be done in the app: the doctors' page lets you make the first account, and admins
can add and disable doctors there under "Doctor accounts".)

    python manage_doctors.py add            add a doctor (asks for username, name and password)
    python manage_doctors.py list           show all doctors
    python manage_doctors.py password USER  set a new password (signs that doctor out everywhere)
    python manage_doctors.py disable USER   stop a doctor from signing in
    python manage_doctors.py enable USER    allow them again
"""
import sys
from getpass import getpass

from lungcare import config
from lungcare.chat import ChatError, ChatStore


def ask_password():
    """Ask for a password twice until both match."""
    while True:
        pw = getpass("Password (at least 8 characters): ")
        if pw == getpass("Type it again: "):
            return pw
        print("The two passwords are different. Try again.")


def main(args):
    """Run one command, e.g. ["add"] or ["disable", "sara"]."""
    store = ChatStore(config.CHAT_DB)
    cmd = args[0] if args else ""
    try:
        if cmd == "add" and len(args) == 1:
            username = input("Username (used to sign in): ")
            name = input("Name shown to users, for example Dr. Sara Ali: ")
            admin = store.has_doctors() and input("Can this doctor add other doctors? (y/n): ").strip().lower() == "y"
            store.add_doctor(username, name, ask_password(), admin=admin)
            print(f"Done. {name} can sign in at http://127.0.0.1:7860/doctor")
        elif cmd == "list" and len(args) == 1:
            doctors = store.list_doctors()
            for d in doctors:
                print(f"{d['username']:<20} {d['name']:<30} {'active' if d['active'] else 'disabled':<9} "
                      f"{'admin' if d['admin'] else ''}")
            if not doctors:
                print("No doctors yet. Add one with:  python manage_doctors.py add")
        elif cmd == "password" and len(args) == 2:
            store.set_password(args[1], ask_password())
            print("Password changed.")
        elif cmd in ("disable", "enable") and len(args) == 2:
            store.set_active(args[1], cmd == "enable")
            print(f"{args[1]} is now {cmd}d.")
        else:
            sys.exit(__doc__)
    except ChatError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main(sys.argv[1:])
