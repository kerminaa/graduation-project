"""LungCare AI web app.

Run:  python app.py   (or press Run in VS Code). The browser opens by itself.
Add --phone to open it on a phone on the same Wi-Fi.
"""
import base64
import io
import json
import socket
import sys
import threading
import webbrowser

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from lungcare import config, hospitals
from lungcare.chat import ChatStore
from lungcare.chat_routes import make_router
from lungcare.localize import limit_size
from lungcare.pipeline import LungsNotFound, LungCarePipeline

STATIC = config.ROOT / "static"
print("Loading models...")
PIPE = LungCarePipeline()
PIPE.warm_up()
print("Models ready | lungs:", "on" if PIPE.unet is not None else "OFF", "| lung crop:", "on" if PIPE.crop else "off")

LOCK = threading.Lock()
app = FastAPI(title="LungCare AI")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.include_router(make_router(ChatStore(config.CHAT_DB)))


def as_data_url(img):
    """PIL image -> JPEG data URL the browser can show (None stays None)."""
    if img is None:
        return None
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    """The users' page."""
    return FileResponse(STATIC / "index.html")


@app.get("/doctor")
def doctor_page():
    """The doctors' page."""
    return FileResponse(STATIC / "doctor.html")


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), name: str = Form(""), age: str = Form(""),
            sex: str = Form("Prefer not to say"), force: bool = Form(False)):
    """Check one uploaded X-ray and return the result, the two pictures and the report."""
    try:
        img = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "That file is not a readable image. Choose a JPG or PNG chest X-ray.")
    age = int(age) if age.strip().isdigit() else None
    try:
        with LOCK:
            r = PIPE.analyze(img, {"name": name.strip(), "age": age, "sex": sex},
                             strict=not force, need_lungs=True)
    except LungsNotFound as e:
        return {"rejected": str(e), "no_lungs": True, "original": as_data_url(limit_size(img))}
    keep = ("label", "confidence", "warnings", "report", "marked")
    return {**{k: r[k] for k in keep},
            **{k: as_data_url(r[k]) for k in ("original", "heatmap")}}


@app.get("/api/metrics")
def metrics():
    """The classifier's saved test results, shown in the app."""
    try:
        return json.loads((config.MODELS_DIR / "classifier_test_metrics.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


@app.get("/api/geocode")
def geocode(q: str):
    """Place name or typed coordinates -> latitude and longitude."""
    try:
        lat, lon, label = hospitals.parse_location(q)
    except hospitals.LocationError as e:
        raise HTTPException(400, str(e))
    return {"lat": lat, "lon": lon, "label": label}


@app.get("/api/hospitals")
def nearby(lat: float, lon: float, radius_km: float = 10):
    """Hospitals near a point, nearest first (at most 100)."""
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise HTTPException(400, "Those coordinates are out of range.")
    try:
        found, note = hospitals.search(lat, lon, min(max(radius_km, 0.5), 50))
    except hospitals.LocationError as e:
        raise HTTPException(502, str(e))
    return {"hospitals": found[:100], "note": note}


def free_port(first=7860, tries=20):
    """7860, or the next free port if an older copy of the app (or another program) is using it."""
    for port in range(first, first + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit(f"Ports {first}-{first + tries - 1} are all in use. Close other copies of the app and try again.")


def local_ip():
    """This computer's address on the Wi-Fi, e.g. 192.168.1.23 (what the phone has to type)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return None


if __name__ == "__main__":
    phone = "--phone" in sys.argv
    port = free_port()
    if port != 7860:
        print(f"Port 7860 is busy (probably an older copy of the app is still running), so port {port} is used.")
    url = f"http://127.0.0.1:{port}"
    print(f"\n  LungCare AI:   {url}\n  Doctors page:  {url}/doctor")
    ip = local_ip() if phone else None
    if ip:
        print(f"\n  ON YOUR PHONE (same Wi-Fi as this computer) open:\n      http://{ip}:{port}"
              f"\n  Doctors page on the phone:  http://{ip}:{port}/doctor"
              "\n  If Windows asks about the firewall, tick 'Private networks' and press Allow."
              "\n  If the phone cannot open it, see 'Test it on your phone' in README.md.")
    elif phone:
        print("\n  Could not find this computer's Wi-Fi address. Is it connected to Wi-Fi?")
    print("\n  Press Ctrl+C to stop.\n")
    threading.Timer(1.5, webbrowser.open, (url,)).start()
    uvicorn.run(app, host="0.0.0.0" if phone else "127.0.0.1", port=port)
