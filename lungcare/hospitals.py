"""Hospitals near a point, from OpenStreetMap (free, no API key)."""
import math
import re

import requests

CONTACT = ""
USER_AGENT = f"LungCareGraduationProject/1.0 (student project) {CONTACT}".strip()
HEADERS = {"User-Agent": USER_AGENT}
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URLS = ["https://overpass.private.coffee/api/interpreter",
                 "https://overpass-api.de/api/interpreter",
                 "https://ovp.dresel.systems/api/interpreter"]
BACKUP_NOTE = "Backup search used: the list may be incomplete."
_cache = {}
_COORDS = re.compile(r"^\s*(-?\d{1,2}(?:\.\d+)?)\s*[,; ]\s*(-?\d{1,3}(?:\.\d+)?)\s*$")


class LocationError(Exception):
    """The message is safe to show to the user."""


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance in km between two points on Earth."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def parse_location(text):
    """'30.04, 31.23' or a place name -> (lat, lon, label)."""
    text = (text or "").strip()
    if not text:
        raise LocationError("Enter a city or address, or use your location.")
    m = _COORDS.match(text)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return lat, lon, f"{lat:.4f}, {lon:.4f}"
        raise LocationError("Those coordinates are out of range.")
    try:
        r = requests.get(NOMINATIM_URL, params={"q": text, "format": "jsonv2", "limit": 1},
                         headers=HEADERS, timeout=10)
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError) as e:
        raise LocationError("The place search is not reachable. Click on the map instead.") from e
    if not data:
        raise LocationError(f"Could not find '{text}'. Try a bigger place name.")
    return float(data[0]["lat"]), float(data[0]["lon"]), data[0].get("display_name", text)


def parse_elements(elements, lat, lon):
    """OpenStreetMap elements -> hospitals sorted by distance, duplicates merged."""
    found = []
    for el in elements:
        tags = el.get("tags", {})
        point = el if el.get("type") == "node" else (el.get("center") or {})
        la, lo = point.get("lat"), point.get("lon")
        name = tags.get("name:en") or tags.get("name")
        if la is None or lo is None or not name:
            continue
        street = " ".join(x for x in (tags.get("addr:housenumber"), tags.get("addr:street")) if x)
        found.append({
            "name": name, "lat": la, "lon": lo, "distance_km": haversine_km(lat, lon, la, lo),
            "address": ", ".join(x for x in (street, tags.get("addr:city")) if x),
            "phone": tags.get("phone") or tags.get("contact:phone") or "",
            "emergency": tags.get("emergency") == "yes",
        })
    found.sort(key=lambda h: h["distance_km"])
    unique = []
    for h in found:
        if not any(h["name"].lower() == u["name"].lower()
                   and haversine_km(h["lat"], h["lon"], u["lat"], u["lon"]) < 0.5 for u in unique):
            unique.append(h)
    return unique


def directions_url(h, origin):
    """Google Maps link with directions from origin to hospital h."""
    return (f"https://www.google.com/maps/dir/?api=1&destination={h['lat']},{h['lon']}"
            f"&origin={origin[0]},{origin[1]}")


def _from_overpass(url, lat, lon, radius_km):
    """Hospitals from an Overpass server (the best source)."""
    query = (f'[out:json][timeout:10];nwr["amenity"="hospital"](around:{int(radius_km * 1000)},{lat},{lon});'
             "out center tags;")
    r = requests.post(url, data={"data": query}, headers=HEADERS, timeout=(4, 8))
    r.raise_for_status()
    data = r.json()
    if not data.get("elements") and data.get("remark"):
        raise ValueError(data["remark"])
    return data.get("elements", [])


def _from_nominatim(lat, lon, radius_km):
    """Backup: hospitals from Nominatim, inside a square around the point."""
    dlat = radius_km / 111.0
    dlon = dlat / max(math.cos(math.radians(lat)), 0.1)
    r = requests.get(NOMINATIM_URL, headers=HEADERS, timeout=10, params={
        "q": "hospital", "format": "jsonv2", "limit": 40, "bounded": 1,
        "viewbox": f"{lon - dlon},{lat + dlat},{lon + dlon},{lat - dlat}"})
    r.raise_for_status()
    return [{"type": "node", "lat": float(i["lat"]), "lon": float(i["lon"]),
             "tags": {"name": i.get("name"), "addr:street": i.get("display_name", "")}}
            for i in r.json() if i.get("type") == "hospital"]


def _from_photon(lat, lon, radius_km):
    """Backup: hospitals from Photon, near the point."""
    r = requests.get("https://photon.komoot.io/api/", headers=HEADERS, timeout=8,
                     params={"q": "hospital", "osm_tag": "amenity:hospital", "lat": lat, "lon": lon, "limit": 50})
    r.raise_for_status()
    return [{"type": "node", "lat": f["geometry"]["coordinates"][1], "lon": f["geometry"]["coordinates"][0],
             "tags": {"name": f["properties"].get("name"), "addr:street": f["properties"].get("street"),
                      "addr:city": f["properties"].get("city")}}
            for f in r.json()["features"]]


def search(lat, lon, radius_km):
    """(hospitals nearest first, note). Tries each map server, a simpler search, then an earlier result."""
    key = (round(lat, 3), round(lon, 3), round(radius_km, 1))
    attempts = [(lambda u=u: _from_overpass(u, lat, lon, radius_km), "") for u in OVERPASS_URLS]
    attempts.append((lambda: _from_photon(lat, lon, radius_km), BACKUP_NOTE))
    attempts.append((lambda: _from_nominatim(lat, lon, radius_km), BACKUP_NOTE))
    for fetch, note in attempts:
        try:
            found = [h for h in parse_elements(fetch(), lat, lon) if h["distance_km"] <= radius_km]
        except (requests.RequestException, ValueError, KeyError) as e:
            print("Hospital server failed:", type(e).__name__, str(e)[:150])
            continue
        for h in found:
            h["directions"] = directions_url(h, (lat, lon))
        _cache[key] = found
        return found, note
    if key in _cache:
        return _cache[key], "Showing an earlier result: the map servers are busy."
    raise LocationError("The free hospital servers are busy. Use the Google Maps link, or call your "
                        "local emergency number.")
