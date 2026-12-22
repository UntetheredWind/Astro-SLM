"""What's up in the sky: Skyfield + JPL DE421 positions for the Sun, Moon and naked-eye planets.

`whats_up(lat, lon, when_iso, tz)` returns a JSON-serialisable dict. The model calls it as a tool
so it never has to invent positions.
"""
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from skyfield import almanac
from skyfield.api import Loader, wgs84
from skyfield.magnitudelib import planetary_magnitude

_load = Loader(Path(__file__).resolve().parent)  # de421.bsp (~17 MB) is cached next to this file
ts = _load.timescale()
eph = _load("de421.bsp")
EARTH, SUN, MOON = eph["earth"], eph["sun"], eph["moon"]

# name -> (ephemeris key, min altitude deg, sun must be below this altitude deg to count as visible)
# ponytail: fixed thresholds per planet, a real limiting-magnitude-vs-sky-brightness model if it matters
PLANETS = {
    "Mercury": ("mercury", 5, -6),  # always near the Sun, so only ever seen low in twilight
    "Venus": ("venus", 10, -3),
    "Mars": ("mars", 10, -6),
    "Jupiter": ("jupiter barycenter", 10, -3),
    "Saturn": ("saturn barycenter", 10, -6),
}
COMPASS = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()
PHASES = ["new moon", "waxing crescent", "first quarter", "waxing gibbous",
          "full moon", "waning gibbous", "last quarter", "waning crescent"]
FMT = "%Y-%m-%d %H:%M"

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "whats_up",
        "description": ("Compute what is in the sky for a place and time: sun state (day/twilight/dark), "
                        "sunset and sunrise, moon phase, illumination and rise/set, and for Mercury, Venus, "
                        "Mars, Jupiter and Saturn their altitude, compass direction, visibility, rise/set "
                        "and best time to look tonight. Use it for any 'what can I see / is X up' question."),
        "parameters": {
            "type": "object",
            "properties": {
                "lat": {"type": "number", "description": "Latitude in degrees, north positive."},
                "lon": {"type": "number", "description": "Longitude in degrees, east positive."},
                "when_iso": {"type": "string", "description": ("Local date/time in ISO 8601, e.g. "
                             "'2027-02-19T21:00'. Omit for right now.")},
                "tz": {"type": "string", "description": "IANA time zone of the place, e.g. 'Asia/Kolkata'."},
            },
            "required": ["lat", "lon"],
        },
    },
}


def compass(az: float) -> str:
    return COMPASS[int(((az + 11.25) % 360) // 22.5)]


def sun_state(alt: float) -> str:
    if alt > -0.833:
        return "day"
    if alt > -6:
        return "civil twilight"
    if alt > -12:
        return "nautical twilight"
    if alt > -18:
        return "astronomical twilight"
    return "dark"


def _altaz(observer, body, t):
    alt, az, _ = observer.at(t).observe(body).apparent().altaz()
    return alt.degrees, az.degrees


def _next(finder, observer, body, t, tzinfo, hours=36):
    """Next rise or set within `hours`, as local 'YYYY-MM-DD HH:MM', or None (circumpolar / never rises)."""
    times, real = finder(observer, body, t, t + hours / 24)
    for ti, ok in zip(times, real):
        if ok:
            return ti.astimezone(tzinfo).strftime(FMT)
    return None


def _best_time(observer, body, t, tzinfo, min_alt, sun_limit):
    """Highest dark-enough moment in the first night that starts at or after t (10-minute samples)."""
    grid = ts.tt_jd(t.tt + np.arange(145) / 144)  # next 24 h
    sun_alt = observer.at(grid).observe(SUN).apparent().altaz()[0].degrees
    down = sun_alt < -0.833
    if not down.any():
        return "no darkness in the next 24 hours"
    start = int(down.argmax())
    end = start
    while end < len(down) and down[end]:
        end += 1
    alt, az, _ = observer.at(grid[start:end]).observe(body).apparent().altaz()
    ok = (alt.degrees >= min_alt) & (sun_alt[start:end] < sun_limit)
    if not ok.any():
        return "not well placed tonight"
    i = int(np.where(ok, alt.degrees, -99).argmax())
    when = (grid[start + i].astimezone(tzinfo) + timedelta(seconds=30)).strftime("%H:%M")  # round to minute
    return f"around {when}, {round(alt.degrees[i])}° up in the {compass(az.degrees[i])}"


def whats_up(lat: float, lon: float, when_iso: str | None = None, tz: str | None = None) -> dict:
    if tz:
        tzinfo, tz_name = ZoneInfo(tz), tz
    else:
        # ponytail: longitude-based offset, plug in timezonefinder if callers often omit tz
        hours = round(lon / 15)
        tzinfo = timezone(timedelta(hours=hours))
        tz_name = f"UTC{hours:+d} (approximate, from longitude; pass tz for exact local time)"
    if when_iso:
        dt = datetime.fromisoformat(when_iso.replace("Z", "+00:00"))
        dt = dt.replace(tzinfo=tzinfo) if dt.tzinfo is None else dt.astimezone(tzinfo)
    else:
        dt = datetime.now(tzinfo)
    t = ts.from_datetime(dt)
    observer = EARTH + wgs84.latlon(lat, lon)

    sun_alt, _ = _altaz(observer, SUN, t)
    moon_alt, moon_az = _altaz(observer, MOON, t)
    phase = almanac.moon_phase(eph, t).degrees
    out = {
        "location": {"lat": round(lat, 3), "lon": round(lon, 3)},
        "local_time": dt.strftime(FMT),
        "timezone": tz_name,
        "sun": {
            "state": sun_state(sun_alt),
            "altitude_deg": round(sun_alt),
            "next_sunset": _next(almanac.find_settings, observer, SUN, t, tzinfo),
            "next_sunrise": _next(almanac.find_risings, observer, SUN, t, tzinfo),
        },
        "moon": {
            "phase": PHASES[int(((phase + 22.5) % 360) // 45)],
            "illumination_pct": round(100 * almanac.fraction_illuminated(eph, "moon", t)),
            "altitude_deg": round(moon_alt),
            "direction": compass(moon_az),
            "above_horizon": bool(moon_alt > 0),
            "next_rise": _next(almanac.find_risings, observer, MOON, t, tzinfo),
            "next_set": _next(almanac.find_settings, observer, MOON, t, tzinfo),
        },
        "planets": [],
    }
    for name, (key, min_alt, sun_limit) in PLANETS.items():
        body = eph[key]
        alt, az = _altaz(observer, body, t)
        p = {
            "name": name,
            "altitude_deg": round(alt),
            "azimuth_deg": round(az),
            "direction": compass(az),
            "visible": bool(alt >= min_alt and sun_alt < sun_limit),
        }
        mag = float(planetary_magnitude(EARTH.at(t).observe(body)))
        if not math.isnan(mag):
            p["magnitude"] = round(mag, 1)
        p["next_rise"] = _next(almanac.find_risings, observer, body, t, tzinfo)
        p["next_set"] = _next(almanac.find_settings, observer, body, t, tzinfo)
        p["best_time_tonight"] = _best_time(observer, body, t, tzinfo, min_alt, sun_limit)
        out["planets"].append(p)
    return out


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(whats_up(float(sys.argv[1]), float(sys.argv[2]), *sys.argv[3:5]), indent=1))
