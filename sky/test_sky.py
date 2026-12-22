"""Plain-assert checks for sky.whats_up. Run: uv run python sky/test_sky.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sky import whats_up  # noqa: E402

DELHI = (28.61, 77.21)


def planet(r, name):
    return next(p for p in r["planets"] if p["name"] == name)


# 1. Full moon: total lunar eclipse 2026 Mar 03, greatest eclipse 11:34:52 TD (~11:33 UT).
#    Source: NASA GSFC eclipse catalogue, https://eclipse.gsfc.nasa.gov/LEdecade/LEdecade2021.html
r = whats_up(*DELHI, "2026-03-03T11:33Z", "Asia/Kolkata")
assert r["moon"]["phase"] == "full moon", r["moon"]
assert r["moon"]["illumination_pct"] >= 99, r["moon"]
assert r["local_time"] == "2026-03-03 17:03", r["local_time"]  # UTC converted to IST (+5:30)

# 2. Mars opposition 2027 Feb 19. Source: timeanddate.com/astronomy/planets/mars ("Next opposition:
#    February 19, 2027"). At opposition Mars is opposite the Sun: up all night, highest near local
#    midnight, due-ish south from the northern hemisphere, rising around sunset.
r = whats_up(*DELHI, "2027-02-20T00:30", "Asia/Kolkata")
m = planet(r, "Mars")
assert r["sun"]["state"] == "dark"
assert m["visible"] and m["altitude_deg"] > 55, m
assert m["direction"] in ("SSE", "S", "SSW"), m
sunset_eve = whats_up(*DELHI, "2027-02-19T12:00", "Asia/Kolkata")
rise, sset = planet(sunset_eve, "Mars")["next_rise"], sunset_eve["sun"]["next_sunset"]
rise_min = int(rise[11:13]) * 60 + int(rise[14:16])
set_min = int(sset[11:13]) * 60 + int(sset[14:16])
assert abs(rise_min - set_min) < 60, (rise, sset)

# 3. Timezones: the same instant given three ways gives the same sky.
a = whats_up(*DELHI, "2026-12-11T21:00", "Asia/Kolkata")
b = whats_up(*DELHI, "2026-12-11T15:30Z", "Asia/Kolkata")
c = whats_up(*DELHI, "2026-12-11T15:30+00:00", "Asia/Kolkata")
assert a == b == c
assert a["local_time"] == "2026-12-11 21:00"
# Daylight saving: London is UTC+0 in January and UTC+1 in July.
assert whats_up(51.5, -0.13, "2027-01-15T12:00Z", "Europe/London")["local_time"].endswith("12:00")
assert whats_up(51.5, -0.13, "2027-07-15T12:00Z", "Europe/London")["local_time"].endswith("13:00")
# No tz given: falls back to a longitude offset and says so.
n = whats_up(*DELHI, "2026-12-11T15:30Z")
assert "approximate" in n["timezone"] and n["local_time"] == "2026-12-11 20:30", n["timezone"]

# 4. Polar night: Tromsø (69.65 N) at local noon on the December solstice, the Sun never rises.
r = whats_up(69.65, 18.96, "2026-12-21T12:00", "Europe/Oslo")
assert r["sun"]["state"] != "day" and r["sun"]["altitude_deg"] < 0, r["sun"]
assert r["sun"]["next_sunrise"] is None and r["sun"]["next_sunset"] is None, r["sun"]
# ...and midnight sun in June: daylight all day, so no "best time tonight" exists.
r = whats_up(69.65, 18.96, "2027-06-21T00:30", "Europe/Oslo")
assert r["sun"]["state"] == "day", r["sun"]
assert all(p["best_time_tonight"] == "no darkness in the next 24 hours" for p in r["planets"])

# 5. Daytime: no planet counts as visible at noon.
r = whats_up(*DELHI, "2026-12-11T12:00", "Asia/Kolkata")
assert r["sun"]["state"] == "day" and not any(p["visible"] for p in r["planets"])

# 6. Output is plain JSON.
json.dumps(whats_up(-33.87, 151.21, tz="Australia/Sydney"))  # default time = now, southern hemisphere

print("test_sky: all checks passed")
