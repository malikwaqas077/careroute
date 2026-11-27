"""Synthetic one-day home-care instance for Fife (around Kirkcaldy).

All people and addresses are invented. The structure follows typical
care-at-home rotas: morning / lunch / tea / bed calls with agreed windows,
carers on early, late and long-day shifts, skills, gender preferences and a
small set of familiar carers per client.
"""
from __future__ import annotations

import csv
import os
import random

from .model import hhmm

TOWNS = {  # (lat, lon, weight)
    "Kirkcaldy": (56.1166, -3.1600, 0.34),
    "Glenrothes": (56.1950, -3.1750, 0.22),
    "Leven/Methil": (56.1980, -3.0000, 0.14),
    "Burntisland": (56.0600, -3.2310, 0.08),
    "Cowdenbeath": (56.1100, -3.3430, 0.08),
    "Lochgelly": (56.1350, -3.3110, 0.07),
    "Dysart/East Wemyss": (56.1300, -3.1000, 0.07),
}
CALLS = [  # name, probability a client has it, target window centre range, durations
    ("morning", 0.92, (450, 630), (30, 45, 45, 60)),
    ("lunch", 0.50, (720, 810), (15, 30, 30)),
    ("tea", 0.40, (990, 1080), (15, 30, 30)),
    ("bed", 0.62, (1170, 1260), (30, 30, 45)),
]
FIRST = ["Aileen", "Morag", "Fiona", "Jamie", "Ewan", "Kirsty", "Lorna", "Ross", "Shona", "Gary",
         "Isla", "Craig", "Mhairi", "Callum", "Eilidh", "Stuart", "Catriona", "Graeme", "Donna", "Iain",
         "Heather", "Neil", "Roslyn", "Alan"]
SHIFTS = [("early", 420, 870), ("late", 840, 1320), ("long", 420, 1140)]


def _jitter(rng, lat, lon, km=2.5):
    return lat + rng.gauss(0, km / 111.0), lon + rng.gauss(0, km / 62.0)


def generate(out_dir, n_clients=60, n_carers=24, seed=7, plant_errors=True):
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    towns = list(TOWNS.items())
    weights = [t[1][2] for t in towns]

    carers = []
    shift_mix = ["early", "late", "early", "late", "long", "late"] * 4
    for i in range(n_carers):
        _, (lat, lon, _) = rng.choices(towns, weights)[0]
        lat, lon = _jitter(rng, lat, lon, 3.0)
        shift = next(s for s in SHIFTS if s[0] == shift_mix[i % len(shift_mix)])
        skills = {"medication"} if rng.random() < 0.75 else set()
        if rng.random() < 0.45:
            skills.add("moving_handling")
        if rng.random() < 0.40:
            skills.add("dementia")
        if rng.random() < 0.15:
            skills.add("peg_feeding")
        carers.append({
            "carer_id": f"C{i + 1:02d}", "name": FIRST[i % len(FIRST)], "gender": "F" if rng.random() < 0.78 else "M",
            "lat": round(lat, 5), "lon": round(lon, 5), "shift_start": hhmm(shift[1]), "shift_end": hhmm(shift[2]),
            "skills": ";".join(sorted(skills)),
        })

    visits = []
    for c in range(n_clients):
        _, (lat, lon, _) = rng.choices(towns, weights)[0]
        lat, lon = _jitter(rng, lat, lon)
        needs = set()
        if rng.random() < 0.55:
            needs.add("medication")
        if rng.random() < 0.20:
            needs.add("moving_handling")
        if rng.random() < 0.20:
            needs.add("dementia")
        if rng.random() < 0.04:
            needs.add("peg_feeding")
        gpref = "F" if rng.random() < 0.15 else ""
        familiar = rng.sample([x["carer_id"] for x in carers], 3)
        for name, p, (lo, hi), durs in CALLS:
            if rng.random() > p:
                continue
            centre = rng.randrange(lo, hi + 1, 15)
            half = rng.choice((30, 30, 45, 60))
            visits.append({
                "visit_id": f"V{len(visits) + 1:03d}", "client_id": f"CL{c + 1:03d}", "call": name,
                "lat": round(lat, 5), "lon": round(lon, 5),
                "window_start": hhmm(centre - half), "window_end": hhmm(centre + half),
                "duration_min": rng.choice(durs),
                "skills": ";".join(sorted(needs if name != "tea" else needs - {"moving_handling"})),
                "gender_pref": gpref, "familiar_carers": ";".join(familiar),
            })

    if plant_errors:  # realistic export problems the ingest stage must catch
        bad = [dict(visits[3]), dict(visits[10]), dict(visits[20]), dict(visits[30]), dict(visits[40])]
        bad[0].update(visit_id="V900", window_start="25:10")                   # impossible time
        bad[1].update(visit_id="V901", window_start="11:00", window_end="10:00")  # inverted window
        bad[2].update(visit_id="V902", lat=0.0, lon=0.0)                       # missing geocode
        bad[3].update(visit_id="V903", skills="medication;hoist_double")       # unknown skill code
        bad[4].update(visit_id=visits[41]["visit_id"])                          # duplicate id
        visits.extend(bad)

    cols_c = list(carers[0].keys())
    cols_v = list(visits[0].keys())
    with open(os.path.join(out_dir, "carers.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols_c)
        w.writeheader()
        w.writerows(carers)
    with open(os.path.join(out_dir, "visits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols_v)
        w.writeheader()
        w.writerows(visits)
    return out_dir
