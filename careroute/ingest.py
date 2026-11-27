"""Data ingestion with schema validation and quarantine.

Rows that fail validation are not silently dropped: they are written to a
quarantine file with the reason, so a planner can fix the source system.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

from .model import KNOWN_SKILLS, Carer, Instance, Visit, build_travel_matrix, parse_hhmm

FIFE_BOX = (55.9, 56.5, -3.8, -2.5)  # lat_min, lat_max, lon_min, lon_max (service area)

CARER_COLS = {"carer_id", "name", "gender", "lat", "lon", "shift_start", "shift_end", "skills"}
VISIT_COLS = {"visit_id", "client_id", "lat", "lon", "window_start", "window_end", "duration_min",
              "skills", "gender_pref", "familiar_carers"}


@dataclass
class IngestReport:
    rows_read: dict = field(default_factory=dict)
    rows_loaded: dict = field(default_factory=dict)
    quarantined: list = field(default_factory=list)   # (file, row_no, id, reason)
    warnings: list = field(default_factory=list)

    def summary(self):
        lines = [f"{f}: {self.rows_loaded.get(f, 0)}/{n} rows loaded" for f, n in self.rows_read.items()]
        lines += [f"QUARANTINED {f} row {r} ({i}): {why}" for f, r, i, why in self.quarantined]
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def _skills(s):
    out = frozenset(x.strip() for x in (s or "").split(";") if x.strip())
    unknown = out - set(KNOWN_SKILLS)
    if unknown:
        raise ValueError(f"unknown skill code(s) {sorted(unknown)}")
    return out


def _coords(row):
    lat, lon = float(row["lat"]), float(row["lon"])
    a, b, c, d = FIFE_BOX
    if not (a <= lat <= b and c <= lon <= d):
        raise ValueError(f"location ({lat}, {lon}) outside service area / not geocoded")
    return lat, lon


def _read(path, required):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        missing = required - set(r.fieldnames or [])
        if missing:
            raise ValueError(f"{os.path.basename(path)} is missing columns {sorted(missing)}")
        return list(r)


def load_instance(data_dir, quarantine_path=None, name=None):
    rep = IngestReport()
    carers, visits = [], []

    rows = _read(os.path.join(data_dir, "carers.csv"), CARER_COLS)
    rep.rows_read["carers.csv"] = len(rows)
    seen = set()
    for i, row in enumerate(rows, start=2):
        try:
            cid = row["carer_id"].strip()
            if not cid or cid in seen:
                raise ValueError("missing or duplicate carer_id")
            g = row["gender"].strip().upper()
            if g not in ("F", "M"):
                raise ValueError(f"gender {g!r} not F/M")
            s, e = parse_hhmm(row["shift_start"]), parse_hhmm(row["shift_end"])
            if e <= s:
                raise ValueError("shift_end before shift_start")
            lat, lon = _coords(row)
            carers.append(Carer(cid, row["name"], g, lat, lon, s, e, _skills(row["skills"])))
            seen.add(cid)
        except (ValueError, KeyError) as ex:
            rep.quarantined.append(("carers.csv", i, row.get("carer_id", "?"), str(ex)))
    rep.rows_loaded["carers.csv"] = len(carers)
    carer_ids = {c.id for c in carers}

    rows = _read(os.path.join(data_dir, "visits.csv"), VISIT_COLS)
    rep.rows_read["visits.csv"] = len(rows)
    seen = set()
    for i, row in enumerate(rows, start=2):
        try:
            vid = row["visit_id"].strip()
            if not vid or vid in seen:
                raise ValueError("missing or duplicate visit_id")
            ws, we = parse_hhmm(row["window_start"]), parse_hhmm(row["window_end"])
            if we < ws:
                raise ValueError("window_end before window_start")
            dur = int(row["duration_min"])
            if not 5 <= dur <= 240:
                raise ValueError(f"duration {dur} outside 5-240 min")
            gp = (row.get("gender_pref") or "").strip().upper()
            if gp not in ("", "F", "M"):
                raise ValueError(f"gender_pref {gp!r} not F/M/blank")
            lat, lon = _coords(row)
            fam = tuple(x for x in (row.get("familiar_carers") or "").split(";") if x)
            unknown = [x for x in fam if x not in carer_ids]
            if unknown:
                rep.warnings.append(f"visit {vid}: familiar carer(s) {unknown} not on roster; ignored")
                fam = tuple(x for x in fam if x in carer_ids)
            visits.append(Visit(vid, row["client_id"].strip(), lat, lon, ws, we, dur,
                                _skills(row["skills"]), gp, fam))
            seen.add(vid)
        except (ValueError, KeyError) as ex:
            rep.quarantined.append(("visits.csv", i, row.get("visit_id", "?"), str(ex)))
    rep.rows_loaded["visits.csv"] = len(visits)

    if quarantine_path and rep.quarantined:
        with open(quarantine_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "row", "id", "reason"])
            w.writerows(rep.quarantined)

    inst = Instance(carers, visits, build_travel_matrix(visits, carers),
                    name=name or os.path.basename(os.path.normpath(data_dir)))
    return inst, rep
