"""Core data model: carers, visits, a one-day planning instance and a solution."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

KNOWN_SKILLS = ("medication", "moving_handling", "dementia", "peg_feeding")


@dataclass(frozen=True)
class Carer:
    id: str
    name: str
    gender: str              # "F" or "M"
    lat: float
    lon: float
    shift_start: int         # minutes after midnight
    shift_end: int
    skills: frozenset = frozenset()


@dataclass(frozen=True)
class Visit:
    id: str
    client_id: str
    lat: float
    lon: float
    earliest: int            # earliest start, minutes after midnight
    latest: int              # latest start
    duration: int            # minutes
    skills: frozenset = frozenset()
    gender_pref: str = ""    # "", "F" or "M"
    familiar: tuple = ()     # carer ids the client knows


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_travel_matrix(visits, carers, speed_kmh=40.0, road_factor=1.35, park_min=2.0):
    """Travel minutes between all nodes. Nodes 0..V-1 are visits, V..V+C-1 carer homes.

    Straight-line distance x road factor at an average urban/rural speed, plus a
    parking allowance. A production system would swap in a road-network matrix
    (e.g. OSRM) through the same interface.
    """
    pts = [(v.lat, v.lon) for v in visits] + [(c.lat, c.lon) for c in carers]
    n = len(pts)
    m = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            km = haversine_km(*pts[i], *pts[j]) * road_factor
            t = km / speed_kmh * 60.0 + park_min
            m[i, j] = m[j, i] = round(t, 1)
    return m


@dataclass
class Instance:
    carers: list
    visits: list
    travel: np.ndarray
    name: str = "instance"

    @property
    def V(self):
        return len(self.visits)

    @property
    def C(self):
        return len(self.carers)

    def home(self, k):
        return self.V + k

    def carer_index(self):
        return {c.id: k for k, c in enumerate(self.carers)}


@dataclass
class Solution:
    routes: list                      # routes[k] = ordered list of visit indices
    unassigned: set = field(default_factory=set)
    cost: float = math.inf

    def copy(self):
        return Solution([list(r) for r in self.routes], set(self.unassigned), self.cost)

    def assignment(self):
        out = {}
        for k, r in enumerate(self.routes):
            for v in r:
                out[v] = k
        return out


def hhmm(minutes):
    minutes = int(round(minutes))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def parse_hhmm(s):
    s = str(s).strip()
    h, m = s.split(":")
    h, m = int(h), int(m)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"invalid time {s!r}")
    return h * 60 + m


def sub_instance(inst, visit_idx, carer_idx, name="sub"):
    """Instance restricted to the given visits and carers (travel matrix sliced)."""
    nodes = list(visit_idx) + [inst.V + k for k in carer_idx]
    return Instance([inst.carers[k] for k in carer_idx], [inst.visits[i] for i in visit_idx],
                    inst.travel[np.ix_(nodes, nodes)].copy(), name=name)


def small_benchmark(inst, solution, n_carers=3, max_visits=12, seed=0, before=720):
    """Feasible sub-problem: a few carers and the morning visits they serve in a
    full-day solution. The exact MILP may then re-assign them however it likes."""
    import random
    rng = random.Random(seed)
    cand = [k for k, r in enumerate(solution.routes) if any(inst.visits[v].earliest < before for v in r)]
    car = sorted(rng.sample(cand, min(n_carers, len(cand))))
    vis = [v for k in car for v in solution.routes[k] if inst.visits[v].earliest < before]
    vis = sorted(rng.sample(vis, min(max_visits, len(vis))))
    return sub_instance(inst, vis, car, name=f"morning-{len(vis)}v-{len(car)}c-s{seed}")
