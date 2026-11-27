"""Planning Restrictions and Goals (PRGs) as switchable plug-ins.

Each PRG is a small class that *compiles* itself into the solver's parameters
instead of being hard-wired into the search. A PRG can contribute to:

  * a static carer x visit cost matrix (inf = forbidden pairing),
  * the route-timing kernel (weights and hard/soft flags),
  * a solution-level cost (for goals that are not additive per insertion).

So switching a rule on/off, or moving it between hard and soft, is a config
change; the ALNS solver, the C++ kernel and the MILP never change.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

INF = math.inf
BIG_TIME = 10_000.0

REGISTRY = {}


def register(cls):
    REGISTRY[cls.key] = cls
    return cls


@dataclass
class KernelParams:
    w_travel: float = 1.0
    w_late: float = 0.0
    w_over: float = 0.0
    w_wait: float = 0.0
    hard_tw: bool = False
    hard_shift: bool = False


@dataclass
class Compiled:
    static: np.ndarray                 # C x V, inf = forbidden
    kernel: KernelParams
    earliest: np.ndarray               # effective windows (relaxed if PRG off)
    latest: np.ndarray
    shift_end: np.ndarray
    unassigned_penalty: float
    solution_prgs: list = field(default_factory=list)
    active: list = field(default_factory=list)


class PRG:
    key = ""
    description = ""
    supports_hard = True

    def __init__(self, enabled=True, hard=True, weight=1.0, **opts):
        self.enabled = enabled
        self.hard = hard if self.supports_hard else False
        self.weight = float(weight)
        self.opts = opts

    def apply(self, inst, comp: Compiled):
        """Mutate the compiled parameters. Called only when enabled."""

    def solution_cost(self, inst, sol, stats):
        return 0.0

    def label(self):
        mode = "hard" if self.hard else f"soft (w={self.weight:g})"
        return f"{self.key}: {mode}"


@register
class TimeWindows(PRG):
    key = "time_windows"
    description = "Visit must start inside the client's agreed window (soft: penalty per minute late)."

    def apply(self, inst, comp):
        comp.earliest = np.array([v.earliest for v in inst.visits], dtype=float)
        comp.latest = np.array([v.latest for v in inst.visits], dtype=float)
        if self.hard:
            comp.kernel.hard_tw = True
        else:
            comp.kernel.w_late = self.weight


@register
class ShiftHours(PRG):
    key = "shift_hours"
    description = "Carer must be back home by shift end (soft: penalty per minute of overtime)."

    def apply(self, inst, comp):
        comp.shift_end = np.array([c.shift_end for c in inst.carers], dtype=float)
        if self.hard:
            comp.kernel.hard_shift = True
        else:
            comp.kernel.w_over = self.weight


@register
class Skills(PRG):
    key = "skills"
    description = "Carer holds every skill the visit needs (medication, moving & handling, ...)."

    def apply(self, inst, comp):
        for k, c in enumerate(inst.carers):
            for j, v in enumerate(inst.visits):
                missing = len(v.skills - c.skills)
                if missing:
                    comp.static[k, j] = INF if self.hard else comp.static[k, j] + self.weight * missing


@register
class GenderPreference(PRG):
    key = "gender_preference"
    description = "Respect a client's stated carer-gender preference."

    def apply(self, inst, comp):
        for k, c in enumerate(inst.carers):
            for j, v in enumerate(inst.visits):
                if v.gender_pref and v.gender_pref != c.gender:
                    comp.static[k, j] = INF if self.hard else comp.static[k, j] + self.weight


@register
class ContinuityOfCare(PRG):
    key = "continuity_of_care"
    description = "Prefer carers the client already knows (hard: only familiar carers)."

    def apply(self, inst, comp):
        for k, c in enumerate(inst.carers):
            for j, v in enumerate(inst.visits):
                if v.familiar and c.id not in v.familiar:
                    comp.static[k, j] = INF if self.hard else comp.static[k, j] + self.weight


@register
class PaidWaiting(PRG):
    key = "paid_waiting"
    description = "Penalise idle minutes between visits (carers are paid while waiting)."
    supports_hard = False

    def apply(self, inst, comp):
        comp.kernel.w_wait = self.weight


@register
class WorkloadBalance(PRG):
    key = "workload_balance"
    description = "Even out working minutes across the carers used (penalty x std-dev)."
    supports_hard = False

    def apply(self, inst, comp):
        comp.solution_prgs.append(self)

    def solution_cost(self, inst, sol, stats):
        mins = [s["work"] for s, r in zip(stats, sol.routes) if r]
        if len(mins) < 2:
            return 0.0
        return self.weight * float(np.std(mins))


DEFAULT_CONFIG = {
    "objective": {"travel_weight": 1.0, "unassigned_penalty": 1000.0},
    "prgs": {
        "time_windows": {"enabled": True, "hard": True, "weight": 5.0},
        "shift_hours": {"enabled": True, "hard": True, "weight": 3.0},
        "skills": {"enabled": True, "hard": True, "weight": 200.0},
        "gender_preference": {"enabled": True, "hard": True, "weight": 100.0},
        "continuity_of_care": {"enabled": True, "hard": False, "weight": 10.0},
        "paid_waiting": {"enabled": True, "weight": 0.2},
        "workload_balance": {"enabled": False, "weight": 0.5},
    },
}


def load_config(path=None, overrides=None):
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path:
        with open(path) as f:
            user = json.load(f)
        cfg["objective"].update(user.get("objective", {}))
        for k, v in user.get("prgs", {}).items():
            if k.startswith("_"):
                continue
            if k not in REGISTRY:
                raise ValueError(f"unknown PRG {k!r}; known: {sorted(REGISTRY)}")
            cfg["prgs"].setdefault(k, {}).update(v)
    for k, v in (overrides or {}).items():
        cfg["prgs"].setdefault(k, {}).update(v)
    return cfg


def compile_prgs(inst, cfg) -> Compiled:
    V, C = inst.V, inst.C
    comp = Compiled(
        static=np.zeros((C, V)),
        kernel=KernelParams(w_travel=float(cfg["objective"].get("travel_weight", 1.0))),
        earliest=np.zeros(V),
        latest=np.full(V, BIG_TIME),
        shift_end=np.full(C, BIG_TIME),
        unassigned_penalty=float(cfg["objective"].get("unassigned_penalty", 1000.0)),
    )
    for key, opts in cfg["prgs"].items():
        opts = dict(opts)
        enabled = opts.pop("enabled", True)
        prg = REGISTRY[key](enabled=enabled, **opts)
        if prg.enabled:
            prg.apply(inst, comp)
            comp.active.append(prg)
    return comp
