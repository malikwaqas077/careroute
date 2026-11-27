"""Exact MILP for small instances: validates the ALNS heuristic.

Multi-depot VRP with time windows, per-carer shifts and carer/visit pairing
costs (the same compiled PRG static matrix the heuristic uses). Solved with
HiGHS through scipy.optimize.milp. Time variables with big-M precedence
constraints also eliminate sub-tours (all durations are positive).
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .prgs import compile_prgs

S, E = "S", "E"


def solve_milp(inst, cfg, time_limit=300.0, verbose=False):
    comp = compile_prgs(inst, cfg)
    kp = comp.kernel
    if not (kp.hard_tw and kp.hard_shift) or kp.w_late or kp.w_over or kp.w_wait or comp.solution_prgs:
        raise ValueError("MILP baseline supports hard windows/shifts, travel + pairing costs only "
                         "(disable paid_waiting and workload_balance)")
    V, C, T = inst.V, inst.C, inst.travel
    E_, L_ = comp.earliest, comp.latest
    dur = [v.duration for v in inst.visits]
    M = 2000.0

    arcs = []  # (k, i, j)
    for k in range(C):
        arcs.append((k, S, E))
        for j in range(V):
            arcs.append((k, S, j))
            arcs.append((k, j, E))
            for i in range(V):
                if i != j:
                    arcs.append((k, i, j))
    nx = len(arcs)
    t_idx = {j: nx + j for j in range(V)}
    tend_idx = {k: nx + V + k for k in range(C)}
    n = nx + V + C

    def node(k, a):
        return inst.home(k) if a in (S, E) else a

    c = np.zeros(n)
    ub = np.ones(n)
    lb = np.zeros(n)
    for x, (k, i, j) in enumerate(arcs):
        if i == S and j == E:
            continue
        c[x] = kp.w_travel * T[node(k, i), node(k, j)]
        if j != E:
            s = comp.static[k, j]
            if s == math.inf:
                ub[x] = 0
            else:
                c[x] += s
        if i not in (S, E) and comp.static[k, i] == math.inf:
            ub[x] = 0
    for j in range(V):
        lb[t_idx[j]], ub[t_idx[j]] = E_[j], L_[j]
    for k in range(C):
        lb[tend_idx[k]], ub[tend_idx[k]] = inst.carers[k].shift_start, comp.shift_end[k]

    by_in, by_out = {}, {}
    for x, (k, i, j) in enumerate(arcs):
        by_in.setdefault((k, j), []).append(x)
        by_out.setdefault((k, i), []).append(x)

    rows, rlb, rub = [], [], []

    def add(coefs, lo, hi):
        rows.append(coefs)
        rlb.append(lo)
        rub.append(hi)

    for j in range(V):  # every visit served exactly once
        add({x: 1 for k in range(C) for x in by_in.get((k, j), []) if arcs[x][1] != E}, 1, 1)
    for k in range(C):
        for j in range(V):  # flow conservation
            d = {x: 1 for x in by_in.get((k, j), [])}
            for x in by_out.get((k, j), []):
                d[x] = d.get(x, 0) - 1
            add(d, 0, 0)
        add({x: 1 for x in by_out[(k, S)]}, 1, 1)
        add({x: 1 for x in by_in[(k, E)]}, 1, 1)
    arc_ij = {}
    for x, (k, i, j) in enumerate(arcs):
        arc_ij.setdefault((i, j), []).append(x)
    for i in range(V):  # precedence between visits (aggregated over carers)
        for j in range(V):
            if i == j:
                continue
            d = {t_idx[j]: 1, t_idx[i]: -1}
            for x in arc_ij[(i, j)]:
                d[x] = -M
            add(d, dur[i] + T[i, j] - M, math.inf)
    for k in range(C):
        h, ss = inst.home(k), inst.carers[k].shift_start
        for j in range(V):
            x = next(x for x in by_out[(k, S)] if arcs[x][2] == j)
            add({t_idx[j]: 1, x: -M}, ss + T[h, j] - M, math.inf)
            x = next(x for x in by_in[(k, E)] if arcs[x][1] == j)
            add({tend_idx[k]: 1, t_idx[j]: -1, x: -M}, dur[j] + T[j, h] - M, math.inf)

    A = lil_matrix((len(rows), n))
    for r, d in enumerate(rows):
        for col, v in d.items():
            A[r, col] = v
    integrality = np.zeros(n)
    integrality[:nx] = 1
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A.tocsr(), rlb, rub), integrality=integrality,
               bounds=Bounds(lb, ub), options={"time_limit": time_limit, "disp": verbose, "mip_rel_gap": 1e-6})
    secs = time.perf_counter() - t0
    out = {"status": res.status, "message": res.message, "seconds": secs, "objective": None,
           "bound": getattr(res, "mip_dual_bound", None), "routes": None, "n_vars": n, "n_cons": len(rows)}
    if res.x is None:
        return out
    x = np.round(res.x[:nx]).astype(int)
    succ = {}
    for idx, (k, i, j) in enumerate(arcs):
        if x[idx]:
            succ[(k, i)] = j
    routes = []
    for k in range(C):
        r, cur = [], succ.get((k, S), E)
        while cur != E:
            r.append(cur)
            cur = succ[(k, cur)]
        routes.append(r)
    out.update(objective=float(res.fun), routes=routes)
    return out
