"""Adaptive Large Neighbourhood Search (ALNS) for home-care routing & scheduling.

Destroy operators remove a set of visits; repair operators re-insert them using
the kernel's best-insertion search. Operator weights adapt to past success
(Ropke & Pisinger, 2006) and a simulated-annealing criterion accepts moves.
"""
from __future__ import annotations

import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .kernel import make_kernel
from .model import Solution
from .prgs import compile_prgs

INF = math.inf


@dataclass
class SolveResult:
    solution: Solution
    cost: float
    iterations: int
    seconds: float
    history: list = field(default_factory=list)
    op_weights: dict = field(default_factory=dict)
    seed: int = 0
    kernel: str = ""


class Evaluator:
    """Bundles the kernel with static (carer x visit) and solution-level costs."""

    def __init__(self, inst, comp, backend="cpp"):
        self.inst, self.comp = inst, comp
        self.kernel = make_kernel(inst, comp, backend)
        self.static = comp.static
        self.static_list = comp.static.tolist()
        self.unassigned_penalty = comp.unassigned_penalty

    def route_cost(self, k, route):
        c = self.kernel.route_cost(k, route)
        if c == INF:
            return INF
        s = self.static_list[k]
        return c + sum(s[v] for v in route)

    def stats(self, sol):
        out = []
        for k, r in enumerate(sol.routes):
            c, st = self.kernel.route_stats(k, r)
            if st is None:
                out.append(None)
            else:
                out.append(dict(zip(("travel", "late", "over", "wait", "work"), st)))
        return out

    def total(self, sol, route_costs):
        cost = sum(route_costs) + self.unassigned_penalty * len(sol.unassigned)
        if self.comp.solution_prgs:
            st = self.stats(sol)
            for p in self.comp.solution_prgs:
                cost += p.solution_cost(self.inst, sol, st)
        return cost

    def insert_delta(self, k, route, route_cost, v):
        """Cost increase of the cheapest insertion of v into route k."""
        s = self.static_list[k][v]
        if s == INF:
            return INF, -1
        new, pos = self.kernel.best_insert(k, route, v)
        if new == INF:
            return INF, -1
        return new + s - (route_cost - sum(self.static_list[k][u] for u in route)), pos


class ALNS:
    def __init__(self, inst, cfg, backend="cpp", seed=0):
        self.inst, self.cfg = inst, cfg
        self.comp = compile_prgs(inst, cfg)
        self.ev = Evaluator(inst, self.comp, backend)
        self.rng = random.Random(seed)
        self.seed = seed
        T = inst.travel[: inst.V, : inst.V]
        self.T_norm = T / max(T.max(), 1e-9)
        e = np.array([v.earliest for v in inst.visits], dtype=float)
        self.E_norm = np.abs(e[:, None] - e[None, :]) / 720.0
        clients = [v.client_id for v in inst.visits]
        self.same_client = np.array([[a == b for b in clients] for a in clients])
        self.destroy_ops = {
            "random": self.d_random,
            "worst": self.d_worst,
            "related": self.d_related,
            "client": self.d_client,
            "route": self.d_route,
        }
        self.repair_ops = {"greedy": self.r_greedy, "regret2": self.r_regret}

    # ------------------------------------------------------------------ repair
    def _insert_all(self, sol, costs, visits, regret):
        """Insert `visits` one by one, each time choosing the visit with the
        cheapest (greedy) or most-regretted (regret-2) insertion."""
        C = self.inst.C
        pending = list(visits)
        self.rng.shuffle(pending)
        # cache[v][k] = (delta, pos); invalidated per carer after each insertion
        cache = {v: [self.ev.insert_delta(k, sol.routes[k], costs[k], v) for k in range(C)] for v in pending}
        while pending:
            best_v, best_key, best_k, best_pos = None, None, -1, -1
            for v in pending:
                row = cache[v]
                order = sorted(range(C), key=lambda k: row[k][0])
                d1 = row[order[0]][0]
                if d1 == INF:
                    continue
                if regret:
                    d2 = row[order[1]][0] if C > 1 else INF
                    key = -((d2 if d2 < INF else 1e6) - d1)
                else:
                    key = d1
                if best_key is None or key < best_key:
                    best_v, best_key, best_k, best_pos = v, key, order[0], row[order[0]][1]
            if best_v is None:  # nothing fits anywhere
                sol.unassigned.update(pending)
                return
            sol.routes[best_k].insert(best_pos, best_v)
            costs[best_k] = self.ev.route_cost(best_k, sol.routes[best_k])
            sol.unassigned.discard(best_v)
            pending.remove(best_v)
            for v in pending:
                cache[v][best_k] = self.ev.insert_delta(best_k, sol.routes[best_k], costs[best_k], v)

    def r_greedy(self, sol, costs, removed):
        self._insert_all(sol, costs, removed, regret=False)

    def r_regret(self, sol, costs, removed):
        self._insert_all(sol, costs, removed, regret=True)

    # ----------------------------------------------------------------- destroy
    def _q(self):
        V = self.inst.V
        return self.rng.randint(max(2, int(0.08 * V)), max(3, int(0.25 * V)))

    def _remove(self, sol, costs, visits):
        vs = set(visits)
        for k, r in enumerate(sol.routes):
            if vs.intersection(r):
                sol.routes[k] = [v for v in r if v not in vs]
                costs[k] = self.ev.route_cost(k, sol.routes[k])
        return list(vs) + [u for u in sol.unassigned if u not in vs]

    def _assigned(self, sol):
        return [v for r in sol.routes for v in r]

    def d_random(self, sol, costs):
        a = self._assigned(sol)
        return self._remove(sol, costs, self.rng.sample(a, min(self._q(), len(a))))

    def d_worst(self, sol, costs):
        saving = []
        for k, r in enumerate(sol.routes):
            for i, v in enumerate(r):
                c = self.ev.route_cost(k, r[:i] + r[i + 1:])
                saving.append((costs[k] - c, v))
        saving.sort(reverse=True)
        q = self._q()
        picked = []
        while saving and len(picked) < q:  # randomised worst (p = 3)
            idx = int(len(saving) * self.rng.random() ** 3)
            picked.append(saving.pop(idx)[1])
        return self._remove(sol, costs, picked)

    def d_related(self, sol, costs):
        a = self._assigned(sol)
        if not a:
            return self._remove(sol, costs, [])
        seed = self.rng.choice(a)
        rel = self.T_norm[seed] + self.E_norm[seed] - 0.5 * self.same_client[seed]
        cand = sorted(a, key=lambda v: rel[v])
        q = self._q()
        picked = []
        while cand and len(picked) < q:
            idx = int(len(cand) * self.rng.random() ** 6)
            picked.append(cand.pop(idx))
        return self._remove(sol, costs, picked)

    def d_client(self, sol, costs):
        """Remove every visit of a few clients: lets continuity re-form."""
        clients = list({self.inst.visits[v].client_id for v in self._assigned(sol)})
        pick = set(self.rng.sample(clients, min(len(clients), self.rng.randint(2, 5))))
        vs = [v for v in self._assigned(sol) if self.inst.visits[v].client_id in pick]
        return self._remove(sol, costs, vs)

    def d_route(self, sol, costs):
        used = [k for k, r in enumerate(sol.routes) if r]
        ks = self.rng.sample(used, min(len(used), self.rng.randint(1, 2)))
        vs = [v for k in ks for v in sol.routes[k]]
        return self._remove(sol, costs, vs)

    # -------------------------------------------------------------------- main
    def initial(self):
        sol = Solution([[] for _ in range(self.inst.C)], set())
        costs = [0.0] * self.inst.C
        self.r_regret(sol, costs, list(range(self.inst.V)))
        sol.cost = self.ev.total(sol, costs)
        return sol, costs

    def solve(self, iterations=2000, time_limit=None, segment=50, reaction=0.2, log_every=0):
        t0 = time.perf_counter()
        rng = self.rng
        cur, cur_costs = self.initial()
        best = cur.copy()
        history = [(0, 0.0, best.cost)]
        dw = {k: 1.0 for k in self.destroy_ops}
        rw = {k: 1.0 for k in self.repair_ops}
        ds = {k: [0.0, 0] for k in dw}
        rs = {k: [0.0, 0] for k in rw}
        # SA: a 5% worse solution is accepted with p=0.5 at the start
        T0 = 0.05 * cur.cost / math.log(2) if cur.cost < INF else 1.0
        Tend = T0 / 1000.0
        it = 0
        for it in range(1, iterations + 1):
            if time_limit and time.perf_counter() - t0 > time_limit:
                break
            temp = T0 * (Tend / T0) ** (it / iterations)
            dname = rng.choices(list(dw), weights=list(dw.values()))[0]
            rname = rng.choices(list(rw), weights=list(rw.values()))[0]
            cand = cur.copy()
            costs = list(cur_costs)
            removed = self.destroy_ops[dname](cand, costs)
            cand.unassigned.difference_update(removed)
            self.repair_ops[rname](cand, costs, removed)
            cand.cost = self.ev.total(cand, costs)

            score = 0.0
            if cand.cost < best.cost - 1e-9:
                best, score = cand.copy(), 33.0
                history.append((it, time.perf_counter() - t0, best.cost))
            if cand.cost < cur.cost - 1e-9:
                score = max(score, 9.0)
                cur, cur_costs = cand, costs
            elif cand.cost < INF and rng.random() < math.exp(-(cand.cost - cur.cost) / max(temp, 1e-9)):
                score = max(score, 13.0)
                cur, cur_costs = cand, costs
            ds[dname][0] += score
            ds[dname][1] += 1
            rs[rname][0] += score
            rs[rname][1] += 1
            if it % segment == 0:
                for w, s in ((dw, ds), (rw, rs)):
                    for k in w:
                        if s[k][1]:
                            w[k] = (1 - reaction) * w[k] + reaction * s[k][0] / s[k][1]
                        w[k] = max(w[k], 0.05)
                        s[k] = [0.0, 0]
            if log_every and it % log_every == 0:
                print(f"  it {it:5d}  best {best.cost:9.1f}  current {cur.cost:9.1f}  T {temp:7.2f}")
        return SolveResult(best, best.cost, it, time.perf_counter() - t0, history,
                           {**{f"destroy:{k}": round(v, 2) for k, v in dw.items()},
                            **{f"repair:{k}": round(v, 2) for k, v in rw.items()}},
                           self.seed, self.ev.kernel.name)


def _run_one(args):
    inst, cfg, seed, iterations, backend, time_limit = args
    return ALNS(inst, cfg, backend=backend, seed=seed).solve(iterations=iterations, time_limit=time_limit)


def solve_parallel(inst, cfg, seeds=(0, 1, 2, 3), iterations=2000, backend="cpp", workers=None,
                   time_limit=None):
    """Independent multi-start ALNS runs across CPU cores; returns (best, all)."""
    jobs = [(inst, cfg, s, iterations, backend, time_limit) for s in seeds]
    if workers == 1 or len(jobs) == 1:
        results = [_run_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_one, jobs))
    best = min(results, key=lambda r: r.cost)
    return best, results
