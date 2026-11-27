"""KPIs, unassigned-visit explanations and plots for planners."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .kernel import make_kernel  # noqa: E402
from .model import hhmm  # noqa: E402
from .prgs import compile_prgs  # noqa: E402


def kpis(inst, cfg, sol):
    comp = compile_prgs(inst, cfg)
    K = make_kernel(inst, comp)
    travel = wait = work = late = over = 0.0
    familiar = with_pref = 0
    used = 0
    for k, r in enumerate(sol.routes):
        if not r:
            continue
        used += 1
        _, st = K.route_stats(k, r)
        travel += st[0]
        late += st[1]
        over += st[2]
        wait += st[3]
        work += st[4]
        for v in r:
            vis = inst.visits[v]
            if vis.familiar:
                with_pref += 1
                familiar += inst.carers[k].id in vis.familiar
    assigned = sum(len(r) for r in sol.routes)
    care = sum(inst.visits[v].duration for r in sol.routes for v in r)
    return {
        "visits": inst.V,
        "assigned": assigned,
        "unassigned": len(sol.unassigned),
        "carers_used": used,
        "care_minutes": round(care),
        "travel_minutes": round(travel),
        "waiting_minutes": round(wait),
        "late_minutes": round(late),
        "overtime_minutes": round(over),
        "care_share_of_paid_time_pct": round(100 * care / work, 1) if work else 0.0,
        "familiar_carer_pct": round(100 * familiar / with_pref, 1) if with_pref else 0.0,
        "objective": round(sol.cost, 1),
    }


def explain_unassigned(inst, cfg, sol):
    """Why each unassigned visit could not be placed: which PRG blocks it,
    or whether it is a capacity problem at that time of day."""
    comp = compile_prgs(inst, cfg)
    K = make_kernel(inst, comp)
    out = []
    for v in sorted(sol.unassigned):
        vis = inst.visits[v]
        allowed = [k for k in range(inst.C) if comp.static[k, v] < math.inf]
        alone = [k for k in allowed if K.route_cost(k, [v]) < math.inf]
        if not allowed:
            why = "no carer satisfies the hard pairing rules (skills / gender / continuity)"
        elif not alone:
            why = "no qualified carer's shift covers the visit window"
        else:
            names = ", ".join(inst.carers[k].id for k in alone)
            why = f"capacity: qualified carers on shift ({names}) are fully booked at that time"
        out.append({"visit": vis.id, "client": vis.client_id,
                    "window": f"{hhmm(vis.earliest)}-{hhmm(vis.latest)}", "duration": vis.duration,
                    "skills": ";".join(sorted(vis.skills)) or "-", "gender_pref": vis.gender_pref or "-",
                    "reason": why})
    return out


def _colors(n):
    cmap = plt.get_cmap("tab20")
    return [cmap(i % 20) for i in range(n)]


def plot_map(inst, sol, path=None, title=""):
    fig, ax = plt.subplots(figsize=(9, 7))
    cols = _colors(inst.C)
    for k, r in enumerate(sol.routes):
        if not r:
            continue
        c = inst.carers[k]
        pts = [(c.lon, c.lat)] + [(inst.visits[v].lon, inst.visits[v].lat) for v in r] + [(c.lon, c.lat)]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "-", color=cols[k], lw=1.1, alpha=0.8)
        ax.plot(c.lon, c.lat, "s", color=cols[k], ms=6, mec="black", mew=0.5)
    for v in sol.unassigned:
        ax.plot(inst.visits[v].lon, inst.visits[v].lat, "x", color="red", ms=10, mew=2)
    xs = [v.lon for v in inst.visits]
    ys = [v.lat for v in inst.visits]
    ax.scatter(xs, ys, s=10, c="black", zorder=3)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(title or "Carer routes (squares = carer homes, x = unassigned)")
    ax.set_aspect(1 / math.cos(math.radians(56.1)))
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140)
    plt.close(fig)
    return fig


def plot_gantt(inst, cfg, sol, path=None, title=""):
    comp = compile_prgs(inst, cfg)
    T = inst.travel
    used = [k for k, r in enumerate(sol.routes) if r]
    fig, ax = plt.subplots(figsize=(12, 0.38 * len(used) + 1.5))
    for row, k in enumerate(used):
        c = inst.carers[k]
        ax.barh(row, c.shift_end - c.shift_start, left=c.shift_start, color="#eeeeee", edgecolor="#cccccc")
        t, prev = c.shift_start, inst.home(k)
        for i, v in enumerate(sol.routes[k]):
            vis = inst.visits[v]
            tt = T[prev, v]
            start = max(t + tt, comp.earliest[v])
            leave = start - tt if i == 0 else t  # first trip: leave home just in time
            ax.barh(row, tt, left=leave, color="#f4b183", height=0.35)
            ax.barh(row, vis.duration, left=start, color="#4472c4", height=0.6)
            t, prev = start + vis.duration, v
        ax.barh(row, T[prev, inst.home(k)], left=t, color="#f4b183", height=0.35)
    ax.set_yticks(range(len(used)))
    ax.set_yticklabels([f"{inst.carers[k].id} {inst.carers[k].name}" for k in used], fontsize=8)
    ax.invert_yaxis()
    ticks = list(range(420, 1381, 60))
    ax.set_xticks(ticks)
    ax.set_xticklabels([hhmm(x) for x in ticks], fontsize=8)
    ax.set_xlim(400, 1340)
    ax.set_title(title or "Daily rota (blue = care visit, orange = travel/wait, grey = shift)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140)
    plt.close(fig)
    return fig


def plot_tradeoff(points, path=None):
    """points: list of dicts with weight, travel_minutes, familiar_carer_pct."""
    fig, ax = plt.subplots(figsize=(7, 5))
    xs = [p["travel_minutes"] for p in points]
    ys = [p["familiar_carer_pct"] for p in points]
    ax.plot(xs, ys, "o-", color="#4472c4")
    for p in points:
        ax.annotate(f"w={p['weight']:g}", (p["travel_minutes"], p["familiar_carer_pct"]),
                    textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xlabel("total travel minutes")
    ax.set_ylabel("visits by a familiar carer (%)")
    ax.set_title("Trade-off: continuity of care vs travel")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140)
    plt.close(fig)
    return fig
