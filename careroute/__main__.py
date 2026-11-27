"""CareRoute command line.

  python -m careroute generate  [--out data/fife_day]
  python -m careroute solve     [data/fife_day] [--config configs/default.json] [--iters 3000] [--seeds 4]
  python -m careroute validate  [data/fife_day]      # ALNS vs exact MILP on sub-problems
  python -m careroute tradeoff  [data/fife_day]      # continuity vs travel sweep
  python -m careroute bench     [data/fife_day]      # C++ vs Python kernel, parallel speed-up
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time

from .generate import generate
from .ingest import load_instance
from .kernel import make_kernel
from .model import hhmm, small_benchmark
from .prgs import compile_prgs, load_config
from .report import explain_unassigned, kpis, plot_gantt, plot_map, plot_tradeoff
from .solver import ALNS, solve_parallel

OUT = "out"


def _load(args):
    os.makedirs(OUT, exist_ok=True)
    inst, rep = load_instance(args.data, quarantine_path=os.path.join(OUT, "quarantine.csv"))
    print(rep.summary())
    return inst


def _md_table(rows):
    if not rows:
        return ""
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(lines)


def cmd_generate(args):
    generate(args.out)
    print(f"wrote {args.out}/carers.csv and {args.out}/visits.csv")


def write_routes(inst, cfg, sol, path):
    comp = compile_prgs(inst, cfg)
    T = inst.travel
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["carer", "seq", "visit", "client", "start", "end", "window", "skills"])
        for k, r in enumerate(sol.routes):
            t, prev = inst.carers[k].shift_start, inst.home(k)
            for i, v in enumerate(r):
                vis = inst.visits[v]
                start = max(t + T[prev, v], comp.earliest[v])
                t, prev = start + vis.duration, v
                w.writerow([inst.carers[k].id, i + 1, vis.id, vis.client_id, hhmm(start), hhmm(t),
                            f"{hhmm(vis.earliest)}-{hhmm(vis.latest)}", ";".join(sorted(vis.skills))])


def cmd_solve(args):
    inst = _load(args)
    cfg = load_config(args.config)
    comp = compile_prgs(inst, cfg)
    print("active PRGs:", "; ".join(p.label() for p in comp.active))
    seeds = list(range(args.seeds))
    best, runs = solve_parallel(inst, cfg, seeds=seeds, iterations=args.iters, backend=args.backend)
    print("runs:", ", ".join(f"seed {r.seed}: {r.cost:.1f} ({r.seconds:.1f}s)" for r in runs))
    sol = best.solution
    k = kpis(inst, cfg, sol)
    print(json.dumps(k, indent=2))
    why = explain_unassigned(inst, cfg, sol)
    for w in why:
        print(f"UNASSIGNED {w['visit']} {w['window']} {w['skills']}: {w['reason']}")
    tag = args.tag or os.path.splitext(os.path.basename(args.config or "default"))[0]
    write_routes(inst, cfg, sol, os.path.join(OUT, f"routes_{tag}.csv"))
    plot_map(inst, sol, os.path.join(OUT, f"map_{tag}.png"))
    plot_gantt(inst, cfg, sol, os.path.join(OUT, f"rota_{tag}.png"))
    with open(os.path.join(OUT, f"kpis_{tag}.json"), "w") as f:
        json.dump({"kpis": k, "unassigned": why, "op_weights": best.op_weights,
                   "runs": [{"seed": r.seed, "cost": r.cost, "seconds": r.seconds} for r in runs]}, f, indent=2)
    print(f"outputs in {OUT}/ (routes_{tag}.csv, map_{tag}.png, rota_{tag}.png, kpis_{tag}.json)")


def cmd_validate(args):
    inst = _load(args)
    cfg = load_config(overrides={"paid_waiting": {"enabled": False}})
    from .milp import solve_milp
    full = ALNS(inst, cfg, seed=0).solve(iterations=1500).solution
    rows = []
    for nc, mv, seed in [(2, 8, 0), (3, 10, 1), (3, 12, 2), (4, 14, 3), (4, 16, 4), (5, 20, 5), (6, 24, 6),
                         (7, 28, 7)]:
        sub = small_benchmark(inst, full, nc, mv, seed)
        m = solve_milp(sub, cfg, time_limit=args.time_limit)
        a1 = ALNS(sub, cfg, seed=0).solve(iterations=1000)
        a4, _ = solve_parallel(sub, cfg, seeds=range(4), iterations=1000)
        opt = m["objective"]
        gap = lambda c: f"{100 * (c - opt) / opt:+.2f}%" if opt else "n/a"
        rows.append({
            "instance": sub.name,
            "MILP obj": f"{opt:.1f}" if opt else "-",
            "MILP bound": f"{m['bound']:.1f}" if m["bound"] is not None else "-",
            "MILP s": f"{m['seconds']:.1f}",
            "ALNS 1 run": f"{a1.cost:.1f} ({gap(a1.cost)})",
            "ALNS s": f"{a1.seconds:.2f}",
            "ALNS best of 4": f"{a4.cost:.1f} ({gap(a4.cost)})",
        })
        print(rows[-1])
    md = _md_table(rows)
    with open(os.path.join(OUT, "validation.md"), "w") as f:
        f.write(md + "\n")
    print(md)


def _tradeoff_one(a):
    inst, w, iters = a
    cfg = load_config(overrides={"continuity_of_care": {"hard": False, "weight": w}})
    best, _ = solve_parallel(inst, cfg, seeds=[0], iterations=iters, workers=1)
    k = kpis(inst, cfg, best.solution)
    return {"weight": w, "travel_minutes": k["travel_minutes"], "familiar_carer_pct": k["familiar_carer_pct"],
            "unassigned": k["unassigned"], "waiting_minutes": k["waiting_minutes"]}


def cmd_tradeoff(args):
    inst = _load(args)
    from concurrent.futures import ProcessPoolExecutor
    weights = [0, 2, 5, 10, 20, 40, 80]
    with ProcessPoolExecutor() as ex:
        pts = list(ex.map(_tradeoff_one, [(inst, w, args.iters) for w in weights]))
    md = _md_table(pts)
    print(md)
    with open(os.path.join(OUT, "tradeoff.md"), "w") as f:
        f.write(md + "\n")
    plot_tradeoff(pts, os.path.join(OUT, "tradeoff.png"))


def cmd_bench(args):
    inst = _load(args)
    cfg = load_config()
    comp = compile_prgs(inst, cfg)
    rng = random.Random(0)
    routes = [(rng.randrange(inst.C), rng.sample(range(inst.V), rng.randint(6, 12)), rng.randrange(inst.V))
              for _ in range(20000)]
    rows = []
    times = {}
    for be in ("python", "cpp"):
        K = make_kernel(inst, comp, be)
        t0 = time.perf_counter()
        for k, r, v in routes:
            K.best_insert(k, r, v)
        times[be] = time.perf_counter() - t0
        rows.append({"benchmark": f"best-insertion x20k ({be})", "seconds": f"{times[be]:.3f}"})
    rows.append({"benchmark": "kernel speed-up (C++ vs Python)", "seconds": f"{times['python'] / times['cpp']:.1f}x"})
    its = 300
    ips = {}
    for be in ("python", "cpp"):
        r = ALNS(inst, cfg, backend=be, seed=0).solve(iterations=its)
        ips[be] = r.iterations / r.seconds
        rows.append({"benchmark": f"ALNS iterations/s ({be})", "seconds": f"{ips[be]:.0f} it/s"})
    rows.append({"benchmark": "end-to-end ALNS speed-up", "seconds": f"{ips['cpp'] / ips['python']:.1f}x"})
    n = os.cpu_count() or 1
    w = min(4, n)
    t0 = time.perf_counter()
    solve_parallel(inst, cfg, seeds=range(w), iterations=500, workers=1)
    seq = time.perf_counter() - t0
    t0 = time.perf_counter()
    solve_parallel(inst, cfg, seeds=range(w), iterations=500, workers=w)
    par = time.perf_counter() - t0
    rows.append({"benchmark": f"{w} ALNS runs sequential", "seconds": f"{seq:.1f}"})
    rows.append({"benchmark": f"{w} ALNS runs on {w} processes ({n} cores)", "seconds": f"{par:.1f} ({seq / par:.1f}x)"})
    md = _md_table(rows)
    print(md)
    with open(os.path.join(OUT, "bench.md"), "w") as f:
        f.write(md + "\n")


def main():
    p = argparse.ArgumentParser(prog="careroute")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", default="data/fife_day")
    for name in ("solve", "validate", "tradeoff", "bench"):
        s = sub.add_parser(name)
        s.add_argument("data", nargs="?", default="data/fife_day")
        s.add_argument("--iters", type=int, default=3000)
        s.add_argument("--time-limit", type=float, default=120.0)
        if name == "solve":
            s.add_argument("--config", default=None)
            s.add_argument("--seeds", type=int, default=4)
            s.add_argument("--backend", default="cpp", choices=["cpp", "python"])
            s.add_argument("--tag", default=None)
    args = p.parse_args()
    {"generate": cmd_generate, "solve": cmd_solve, "validate": cmd_validate, "tradeoff": cmd_tradeoff,
     "bench": cmd_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
