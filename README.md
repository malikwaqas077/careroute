# CareRoute

**Home-care routing and scheduling with switchable planning rules.** Walkthrough video: [docs/CareRoute_Demo_Waqas_Ahmad.mp4](docs/CareRoute_Demo_Waqas_Ahmad.mp4) · dashboard: `streamlit run app.py`
A self-initiated demo built for the University of Edinburgh × Oran Homecare KTP
(Home Healthcare Optimisation Engineer). All data is synthetic: the clients,
carers and addresses are invented and placed around Kirkcaldy and Fife.

CareRoute plans one day of care-at-home visits (morning, lunch, tea and bed calls)
across a team of carers. It respects agreed time windows, shifts, skills and gender
preferences, and trades off travel time against continuity of care and paid waiting.

```
CSV exports ──► ingest + validation ──► PRG compiler ──► ALNS search ──► rota, map, KPIs
 (carers,        (quarantine with      (rules → costs,    (C++ kernel,    unassigned-visit
  visits)         reasons)              flags, matrices)   multi-start)    explanations
                                              │
                                              └──► exact MILP (HiGHS) on sub-problems = validation
```

## Why it is built this way

The KTP brief asks for a tool where **planning restrictions and goals (PRGs) can be
switched on and off without rewriting the tool**, plus trade-off mechanisms for goals
that conflict. Every rule in CareRoute is a small plug-in class (`careroute/prgs.py`)
that *compiles itself* into three kinds of solver input:

| PRG contributes to | Used for |
|---|---|
| a carer × visit cost matrix (∞ = forbidden) | skills, gender preference, continuity of care |
| the route-timing kernel (weights + hard/soft flags) | time windows, shift hours, paid waiting |
| a solution-level cost | workload balance (not additive per visit) |

Each PRG can be enabled or disabled, set hard or soft, and weighted in JSON. The search,
the C++ kernel and the MILP never change:

```json
{ "prgs": {
    "time_windows":       {"enabled": true,  "hard": true},
    "continuity_of_care": {"enabled": true,  "hard": false, "weight": 25},
    "workload_balance":   {"enabled": true,  "weight": 1.0} } }
```

| PRG | Hard | Soft |
|---|---|---|
| `time_windows` | start inside the agreed window | penalty per minute late |
| `shift_hours` | home by shift end | penalty per minute of overtime |
| `skills` | carer holds every required skill | penalty per missing skill |
| `gender_preference` | respect client preference | penalty |
| `continuity_of_care` | only familiar carers | penalty per unfamiliar visit |
| `paid_waiting` | – | penalty per idle minute between visits |
| `workload_balance` | – | penalty × std-dev of carer working minutes |

Adding a new rule means writing one class with an `apply()` method.

## Components

* **Ingest** (`ingest.py`): checks the schema, times, windows, durations, skill codes,
  duplicate IDs and service-area geocodes. Bad rows go to `out/quarantine.csv` with a
  reason instead of being dropped silently. The generator plants five realistic export
  errors and all five are caught.
* **ALNS** (`solver.py`): adaptive large neighbourhood search. There are five destroy
  operators (random, worst, related/Shaw, *client*, route) and two repair operators
  (greedy, regret-2). Operator weights adapt and a simulated-annealing acceptance
  criterion is used. The *client* operator removes all of a client's visits, which
  lets continuity re-form.
* **Kernel** (`csrc/route_kernel.cpp`, `kernel.py`): the C++ code for route timing and
  best insertion, called through ctypes. A pure-Python twin has identical semantics, and
  a test checks that the two agree on 2,000 random routes for each rule setting.
* **Parallel multi-start**: independent ALNS runs on separate CPU cores, keeping the best.
* **Exact MILP** (`milp.py`): a multi-depot VRP with time windows, shifts and the same
  compiled pairing costs, solved with HiGHS. It is used to measure the heuristic's gap
  to the proven optimum.
* **Planner outputs** (`report.py`): KPIs, a per-carer rota (Gantt), a route map, a routes
  CSV, and an explanation of *why* each unfilled visit could not be placed: a hard rule,
  shift coverage, or capacity at that hour.

## Results (synthetic Fife day: 150 visits, 60 clients, 24 carers)

All numbers come from `python -m careroute …` on a 4-core desktop and are copied into `results/`.

### 1. Same data, different rules (config change only)

| config | travel min | paid waiting min | familiar carer | care share of paid time | unfilled |
|---|---|---|---|---|---|
| `travel_only` (legal/safety rules only) | 1,680 | 2,093 | 8.7% | 57.8% | 1 |
| `default` (+ continuity w=10, waiting w=0.2) | 1,871 | 349 | 23.5% | 69.9% | 1 |
| `fair_and_familiar` (continuity w=25, workload balance) | 2,349 | 419 | 49.0% | 65.1% | 1 |

The pure travel minimiser leaves carers idle for about 35 hours, because it packs short
hops and then waits for windows to open. Turning on `paid_waiting` cuts that by 83% for
11% more travel. One morning visit (07:15–08:45, dementia + medication) is unfilled under
every config. The explainer reports this as **capacity**: all six qualified carers on
shift are fully booked. That is a staffing insight for the planner, not a solver failure.

### 2. Continuity vs travel trade-off (`results/tradeoff.png`)

| continuity weight | 0 | 2 | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|---|---|
| travel minutes | 1,808 | 1,834 | 1,883 | 1,841 | 2,183 | 2,455 | 2,573 |
| familiar carer % | 10.7 | 16.1 | 17.4 | 19.6 | 38.9 | 48.0 | 56.1 |

About 71% of visits *can* be served by a familiar carer who is qualified and on shift,
so that is the ceiling. Doubling continuity from about 20% to about 39% costs about 18%
more travel. Each point is a single-seed run, so the curve has some noise (w=5 is
dominated by w=10). Multi-seed runs smooth it.

### 3. Heuristic vs exact optimum (`results/validation.md`)

Each sub-problem takes a few carers and the morning visits they serve. The MILP may
re-assign them freely.

| instance | MILP optimum | MILP time | ALNS, 1 run | ALNS time | ALNS, best of 4 |
|---|---|---|---|---|---|
| 8 visits / 2 carers | 205.4 | 0.0 s | 0.00% | 0.14 s | 0.00% |
| 10 / 3 | 210.6 | 0.0 s | 0.00% | 0.17 s | 0.00% |
| 12 / 3 | 330.4 | 0.0 s | 0.00% | 0.17 s | 0.00% |
| 14 / 4 | 286.4 | 0.1 s | +2.69% | 0.19 s | +2.69% |
| 16 / 4 | 484.8 | 1.4 s | 0.00% | 0.20 s | 0.00% |
| 20 / 5 | 435.3 | 10.5 s | +1.26% | 0.23 s | 0.00% |
| 24 / 6 | 537.9 | 9.4 s | +0.45% | 0.29 s | 0.00% |
| 28 / 7 | 619.2 | 79.0 s | 0.00% | 0.32 s | 0.00% |

The MILP proves optimality (bound = objective) but its time grows quickly: 79 s at 28
visits, and a full day of 150 visits is out of reach. ALNS stays under 0.35 s and the
best-of-4 parallel run hits the proven optimum on 7 of the 8 instances (`results/validation.md`).

### 4. Performance (`results/bench.md`)

| | |
|---|---|
| best-insertion kernel, C++ vs Python | 3.8× faster |
| end-to-end ALNS, C++ vs Python | 2.5× faster (262 vs 107 iterations/s) |
| 4 ALNS runs on 4 cores vs sequential | 3.5× faster |

The end-to-end gain is smaller than the kernel gain because the search loop is still
Python and every kernel call crosses ctypes. The next steps are below.

## Run it

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python numpy scipy matplotlib pytest
.venv/bin/python -m careroute generate                       # synthetic Fife day → data/fife_day
.venv/bin/python -m careroute solve --config configs/default.json
.venv/bin/python -m careroute validate                       # ALNS vs exact MILP
.venv/bin/python -m careroute tradeoff                       # continuity vs travel sweep
.venv/bin/python -m careroute bench                          # C++ vs Python, parallel speed-up
.venv/bin/python -m pytest -q                                # 7 tests
```

The C++ kernel is compiled automatically with `g++ -O3` on first use. If no compiler is
found, CareRoute falls back to the Python kernel.

## Limitations and next steps

* **Travel times** are straight-line × 1.35 at 40 km/h plus parking. A real deployment
  would plug a road-network matrix (e.g. OSRM) into `build_travel_matrix`.
* **Not yet modelled**: double-handed visits (two carers with a hoist, synchronised
  starts), breaks, visits that depend on each other, and multi-day continuity. All of
  these fit the PRG pattern, apart from synchronisation, which needs a kernel extension.
* **Performance**: move the whole repair loop (all carers × positions, cached deltas) into
  C++ to remove per-call overhead. Add delta evaluation with forward time slack (O(1)
  feasibility checks). Use OpenMP inside one run, on top of the process-level multi-start.
* **Trade-offs**: replace weight sweeps with ε-constraint or an NSGA-II front, so
  planners pick from a set of non-dominated rotas.
* **Re-planning**: same-day disruption (sickness, hospital discharge) via repair-only ALNS
  that starts from the live rota.
