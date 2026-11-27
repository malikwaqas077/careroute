import math
import random

import pytest

from careroute.generate import generate
from careroute.ingest import load_instance
from careroute.kernel import CppKernel, PyKernel
from careroute.model import small_benchmark
from careroute.prgs import compile_prgs, load_config
from careroute.solver import ALNS


@pytest.fixture(scope="module")
def inst(tmp_path_factory):
    d = tmp_path_factory.mktemp("fife")
    generate(str(d))
    i, rep = load_instance(str(d))
    i._report = rep
    return i


def test_ingest_quarantines_planted_errors(inst):
    reasons = " | ".join(q[3] for q in inst._report.quarantined)
    assert len(inst._report.quarantined) == 5
    for needle in ("invalid time", "window_end before", "outside service area", "unknown skill", "duplicate"):
        assert needle in reasons


@pytest.mark.parametrize("cfg_over", [{}, {"time_windows": {"hard": False, "weight": 5}},
                                      {"shift_hours": {"hard": False, "weight": 3}}])
def test_cpp_and_python_kernels_agree(inst, cfg_over):
    comp = compile_prgs(inst, load_config(overrides=cfg_over))
    py, cpp = PyKernel(inst, comp), CppKernel(inst, comp)
    rng = random.Random(1)
    for _ in range(2000):
        k = rng.randrange(inst.C)
        r = rng.sample(range(inst.V), rng.randint(0, 10))
        a, b = py.route_cost(k, r), cpp.route_cost(k, r)
        assert (a == b == math.inf) or abs(a - b) < 1e-6
        v = rng.randrange(inst.V)
        if v not in r:
            (ca, pa), (cb, pb) = py.best_insert(k, r, v), cpp.best_insert(k, r, v)
            assert (ca == cb == math.inf) or (abs(ca - cb) < 1e-6 and pa == pb)


def test_hard_rules_hold_in_solution(inst):
    cfg = load_config()
    r = ALNS(inst, cfg, seed=0).solve(iterations=300)
    comp = compile_prgs(inst, cfg)
    K = PyKernel(inst, comp)
    for k, route in enumerate(r.solution.routes):
        c = inst.carers[k]
        assert K.route_cost(k, route) < math.inf          # windows + shift
        for v in route:
            vis = inst.visits[v]
            assert vis.skills <= c.skills                   # skills
            assert not vis.gender_pref or vis.gender_pref == c.gender
    seen = [v for rt in r.solution.routes for v in rt] + list(r.solution.unassigned)
    assert sorted(seen) == list(range(inst.V))              # every visit exactly once


def test_switching_prg_changes_compiled_model_not_code(inst):
    on = compile_prgs(inst, load_config())
    off = compile_prgs(inst, load_config(overrides={"continuity_of_care": {"enabled": False}}))
    hard = compile_prgs(inst, load_config(overrides={"continuity_of_care": {"hard": True}}))
    fin = lambda a: a[a < math.inf].sum()
    assert fin(on.static) > fin(off.static)
    assert (hard.static == math.inf).sum() > (on.static == math.inf).sum()
    assert "continuity_of_care" not in [p.key for p in off.active]


def test_alns_matches_exact_milp_on_small_instance(inst):
    from careroute.milp import solve_milp
    cfg = load_config(overrides={"paid_waiting": {"enabled": False}})
    full = ALNS(inst, cfg, seed=0).solve(iterations=300).solution
    sub = small_benchmark(inst, full, n_carers=3, max_visits=10, seed=1)
    m = solve_milp(sub, cfg, time_limit=60)
    a = ALNS(sub, cfg, seed=0).solve(iterations=800)
    assert m["objective"] is not None
    assert a.cost >= m["objective"] - 1e-6                  # MILP is a valid lower bound
    assert a.cost <= m["objective"] * 1.05                  # heuristic within 5%
