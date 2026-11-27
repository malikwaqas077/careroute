"""CareRoute dashboard: switch planning rules and re-plan a synthetic Fife care day.

    streamlit run app.py
"""
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from careroute.generate import generate
from careroute.ingest import load_instance
from careroute.model import hhmm
from careroute.prgs import DEFAULT_CONFIG, REGISTRY, load_config
from careroute.report import explain_unassigned, kpis, plot_gantt, plot_map
from careroute.solver import ALNS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fife_day"
st.set_page_config(page_title="CareRoute", layout="wide")


@st.cache_resource
def get_instance():
    if not (DATA / "visits.csv").exists():
        generate(str(DATA))
    return load_instance(str(DATA))


@st.cache_data
def get_results():
    p = ROOT / "docs" / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


inst, rep = get_instance()
R = get_results()

st.title("CareRoute")
st.caption("Home-care routing and scheduling with switchable planning rules · synthetic care day around "
           "Kirkcaldy, Fife · a self-initiated demo by Waqas Ahmad")

t1, t2, t3, t4 = st.tabs(["1 · Care day", "2 · Planning rules", "3 · Trade-offs", "4 · Proof & speed"])

# --------------------------------------------------------------------------- 1
with t1:
    st.subheader("One day of care at home")
    c = st.columns(4)
    c[0].metric("Visits", inst.V)
    c[1].metric("Clients", len({v.client_id for v in inst.visits}))
    c[2].metric("Carers", inst.C)
    c[3].metric("Care minutes", sum(v.duration for v in inst.visits))
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Data checks on the CSV export**")
        st.caption(f"{rep.rows_loaded['visits.csv']} of {rep.rows_read['visits.csv']} visit rows loaded; "
                   "bad rows are quarantined with a reason, never dropped silently.")
        st.dataframe(pd.DataFrame(rep.quarantined, columns=["file", "row", "id", "reason"]),
                     hide_index=True, use_container_width=True)
        calls = pd.Series([v.earliest // 60 for v in inst.visits]).value_counts().sort_index()
        st.markdown("**Visits by window start (hour)**")
        st.bar_chart(calls)
    with right:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter([v.lon for v in inst.visits], [v.lat for v in inst.visits], s=12, c="black", label="client")
        ax.scatter([c.lon for c in inst.carers], [c.lat for c in inst.carers], s=40, marker="s",
                   c="#4472c4", label="carer home")
        ax.legend(loc="lower right")
        ax.set_title("Clients and carer homes")
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        st.pyplot(fig)
        shifts = pd.Series([f"{hhmm(c.shift_start)}-{hhmm(c.shift_end)}" for c in inst.carers]).value_counts()
        st.markdown("**Carer shifts**")
        st.dataframe(shifts.rename("carers"), use_container_width=True)

# --------------------------------------------------------------------------- 2
with t2:
    st.subheader("Switch planning restrictions and goals, then re-plan")
    st.caption("Each rule is a plug-in that compiles itself into the solver. Changing a rule never changes "
               "the search code.")
    overrides = {}
    cols = st.columns(len(REGISTRY))
    for col, (key, cls) in zip(cols, REGISTRY.items()):
        d = DEFAULT_CONFIG["prgs"].get(key, {})
        with col:
            st.markdown(f"**{key.replace('_', ' ')}**")
            en = st.checkbox("on", value=d.get("enabled", True), key=f"en_{key}")
            hard = False
            if cls.supports_hard:
                hard = st.toggle("hard", value=d.get("hard", True), key=f"hard_{key}", disabled=not en)
            w = st.number_input("weight", value=float(d.get("weight", 1.0)), min_value=0.0, step=1.0,
                                key=f"w_{key}", disabled=not en or hard)
            overrides[key] = {"enabled": en, "hard": hard, "weight": w}
    iters = st.slider("Search iterations", 200, 3000, 1200, step=100)
    if st.button("Plan the day", type="primary"):
        cfg = load_config(overrides=overrides)
        t0 = time.perf_counter()
        res = ALNS(inst, cfg, seed=0).solve(iterations=iters)
        st.session_state["plan"] = (cfg, res, time.perf_counter() - t0)
    if "plan" in st.session_state:
        cfg, res, secs = st.session_state["plan"]
        sol = res.solution
        k = kpis(inst, cfg, sol)
        m = st.columns(6)
        m[0].metric("Visits planned", f"{k['assigned']}/{k['visits']}")
        m[1].metric("Travel (min)", k["travel_minutes"])
        m[2].metric("Paid waiting (min)", k["waiting_minutes"])
        m[3].metric("Familiar carer", f"{k['familiar_carer_pct']}%")
        m[4].metric("Care share of paid time", f"{k['care_share_of_paid_time_pct']}%")
        m[5].metric("Planned in", f"{secs:.1f} s")
        why = explain_unassigned(inst, cfg, sol)
        if why:
            st.markdown("**Unfilled visits, and why**")
            st.dataframe(pd.DataFrame(why), hide_index=True, use_container_width=True)
        st.pyplot(plot_gantt(inst, cfg, sol))
        st.pyplot(plot_map(inst, sol))
    else:
        st.info("Press **Plan the day** to build a rota with these rules.")

# --------------------------------------------------------------------------- 3
with t3:
    st.subheader("Trade-offs between goals")
    if R:
        names = {"travel_only": "Legal & safety rules only", "default": "+ continuity & paid waiting",
                 "fair_and_familiar": "+ stronger continuity & fair workload"}
        df = pd.DataFrame([{"rule set": names[n], "travel min": k["travel_minutes"],
                            "paid waiting min": k["waiting_minutes"], "familiar carer %": k["familiar_carer_pct"],
                            "care share of paid time %": k["care_share_of_paid_time_pct"],
                            "unfilled": k["unassigned"]} for n, k in R["configs"].items()])
        st.dataframe(df, hide_index=True, use_container_width=True)
        tr = pd.DataFrame(R["tradeoff"])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(tr["travel_minutes"], tr["familiar_carer_pct"], "o-", color="#4472c4")
        for _, r in tr.iterrows():
            ax.annotate(f"w={r['weight']:g}", (r["travel_minutes"], r["familiar_carer_pct"]),
                        textcoords="offset points", xytext=(6, -10), fontsize=8)
        ax.set_xlabel("total travel minutes")
        ax.set_ylabel("visits by a familiar carer (%)")
        ax.set_title("Continuity of care vs travel (weight sweep)")
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        st.caption("About 71% of visits can be served by a familiar carer who is qualified and on shift: that "
                   "is the ceiling. Single-seed runs, so the curve has some noise.")
    else:
        st.warning("Run scripts/precompute.py to load measured results.")

# --------------------------------------------------------------------------- 4
with t4:
    st.subheader("Is the heuristic any good? Compared with an exact MILP")
    if R:
        s = R["validation_summary"]
        c = st.columns(3)
        c[0].metric("Proven optimum matched", f"{s['best_of_4_optimal']} of {s['instances']}")
        c[1].metric("Worst gap", f"{s['worst_gap_pct']:.2f}%")
        c[2].metric("ALNS vs MILP time", f"{s['max_alns_s']:.2f} s vs {s['max_milp_s']:.0f} s")
        st.dataframe(pd.DataFrame(R["validation"]), hide_index=True, use_container_width=True)
        st.subheader("Performance")
        st.dataframe(pd.DataFrame(R["bench"]), hide_index=True, use_container_width=True)
        st.caption("C++ route kernel with a Python twin (tested to agree), plus independent ALNS runs on "
                   "separate cores. The search loop itself is still Python, which caps the end-to-end gain.")
