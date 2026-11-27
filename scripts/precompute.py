"""Collect measured results into docs/results.json for the dashboard and the video.

Run the experiments first (they write results/):
    python -m careroute solve --config configs/<name>.json --tag <name>   (default, travel_only, fair_and_familiar)
    python -m careroute validate ; python -m careroute tradeoff ; python -m careroute bench
then:  python scripts/precompute.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def md_rows(path):
    lines = [ln for ln in path.read_text().splitlines() if ln.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(head, [c.strip() for c in ln.strip("|").split("|")])) for ln in lines[2:]]


def main():
    out = {"configs": {}}
    for name in ("travel_only", "default", "fair_and_familiar"):
        out["configs"][name] = json.loads((RES / f"kpis_{name}.json").read_text())["kpis"]
    out["validation"] = md_rows(RES / "validation.md")
    out["tradeoff"] = [{k: float(v) for k, v in r.items()} for r in md_rows(RES / "tradeoff.md")]
    out["bench"] = md_rows(RES / "bench.md")
    pct = lambda s: float(re.search(r"\(([-+]?\d+\.\d+)%\)", s).group(1))
    v = out["validation"]
    out["validation_summary"] = {
        "instances": len(v),
        "best_of_4_optimal": sum(abs(pct(r["ALNS best of 4"])) < 1e-9 for r in v),
        "worst_gap_pct": max(pct(r["ALNS best of 4"]) for r in v),
        "max_alns_s": max(float(r["ALNS s"]) for r in v),
        "max_milp_s": max(float(r["MILP s"]) for r in v),
    }
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["validation_summary"]))


if __name__ == "__main__":
    main()
