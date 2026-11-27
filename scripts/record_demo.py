"""Record a captioned walkthrough of the CareRoute dashboard (Playwright + Chrome).

    streamlit run app.py --server.port 8630 --server.headless true
    python scripts/record_demo.py CareRoute_Demo_Waqas_Ahmad.mp4
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = "http://localhost:8630"
OUT = Path(sys.argv[1]).resolve()
TMP = OUT.parent / "_video_tmp"
W, H = 1440, 900
R = json.loads((ROOT / "docs" / "results.json").read_text())

OVERLAY_JS = """
([kind, title, sub]) => {
  let el = document.getElementById('cr-cap');
  if (!el) { el = document.createElement('div'); el.id = 'cr-cap'; document.body.appendChild(el); }
  if (kind === 'none') { el.style.display = 'none'; return; }
  if (kind === 'card') {
    el.style.cssText = 'display:flex;position:fixed;inset:0;z-index:2147483647;background:linear-gradient(135deg,#0f2742,#1f4e79);' +
      'color:#fff;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:60px;' +
      'font-family:Segoe UI,Arial,sans-serif;';
    el.innerHTML = '<div style="font-size:52px;font-weight:700;margin-bottom:22px">' + title + '</div>' +
                   '<div style="font-size:26px;line-height:1.5;max-width:1150px;opacity:.93">' + sub + '</div>';
  } else {
    el.style.cssText = 'display:block;position:fixed;left:50%;bottom:22px;transform:translateX(-50%);z-index:2147483647;width:1150px;' +
      'background:rgba(15,39,66,.94);color:#fff;padding:16px 26px;border-radius:12px;max-width:1150px;' +
      'font-family:Segoe UI,Arial,sans-serif;box-shadow:0 8px 30px rgba(0,0,0,.35);';
    el.innerHTML = '<div style="font-size:15px;letter-spacing:.08em;text-transform:uppercase;color:#9cc3ea;margin-bottom:6px">' +
                   title + '</div><div style="font-size:22px;line-height:1.45">' + sub + '</div>';
  }
}
"""


def main():
    c = R["configs"]
    to, de, ff = c["travel_only"], c["default"], c["fair_and_familiar"]
    v = R["validation_summary"]
    TMP.mkdir(exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        ctx = b.new_context(viewport={"width": W, "height": H}, record_video_dir=str(TMP),
                            record_video_size={"width": W, "height": H})
        page = ctx.new_page()
        t_start = time.monotonic()
        page.goto(URL)
        page.get_by_text("One day of care at home").wait_for(timeout=180_000)
        page.wait_for_timeout(3000)

        def cap(kind, title="", sub="", hold=0):
            page.evaluate(OVERLAY_JS, [kind, title, sub])
            if hold:
                page.wait_for_timeout(hold)

        def tab(name):
            page.get_by_role("tab", name=name).click()
            page.wait_for_timeout(2000)

        def plan():
            page.get_by_role("button", name="Plan the day").click()
            page.wait_for_timeout(800)
            page.get_by_text("Planned in").wait_for(timeout=120_000)
            page.wait_for_timeout(1500)

        t_card = time.monotonic() - t_start
        cap("card", "CareRoute",
            "Home-care routing and scheduling with switchable planning rules"
            "<br><br><span style='font-size:22px'>A self-initiated demo by <b>Waqas Ahmad</b><br>"
            "for the University of Edinburgh × Oran Homecare KTP (job 15240)"
            "<br><br>Synthetic care day around Kirkcaldy, Fife · invented clients, carers and addresses</span>", 7000)

        cap("bar", "Step 1 · The care day",
            "150 morning, lunch, tea and bed calls for 60 clients, and 24 carers on early, late and long shifts, "
            "with skills, gender preferences and familiar carers.", 8000)
        cap("bar", "Data checks before planning",
            "Five realistic export errors were planted in the CSV: an impossible time, an inverted window, a "
            "missing geocode, an unknown skill code and a duplicate ID. All five are quarantined with a reason.", 9000)

        tab("2 · Planning rules")
        cap("bar", "Step 2 · Every rule is a switchable plug-in",
            "Time windows, shift hours, skills, gender preference, continuity of care, paid waiting and workload "
            "balance. Each can be turned on or off, made hard or soft, and weighted without touching the solver.",
            9000)
        plan()
        cap("bar", "The default rule set",
            "Adaptive large neighbourhood search with a C++ route kernel plans the day in a few seconds. "
            "Hard rules are never broken.", 8000)

        for key in ("en_continuity_of_care", "en_paid_waiting"):
            page.locator(f".st-key-{key} label").click()
            page.wait_for_timeout(700)
        cap("bar", "Switch the goals off: travel only",
            "Turning off continuity and paid waiting leaves a pure travel minimiser.", 4000)
        plan()
        cap("bar", "Shorter travel, but carers sit idle",
            f"Measured over full runs: travel {to['travel_minutes']:,} min, but paid waiting {to['waiting_minutes']:,} "
            f"min and only {to['familiar_carer_pct']}% of visits by a familiar carer. With the goals on, waiting "
            f"drops to {de['waiting_minutes']} min for {100 * (de['travel_minutes'] / to['travel_minutes'] - 1):.0f}% "
            "more travel.", 10000)

        for key in ("en_continuity_of_care", "en_paid_waiting"):
            page.locator(f".st-key-{key} label").click()
            page.wait_for_timeout(500)
        w = page.locator(".st-key-w_continuity_of_care input")
        w.fill("25")
        w.press("Enter")
        page.wait_for_timeout(800)
        cap("bar", "Weight continuity of care more heavily",
            "Same data, one number changed in the configuration.", 3500)
        plan()
        cap("bar", "Familiar faces for clients",
            f"Measured: {ff['familiar_carer_pct']}% of visits by a familiar carer, against {de['familiar_carer_pct']}% "
            f"by default, for {ff['travel_minutes'] - de['travel_minutes']:,} more travel minutes. The planner "
            "chooses the balance.", 9500)
        page.mouse.wheel(0, 500)
        page.wait_for_timeout(1200)
        cap("bar", "Unfilled visits are explained",
            "One 07:15 dementia-and-medication call cannot be placed: all six qualified carers on shift are fully "
            "booked. That is a staffing conversation, not a solver bug.", 9000)
        page.mouse.wheel(0, 900)
        page.wait_for_timeout(1500)
        cap("bar", "The rota the planner sees",
            "Blue bars are care visits, orange is travel, grey is the shift. Every hard rule holds.", 8000)
        page.mouse.wheel(0, -1400)

        tab("3 · Trade-offs")
        cap("bar", "Step 3 · Trade-offs laid out",
            "A weight sweep shows what each extra point of continuity costs in travel, so Oran can pick a "
            "policy rather than accept one hidden in the code.", 9000)

        tab("4 · Proof & speed")
        cap("bar", "Step 4 · Checked against the exact optimum",
            f"An exact MILP (HiGHS) proved the optimum on {v['instances']} sub-problems of up to 28 visits. "
            f"The best of four parallel ALNS runs matched it on {v['best_of_4_optimal']} and came within "
            f"{v['worst_gap_pct']:.1f}% on the other, in under {v['max_alns_s']:.2f} s against up to "
            f"{v['max_milp_s']:.0f} s for the MILP.", 10500)
        cap("bar", "Performance",
            "C++ route kernel 3.8× faster than Python (with a test that both agree), and independent searches "
            "on four cores 3.5× faster. Next: move the repair loop into C++ and add OpenMP within a run.", 9000)

        cap("card", "github.com/malikwaqas077/careroute",
            "Python · C++ · adaptive large neighbourhood search · SciPy/HiGHS MILP · Streamlit · tests · CI<br><br>"
            "<span style='font-size:22px'>Next for a real deployment: Oran's planning data, road-network travel "
            "times, double-handed visits, breaks and same-day re-planning"
            "<br><br>Waqas Ahmad · malikwaqas077@gmail.com</span>", 8000)
        video = page.video
        ctx.close()
        src = Path(video.path())
        b.close()

    ffm = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffm, "-y", "-loglevel", "error", "-ss", f"{max(t_card - 0.3, 0):.2f}", "-i", str(src),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "medium",
                    "-movflags", "+faststart", str(OUT)], check=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
