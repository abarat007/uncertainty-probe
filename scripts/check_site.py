"""Check the demo before it is deployed. Run it from the project root:

    uv run --with playwright python scripts/check_site.py [--shots DIR] [--url https://...]

It copies exactly the files Vercel would upload, checks them, then uses the site in a real browser at six screen sizes. It exits with an error if
anything is wrong. --url runs only the browser checks, on a deployed site. --shots saves screenshots.
"""

import argparse
import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SITE = ROOT / "site"
UPLOAD = {"index.html", "style.css", "app.js", "logic.js", "ui.js", "research.js", "data.json", "research_summary.json", "paper.pdf",
          "mmlu-license.txt", "fonts", "vercel.json"}  # fmt: skip
VIEWS = ("research", "play", "explore", "flag", "types")
SIZES = ((1440, 900), (1280, 800), (1024, 768), (390, 844), (375, 812), (360, 800))
GROUPS = {"": 1446, "both_correct": 458, "only_qwen_wrong": 168, "only_smol_wrong": 365, "both_wrong": 455}
problems: list[str] = []


def check(ok, message):
    if not ok:
        problems.append(message)
        print("FAIL", message)


# ---------- Files ----------
def copy_upload(target: Path) -> None:
    allowed = {
        line[1:].strip() for line in (SITE / ".vercelignore").read_text().splitlines() if line.startswith("!")
    }
    check(allowed == UPLOAD, f"upload list differs from the expected files: {sorted(allowed ^ UPLOAD)}")
    for name in sorted(allowed):
        source = SITE / name
        if not source.exists() or (source.is_file() and source.stat().st_size == 0):
            check(False, f"site/{name} is missing or empty. Run: uv run python scripts/build_site.py")
        elif source.is_dir():
            shutil.copytree(source, target / name)
        else:
            shutil.copyfile(source, target / name)


def check_files(folder: Path) -> None:
    from extension import site_summary
    from extension.common import load_published

    data = json.loads((folder / "data.json").read_text())
    summary = json.loads((folder / "research_summary.json").read_text())
    check(
        set(data) == {"items", "models"} and set(data["models"]) == {"qwen", "smol"},
        "data.json has unexpected keys or models",
    )
    check(len(data["items"]) == 1446, f"data.json has {len(data['items'])} questions")
    check(
        all(
            set(q) == {"id", "subject", "question", "choices", "gold", "numeric"} and len(q["choices"]) == 4
            for q in data["items"]
        ),
        "a question has unexpected fields",
    )
    for name, m in data["models"].items():
        check(
            set(m) == {"chosen", "probs", "stated", "weighted_percent", "risk"},
            f"{name} has unexpected fields",
        )
        check(
            set(m["risk"]) == {"probe", "max_prob", "weighted", "output_only", "combined"},
            f"{name} is missing a method",
        )
        check(
            all(len(v) == 1446 for v in (m["chosen"], m["probs"], m["stated"], *m["risk"].values())),
            f"{name} has the wrong number of rows",
        )
        published = load_published().query("model == @name").sort_values("item_id")
        wrong = [int(c != q["gold"]) for c, q in zip(m["chosen"], data["items"], strict=True)]
        check(
            wrong == published.y.tolist(),
            f"{name}: right and wrong answers differ from the published predictions",
        )
    check(
        summary == json.loads(json.dumps(site_summary.build())),
        "research_summary.json is out of date. Run: uv run python -m extension.site_summary",
    )
    check(
        (folder / "paper.pdf").read_bytes() == (ROOT / "RESEARCH_REPORT.pdf").read_bytes(),
        "paper.pdf is not the current report",
    )
    check((folder / "paper.pdf").read_bytes().startswith(b"%PDF"), "paper.pdf is not a PDF")

    private = re.compile(
        r"/Users/|RESEARCH_GUIDE|Probe_Spec|[\w.]+@[\w]+\.edu|\bMATS\b|matsprogram|api[_-]?key|secret"
    )
    for path in folder.rglob("*"):
        if path.suffix in (".js", ".html", ".css", ".json", ".txt") and path.name != "data.json":
            found = private.findall(path.read_text())
            check(not found, f"{path.name} contains private text: {found}")
    for path in folder.glob("*.js"):
        check(
            subprocess.run(["node", "--check", path], capture_output=True).returncode == 0,
            f"{path.name} has a syntax error",
        )
    logic = subprocess.run(["node", str(SITE / "test.mjs")], capture_output=True, text=True)
    check(logic.returncode == 0, f"site/test.mjs failed:\n{logic.stderr[-800:]}")


def check_link(url: str) -> None:
    prefix = "https://github.com/abarat007/uncertainty-probe/blob/main/"
    if url.startswith(prefix):
        check((ROOT / url.removeprefix(prefix)).exists(), f"{url} has no matching file in this repository")
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "link-check"}), timeout=15)
    except urllib.error.HTTPError as err:
        check(err.code not in (404, 410), f"{url} returned {err.code}")
    except OSError as err:
        print("warning: could not reach", url, err)


# ---------- Browser ----------
def launch(p):
    for options in ({}, {"channel": "chrome"}, {"executable_path": os.environ.get("CHROMIUM_PATH")}):
        try:
            return p.chromium.launch(**options)
        except Exception:  # noqa: BLE001 - try the next browser
            continue
    raise SystemExit("No browser found. Run: uv run --with playwright playwright install chromium")


def layout(page, name):
    """Things that would look broken: sideways scrolling, clipped controls, text outside its box, tiny type."""
    bad = page.evaluate("""() => {
      const out = [], seen = (e) => e.getClientRects().length && getComputedStyle(e).visibility !== "hidden";
      if (document.documentElement.scrollWidth > innerWidth) out.push("page scrolls sideways");
      for (const e of document.querySelectorAll("button, a, h1, h2, h3, p, .value, .plotrow span, dt, dd, th, td, select")) {
        if (!seen(e) || e.closest("[aria-hidden=true] svg")) continue;
        const r = e.getBoundingClientRect();
        if ((r.right > innerWidth + 1 || r.left < -1) && !e.closest(".scroll")) out.push("off screen: " + e.textContent.slice(0, 40));
        if (/^(BUTTON|A|H1|H2|H3)$/.test(e.tagName) && e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).display !== "inline") out.push("clipped: " + e.textContent.slice(0, 40));
        if (parseFloat(getComputedStyle(e).fontSize) < 12 && e.textContent.trim()) out.push("small text: " + e.textContent.slice(0, 40));
      }
      const wide = (e) => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect(); };
      for (const e of document.querySelectorAll(".card p, .card dd, .card h2, .card h3, .plotrow .value")) {
        if (seen(e) && wide(e).right > e.closest(".card").getBoundingClientRect().right - 8) out.push("text past the card edge: " + e.textContent.slice(0, 40));
      }
      for (const t of document.querySelectorAll(".plot text")) {
        const r = t.getBoundingClientRect(), b = t.ownerSVGElement.getBoundingClientRect();
        if (r.right > b.right + 1 || r.left < b.left - 1) out.push("chart label cut off: " + t.textContent);
      }
      for (const a of document.querySelectorAll(".axis div")) {
        const m = a.parentElement.previousElementSibling.querySelector(".mark").getBoundingClientRect(), r = a.getBoundingClientRect();
        if (Math.abs(m.left - r.left) > 1 || Math.abs(m.right - r.right) > 1) out.push("axis does not line up with its chart");
      }
      for (const d of document.querySelectorAll(".dial")) {
        if (!seen(d)) continue;
        const [r, f] = [".bed", ".face"].map((c) => d.querySelector(c).getBoundingClientRect());
        if (Math.abs(r.top + r.bottom - f.top - f.bottom) > 2 || Math.abs(r.left + r.right - f.left - f.right) > 2) out.push("dial is off centre");
      }
      for (const s of document.querySelectorAll(".scroll")) if (s.scrollWidth > s.clientWidth + 1) out.push("table scrolls sideways");
      for (const row of document.querySelectorAll(".plotrow:not(.axis)")) {
        const [a, m, v] = [...row.children].map((c) => c.getBoundingClientRect());
        const hit = (p, q) => p.left < q.right - 1 && q.left < p.right - 1 && p.top < q.bottom - 1 && q.top < p.bottom - 1;
        if (hit(a, m) || hit(m, v) || hit(a, v)) out.push("overlap in chart row: " + row.textContent.slice(0, 40));
      }
      const levels = [...document.querySelectorAll("h1,h2,h3,h4")].filter(seen).map((h) => +h.tagName[1]);
      levels.forEach((l, i) => { if (i && l > levels[i - 1] + 1) out.push("heading level skipped"); });
      for (const e of document.querySelectorAll("button, a, input, select")) if (seen(e) && !(e.textContent.trim() || e.getAttribute("aria-label") || e.labels?.length)) out.push("control without a name");
      const ids = [...document.querySelectorAll("[id]")].map((e) => e.id); if (new Set(ids).size < ids.length) out.push("repeated id");
      return [...new Set(out)];
    }""")
    for b in bad:
        check(False, f"{name}: {b}")


def visit(page, base, view):
    page.goto(f"{base}/#{view}")
    page.wait_for_selector("main[aria-busy=false] .card")


def screens(base, size, shots):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = launch(p)
        page = browser.new_page(viewport={"width": size[0], "height": size[1]}, reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        for view in VIEWS:
            visit(page, base, view)
            if view == "explore":
                page.locator("#main details summary").first.click()
            if view == "flag":
                page.click("#baselines")
            if view == "play":
                page.locator(".info summary").click()
                layout(page, f"{size[0]}px {view} question")
                page.click("text=It's wrong")
            layout(page, f"{size[0]}px {view}")
            if shots:
                page.screenshot(path=f"{shots}/{size[0]}-{view}.png", full_page=view != "explore")
        check(not errors, f"{size[0]}px: browser errors {errors[:3]}")
        browser.close()


def behaviour(base):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = launch(p)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(base)
        page.wait_for_selector("main[aria-busy=false] .card")
        current = lambda: page.locator("nav [aria-current]").inner_text()  # noqa: E731
        check(
            current() == "Research" and page.locator("nav a").count() == 5,
            "the site does not open on Research with five tabs",
        )
        check(not page.locator("#models").is_visible(), "the model switch shows on the Research page")
        body = page.locator("main").inner_text()
        for value in (
            "0.687",
            "0.625",
            "40.7 → 22.6",
            "0.687 → 0.689",
            "458",
            "365",
            "168",
            "455",
            "0.642",
            "0.512",
            "1,446",
            "about 44%",
            "Exploratory",
            "38.5",
            "3.8",
            "67% wrong",
            "31% wrong",
        ):
            check(value in body, f"Research page does not show {value}")
        links = set(page.eval_on_selector_all("a[href^=http]", "a => a.map(x => x.href)"))
        check(
            page.request.get(f"{base}/paper.pdf").headers["content-type"] == "application/pdf",
            "the paper link does not serve a PDF",
        )
        for k, view in enumerate(VIEWS):  # keyboard navigation
            page.locator("nav a").nth(k).focus()
            page.keyboard.press("Enter")
            page.wait_for_function(f"document.body.dataset.view === '{view}'")
            check(
                page.locator("#models").is_visible() == (view != "research"), f"wrong model switch on {view}"
            )
        page.evaluate("location.hash = '#constructor'")
        page.wait_for_function("document.body.dataset.view === 'research'")

        # Game: right and wrong guesses score correctly, and each model keeps its own game.
        visit(page, base, "play")
        for k in range(1, 7):
            check(
                "✓ Correct" not in page.locator(".ask").inner_text(), "the answer is visible before guessing"
            )
            page.click("text=It's wrong" if k % 2 else "text=It's right")
            said = page.locator("#verdict").inner_text()
            check(
                ("incorrectly" not in said) == (("was wrong" in said) == bool(k % 2)),
                f"wrong verdict: {said}",
            )
            check(
                page.locator(".dial.big .face").inner_text().split("\n")[0].endswith(f"/{k}"),
                "score does not count rounds",
            )
            page.keyboard.press("Enter")  # focus moves to "Next question"
            page.wait_for_selector("text=It's wrong")
        page.click("[data-model=smol]")
        check(
            "–" in page.locator(".dial.big .face").inner_text(),
            "the second model does not start its own game",
        )
        page.click("[data-model=qwen]")
        check("/6" in page.locator(".dial.big .face").inner_text(), "switching models loses the score")

        # Explore
        visit(page, base, "explore")
        found = lambda: int(page.locator("p[role=status]").inner_text().split()[0].replace(",", ""))  # noqa: E731
        for group, n in GROUPS.items():
            page.select_option("#f-group", group)
            check(found() == n, f"cross-model filter {group or 'all'} shows {found()}, expected {n}")
        page.select_option("#f-group", "only_qwen_wrong")
        page.select_option("#f-outcome", "wrong")
        check(found() == 168, "filters do not combine")
        page.select_option("#f-outcome", "right")
        check(found() == 0 and page.locator(".empty").is_visible(), "no message when nothing matches")
        page.click(".empty button")
        check(found() == 1446 and page.input_value("#f-group") == "", "reset does not clear the filters")
        page.select_option("#f-group", "only_smol_wrong")
        page.locator("#main details summary").first.click()
        sides = [page.locator(".side").nth(k).inner_text() for k in (0, 1)]
        check("correct ✓" in sides[0] and "incorrect ✗" in sides[1], "side-by-side comparison is wrong")

        # Flag answers
        visit(page, base, "flag")
        tiles = lambda: page.locator(".tile .huge").all_inner_texts()  # noqa: E731
        check(tiles() == ["168", "182", "137", "124"], f"20% counts for Qwen: {tiles()}")
        page.click("#baselines")
        check(tiles() == ["168", "182", "137", "188", "183", "124"], f"baselines for Qwen: {tiles()}")
        check(
            page.locator(".legend > span").count() == 6 and page.locator(".plot polyline").count() == 5,
            "chart and legend disagree",
        )
        page.click("[data-model=smol]")
        check(tiles() == ["194", "210", "166", "204", "209", "164"], f"baselines for SmolLM2: {tiles()}")
        page.focus("#share")
        page.keyboard.press("ArrowRight")
        check(
            page.locator("#share").get_attribute("aria-valuetext").startswith("21%"),
            "the slider ignores the keyboard",
        )

        # Question types, and the link to the ablation
        visit(page, base, "types")
        page.click("#types-only")
        text = page.locator("main").inner_text()
        check("141 questions" in text and "169 in total" in text, "numeric counts are not explained")
        page.click("text=see the mathematics result")
        page.wait_for_function("document.activeElement.id === 'ablation'")

        # A missing file gives a message, and the other pages still work.
        for blocked, broken, fine in (
            ("data.json", "play", "research"),
            ("research_summary.json", "research", "types"),
        ):
            other = browser.new_page()
            other.route(f"**/{blocked}", lambda r: r.abort())
            visit(other, base, broken)
            check(other.locator("[role=alert]").is_visible(), f"no message when {blocked} is missing")
            other.evaluate(f"location.hash = '#{fine}'")
            other.wait_for_function(f"document.body.dataset.view === '{fine}'")
            check(other.locator("[role=alert]").count() == 0, f"{fine} fails without {blocked}")
        browser.close()
        return links


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url")
    parser.add_argument("--shots")
    args = parser.parse_args()
    if args.shots:
        Path(args.shots).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        base = args.url
        if not base:
            copy_upload(Path(tmp))
            if problems:
                return 1
            check_files(Path(tmp))

            class Quiet(http.server.SimpleHTTPRequestHandler):
                def log_message(self, *args):
                    pass

            server = http.server.ThreadingHTTPServer(
                ("127.0.0.1", 0), functools.partial(Quiet, directory=tmp)
            )
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_port}"
        with ThreadPoolExecutor(4) as pool:
            looks = [pool.submit(screens, base.rstrip("/"), size, args.shots) for size in SIZES]
            links = pool.submit(behaviour, base.rstrip("/")).result()
            for job in looks:
                job.result()
            list(pool.map(check_link, sorted(links)))
    print(f"{len(problems)} problems" if problems else "Site check passed.")
    return bool(problems)


if __name__ == "__main__":
    raise SystemExit(main())
