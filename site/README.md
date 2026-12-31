# Demo site

A static page with no framework, build step or server. Live at https://uncertainty-probe.vercel.app.

| File | Role |
|---|---|
| `index.html`, `style.css`, `ui.js` | Page frame, styling and shared helpers |
| `research.js` | Research tab |
| `app.js` | Game, explorer, flagging and question types |
| `logic.js` | Calculations, using the same rules as the Python analysis |
| `research_summary.json` | Findings shown on the page, generated from `results/` |
| `data.json` | Generated locally and ignored by Git |

## Where the data comes from

`data.json` holds MMLU question text with both models' saved answers and scores. MMLU is MIT licensed and its notice is in
`mmlu-license.txt`, but this repository leaves out raw benchmark text, so the file is built on a machine that has the pilot run.
**A fresh clone therefore cannot deploy the site.** The check below stops with an error if the file is missing. Do not connect the Vercel
project to Git, because a build from the repository would publish a site without its questions.

## Build, check, preview

Run these from the project root. The check needs Node.

```bash
uv run python -m extension.site_summary                       # site/research_summary.json
uv run python scripts/build_site.py                           # site/data.json
uv run --with playwright python scripts/check_site.py         # must end with "Site check passed."
python3 -m http.server 4173 --directory site                  # http://localhost:4173
```

The check copies exactly the files that Vercel would upload. It validates their structure and counts, compares them with the published tables,
looks for private files, tests the links, and uses every tab in a real browser at six screen sizes. If Playwright has no browser, run
`uv run --with playwright playwright install chromium`, or set `CHROMIUM_PATH`.

## Deploy

Only after the check passes, from this `site/` folder:

```bash
npx -y vercel@69.11.1 deploy --prod --yes --project uncertainty-probe --scope abhinav-barats-projects
```

Then test the live site with `scripts/check_site.py --url https://uncertainty-probe.vercel.app`. To undo a deployment, promote the previous one
in the Vercel dashboard. Uploads follow `.vercelignore`, which is a list of allowed files.
