"""Draw confusion matrices of the labels from the finished reliability runs.

    python confusion.py    # free: writes docs/reliability/confusion.html

There is no ground truth here: a cell says how often two runs disagreed, not which
of them was wrong. The "Baseline repeats" view is the noise to compare variants with.
"""

import json
from collections import Counter
from itertools import permutations

from reliability import FALLBACKS, RUNS, codebook_path, docs_folder, results

TITLES = {"var-1": "Paraphrase", "var-2": "Reorder", "var-3": "No fallback guidance",
          "var-4": "No quote"}


def load_labels():
    """Map each finished run to its list of labels, in record order."""
    return {name: [r["label"] for r in json.loads(
                (results / f"{name}.json").read_text(encoding="utf-8"))["records"]]
            for name in RUNS if (results / f"{name}.json").exists()}


def confusion(runs, pairs, order):
    """Count (row run's label, column run's label), averaged over the pairs of runs."""
    counts = Counter()
    for row_run, column_run in pairs:
        counts.update(zip(runs[row_run], runs[column_run], strict=True))
    return [[counts[row, column] / len(pairs) for column in order] for row in order]


def build_views(runs, order):
    """One matrix for the baseline repeats, then one for each variant."""
    baselines = [name for name in runs if name.startswith("inv-")]
    # Both directions of each pair, since neither repeat is the reference.
    views = [{"title": "Baseline repeats", "row": "one baseline run", "column": "another baseline run",
              "matrix": confusion(runs, list(permutations(baselines, 2)), order)}]
    for name in runs:
        if name not in baselines:
            views.append({"title": f"{name}: {TITLES[name]}", "row": "baseline", "column": name,
                          "matrix": confusion(runs, [(b, name) for b in baselines], order)})
    return views


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label confusion between runs</title>
<style>
:root { color-scheme: light; --page:#f9f9f9; --surface:#fff; --ink:#191919; --muted:#666; --line:#e7e7e7; --same:#e7e7e7;
  --s0:#cce3fd; --s1:#9dc8f7; --s2:#6aabf1; --s3:#338ced; --s4:#2370cd; --s5:#1757ac; --s6:#0e3d7e; --low:#191919; --high:#fff; }
@media (prefers-color-scheme: dark) {
  :root { color-scheme: dark; --page:#0b0b0b; --surface:#191919; --ink:#efefef; --muted:#9c9c9c; --line:#303030; --same:#383838;
    /* Reversed, so small values recede into the dark background. */
    --s0:#0e3d7e; --s1:#1757ac; --s2:#2370cd; --s3:#338ced; --s4:#6aabf1; --s5:#9dc8f7; --s6:#cce3fd; --low:#fff; --high:#191919; }
}
body { margin:0; padding:24px; background:var(--page); color:var(--ink); font:14px/1.45 system-ui,sans-serif; }
main { max-width:1080px; margin:auto; }
h1 { font-size:20px; margin:0 0 4px; } h2 { font-size:15px; margin:24px 0 8px; }
p { margin:0 0 12px; color:var(--muted); max-width:75ch; }
nav { display:flex; flex-wrap:wrap; gap:6px; margin:16px 0; }
button { font:inherit; padding:5px 11px; border:1px solid var(--line); border-radius:6px; background:var(--surface); color:var(--ink); cursor:pointer; }
button[aria-pressed=true] { background:var(--ink); color:var(--surface); }
.card { background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:16px; overflow-x:auto; }
#matrix { border-collapse:separate; border-spacing:2px; font-size:11px; font-variant-numeric:tabular-nums; }
#matrix th { font-weight:400; color:var(--muted); white-space:nowrap; }
#matrix tbody th { text-align:right; padding-right:6px; }
#matrix thead th { height:165px; vertical-align:bottom; padding:0; }
#matrix thead span { writing-mode:vertical-rl; transform:rotate(180deg); }
#matrix td { width:30px; min-width:30px; height:24px; padding:0; text-align:center; border-radius:3px; }
#matrix td:hover { outline:2px solid var(--ink); }
#matrix .on { color:var(--ink); font-weight:600; }
.key { display:flex; align-items:center; gap:8px; margin-top:12px; color:var(--muted); font-size:12px; flex-wrap:wrap; }
.ramp { width:140px; height:10px; border-radius:3px; } .swatch { width:20px; height:12px; border-radius:3px; background:var(--same); margin-left:12px; }
#swaps { border-collapse:collapse; } #swaps td, #swaps th { text-align:left; padding:4px 20px 4px 0; border-bottom:1px solid var(--line); font-weight:400; }
#swaps th { color:var(--muted); } #swaps td:last-child { text-align:right; font-variant-numeric:tabular-nums; }
#tip { position:fixed; display:none; pointer-events:none; max-width:300px; padding:8px 10px; border-radius:6px; background:var(--ink); color:var(--surface); font-size:12px; }
</style>
</head>
<body><main>
<h1>Label confusion between runs</h1>
<p>Of the records the row run gave a label, the percentage the column run gave each label. Rows add to about 100%. Neither run is the truth, so this shows disagreement, not error.</p>
<nav id="views" aria-label="Runs to compare"></nav>
<div class="card">
  <p id="caption"></p>
  <table id="matrix"></table>
  <div class="key"><span>Different label: 0%</span><span class="ramp" id="ramp"></span><span>__CAP__% or more</span>
    <span class="swatch"></span><span>Same label</span><span>· under 1%</span></div>
</div>
<h2>Largest disagreements in this view</h2>
<div class="card"><table id="swaps"></table></div>
</main><div id="tip"></div>
<script>
const labels = __LABELS__, views = __VIEWS__, cap = __CAP__;
const ramp = [0, 1, 2, 3, 4, 5, 6].map(step => `var(--s${step})`);
const $ = id => document.getElementById(id), sum = row => row.reduce((a, b) => a + b, 0);
const element = (tag, text, parent) => { const e = document.createElement(tag); e.textContent = text; parent.append(e); return e; };
$("ramp").style.background = `linear-gradient(90deg, ${ramp.join()})`;

function show(index) {
  const view = views[index], total = sum(view.matrix.map(sum));
  [...$("views").children].forEach((b, i) => b.setAttribute("aria-pressed", i === index));
  const same = sum(view.matrix.map((row, i) => row[i]));
  $("caption").textContent = `Rows: ${view.row}. Columns: ${view.column}. Same label on ${(100 * same / total).toFixed(1)}% of records. `
    + "The number after each row label is how many records it has, on average.";
  const table = $("matrix"); table.replaceChildren();
  const head = element("tr", "", element("thead", "", table)); element("th", "", head);
  labels.forEach(l => element("span", l, element("th", "", head)));
  const body = element("tbody", "", table), swaps = [];
  view.matrix.forEach((row, i) => {
    const size = sum(row), line = element("tr", "", body);
    element("th", `${labels[i]}  ${Math.round(size)}`, line);
    row.forEach((count, j) => {
      const percent = size ? 100 * count / size : 0;
      const cell = element("td", percent >= 1 ? Math.round(percent) : count ? "·" : "", line);
      if (i === j) { cell.className = "on"; cell.style.background = "var(--same)"; }
      else if (percent >= 1) {
        const step = Math.min(ramp.length - 1, Math.floor(percent / cap * ramp.length));
        cell.style.background = ramp[step]; cell.style.color = step === 3 ? "#191919" : step > 3 ? "var(--high)" : "var(--low)";
      }
      if (i !== j && count) swaps.push([labels[i], labels[j], count]);
      cell.onmousemove = e => {
        const tip = $("tip"); tip.style.display = "block";
        tip.textContent = `${view.row}: ${labels[i]} → ${view.column}: ${labels[j]}. ${count.toFixed(1)} records on average, ${percent.toFixed(1)}% of the row.`;
        tip.style.left = Math.min(e.clientX + 14, innerWidth - 310) + "px"; tip.style.top = e.clientY + 14 + "px";
      };
      cell.onmouseleave = () => $("tip").style.display = "none";
    });
  });
  const list = $("swaps"); list.replaceChildren();
  const header = element("tr", "", list);
  [view.row, view.column, "records (average)"].forEach(t => element("th", t, header));
  swaps.sort((a, b) => b[2] - a[2]).slice(0, 10).forEach(([from, to, count]) => {
    const line = element("tr", "", list);
    [from, to, count.toFixed(1)].forEach(t => element("td", t, line));
  });
}
views.forEach((view, i) => element("button", view.title, $("views")).onclick = () => show(i));
show(Math.max(0, Math.min(views.length - 1, Number(location.hash.slice(1)) || 0)));
</script>
</body></html>
"""


if __name__ == "__main__":
    codebook = json.loads(codebook_path.read_text(encoding="utf-8"))
    label_order = [label["id"] for label in codebook["labels"]] + list(FALLBACKS)
    page = (PAGE.replace("__LABELS__", json.dumps(label_order))
            .replace("__VIEWS__", json.dumps(build_views(load_labels(), label_order)))
            .replace("__CAP__", "30"))
    docs_folder.mkdir(parents=True, exist_ok=True)
    (docs_folder / "confusion.html").write_text(page, encoding="utf-8")
    print(f"Wrote {docs_folder / 'confusion.html'}")
