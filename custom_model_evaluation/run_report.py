"""Portable comparison of several saved runs. No remote assets or active scripts."""

from __future__ import annotations

from collections import defaultdict

from .comparison import COST, LABELS, PRESSURE, RDF, REPORT_MARKER, VDOS
from .comparison_plots import run_colour
from .comparison_report import STYLE, _e, _link, _num, _table, _url


EXTRA_STYLE = """
h1{font-size:2.1rem}h3{font-size:1rem;margin:18px 0 6px;overflow-wrap:anywhere}
.run{border-left:4px solid var(--accent);background:#fafaff}
.run td:first-child{color:var(--accent);font-weight:700}
td small{display:block;font-size:.78rem;font-weight:400}
td strong{font-size:1rem}td:first-child{min-width:9em}
.notice{border-left:3px solid #b77727;background:#fff8ea;padding:10px 18px 10px 30px;
font-size:.9rem;margin:14px 0 0}
details{margin:14px 0}summary{cursor:pointer;font-weight:600;color:#512d91}
section{padding:16px 0}section>p{font-size:.94rem}
@media print{.notice{background:white}h3,summary{break-after:avoid}}
"""


def _warnings(configs, custom, details, metrics):
    notes = []
    matched = custom[0]["matched_systems"]
    if not matched:
        notes.append("No common paper systems match every run. Only the local measurements are shown.")
    elif any(not d["matched"] for d in details):
        notes.append("Selections, reference data or simulation settings differ. "
                     "Only shared paper-compatible systems contribute to the means. See the exclusions below.")
    if matched and not metrics:
        notes.append("No run has complete scores for a rankable observable on the shared systems.")
    if any(r[k] is None for r in custom for k in metrics):
        notes.append("A dash indicates missing coverage. Only runs with complete scores for a metric "
                     "participate in its ranking.")
    if len({tuple(c.get("metrics", [])) for c in configs}) > 1:
        notes.append("The runs requested different metrics. Check the available scores before comparing ranks.")
    if any(r["failed_systems"] for r in custom):
        notes.append("Some runs have failures or scoring errors. Failed and unstable MD retain the saved "
                     "100% penalties and contribute no timing. A successful run can also score 100%.")
    if any(r[COST] is not None for r in custom):
        different = len({(r["backend"], r["mode"], r["device"], r["dtype"]) for r in custom}) > 1
        warning = ("Devices or execution settings differ." if different else
                   "Device names alone do not establish identical hardware.")
        notes.append(f"{warning} The paper used an NVIDIA RTX A6000. Compare speeds only on equivalent "
                     "hardware and settings, with matching timing coverage. Only paper models define the frontier.")
    return notes


def _scores(rows, metrics, colours):
    """Keep each error next to its own denominator, even with different metric coverage."""
    headings = ["Model", "Tier", *[LABELS[k] + " (%)" for k in metrics], "µs/step/atom", "Timed"]
    header = "".join(f'<th scope="col">{title}</th>' for title in headings)
    parts = [f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>']
    for row in rows:
        custom = row["custom"]
        style = f' class="run" style="--accent:{colours[row["run_id"]]}"' if custom else ""
        label = _e(row["label"])
        if custom:
            label += f'<small>{_e(row["folder"])}</small>'
        parts.append(f'<tr{style}><td>{label}</td><td>{row["tier"] or "Yours"}</td>')
        for k in metrics:
            rank = row[k + "_rank"]
            value = "—" if rank is None else (
                f'<strong>{_num(row[k], 3)}</strong><small>Rank {rank} of {row[k + "_rank_count"]}</small>')
            parts.append(f"<td>{value}</td>")
        parts.append(f'<td>{_num(row[COST])}</td><td>{row["timed_systems"]}</td></tr>')
    parts.append("</tbody></table></div>")
    return "".join(parts)


def _coverage(configs, custom, details):
    rows = []
    for config, row in zip(configs, custom):
        selected = [d for d in details if d["run_id"] == row["run_id"]]
        failed = sum(d["status"] in ("unstable", "failed_md") for d in selected)
        device = row["device"] or "Unknown"
        mode = " · ".join(v for v in (row["backend"], row["mode"], row["dtype"]) if v)
        metrics = ", ".join(config.get("metrics", [])) or "Unknown"
        rows.append([row["label"], device, mode, metrics, len(selected), row["matched_systems"],
                     failed, row["failed_systems"] - failed])
    return _table(["Run", "Device", "Execution", "Requested metrics", "Selected", "Shared",
                   "Failed MD", "Other errors"], rows)


def _measurement(record, key):
    digits = 6 if key in ("energy_rmse_ev_atom", "force_rmse_ev_angstrom") else 3
    value = _num(record[key], digits)
    rank = record.get(key + "_rank")
    if rank is not None:
        return f"{value} ({rank}/{record[key + '_rank_count']})"
    return value


def _systems(details):
    by_system = defaultdict(list)
    for record in details:
        by_system[record["system"]].append(record)
    parts = ['<section id="systems"><h2>Per-system results</h2>',
             '<p>All saved measurements are listed, including systems outside the rankings. '
             'Errors are percentages unless a unit is shown. Parentheses give the rank on that system. '
             'A dash marks an unavailable measurement.</p>']
    values = [(RDF, "RDF"), (VDOS, "VDOS"), (PRESSURE, "Pressure"), ("pressure_mae_gpa", "MAE (GPa)"),
              ("energy_rmse_ev_atom", "Energy (eV/atom)"), ("force_rmse_ev_angstrom", "Force (eV/Å)"),
              (COST, "µs/step/atom")]
    for system, records in sorted(by_system.items(), key=lambda item: not item[1][0]["matched"]):
        first = records[0]
        parts.append(f'<h3>{_e(system)}</h3>')
        if first["matched"]:
            parts.append(f'<p class="sub">Paper medians &nbsp; RDF {_num(first["paper_median_" + RDF])}%'
                         f' &nbsp; · &nbsp; VDOS {_num(first["paper_median_" + VDOS])}%</p>')
        else:
            parts.append(f'<p class="sub">Excluded from rankings. {_e(first["exclusion"])}</p>')
        metrics = [(k, label) for k, label in values if any(d[k] is not None for d in records)]
        headers = ["Run", "Status", "Pressure status", *[label for _, label in metrics]]
        data = [[d["run_id"], d["status"], d["pressure_status"],
                 *[_measurement(d, k) for k, _ in metrics]] for d in records]
        parts.append(_table(headers, data))
        for d in records:
            if d["notes"]:
                parts.append(f'<p class="sub">{_e(d["run_id"])} · {_e(d["notes"])}</p>')
    parts.append("</section>")
    return "".join(parts)


def write_run_report(directory, configs, rows, details, key, images):
    """Write standalone HTML and return the warnings for the CLI."""
    custom = rows[:len(configs)]
    colours = {row["run_id"]: run_colour(i) for i, row in enumerate(custom)}
    metrics = [k for k in LABELS if any(r[k] is not None for r in custom)]
    matched = custom[0]["matched_systems"]
    shared = list(dict.fromkeys(r["system"] for r in details if r["matched"]))
    notes = _warnings(configs, custom, details, metrics)
    parts = [f"""{REPORT_MARKER}<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Saved runs · Dyna-Mat comparison</title><style>{STYLE}{EXTRA_STYLE}</style></head><body>
<header><p class="kicker">Dyna-Mat &nbsp; / &nbsp; Saved runs</p><h1>Model comparison</h1>
<p>{len(custom)} saved runs &nbsp; · &nbsp; {len(rows) - len(custom)} paper models &nbsp; · &nbsp;
{matched} of 14 paper systems shared</p>
<nav>{_link(directory, 'model_comparison.csv', 'Download model CSV')}
{_link(directory, 'per_system_comparison.csv', 'Download system CSV')}
<a href="#coverage">Coverage</a><a href="#systems">Per-system results</a></nav></header>"""]
    parts.append("<section><h2>Your runs</h2>")
    if matched:
        parts.append('<p>Equal system weights. Lower errors are better. Ties share a rank. '
                     'Times are means over successful MD runs.</p>')
    parts.append(_scores(custom, metrics, colours))
    if shared:
        parts.append('<details><summary>Systems used for ranking</summary><ul>' +
                     "".join(f"<li>{_e(s)}</li>" for s in shared) + "</ul></details>")
    if notes:
        parts.append('<ul class="notice">' + "".join(f"<li>{_e(n)}</li>" for n in notes) + "</ul>")
    parts.append('</section><section id="coverage"><h2>Coverage and execution</h2>')
    parts.append(_coverage(configs, custom, details))
    parts.append('<p class="sub">Selected and failure counts cover each entire run. Rankings use the shared '
                 'systems. Pressure ranks need all 12 eligible systems because only aggregate pressure scores '
                 'are archived. Combined ranks also require RDF and VDOS on all 14 paper systems.</p>')
    if PRESSURE in metrics:
        parts.append("<p>Pressure plots use separate timings that exclude Pt/water and retain CuAu.</p>")
    parts.append("</section>")
    if images:
        parts.append("<section><h2>Accuracy and cost</h2>")
        for image in images:
            extra = image.stem.startswith("pareto_")
            metric = image.stem.split("_", 1)[1].upper() if extra else LABELS[key]
            if extra:
                metric = metric if metric in ("RDF", "VDOS") else metric.title()
                parts.append(f"<details><summary>{metric} error and simulation cost</summary>")
            title = ("Mean errors on shared systems" if image.stem == "errors" else
                     f"{metric} error versus time per step per atom")
            parts.append(f'<figure><img alt="{title}" src="{_url(image, "image/png")}"></figure>')
            if extra:
                parts.append("</details>")
        parts.append("</section>")
    if metrics or any(r[COST] is not None for r in custom):
        sort_key = key or COST
        ordered = sorted(rows, key=lambda r: (r[sort_key] is None, r[sort_key]))
        label = LABELS[key] + " error" if key else "MD cost"
        parts.append(f'<section><h2>All models</h2><p>Sorted by {label}. '
                     'Rank totals include all eligible saved runs and the 17 paper models.</p>')
        parts.append(_scores(ordered, metrics, colours))
        parts.append("</section>")
    parts.append(_systems(details))
    parts.append("<footer>Dyna-Mat · Reference cohort from the v2-submission archive. "
                 "Combined error averages the three observable means. Cost counts all atoms, "
                 "including fixed atoms.</footer></body></html>")
    (directory / "report.html").write_text("\n".join(parts), encoding="utf-8")
    return notes
