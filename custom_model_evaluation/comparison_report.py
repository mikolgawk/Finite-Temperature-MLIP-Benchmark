"""A self-contained printable report with downloadable tables."""

from __future__ import annotations

from base64 import b64encode
from html import escape

from .comparison import COMBINED, COST, LABELS, PRESSURE, RDF, VDOS

STYLE = """
*{box-sizing:border-box}html{background:#f5f7fa;color:#172c42;font:16px/1.48 system-ui,sans-serif}
body{max-width:1180px;margin:auto;padding:28px 4% 64px}header{border-top:5px solid #512d91}
header,section,footer{padding:20px 0}h1,h2,p{margin:0 0 10px}h1{font-size:2.3rem;line-height:1.2;
overflow-wrap:anywhere}h2{font-size:1.3rem;letter-spacing:-.02em}p,li,small{color:#455e76}
.kicker{font-size:.79rem;letter-spacing:.12em;color:#512d91;font-weight:750;text-transform:uppercase}
a{color:#512d91;font-weight:600}nav{display:flex;flex-wrap:wrap;gap:16px}nav a{font-size:.9rem}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.card,.scroll,figure{border:1px solid #d8e0ea;border-radius:10px;background:white}
.card{padding:16px}.card b,.card small{display:block}.card b{font-size:1.65rem;letter-spacing:-.03em}
.card small{margin-top:6px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;
font-size:.87rem;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:9px 13px;text-align:right;border-bottom:1px solid #e4e9f0}
th{font-weight:650;background:#edf2f7}th:first-child,td:first-child{text-align:left}
td:first-child{max-width:34em;overflow-wrap:anywhere;white-space:normal}
tr.mine{font-weight:700;background:#eee9fb;color:#512d91}
tr:last-child td{border:0}tbody tr:hover{background:#f1f4fd}figure{padding:1%;margin:12px 0}
img{display:block;width:100%;height:auto}ul{margin:8px 0;padding-left:22px}li{overflow-wrap:anywhere}
footer{border-top:1px solid #ced8e5;font-size:.85rem}.sub{margin-top:10px;font-size:.9rem}
@media print{html{background:white;font-size:11px}body{padding:0}nav{display:none}figure,tr,.cards{break-inside:avoid}
.scroll{overflow:visible}td,th{padding:4px;white-space:normal}h2{break-after:avoid}section{padding:8px 0}}
"""


def _e(value):
    return escape(str(value))


def _num(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def _table(headers, rows, highlight=False):
    titles = "".join(f'<th scope="col">{_e(name)}</th>' for name in headers)
    body = []
    for i, values in enumerate(rows):
        cells = "".join(f"<td>{_e(v)}</td>" for v in values)
        style = ' class="mine"' if highlight and i == 0 else ""
        body.append(f"<tr{style}>{cells}</tr>")
    return (f'<div class="scroll"><table><thead><tr>{titles}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _url(path, mime):
    return f"data:{mime};base64," + b64encode(path.read_bytes()).decode("ascii")


def _link(directory, file, text):
    return f'<a download="{file}" href="{_url(directory / file, "text/csv")}">{text}</a>'


def write_report(directory, config, rows, details, y_key, images):
    new, others = rows[0], rows[1:]
    matched = new["matched_systems"]
    public = sum(bool(v["metadata"].get("public_reference")) for v in config["systems"].values())
    failed = sum(r["status"] != "ok" for r in details)
    name = _e(config["model"])
    backend = _e(config["backend"])
    mode = "accelerated" if config["accelerated"] else "eager"
    device = _e(config.get("runtime_device") or config.get("device") or "loader default")
    metrics = [k for k in LABELS if new[k] is not None]
    parts = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{name} · Dyna-Mat comparison</title><style>{STYLE}</style></head><body>
<header><p class="kicker">Dyna-Mat &nbsp; / &nbsp; Benchmark comparison</p><h1>{name}</h1>
<p>{backend} · {mode} · {device} &nbsp;|&nbsp; {matched} of 14 paper systems matched
 &nbsp;|&nbsp; {len(details)} selected · {failed} with failures or errors</p>
<nav>{_link(directory, 'model_comparison.csv', 'Download model CSV')}
{_link(directory, 'per_system_comparison.csv', 'Download system CSV')}
<a href="#systems">System results</a></nav></header>"""]
    cards = []
    for k in metrics:
        n = 12 if k == PRESSURE else matched
        count = "1 system" if n == 1 else f"{n} systems"
        cards.append(f'<div class="card">{LABELS[k]} error<b>{new[k]:.2f}%</b>'
                     f'<small>Rank {new[k + "_rank"]} of {len(rows)} · {count}</small></div>')
    if new[COST] is not None:
        cards.append(f'<div class="card">MD cost<b>{new[COST]:,.2f}</b>'
                     f'<small>µs per step per atom · {new["timed_systems"]} timed</small></div>')
    if cards:
        parts.append('<div class="cards">' + "".join(cards) + "</div>")
    notes = []
    if not matched:
        notes.append("No selected system matches the paper's cell and simulation settings. "
                     "The system table reports only local measurements.")
    elif not metrics:
        notes.append("No observable has sufficient coverage for an accuracy comparison.")
    elif matched < 14:
        notes.append("RDF and VDOS comparisons use only the matching systems. "
                     "Ranks on a subset can differ from ranks on the complete benchmark.")
    if public:
        notes.append("The public reference data omits energy and force labels.")
    if new[PRESSURE] is None:
        notes.append("Comparing pressure needs all 12 eligible systems because only aggregate scores "
                     "are archived. Available local pressure results appear below.")
    if new[COMBINED] is None:
        notes.append("A combined rank requires RDF and VDOS on all 14 systems and pressure on all 12 eligible systems.")
    if y_key == PRESSURE:
        notes.append("Pressure-only timing excludes Pt/water and includes CuAu when selected.")
    if failed:
        notes.append("Check failure statuses below. An integration failure or unstable run receives 100% "
                     "for each applicable observable and contributes no timing. A successful run can also score 100%.")
    if notes:
        parts.append("<ul>" + "".join(f"<li>{_e(t)}</li>" for t in notes) + "</ul>")
    if matched and cards:
        parts.append('<section><h2>Model comparison</h2>')
        if metrics:
            parts.append("<p>Lower errors are better. A tie receives the same rank. "
                         "Each system has equal weight within an observable.</p>")
        order = y_key or COST
        ordered = [new] + sorted(others, key=lambda r: (r[order] is None, r[order]))
        headings = ["Model", "Tier", *[LABELS[k] + " (%)" for k in metrics], "µs/step/atom", "Timed"]
        data = [[r["label"], r["tier"] or "Yours", *[_num(r[k], 3) for k in metrics],
                 _num(r[COST]), r["timed_systems"]] for r in ordered]
        parts.append(_table(headings, data, highlight=True))
        parts.append('<p class="sub">The paper used an NVIDIA RTX A6000. Local timings are shown for context. '
                     'Hardware and successful system counts may differ. Only paper models define the frontier.</p></section>')
    if images:
        parts.append("<section><h2>Accuracy and cost</h2>")
        for image in images:
            title = ("Matched observable errors" if image.stem == "errors" else
                     f"{LABELS[y_key]} error versus time per step per atom")
            parts.append(f'<figure><img alt="{title}" src="{_url(image, "image/png")}"></figure>')
        parts.append("</section>")
    parts.append('<section id="systems"><h2>System results</h2><p>Errors are percentages. '
                 'The medians use the 17 models from the paper. A dash indicates an unavailable value.</p>')
    systems = [[r["system"], r["status"], "Yes" if r["matched"] else "No",
                _num(r[RDF]), _num(r["paper_median_" + RDF]), _num(r[VDOS]),
                _num(r["paper_median_" + VDOS]), _num(r[PRESSURE]), _num(r["pressure_mae_gpa"]),
                _num(r[COST])] for r in details]
    parts.append(_table(["System", "Status", "Matched", "RDF", "Median RDF", "VDOS",
                         "Median VDOS", "Pressure", "MAE (GPa)", "µs/step/atom"], systems))
    if any(r["energy_rmse_ev_atom"] is not None for r in details):
        parts.append('<h2 style="margin-top:20px">Energy and force RMSE</h2>')
        parts.append(_table(["System", "eV/atom", "eV/Å"],
                            [[r["system"], _num(r["energy_rmse_ev_atom"], 6),
                              _num(r["force_rmse_ev_angstrom"], 6)] for r in details]))
    problems = [r for r in details if r["notes"] and (r["status"] != "ok" or r["pressure_status"] == "unsupported")]
    if problems:
        parts.append("<ul>" + "".join(f'<li>{_e(r["system"])} · {_e(r["notes"])}</li>'
                                      for r in problems) + "</ul>")
    parts.append("""</section><footer>Dyna-Mat · Reference cohort from the v2-submission archive.
Combined error is the arithmetic mean of the RDF, VDOS and pressure means.
Timings include all atoms, including fixed atoms.</footer></body></html>""")
    (directory / "report.html").write_text("\n".join(parts), encoding="utf-8")
