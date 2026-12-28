"""Static comparison figures for saved runs and the V2 cohort."""

from __future__ import annotations

from math import isfinite
from pathlib import Path

# Figure 7's tier colours and a separate palette for saved runs.
_TIER = {1: "#55A868", 2: "#DD8452", 3: "#C44E52", 4: "#4C72B0"}
_RUN_COLOURS = ("#512D91", "#007578", "#A33274", "#865225", "#17547A", "#45521F")
_INK = "#172C42"
_MUTED = "#52677D"
_GRID = "#DAE3EC"
_ERROR = "combined_error_pct"
_COST = "us_per_step_per_atom"
_METRICS = {"rdf_error_pct": "RDF", "vdos_error_pct": "VDOS",
            "pressure_error_pct": "Pressure", _ERROR: "Combined"}


def _valid(row, key):
    value = row.get(key)
    return value is not None and isfinite(value) and (value > 0 if key == _COST else value >= 0)


def _timed(row, y_key):
    return _valid(row, y_key) and _valid(row, _COST)


def frontier_rows(rows, key):
    """Use the paper's separate timing cohort on pressure frontiers."""
    if key != "pressure_error_pct" or "pressure_us_per_step_per_atom" not in rows[0]:
        return rows
    return [dict(row, us_per_step_per_atom=row["pressure_us_per_step_per_atom"]) for row in rows]


def pareto_indices(rows: list[dict], *, timing_comparable: bool = False,
                   y_key: str = _ERROR) -> set[int]:
    """Return indices of non-dominated points, retaining exact ties on the frontier."""
    candidates = [(i, row[_COST], row[y_key]) for i, row in enumerate(rows)
                  if (timing_comparable or not row["custom"]) and _timed(row, y_key)]
    return {i for i, x, y in candidates
            if not any(u <= x and v <= y and (u < x or v < y) for _, u, v in candidates)}


def run_colour(index: int) -> str:
    """Use the same colour in the report and every plot, independent of sorting."""
    return _RUN_COLOURS[index % len(_RUN_COLOURS)]


def _colour(row):
    return row["_run_colour"] if row["custom"] else _TIER.get(row.get("tier"), _MUTED)


def _label(fig, row):
    """Fit the visible label to the name column, keeping both ends of checkpoint names."""
    from matplotlib.font_manager import FontProperties

    prop = FontProperties(size=9.2, weight="bold" if row["custom"] else "normal")
    measure = fig.canvas.get_renderer().get_text_width_height_descent
    value = " ".join(row["label"].split())
    if measure(value, prop, False)[0] <= 2.3 * fig.dpi:
        return value
    for n in range(min(17, len(value) // 2), 1, -1):
        short = value[:n] + "…" + value[-n:]
        if measure(short, prop, False)[0] <= 2.3 * fig.dpi:
            return short
    return "…"


def _figure(width, height, title, subtitle):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.025, 1 - .22 / height, title, fontsize=16, weight="bold", va="top")
    fig.text(.025, 1 - .56 / height, subtitle, fontsize=10, color=_MUTED, va="top")
    return fig


def _errors(rows, metrics):
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator

    order = _ERROR if _ERROR in metrics else metrics[0]
    ordered = sorted(rows, key=lambda r: r[order] if _valid(r, order) else float("inf"))
    height = 1.65 + len(ordered) * .33
    width = max(9.5, 3.45 + len(metrics) * 2.5)
    metric = _METRICS[order]
    note = f"Sorted by {metric.lower() if metric.istitle() else metric} error. Lower is better."
    if len(metrics) > 1:
        note += " Each column has its own scale."
    fig = _figure(width, height, "Mean errors by model", note)
    bottom, top = .47 / height, 1 - 1.18 / height
    step = (top - bottom) / len(ordered)
    tier_x = 2.98 / width
    heading_y = top + .15 / height
    fig.text(.025, heading_y, "Model", weight="bold", va="center")
    fig.text(tier_x, heading_y, "Tier", weight="bold", ha="center", va="center")
    for i, row in enumerate(ordered):
        y = top - (i + .5) * step
        custom = row["custom"]
        if custom or i % 2:
            fig.add_artist(Rectangle((.014, y - step / 2), .972, step, transform=fig.transFigure,
                                     fc="#F1EBFC" if custom else "#F6F9FC", ec="none", zorder=-1))
        fig.text(.025, y, _label(fig, row), color=_colour(row) if custom else _INK, fontsize=9.2,
                 weight="bold" if custom else "normal", va="center")
        fig.text(tier_x, y, "Yours" if custom else str(row.get("tier") or "–"),
                 color=_colour(row) if custom else _MUTED, fontsize=9.2, ha="center", va="center",
                 weight="bold" if custom else "normal")

    start = 3.46 / width
    column = (1 - start) / len(metrics)
    for index, key in enumerate(metrics):
        left = start + column * index
        fig.text(left, heading_y, _METRICS[key] + " (%)", va="center", weight="bold")
        ax = fig.add_axes([left, bottom, column - .97 / width, top - bottom], frameon=False)
        limit = max(1., max(r[key] for r in ordered if _valid(r, key)))
        ticks = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(0, limit)
        ax.set_xticks(ticks)
        ax.set_xlim(0, ticks[-1])
        ax.set_ylim(len(ordered) - .5, -.5)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=8, colors=_MUTED, length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=_GRID, linewidth=.65)
        for i, row in enumerate(ordered):
            value = "–"
            if _valid(row, key):
                ax.barh(i, row[key], height=.45, color=_colour(row))
                value = f"{row[key]:.2f}"
            fig.text(left + column - .36 / width, top - (i + .5) * step, value,
                     fontsize=9.2, ha="right", va="center",
                     color=_colour(row) if row["custom"] else _INK,
                     weight="bold" if row["custom"] else "normal")
    return fig


def _pareto(rows, timing_comparable, y_key, y_label):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    from paper_v2_configs.correlation_labels import position_model_labels

    note = ("The lower left favours faster and more accurate models." if timing_comparable else
            "Timings may come from different hardware. The frontier includes only models in the paper.")
    multi = sum(r["custom"] for r in rows) > 1
    ordered = sorted((r for r in rows if _timed(r, y_key)),
                     key=lambda r: (r[_COST], r[y_key], not r["custom"]))
    # Keep distinct model rows for exact ties, sharing one label at the true position.
    coords = [(r[_COST], r[y_key]) for r in ordered]
    ties = multi and len(set(coords)) < len(coords)
    if ties:
        note += " Shared numbers mark identical points."
    height = 7.25 + .24 * max(0, len(ordered) - 21)
    fig = _figure(13.45, height, y_label.removesuffix(" (%)") + " and simulation cost", note)
    ax = fig.add_axes([.068, 1.12 / height, .544, 1 - 2.21 / height])
    front = pareto_indices(ordered, timing_comparable=timing_comparable, y_key=y_key)
    points = [ordered[i] for i in sorted(front)]
    ax.plot([r[_COST] for r in points], [r[y_key] for r in points], color=_INK,
            linewidth=1.35, zorder=2)
    low, high = ordered[0][_COST], ordered[-1][_COST]
    if high / low >= 10:
        ax.set_xscale("log")
        if high / low < 1000:
            ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.margins(x=.075)
    else:
        ax.set_xlim(0, high * 1.1)
    ax.margins(y=.13)
    ax.set_axisbelow(True)
    ax.grid(color=_GRID, linewidth=.75)
    ax.grid(axis="x", which="minor", color=_GRID, linewidth=.4, alpha=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(_MUTED)
    ax.set_xlabel("MD time per step per atom (µs)" + (" · log scale" if high / low >= 10 else ""),
                  labelpad=8)
    ax.set_ylabel(y_label, labelpad=8)
    ax.tick_params(colors=_MUTED)

    table = fig.add_axes([.64, .98 / height, .345, 1 - 1.96 / height], frameon=False)
    table.set_axis_off()
    table.set_xlim(0, 1)
    table.set_ylim(len(ordered) - .5, -1.5)
    for x, text, align in ((.11, "Model", "left"), (.825, "µs", "right"), (.995, "Error (%)", "right")):
        table.text(x, -1, text, ha=align, va="center", weight="bold", fontsize=9)
    numbers = {}
    for i, row in enumerate(ordered):
        x, y = coords[i]
        key = (x, y) if ties else i
        first = key not in numbers
        number = numbers.setdefault(key, len(numbers) + 1)
        custom = row["custom"]
        colour = _colour(row)
        marker = "D" if custom else "o"
        if first:
            ax.scatter(x, y, color=colour, marker=marker, s=66 if custom else 46,
                       edgecolors="white", linewidths=.65, zorder=4 if custom else 3)
            label = ax.annotate(str(number), (x, y), xytext=(5, 4), textcoords="offset points",
                                color=colour if custom else _INK, weight="bold" if custom else "normal",
                                fontsize=9, zorder=6)
            label._model_point_label = True
        if i in front:
            ax.scatter(x, y, s=138 if custom else 106, marker=marker, facecolors="none",
                       edgecolors=_INK, linewidths=1.1, zorder=5)

        if custom or i % 2:
            table.axhspan(i - .5, i + .5, fc="#F1EBFC" if custom else "#F6F9FC", ec="none")
        table.scatter(.074, i, color=colour, marker=marker, s=32, zorder=3)
        if i in front:
            table.scatter(.074, i, s=76, marker=marker, facecolors="none", edgecolors=_INK, lw=1)
        for xpos, text, align in ((.037, str(number), "right"), (.11, _label(fig, row), "left"),
                                  (.825, f"{x:.1f}" if .1 <= x < 10000 else f"{x:.2g}", "right"),
                                  (.995, f"{y:.2f}", "right")):
            table.text(xpos, i, text, ha=align, va="center", fontsize=8.6,
                       color=colour if custom else _INK, weight="bold" if custom else "normal")

    handles = [Line2D([], [], color=color, marker="o", lw=0, label=f"Tier {tier}")
               for tier, color in _TIER.items()]
    handles.extend([Line2D([], [], color=_INK if multi else run_colour(0), marker="D", lw=0,
                           label="Your runs" if multi else "Your model"),
                    Line2D([], [], color=_INK, marker="o", markerfacecolor="white",
                           linewidth=1.35, label="Pareto frontier")])
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.026, .012), ncols=6,
               fontsize=9, handletextpad=.4, columnspacing=1.6, frameon=False)
    position_model_labels(fig, [ax], max_offset_points=12, max_distance_points=13)
    return fig


def render_plots(rows: list[dict], directory: Path, *, timing_comparable: bool = False,
                 y_key: str = _ERROR, y_label: str = "Combined error (%)",
                 per_metric: bool = False) -> list[Path]:
    """Draw comparable metrics only. Return PNGs in report order, each beside its SVG."""
    custom = [r for r in rows if r["custom"]]
    paper = [r for r in rows if not r["custom"]]
    if not custom or not paper:
        return []
    metrics = [k for k in _METRICS if any(_valid(r, k) for r in custom)
               and any(_valid(r, k) for r in paper)]
    if not metrics:
        return []

    from matplotlib import rc_context

    colours = (run_colour(i) for i in range(len(custom)))
    rows = [dict(r, _run_colour=next(colours)) if r["custom"] else r for r in rows]
    directory.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, stem):
        png = directory / f"{stem}.png"
        fig.savefig(png, dpi=160)
        fig.savefig(png.with_suffix(".svg"), metadata={"Date": None})
        paths.append(png)

    with rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": _INK,
                     "axes.labelcolor": _INK, "text.parse_math": False, "text.usetex": False,
                     "svg.fonttype": "none", "svg.hashsalt": "dynamat-comparison"}):
        save(_errors(rows, metrics), "errors")
        keys = [y_key] + ([k for k in metrics if k != y_key] if per_metric else [])
        for key in keys:
            cohort = frontier_rows(rows, key)
            if (any(r["custom"] and _timed(r, key) for r in cohort)
                    and any(not r["custom"] and _timed(r, key) for r in cohort)):
                label = y_label if key == y_key else _METRICS[key] + " error (%)"
                stem = "pareto" if key == y_key else "pareto_" + _METRICS[key].lower()
                save(_pareto(cohort, timing_comparable, key, label), stem)
    return paths
