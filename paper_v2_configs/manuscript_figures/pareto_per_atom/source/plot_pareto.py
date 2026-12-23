"""Render all six Pareto figures from the accompanying tables.

Use Python 3.12 and Matplotlib 3.11.2 to reproduce the paper's font metrics.
Timings are normalised within each simulation before taking an unweighted
mean over eligible systems. The complete-cell scores use the same systems.
"""
import csv
from pathlib import Path
from math import isclose
from statistics import mean
from collections import defaultdict

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SRC = Path(__file__).resolve().parent
OUT = SRC.parent
PT = "Pt111w24H2O_380K_Heenen_VASP"
COLORS = ("#55A868", "#DD8452", "#C44E52", "#4C72B0")
LABEL = "Mean time per MD step per atom [µs]"
# Preserve the original page dimensions and axis positions in points.
CONFIG = {
    7: ("pareto", "combined", r"$\bar{E}_{RPV}$ [%]", 371.78375, 33.22515625),
    13: ("pareto", "lehmer", r"$L_{\mathrm{RPV}}$ error [%]", 371.545, 26.50640625),
    14: ("rdf", "rdf", "RDF error [%]", 371.58890625, 26.06890625),
    15: ("pressure", "pressure", "Pressure histogram error [%]", 371.1075, 26.06890625),
    16: ("vdos", "vdos", "VDOS error [%]", 371.58890625, 26.06890625),
    18: ("pareto", "runner", r"$\bar{E}_{RPV}$ [%]", 498.22625, 40.268125),
}


def records(name):
    with (SRC / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fronts(rows):
    """Identify non-dominated points, separately within each runner."""
    for cost, flag in (("ms", "old"), ("us_atom", "new")):
        for r in rows:
            r[flag] = not any(
                q["runner"] == r["runner"] and q[cost] <= r[cost] and q["err"] <= r["err"]
                and (q[cost] < r[cost] or q["err"] < r["err"]) for q in rows
            )


def prepare():
    metrics = records("model_metrics.csv")
    model_info = {d["model"].removesuffix("-torchscript"): d for d in metrics}
    assert len(model_info) == 17
    timings = defaultdict(list)
    for row in records("timings_and_errors.csv"):
        if row["seconds_per_step"]:
            timings[row["model"]].append(row)
    assert sum(map(len, timings.values())) == 230
    result = {n: [] for n in CONFIG}
    for num, (_, metric, *_) in CONFIG.items():
        if num == 18:
            continue
        for m in metrics:
            raw = [t for t in timings[m["model"]] if num != 15 or t["system"] != PT]
            # This uses the total simulated cell size including constrained Pt.
            per_atom = mean(1e6 * float(t["seconds_per_step"]) / int(t["natoms"]) for t in raw)
            full = mean(1e3 * float(t["seconds_per_step"]) for t in raw)
            prefix = "pressure" if num == 15 else "all"
            assert len(raw) == int(m[prefix + "_n"])
            assert isclose(full, float(m[prefix + "_ms"]))
            assert isclose(per_atom, float(m[prefix + "_us_atom"]))
            result[num].append(dict(runner="TorchSim", model=m["model"], label=m["label"],
                                    tier=int(m["tier"]), count=len(raw), ms=full,
                                    us_atom=per_atom, err=float(m[metric])))
    pairs = defaultdict(list)
    for t in records("runner_comparison/figure_SI_18_timings.csv"):
        assert t["system"] != PT
        pairs[t["dataset"], t["model"]].append(t)
    for t in records("runner_comparison/figure_SI_18_metrics.csv"):
        raw = pairs[t["dataset"], t["model"]]
        m = model_info[t["model"].removesuffix("-torchscript")]
        per_atom = mean(1e3 * float(q["time_per_step_ms"]) / int(q["natoms"]) for q in raw)
        full = mean(float(q["time_per_step_ms"]) for q in raw)
        assert isclose(per_atom, float(t["mean_time_per_step_per_atom_us"]))
        assert isclose(full, float(t["mean_time_per_step_ms"]))
        assert len(raw) == int(t["n_timing_systems"])
        runner = "ASE" if "-ase-" in t["dataset"] else "TorchSim"
        if runner == "ASE":
            other = pairs["mlip-trajs-torchsim-accelerated", m["model"]]
            assert {r["system"] for r in raw} == {r["system"] for r in other}
        result[18].append(dict(runner=runner, model=m["model"], label=m["label"],
                               tier=int(m["tier"]), count=len(raw), ms=full,
                               us_atom=per_atom, err=float(t["Combined Error [%]"])))
    assert len(result[18]) == 24
    for rows in result.values():
        fronts(rows)
    return result


def write_tables(result):
    with (OUT / "pareto_values.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["figure_file", "cohort", "model", "tier", "timed_systems",
                         "mean_ms_per_step", "mean_us_per_step_per_atom", "error_pct",
                         "pareto_full_cell", "pareto_per_atom"])
        for n, rows in result.items():
            for r in sorted(rows, key=lambda r:(r["runner"],r["us_atom"])):
                writer.writerow([path(n).name, r["runner"], r["label"], r["tier"],
                                 r["count"], r["ms"], r["us_atom"], r["err"],r["old"],r["new"]])


def path(num):
    name = "figure_7" if num == 7 else f"figure_SI_{num}"
    return OUT / "figs_v2_torchsim" / (CONFIG[num][0] + "_accelerated") / (name + ".pdf")


def limits(rows, num, attr):
    times = [r[attr] for r in rows]
    errors = [r["err"] for r in rows]
    small = num in (14, 15, 16)
    xmin = min(0, min(times) - .12*(max(times)-min(times))) if small else 0
    if num == 18 and attr == "us_atom":
        xmin = -230   # provide a left margin for the two orb-v2 labels
    if num == 14 and attr == 'us_atom':
        xmin = -440  # margin for the adjacent GRACE and orb-v2 labels
    pad = ((max(errors)-min(errors))*.05 if small else max(.75,(max(errors)-min(errors))*.08))
    return (xmin, max(times)*1.10), (min(errors)-pad, max(errors)+pad)


# Label offsets in points. No data point is shifted. For the closest pairs,
# a thin guide connects the label to the corresponding marker.
NE, E, SE, N, S, W, NW, SW = (4,4),(6,0),(4,-4),(0,6),(0,-6),(-6,0),(-4,4),(-4,-4)
POS = {
 7: [N,SE,E,E,NE,NE,E,SE,E,NE,NE,N,N,NE,S,NW,S],
 13:[NE,N,NE,E,NE,N,SE,NE,N,E,NE,N,N,S,N,NW,N],
 14:[N,N,(-6,-4),E,N,N,(6,-4),W,(-6,2.2),(5,4),(6,0),(5,-5),(5,5),N,(5,1),NW,W],
 15:[NE,N,NE,E,N,S,S,NE,W,NE,NE,NW,N,S,N,NW,N],
 16:[N,N,NE,S,N,N,SE,SE,NE,NE,S,NE,S,N,NE,NW,N],
 18:[N,N,E,E,NE,NE,(14,22),(18,-13),W,(12,36),(7,2.7),N,NE,(6,1.5),(0,-7.5),SW,(0,-7.5),
     (7,0),(8,5),(-15,-3),(1,50),(7,8.4),NE,E],
}
GUIDES = {14: {6}, 18: {6,7,9,19,20}}


def draw(n, rows):
    overlay = n == 18
    special = n in (14,15,16)
    size = 8 if overlay else 6
    _,_,ylabel,w,x0 = CONFIG[n]
    h, y0 = (371.16,28.44) if overlay else (371.16390625,24.44390625)
    mpl.rcdefaults()
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":6,"axes.labelsize":6,
        "xtick.labelsize":size,"ytick.labelsize":size,"legend.fontsize":size,
        "lines.markersize":4, "grid.linewidth":.5, "grid.alpha":1., "pdf.fonttype":3})
    fig = plt.figure(figsize=(w/72,h/72))
    ax = fig.add_axes([x0/w,y0/h,(w-x0-1.44)/w,(h-y0-1.44)/h])
    (xmin,xmax),(ymin,ymax) = limits(rows,n,"us_atom")
    ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax))
    ax.set_xlabel(LABEL, fontsize=size)
    ax.set_ylabel(ylabel,fontsize=size)
    ax.set_xticks([i for i in range(0,3000,500) if i<=xmax])
    ax.ticklabel_format(axis="x", style="plain",useOffset=False)
    ax.grid(True, linestyle="--",alpha=.4)
    handles=[]
    for cohort, marker, ls in [("TorchSim","o","-"),("ASE","^","--")]:
        group=[r for r in rows if r["runner"]==cohort]
        if not group: continue
        for tier,c in enumerate(COLORS, start=1):
            points=[r for r in group if r["tier"]==tier]
            if not points: continue
            ax.scatter([r["us_atom"] for r in points],[r["err"] for r in points],
                       color=c,marker=marker,alpha=.9,s=26,label=f"Tier {tier}",zorder=2)
        pareto = sorted([r for r in group if r["new"]], key=lambda r:r["us_atom"])
        x,y=zip(*[(r["us_atom"],r["err"]) for r in pareto])
        ax.scatter(x,y,facecolors="none",edgecolors="black",marker=marker,alpha=.95,
                   s=58,linewidths=1.,label="Pareto-optimal",zorder=4)
        ax.plot(x,y,color="black",linestyle=ls,linewidth=1.2,alpha=.9,zorder=3)
        handles.append(Line2D([], [],color="black",marker=marker,linestyle=ls,
                        markerfacecolor="none",label=f"{cohort} (Pareto frontier)"))
    if overlay:
        tiers=[Line2D([],[],color=c,marker="o",linestyle="none",label=f"Tier {i}")
               for i,c in enumerate(COLORS,1)]
        ax.legend(handles=tiers+handles,loc="upper right",frameon=True,fontsize=size)
    else:
        ax.legend(loc="upper right",frameon=True,fontsize=size)
    assert len(POS[n])==len(rows)
    for i,(r,(dx,dy)) in enumerate(zip(rows,POS[n])):
        guide=i in GUIDES.get(n,set())
        kw=dict(arrowstyle="-",color="#636363",lw=.45,shrinkA=1,shrinkB=4,
                relpos=(0 if dx>0 else 1,.5)) if guide else None
        ax.annotate(r["label"],xy=(r["us_atom"],r["err"]),xytext=(dx,dy),
                    textcoords="offset points",ha="left" if dx>0 else "right" if dx<0 else "center",
                    va="center" if (n==18 and i==10) or dy==0 else "bottom" if dy>0 else "top",
                    fontsize=size,alpha=1 if special else .8,arrowprops=kw,
                    bbox=dict(boxstyle="round,pad=0.08",facecolor="white",edgecolor="none",
                              alpha=.7 if special else .55),zorder=5)
    dest=path(n)
    dest.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(dest, metadata={"Title":ylabel.split(" [")[0]+" versus time per MD step per atom"})
    plt.close(fig)


if __name__=="__main__":
    result=prepare()
    write_tables(result)
    for fig, data in result.items():
        draw(fig, data)
        print(path(fig).name,len(data), "points,", sum(r["new"] for r in data),
              "on frontier,",sum(r["new"]!=r["old"] for r in data), "membership changes")
