#!/usr/bin/env python3
"""Replot Fig. 3 with the manuscript's typography and revised RDF layout.

For exact type metrics use Python 3.12, matplotlib 3.11.2 and numpy.
The two inputs are rdf/rdf_scores.json and rdf/rdf_curves.npz beside this script.
Pass the output folder as the only argument. The PDF has the manuscript figure's exact page size.
All 500 bins remain in the error calculation, including those outside the view.
"""
from pathlib import Path
import sys
from tier_style import TIERS, tier_legend, model_key, fit_heading
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent / "rdf"
SCORES = json.loads((ROOT / "rdf_scores.json").read_text())
with np.load(ROOT / "rdf_curves.npz") as f:
    DATA = dict(f)
OUTPUT = Path(sys.argv[1]) / "rdf"

# Page size and panel (a) axes are in PDF points, from the manuscript Fig. 3.
W, H = 797.48352, 1026.227475597
SIZE, LEGEND = 12, 8
STYLE = ((2., "-", 1.), (1.6, "-", .9), (1.4, "--", .9))
mpl.rcdefaults()
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": SIZE,
    "axes.titlesize": SIZE, "axes.labelsize": SIZE, "axes.linewidth": .8,
    "xtick.labelsize": SIZE, "ytick.labelsize": SIZE, "legend.fontsize": LEGEND,
    "lines.linewidth": 1.5, "lines.markersize": 4,
    "grid.linewidth": .5, "grid.alpha": 1., "pdf.fonttype": 3,
    "mathtext.fontset": "dejavusans", "savefig.bbox": None,
    "path.simplify": False,
})
# Material class, system, minimum radius, tick labels, upper bound and y ticks.
PANELS = [
    ("Pure metals", "bulk Au (1500 K)", 2., [2,3,4,5,6], 4.1, [0,2.5]),
    ("Perovskites", "MAPbBr$_3$ (300 K)", .5, [1,2,3,4,5,6], 11.9, [0,10]),
    ("Transition metal dichalcogenides", "TiSe$_2$ (400 K)", 1.5, [2,4,6,8,10], 15.55, [0,10]),
    ("Metal alloys", "bulk CuAu (500 K)", 2.1, [2.5,3,3.5,4,4.5,5,5.5], 7.7, [0,5]),
    ("Metal-water interfaces", "Pt(111) + 24 H$_2$O (380 K)", .6, [1,2,3,4], 36.3, [0,20]),
    ("Hydrogen", "H (1050 K)", .2, [1,2,3,4,5], 2.22, [0,2]),
]


def axes(fig, x, y, w, h):
    """Place an axes in points, with the origin at the top left of the page."""
    return fig.add_axes([x/W, 1-(y+h)/H, w/W, h/H])


def text(fig, x, y, s, size=LEGEND, color="black", align="left"):
    return fig.text(x/W, 1-y/H, s, ha=align, va="center", size=size, color=color)


def overview(fig):
    """Match the original draw_overall_error_plot, including tier median pointers."""
    ax = axes(fig, 75.6352058966, 17.0195878865, 720.4083141034, 178.9793943279)
    models = [m for tier in SCORES["tiers"] for m in tier]
    values = np.array([m["mean"] for m in models])
    x = np.arange(len(models))
    colors = [c for c, group in zip(TIERS, SCORES["tiers"]) for m in group]
    ax.bar(x, values, color=colors, alpha=.8, edgecolor="black", linewidth=.5)
    ax.text(0, 1.02, "(a)", transform=ax.transAxes, ha="left", va="bottom")
    ax.set_xlabel("Model")
    ax.set_ylabel("RDF error [%]")
    ax.set_xticks(x, [m["name"] for m in models], rotation=45, ha="right")
    ax.grid(axis="x")
    ymax = values.max()
    ax.set_ylim(0, ymax * 1.25)
    ax.set_yticks(range(0,21,5))
    ax.set_xlim(-.5, len(models)-.5)
    start = -.5
    for i, (color, group) in enumerate(zip(TIERS, SCORES["tiers"]), start=1):
        med = np.median([m["mean"] for m in group])
        end = start + len(group)
        mid = (start+end)/2
        if i < 4:
            ax.axvline(end, color="black", linestyle="--", linewidth=1.5, alpha=.7)
        ax.text(mid, ymax*1.15, f"Tier {i}", ha="center", color=color)
        ax.hlines(med, start, end, colors=color, linestyles="--", linewidth=2, alpha=.9)
        ax.annotate(f"{med:.2f}%", xy=(mid,med), xytext=(mid,ymax*1.02),
                    ha="center", va="bottom", fontweight="bold", color=color,
                    zorder=10, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=color, linewidth=.7,
                                    alpha=.8, shrinkA=0, shrinkB=0))
        start=end


def annotate(fig, x, y, width, row, tier):
    """Keep the original legend typography in a dedicated two-line margin."""
    lines = row["lines"]
    for i, item in enumerate(lines):
        start = model_key(fig, x, y-16.5+9.6*i, tier, ("best","worst")[i], LEGEND)
        text(fig, start, y-16.5+9.6*i, item["model"])
        text(fig, x+width-59, y-16.5+9.6*i, f'{item["error"]:.1f}%',
             align="right")
    if len(lines)==0:
        text(fig, x, y-11.7, "No stable MD trajectories")
    elif len(lines)==1:
        text(fig, x, y-6.9, "Only eligible model")
    divider = x+width-51
    fig.add_artist(Line2D([divider/W]*2, [1-(y-20.2)/H, 1-(y-3.4)/H],
                          transform=fig.transFigure, color="#b0b0b0", lw=.5))
    text(fig, x+width-23, y-16.5, "Tier mean", align="center")
    text(fig, x+width-23, y-6.9, f'{row["mean"]:.1f}%', align="center")


def panels(fig):
    gap = 31.5
    width = (780.035706 - 43.533749 - 2*gap) / 3.
    for idx, (panel, spec) in enumerate(zip(SCORES["panels"], PANELS)):
        row, col = divmod(idx,3)
        letter = panel["key"]
        material, system, left, xticks, ymax, yticks = spec
        x = 43.533749+col*(width+gap)
        top = (422.,752.)[row]
        fit_heading(fig, text(fig, x, top-42, f"({letter})", SIZE),
                    text(fig, x+width/2, top-42, material, SIZE, align="center"), x, width)
        text(fig, x+width/2, top-27.8, system, SIZE, align="center")
        ref = DATA[letter]
        right = max(ref[0,-1],xticks[-1])
        for number, tier in enumerate(panel["tiers"]):
            y = top + number*66.5
            annotate(fig, x, y, width, tier, number)
            ax = axes(fig,x,y,width,40.1)
            ax.set(xticks=xticks, yticks=yticks, xlim=(left,right), ylim=(-.05*ymax,ymax))
            if number==3:
                ax.set_xlabel("r [Å]")
            else:
                ax.tick_params(labelbottom=False)
            if col==0:
                ax.set_ylabel("g(r)")
            if col==2:
                ax.set_ylabel(f"Tier {number+1}", color=TIERS[number])
                ax.yaxis.set_label_position("right")
            ax.grid(False)
            curves = [ref]+[DATA[m["key"]] for m in tier["lines"]]
            for i, ((xx,gg),(lw,ls,alpha)) in enumerate(zip(curves,STYLE)):
                first = xx[np.flatnonzero(gg>0)[0]]
                assert left < first and (first-left)/(right-left) <= .1
                assert gg.max()<ymax
                if i:
                    error = 100*np.sum(abs(ref[1]-np.interp(ref[0],xx,gg)))/np.sum(abs(ref[1]-1))
                    assert abs(error-tier["lines"][i-1]["error"])<1.e-7
                ax.plot(xx,gg,color=TIERS[number] if i else "black",lw=lw,ls=ls,alpha=alpha)


if __name__=="__main__":
    OUTPUT.parent.mkdir(exist_ok=True,parents=True)
    fig=plt.figure(figsize=(W/72,H/72),dpi=144)
    overview(fig)
    tier_legend(fig, 362, LEGEND)
    panels(fig)
    assert sum(len(a.lines) for a in fig.axes[1:])==69
    fig.savefig(OUTPUT.with_suffix(".pdf"),metadata={"Title":"Radial distribution functions and RDF errors"})

    plt.close(fig)
    print("Verified 69 traces and 45 full-range RDF errors.")
