"""Draw the Pt3Co RDF panel using Fig. 3's tier colours and annotations.

The eight displayed curves are selected from 17 system-specific errors.
All 500 radial bins contribute to each error, including those below the
plot's lower limit. The four means are for Pt3Co alone.
"""
from pathlib import Path
import argparse
import csv
from statistics import mean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from tier_style import model_key, TIERS, tier_legend

ROOT = Path(__file__).resolve().parent
W, H = 263.74723, 416.24354
LEFT, RIGHT = 32.08062, 246.02060
FONT, SMALL = 12, 8
TOP, BOTTOM, GAP = 76.5, 377.78, 27.
HEIGHT = (BOTTOM - TOP - 3*GAP)/4
XMIN = 2.0


def text(fig, x, y, string, size=SMALL, align="left"):
    return fig.text(x/W, 1-y/H, string, fontsize=size, ha=align, va="center")


def inputs():
    groups = [[] for _ in TIERS]
    with (ROOT/"pt3co_rdf_errors.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            groups[int(row["tier"])-1].append((float(row["error_pct"]), row["model"]))
    assert [len(g) for g in groups]==[3,2,6,6]
    with np.load(ROOT/"pt3co_rdf.npz") as data:
        curves = dict(data)
    xref, gref = curves["ref"]
    assert len(xref)==500
    for xx,gg in curves.values():
        assert len(xx)==500 and (np.diff(xx)>0).all()
        first = xx[np.flatnonzero(gg>0)[0]]
        assert XMIN<first and (first-XMIN)/(xref[-1]-XMIN)<=.10
    return groups,curves


def draw(folder):
    groups,curves=inputs()
    mpl.rcdefaults()
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":FONT,
        "axes.labelsize":FONT,"axes.linewidth":.8,"xtick.labelsize":FONT,
        "ytick.labelsize":FONT,"legend.fontsize":SMALL,"pdf.fonttype":3,
        "mathtext.fontset":"dejavusans","savefig.bbox":None,"path.simplify":False})
    fig=plt.figure(figsize=(W/72,H/72),dpi=144)
    text(fig,W/2,8.3,"Metal alloys",FONT,"center")
    text(fig,W/2,22.7,"bulk Pt$_3$Co (300 K)",FONT,"center")
    tier_legend(fig,41.6,SMALL,compact=True)
    xref,gref=curves["ref"]
    ymax=1.05*max(np.max(gg) for xx,gg in curves.values())
    for idx,(group,colour) in enumerate(zip(groups,TIERS)):
        y=TOP+idx*(HEIGHT+GAP)
        ax=fig.add_axes([LEFT/W,1-(y+HEIGHT)/H,(RIGHT-LEFT)/W,HEIGHT/H])
        ax.set(xticks=np.arange(2.,5.6,.5),yticks=[0,5],
               xlim=(XMIN,xref[-1]),ylim=(-.05*ymax,ymax))
        ax.set_ylabel("g(r)")
        text(fig,RIGHT+4+FONT*.50,y+HEIGHT/2,f"Tier {idx+1}",FONT,"center").set(
            rotation=90,color=colour)
        if idx==3:
            ax.set_xlabel("r [Å]")
        else:
            ax.tick_params(labelbottom=False)
        ax.plot(xref,gref,color="black",lw=2.)
        for j,(role,(error,name)) in enumerate(zip(("best","worst"),(min(group),max(group)))):
            xx,gg=curves[f"t{idx+1}_{role}"]
            actual=100*np.sum(abs(gref-np.interp(xref,xx,gg)))/np.sum(abs(gref-1))
            assert abs(actual-error)<1e-7,(name,actual,error)
            ax.plot(xx,gg,color=colour,lw=(1.6,1.4)[j],ls=("-","--")[j],alpha=.9)
            yy=y-16.5+9.6*j
            left=model_key(fig,LEFT,yy,idx,role,SMALL)
            text(fig,left,yy,name)
            text(fig,RIGHT-52.5,yy,f"{error:.1f}%",align="right")
        fig.add_artist(Line2D([(RIGHT-46.3)/W]*2,[1-(y-20.2)/H,1-(y-3.4)/H],
                             transform=fig.transFigure,color="#b0b0b0",lw=.5))
        text(fig,RIGHT-21.3,y-16.5,"Tier mean",align="center")
        avg=mean(pair[0] for pair in group)
        text(fig,RIGHT-21.3,y-6.9,f"{avg:.1f}%",align="center")
        print(f"Tier {idx+1}: {min(group)[1]} / {max(group)[1]}, mean {avg:.1f}%")
    assert sum(len(a.lines) for a in fig.axes)==12
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/"rdf_s4.pdf",metadata={"Title":"Radial distribution functions for bulk Pt3Co at 300 K"})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("temporary_folder",type=Path)
    draw(parser.parse_args().temporary_folder)
