"""Draw the lower panels using the typography of the manuscript and Fig. 3 layout.

Run with Matplotlib 3.11.2. assemble_panels.py places the vector overviews.
The view limits affect only the plotted range, never the metric inputs.
"""
from pathlib import Path
import argparse
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tier_style import TIERS, tier_legend, model_key, fit_heading
import numpy as np

BASE = Path(__file__).resolve().parent
# Width, height, and lower boundary of the unchanged overview in PDF points.
PAGES = {
    "pressure_4": (646.692627, 753.777954, 260),
    "vdos": (647.880127, 728.626343, 246),
    "pressure_si": (646.692627, 760.399719, 249),
}
STYLE = {
    "ref": (1.60, "-", 1.0),
    "best": (1.32, "-", .9),
    "worst": (1.18, "--", .9),
}
# Headings spell out the class name used in the paper. The JSON keeps its own class labels.
HEADINGS = {"Metal dichalcogenides": "Transition metal dichalcogenides"}
ENERGY_TICKS = [[0,.01,.02,.03], [0,.005,.010,.015,.020], [0,.02,.04,.06],
                [0,.01,.02,.03,.04], [0,.05,.10,.15,.20], [0,.2,.4,.6]]
mpl.rcdefaults()
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 10, "axes.labelsize": 10, "axes.linewidth": .8,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 6,
    "pdf.fonttype": 3, "mathtext.fontset": "dejavusans",
    "savefig.bbox": None, "path.simplify": False, "axes.unicode_minus": True,
})


def label(fig, x, y, s, size=6, color="black", align="left", rotation=0):
    w,h = fig.get_size_inches()*72
    return fig.text(x/w, 1-y/h, s, ha=align, va="center", fontsize=size,
                    color=color, rotation=rotation)


def number(x, kind):
    if x is None:
        return "n/a"
    return f"{x:.2f} GPa" if kind=="pressure_4" else f"{x:.1f}%"


def annotate(fig, x, y, width, row, kind, is_hydrogen, tier):
    """Two lines above the axes, with original 6-pt annotations."""
    w,h = fig.get_size_inches()*72
    lines = row["lines"]
    assert len(lines) <= 2
    for item in lines:
        role = item["role"]
        yy = y-13 if role=="best" else y-5.6
        start = model_key(fig, x, yy, tier, role, 6)
        label(fig,start,yy,item["model"])
        err=item.get("error_label") or number(item["error"],kind)
        label(fig,x+width-45,yy,err,align="right")
    if not lines:
        message = "No stable MD trajectories" if is_hydrogen and row.get("n_valid",0)==0 else "No model with error < 100%"
        label(fig,x,y-9.3,message)
    if len(lines)==1:
        if lines[0]["role"] == "worst":
            label(fig,x,y-13,"No overlap with reference")
        else:
            label(fig,x,y-5.6,"Only eligible model")
    divider=x+width-39
    fig.add_artist(Line2D([divider/w]*2,[1-(y-16.25)/h,1-(y-2.35)/h],
                          transform=fig.transFigure, color="#b0b0b0", lw=.5))
    label(fig,x+width-17.6,y-13,"Tier mean",align="center")
    label(fig,x+width-17.6,y-5.6,row.get("mean_label") or number(row["mean"],kind),align="center")


def format_tick(number):
    return f"{number:g}".replace("-","−")


def plot_line(ax, curve, role, tier):
    c="black" if role=="ref" else TIERS[tier]
    lw,ls,alpha=STYLE[role]
    xx,yy=curve
    if np.any(np.diff(xx)==0):
        # Omit redundant tails along y=0. Leave all bins with counts intact.
        ix=np.flatnonzero(yy>0)
        sl=slice(max(0,ix[0]-1),ix[-1]+2)
        xx,yy=xx[sl],yy[sl]
    ax.plot(xx,yy,color=c,lw=lw,ls=ls,alpha=alpha,solid_capstyle="butt")


def density_view(kind, i, curves):
    # Tighten only outside the occupied bins. All tiers share the same x axis.
    nonzero = np.concatenate([xx[yy>0] for xx,yy in curves])
    lo,hi=nonzero.min(),nonzero.max()
    # For Pt3Co, a very distant distribution would squeeze all other peaks.
    # Preserve the low-pressure region and the full outlier on separate scales.
    if kind=="pressure_4" and i==3:
        assert lo>=-1.75 and hi<=76.5
        for xx,yy in curves:
            assert not np.any((yy[:-1]>0) & (xx[:-1]<22.) & (xx[1:]>14.5))
        return [((-1.75,14.5),[0,5,10],.61),((22.,76.5),[30,50,70],.39)]
    margin=.031*(hi-lo)
    lim = (lo-margin,hi+margin)
    ticks=([[-1,0,1,2,3,4],[-1.5,0,1.5],[3,5,7,9],[],[80,100,120,140,160,180]]
           if kind=="pressure_4" else [[4.5,5,5.5,6,6.5,7],[.6,.8,1.,1.2,1.4],[3,5,7,9],
                                       [0,3,6,9,12],[120,140,160,180]])[i]
    ticks=[t for t in ticks if lim[0]<=t<=lim[1]]
    return [(lim,ticks,1.)]


def axis_break(ax, side):
    ax.spines[side].set_visible(False)
    x=1 if side=="right" else 0
    ax.plot([x,x],[0,1], marker=[(-.55,-1),(.55,1)],markersize=4.4,
            transform=ax.transAxes,linestyle="none",color="black",
            markeredgewidth=.8,clip_on=False)


def plot(kind, target):
    data = BASE / ("vdos" if kind=="vdos" else "pressure")
    panels = json.loads((data / (kind+".json")).read_text())["panels"]
    with np.load(data / (kind+".npz")) as arrays:
        curves = dict(arrays)
    spectra = kind=="vdos"
    w,h,cut = PAGES[kind]
    fig=plt.figure(figsize=(w/72,h/72),dpi=144)
    tier_legend(fig,cut+8.0,6)
    gap=33. if spectra else 29.
    x0=41.5
    width=(w-15.5-x0-2*gap)/3
    first = cut+56
    step_gap = 20.
    row_gap = 71.
    height=(h-31-first-row_gap-6*step_gap)/8
    span=height*4+3*step_gap
    assert len(panels)==(6 if spectra else 5)
    for index,panel in enumerate(panels):
        row,col=divmod(index,3)
        ncol=min(3,len(panels)-3*row)
        letter=panel["key"]
        assert letter==chr(98+index) and len(panel["tiers"])==4
        material=panel["material"]
        system=panel["system"]
        x=x0+(col+(3-ncol)/2)*(width+gap)
        first_y=first+row*(span+row_gap)
        fit_heading(fig,label(fig,x,first_y-34.5,f"({letter})",10),
                    label(fig,x+width/2,first_y-34.5,HEADINGS.get(material,material),10,align="center"),
                    x,width)
        label(fig,x+width/2,first_y-22.9,system,10,align="center")
        refs=[curves[t.get("reference",letter)] for t in panel["tiers"]]
        traces=refs+[curves[m["key"]] for t in panel["tiers"] for m in t["lines"]]
        if spectra:
            views=[((0,panel["xmax"]),ENERGY_TICKS[index],1.)]
        else:
            views=density_view(kind,index,traces)
        xlim=(views[0][0][0],views[-1][0][1])
        peak=max(max(yy[(xx>=xlim[0])&(xx<=xlim[1])]) for xx,yy in traces)
        print(kind, letter, material, xlim, "peak", round(peak,3), "lines",len(traces)-4)
        ymax=peak*1.10
        if spectra:
            assert np.isclose(panel["ymax"],ymax)
        candidates=[a*10**b for b in range(-3,4) for a in (1,1.5,2,2.5,3,4,5,6,8)]
        tick=max(n for n in candidates if n<=.87*ymax)
        if col==0:
            label(fig,7.2 if row==0 or ncol==3 else x-34,first_y+span/2,
                  "VDOS" if spectra else "Density",10,align="center",rotation=90)
        for tier,t in enumerate(panel["tiers"]):
            y=first_y+tier*(height+step_gap)
            annotate(fig,x,y,width,t,kind,material=="Hydrogen",tier)
            left=x
            for j,(limits,xticks,fraction) in enumerate(views):
                part=(width-6*(len(views)-1))*fraction
                ax=fig.add_axes([left/w,1-(y+height)/h,part/w,height/h])
                ax.set_xticks(xticks)
                if j==0:
                    ax.set_yticks([0,tick],["0",format_tick(tick)])
                else:
                    ax.set_yticks([])
                ax.set(xlim=limits,ylim=(-.05*ymax,ymax))
                ax.tick_params(length=2.8,pad=2.3,labelbottom=tier==3)
                if len(views)>1:
                    axis_break(ax,"right" if j==0 else "left")
                if col==ncol-1 and j==len(views)-1:
                    ax.set_ylabel(f"Tier {tier+1}",labelpad=2.5,color=TIERS[tier])
                    ax.yaxis.set_label_position("right")
                plot_line(ax,refs[tier],"ref",tier)
                for m in t["lines"]:
                    plot_line(ax,curves[m["key"]],m["role"],tier)
                left+=part+6
            if tier==3:
                label(fig,x+width/2,y+height+22.5,"Energy [eV]" if spectra else "Pressure [GPa]",10,align="center")
    assert len(fig.axes)==len(panels)*4+(4 if kind=="pressure_4" else 0)
    fig.savefig(target/(kind+".pdf"), transparent=True)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("temporary_folder",type=Path)
    parser.add_argument("figures",nargs="*")
    options=parser.parse_args()
    options.temporary_folder.mkdir(parents=True,exist_ok=True)
    for name in (options.figures or PAGES):
        plot(name,options.temporary_folder)
