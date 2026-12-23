"""Shared tier palette and keys for the stacked observable figures."""

from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

TIERS = ("#55A868", "#DD8452", "#C44E52", "#4C72B0")


def model_key(fig, x, y, tier, role, size):
    """Draw a coloured stroke in front of a model name. Positions are in points."""
    w, h = fig.get_size_inches() * 72
    length = 1.8 * size
    fig.add_artist(Line2D(
        [x/w, (x+length)/w], [1-y/h]*2, transform=fig.transFigure,
        color=TIERS[tier], lw=.20*size, ls="-" if role=="best" else (0,(3.5,2.0)),
        solid_capstyle="butt", dash_capstyle="butt"))
    return x + length + .42*size


def fit_heading(fig, letter, heading, x, width, gap=4.):
    """Keep a centred class heading clear of its panel letter.

    Short headings stay centred over the panel. A heading that would touch the letter
    starts just after it, and if it would then pass the panel's right edge, it ends at
    that edge and the letter moves left into the gutter. Positions are in points.
    """
    w = fig.get_figwidth() * 72
    renderer = fig.canvas.get_renderer()
    scale = 72 / fig.dpi
    letter_w = letter.get_window_extent(renderer).width * scale
    heading_w = heading.get_window_extent(renderer).width * scale
    if x + (width-heading_w)/2 >= x + letter_w + gap:
        return
    left = min(x + letter_w + gap, x + width - heading_w)
    heading.set_horizontalalignment("left")
    heading.set_x(left / w)
    letter.set_x((left - gap - letter_w) / w)


def tier_legend(fig, y, size, *, compact=False):
    """Each model style is illustrated in all four colours, in tier order."""
    h = fig.get_figheight()*72
    reference = Line2D([], [], color="black", lw=.255*size, solid_capstyle="butt")
    def samples(style):
        return tuple(Line2D([], [], lw=.20*size, color=c, ls=style,
                            solid_capstyle="butt", dash_capstyle="butt") for c in TIERS)
    # S4 uses a single-column canvas. Shorten the samples without shrinking the type.
    dashes = (2.25,1.5) if compact else (3.5,2.0)
    fig.legend(handles=[reference, samples("-"), samples((0,dashes))],
               labels=["Reference","Best","Worst"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.24 if compact else .32)},
               ncol=3, loc="center", bbox_to_anchor=(.5, 1-y/h),
               borderaxespad=0, handlelength=5.52 if compact else 8.16,
               columnspacing=1.2 if compact else 2.4,
               handletextpad=.5 if compact else .65, borderpad=.36, fontsize=size)
