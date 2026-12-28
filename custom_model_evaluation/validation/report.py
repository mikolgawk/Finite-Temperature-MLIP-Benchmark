"""Human-readable results for the single-system CHGNet validation."""

from __future__ import annotations

import numpy as np

from .checks import KEYS


def _matches(info):
    same_state = all(info["states"][f"first_{key}_difference_step"] is None
                     for key in ("position", "velocity"))
    return same_state and all(delta == 0 for delta in info["cli_minus_paper_run_pp"].values())


def _agreement_panel(ax, info, ink, gray, highlight):
    ax.set_axis_off()
    ax.text(0, .87, f"Identical positions and velocities in all {info['states']['saved']:,} frames",
            color=highlight, fontsize=10.5, weight="bold")
    rows = [("Benchmark CLI", info["scoring"]["cli"]["current"]),
            ("V2 runner", info["scoring"]["paper"]["current"]),
            ("Archived V2", info["archived"])]
    for i, (name, data) in enumerate([("Source", None), *rows]):
        y = .66 - .18 * i
        fields = [name] + ([f"{data[key]:.6f}%" for key in KEYS] if data else ["RDF error", "VDOS error"])
        for x, item in zip((0, .63, .99), fields):
            ax.text(x, y, item, fontsize=10.5, color=ink if i else gray, va="center",
                    weight="normal" if i else "bold", ha="right" if x else "left")
        ax.plot([0, 1], [y - .09] * 2, lw=.8, color="#dee5ec")
    ax.set(xlim=(0, 1), ylim=(0, 1))


def diagnostics(info, output):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    reference = output / "cli/current"
    paper = output / "paper/current"
    ink, blue, orange, gray = "#182a40", "#1266b2", "#cb5317", "#637185"
    identical = _matches(info)
    last = "D    Agreement between runners" if identical else "D    Separation between runs"
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": ink, "axes.edgecolor": "#becad6",
                         "xtick.color": gray, "ytick.color": gray,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig = Figure(figsize=(10.8, 7.4), facecolor="white")
        grid = fig.subplots(2, 2)
        fig.subplots_adjust(left=.086, bottom=.102, right=.974, top=.78, hspace=.56, wspace=.26)
        fig.text(.086, .939, "CHGNet on CuZrAl", fontsize=19, weight="bold")
        device = info["device"].upper()
        fig.text(.086, .897, f"150 atoms   /   1,500 K   /   1,418 steps   /   ASE on {device}",
                 fontsize=11, color=gray)
        for ax, title in zip(grid.flat, ["A    Radial distribution", "B    Vibrational spectrum",
                                         "C    Kinetic temperature", last]):
            ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=9)
            ax.grid(axis="y", color="#e4eaf1", linewidth=.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        rdf, vdos, temp, separation = grid.flat
        for label, directory, role, color, ls, width in (
                ("AIMD reference", reference, "reference", ink, "-", 2.4),
                ("Benchmark CLI and V2 runner" if identical else "Benchmark CLI", reference, "model", blue, "-", 1.6),
                ("V2 runner", paper, "model", orange, (0, (4, 2)), 1.6)):
            if identical and directory == paper:
                continue
            for metric, axis, xcol in (("rdf", rdf, 0), ("vdos", vdos, 1)):
                data = np.loadtxt(directory / f"{metric}_{role}.csv", delimiter=",", skiprows=1)
                scale = 1000 if metric == "vdos" else 1
                axis.plot(data[:, xcol] * scale, data[:, -1] / scale, color=color, label=label,
                          lw=width, ls=ls)
        rdf.set(xlim=(1.7, 6.61), xlabel="Pair distance (Å)", ylabel=r"$g(r)$")
        vdos.set(xlim=(0, 80), xlabel="Energy (meV)", ylabel=r"VDOS (meV$^{-1}$)")
        for ax in (rdf, vdos):
            ax.set_ylim(bottom=0)
        steps, cli_t, paper_t, distance = np.loadtxt(
            output / "frames.csv", delimiter=",", skiprows=1, unpack=True)
        time = steps / 1000
        temp.axhline(1500, color=ink, linestyle=":", lw=1.2)
        temp.plot(time, cli_t, color=blue, lw=1.1)
        temp.set(ylabel="Temperature (K)", xlim=(0, time[-1]), xlabel="Time (ps)")
        if identical:
            _agreement_panel(separation, info, ink, gray, "#007c75")
        else:
            temp.plot(time, paper_t, color=orange, lw=1.1, ls=(0, (4, 2)))
            separation.plot(time, distance, color="#007c75", lw=1.8)
            separation.set(ylabel="RMS distance (Å)", ylim=(0, max(1e-5, 1.12 * distance.max())),
                           xlim=(0, time[-1]), xlabel="Time (ps)")
        fig.legend(*rdf.get_legend_handles_labels(), ncol=3, loc="lower left", frameon=False,
                   bbox_to_anchor=(.086, .833), borderaxespad=0, borderpad=0, handlelength=3)
        note = ("C shows the 1,500 K target as a dotted line." if identical else
                "D uses the nearest periodic image of each atom.")
        fig.text(.086, .016, "A and B show selected ranges. Scores use all bins. " + note,
                 fontsize=9, color=gray)
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"diagnostics.{suffix}", dpi=200)


def _run_comparison(info):
    if _matches(info):
        return (f"The two runners saved identical positions and velocities at all {info['states']['saved']:,} "
                "frames and produced identical RDF and VDOS errors.")
    rdf, vdos = KEYS
    delta = info["cli_minus_paper_run_pp"]
    return (f"The CLI minus V2 runner differences were {delta[rdf]:+.6g} percentage points for RDF "
            f"and {delta[vdos]:+.6g} for VDOS.")


def write_report(info, output):
    diagnostics(info, output)
    stats, scores = info["states"], info["scoring"]
    device = info["device"].upper()
    passed = info["paired_scores_pass"]
    pred = info["predictions"]
    control = info["force_control"]
    rdf, vdos = KEYS
    reference = "public DynaMat" if info["public_reference"] else "labelled V2"
    heading = "Passed" if passed else "Failed"
    lines = [
        "# CHGNet on CuZrAl at 1,500 K", "",
        f"**{heading} the same-trajectory scoring checks.** Each of two independent {device} runs "
        "was scored with the benchmark CLI routines and the original V2 analysis scripts. "
        "The archived scores are included for context.", "",
        "## Independent MD runs", "",
        "| Trajectory | RDF error | VDOS error | RDF vs archive (pp) | VDOS vs archive (pp) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    labels = {"cli": "Benchmark CLI", "paper": "V2 runner"}
    for mode, label in labels.items():
        new, diff = scores[mode]["current"], scores[mode]["minus_archive_pp"]
        lines.append(f"| {label} | {new[rdf]:.6f}% | {new[vdos]:.6f}% "
                     f"| {diff[rdf]:+.6f} | {diff[vdos]:+.6f} |")
    archive = info["archived"]
    lines += [
        f"| Archived V2 | {archive[rdf]:.6f}% | {archive[vdos]:.6f}% | — | — |", "",
        _run_comparison(info) + " A single pair of trajectories cannot establish a "
        "systematic bias or quantify sampling uncertainty. The archived GPU trajectory was "
        "unavailable for rescoring. No timing comparison was made.", "",
        "![Comparison of RDF, VDOS, temperature and trajectory agreement](diagnostics.png)", "",
        "## Same trajectories scored twice", "",
        "| Trajectory | Absolute RDF difference (pp) | Absolute VDOS difference (pp) "
        "| Byte-identical curve files | Largest difference from direct integration or sum (pp) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode, label in labels.items():
        check = scores[mode]
        diff = check["abs_difference_pp"]
        count = sum(check["identical_curves"].values())
        independent = max(check["curve_difference_pp"].values())
        lines.append(f"| {label} | {diff[rdf]:.4g} | {diff[vdos]:.4g} | {count}/4 | {independent:.4g} |")
    lines += [
        "", "Rescoring the CLI trajectory " + ("reproduced" if scores["cli"]["cli_output"]["passed"]
            else "did not reproduce") + " the original command's curves and scores.", "",
        f"The absolute tolerance of {info['score_atol_pp']:g} percentage points applies to "
        "scores for the same inputs only. Both paths use the V2 kernels. A separate check "
        "recomputed the RDF error from all 500 bins and the VDOS error from the full unit-area "
        "spectra using half the integral of the absolute difference.", "",
        "## Simulation and controls", "",
        f"Both runs used the same {reference} reference, 150 atoms, seed 42, a 1 fs timestep "
        "and a Nosé–Hoover thermostat with 40 fs coupling. Initial positions and velocities "
        f"matched the seeded state. Each run saved {stats['saved']:,} frames including step zero. "
        f"Both metrics used the first {stats['matched']:,} frames.", "",
        f"Mean kinetic temperatures over all saved frames were {stats['mean_temperature_K']['cli']:.2f} K "
        f"(CLI) and {stats['mean_temperature_K']['paper']:.2f} K (V2), using ASE's 3N convention. "
        f"The final RMS separation of corresponding atoms was {stats['final_rms_distance_A']:.6g} Å "
        "after periodic wrapping.", "",
        f"In the {control['steps']}-step control the CLI reproduced all {control['exact_geometries']} "
        "V2 geometries with the same supplied forces. All six saved state arrays matched exactly.", "",
        f"Separate model loads gave identical CHGNet {pred['checkpoint']} weights. The table compares "
        "the two predictions at each fixed reference geometry. These differences measure "
        "repeatability across model loads.", "",
        "| Frame | Absolute energy difference (meV/atom) | Force component RMS difference (eV/Å) "
        "| Largest component difference (eV/Å) |", "| ---: | ---: | ---: | ---: |",
    ]
    for row in pred["frames"]:
        lines.append(f"| {row['frame']} | {1000 * row['abs_energy_difference_eV_atom']:.6g} "
                     f"| {row['force_rms_difference_eV_A']:.6g} | {row['max_abs_force_difference_eV_A']:.6g} |")
    lines += [
        "", "[Full results, hashes and package versions](validation.json) · "
        "[Frame diagnostics](frames.csv) · [Vector figure](diagnostics.pdf)", "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
