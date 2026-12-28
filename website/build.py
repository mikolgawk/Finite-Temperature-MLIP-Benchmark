"""Build a self-contained local results page from the checked-in Dyna-Mat tables."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
import shlex
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "paper_v2_configs"
PARETO = V2 / "manuscript_figures/pareto_per_atom"
FILES = {
    "models": PARETO / "source/model_metrics.csv",
    "pairs": PARETO / "source/timings_and_errors.csv",
    "fronts": PARETO / "pareto_values.csv",
    "metadata": V2 / "data/ref-trajs/md_metadata.json",
}
LABELS = {
    "bulkAg": ("Ag", "Pure metal"),
    "bulkAu": ("Au", "Pure metal"),
    "bulkCu": ("Cu", "Pure metal"),
    "bulkCuAu": ("CuAu", "Metal alloy"),
    "bulkCuZrAl": ("CuZrAl", "Metal alloy"),
    "bulkLiMgAlZnSn": ("LiMgAlZnSn", "Metal alloy"),
    "bulkPt3Co": ("Pt₃Co", "Metal alloy"),
    "CsSnI3": ("CsSnI₃", "Perovskite"),
    "MAPbBr3": ("MAPbBr₃", "Perovskite"),
    "bulkMoS2": ("MoS₂", "Metal dichalcogenide"),
    "TiSe2": ("TiSe₂", "Metal dichalcogenide"),
    "Pt111w24H2O": ("Pt(111) / water", "Metal–water interface"),
    "H": ("Hydrogen", "Hydrogen"),
}
FIGURES = {
    "figure_7.pdf": "combined",
    "figure_SI_14.pdf": "rdf",
    "figure_SI_15.pdf": "pressure",
    "figure_SI_16.pdf": "vdos",
}


def read_table(name):
    with FILES[name].open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(valid, message):
    if not valid:
        raise ValueError(message)


def percent(raw):
    x = float(raw)
    check(0 <= x <= 100, f"Invalid percentage {x}")
    return x


def close(value, expected, label, tol=1e-8):
    check(math.isclose(value, expected, rel_tol=1e-10, abs_tol=tol),
          f"{label} differs from archive ({value} vs {expected})")


def load_data():
    metadata = json.loads(FILES["metadata"].read_text())
    prefixes = Counter(key.split("_")[0] for key in metadata)
    summary = read_table("models")
    pairs = read_table("pairs")
    models, systems = {}, {}
    for row in summary:
        key = row["model"]
        check(key not in models and row["tier"] in {"1", "2", "3", "4"}, f"Invalid model {key}")
        models[key] = dict(id=key, name=row["label"], tier=int(row["tier"]), runs={},
                           cost=float(row["all_us_atom"]), timed=int(row["all_n"]),
                           pressureCost=float(row["pressure_us_atom"]),
                           **{k: percent(row[k]) for k in ("combined", "rdf", "vdos", "pressure")})
    check(len(models) == 17 and len(pairs) == 238, "Expected the 17 × 14 paper benchmark")
    for row in pairs:
        model, key = models[row["model"]], row["system"]
        check(key not in model["runs"] and row["label"] == model["name"]
              and int(row["tier"]) == model["tier"], f"Duplicate or mismatched row {row}")
        prefix = key.split("_")[0]
        label, group = LABELS[prefix]
        meta = metadata[key]
        atoms = int(row["natoms"])
        # Keep CLI commands short, but disambiguate e.g. the two LiMgAlZnSn temperatures.
        cli_key = prefix if prefixes[prefix] == 1 else key
        system = dict(id=key, cliKey=shlex.quote(cli_key), label=label, group=group, kelvin=meta["temperature"],
                      atoms=atoms, frames=meta["n_frames"],
                      public=key != "H_1050K_Rupp_QE",
                      pressureEligible=meta["stress_print_stride"] is not None and prefix != "Pt111w24H2O")
        check(systems.setdefault(key, system) == system, f"Inconsistent metadata for {key}")
        rdf, vdos = percent(row["rdf_error_pct"]), percent(row["vdos_error_pct"])
        cost = None
        if row["us_per_step_per_atom"]:
            cost = float(row["us_per_step_per_atom"])
            check(cost > 0 and math.isfinite(cost), f"Invalid time for {key}")
            close(cost, 1e6 * float(row["seconds_per_step"]) / atoms, key)
        else:
            check(not row["seconds_per_step"] and rdf == vdos == 100, f"Invalid penalty for {key}")
        model["runs"][key] = dict(rdf=rdf, vdos=vdos, cost=cost)
    public = [s for s in systems.values() if s["public"]]
    check(len(systems) == 14 and len(public) == 13 and sum(s["frames"] for s in public) == 223013,
          "Unexpected Zenodo coverage")
    check(sum(s["pressureEligible"] for s in systems.values()) == 12
          and sum(s["pressureEligible"] for s in public) == 11, "Unexpected pressure coverage")
    for model in models.values():
        runs = model["runs"]
        check(runs.keys() == systems.keys(), f"Incomplete coverage for {model['name']}")
        times = [r["cost"] for r in runs.values() if r["cost"] is not None]
        check(len(times) == model["timed"], "Inconsistent timing coverage")
        mean = statistics.mean
        close(model["cost"], mean(times), "Mean time")
        close(model["pressureCost"], mean(r["cost"] for k, r in runs.items()
                                         if r["cost"] and not k.startswith("Pt111")), "Pressure time")
        # The paper stores the mean RDF error rounded to three decimal places.
        close(model["rdf"], mean(r["rdf"] for r in runs.values()), "RDF", 0.000501)
        close(model["vdos"], mean(r["vdos"] for r in runs.values()), "VDOS")
        close(model["combined"], mean(model[k] for k in ("rdf", "vdos", "pressure")), "Combined")

    by_label = {m["name"]: m for m in models.values()}
    for row in read_table("fronts"):
        metric = FIGURES.get(row["figure_file"])
        if metric:
            model = by_label[row["model"]]
            close(model[metric], float(row["error_pct"]), metric)
            cost = "pressureCost" if metric == "pressure" else "cost"
            close(model[cost], float(row["mean_us_per_step_per_atom"]), "Pareto cost")
            check(row["pareto_per_atom"] in ("True", "False") and metric not in model.get("front", {}),
                  f"Invalid frontier entry for {model['name']}")
            model.setdefault("front", {})[metric] = row["pareto_per_atom"] == "True"
    for model in models.values():
        check(set(model["front"]) == set(FIGURES.values()), "Incomplete Pareto flags")
    ordered = sorted(systems.values(), key=lambda s: (list(LABELS).index(s["id"].split("_")[0]), s["kelvin"]))
    return {"models": sorted(models.values(), key=lambda m: m["combined"]), "systems": ordered,
            "sources": {p.relative_to(HERE.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in FILES.values()}}


def render():
    data = json.dumps(load_data(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for marker, value in {"/* STYLES */": (HERE / "styles.css").read_text(encoding="utf-8"),
                          "<!-- DATA -->": data.replace("<", r"\u003c"),
                          "/* SCRIPT */": (HERE / "app.js").read_text(encoding="utf-8")}.items():
        check(html.count(marker) == 1, f"Expected one {marker}")
        html = html.replace(marker, value)
    return html


def build():
    html = render()
    out = HERE / "dist/index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
