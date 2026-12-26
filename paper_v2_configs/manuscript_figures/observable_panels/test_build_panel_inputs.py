"""Exercise the topic readers without requiring the large trajectory archive."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_panel_inputs as build
from metric_sources import model_trajectory_source


SOURCE = build.SOURCE
INPUTS = build.HERE / "source"
PARETO = build.HERE.parent / "pareto_per_atom" / "source"


def save_curve(path, curve):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, curve.T, header="r,g", delimiter=",", comments="")


class PanelInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.models = pd.read_csv(PARETO / "model_metrics.csv")
        self.pairs = pd.read_csv(PARETO / "timings_and_errors.csv")
        self.ids = dict(zip(self.models.label, self.models.model))

    def test_rdf_and_s4(self):
        # Reconstruct the topic format from the independent 238-score table.
        # Only the displayed curves are shipped. All 17 scores per system
        # must contribute to the choice of system and the tier means.
        result = self.root / "rdfs" / "results" / SOURCE
        saved = result / "rdf_same_simulation_length_saved"
        result.mkdir(parents=True)
        overall = self.pairs.groupby("model").rdf_error_pct.mean().round(3)
        stem = "rdf_similarity_scores_same_simulation_length"
        overall.rename_axis("Calculator").rename("Mean RDF Error [%]").to_csv(result / f"{stem}.csv")
        for model, pairs in self.pairs.groupby("model"):
            pairs[["system", "rdf_error_pct"]].to_csv(result / f"{stem}_{model}.csv", index=False,
                                                      header=["System", "RDF_Error"])
        panels = json.loads((INPUTS / "rdf/rdf_scores.json").read_text())["panels"]
        with np.load(INPUTS / "rdf/rdf_curves.npz") as curves:
            for panel in panels:
                file = panel["system"] + ".csv"
                save_curve(saved / "reference" / file, curves[panel["key"]])
                for tier in panel["tiers"]:
                    for line in tier["lines"]:
                        model = self.ids[line["model"]]
                        save_curve(saved / "mlip" / model / file, curves[line["key"]])
        with np.load(INPUTS / "pt3co_rdf.npz") as curves:
            file = build.PT3CO + ".csv"
            save_curve(saved / "reference" / file, curves["ref"])
            for tier, rows in self.pairs[self.pairs.system == build.PT3CO].groupby("tier"):
                for role, idx in [("best", rows.rdf_error_pct.idxmin()), ("worst", rows.rdf_error_pct.idxmax())]:
                    save_curve(saved / "mlip" / rows.loc[idx, "model"] / file, curves[f"t{tier}_{role}"])
        build.build_rdf(self.root, self.out)
        build.check_inputs(self.out, INPUTS, "rdf")

    def test_vdos_including_relocated_spectra(self):
        result = self.root / "vdos" / "results" / SOURCE
        result.mkdir(parents=True)
        pairs = self.pairs.rename(columns={"vdos_error_pct": "vdos_error_percent"})
        pairs["mlip_spectrum"] = ""
        pairs["reference_spectrum"] = ""
        systems = {build.system_label(build.vdos, s): s for s in pairs.system.unique()}
        panels = json.loads((INPUTS / "vdos/vdos.json").read_text())["panels"]
        with np.load(INPUTS / "vdos/vdos.npz") as curves:
            def spectrum(key):
                x, y = curves[key]
                np.savetxt(result / f"{key}.csv", np.column_stack([x / build.vdos.CM_INV_TO_EV, y]))
                return f"/old/archive/{SOURCE}/{key}.csv"

            for panel in panels:
                mask = pairs.system == systems[panel["system"]]
                pairs.loc[mask, "reference_spectrum"] = spectrum(panel["key"])
                for tier in panel["tiers"]:
                    for line in tier["lines"]:
                        selected = mask & (pairs.model == self.ids[line["model"]])
                        pairs.loc[selected, "mlip_spectrum"] = spectrum(line["key"])
        pairs.to_csv(result / "vdos_pair_errors_ev_normalized_same_simulation_length.csv", index=False)
        build.build_vdos(self.root, self.out)
        build.check_inputs(self.out, INPUTS, "vdos")

    def test_pressure_including_disjoint_and_failed_hydrogen(self):
        # One representative per class with model-matched references. Retain
        # per-frame rows on failed runs to exercise the actual MD status filter.
        results = self.root / "pressures" / "results"
        (results / SOURCE).mkdir(parents=True)
        self.models[["model", "pressure"]].to_csv(results / SOURCE / "model_pressure_error_metric.csv",
                                                  index=False, header=["model", "pressure_error_percent"])
        systems = [build.mae.SYSTEMS[g][0] for g in build.CLASSES if g in build.mae.SYSTEMS]
        for i, model in enumerate(self.models.model):
            physical = model_trajectory_source(SOURCE, model)
            folder = results / physical
            (folder / "references").mkdir(parents=True, exist_ok=True)
            ref, pred = [], []
            for system in systems:
                hydrogen = system.startswith("H_")
                trajectory = self.root / "data" / physical / system
                trajectory.mkdir(parents=True, exist_ok=True)
                (trajectory / f"nvt_{model}.h5").touch()
                # The audited grace-mp hydrogen failure has a complete timing
                # record but must still be absent from the plotted curves.
                if not hydrogen or model in {"grace-mp", "orb-v2", "pet-oam-xl-torchscript"}:
                    (trajectory / f"md_timing_{model}.csv").write_text(
                        f"calculator,system,n_steps\n{model},{system},200\n"
                    )
                shift = 2.0 if hydrogen and model == "orb-v2" else 0.002 * i
                length = 60 if hydrogen and model == "chgnet" else 200
                for frame in range(length):
                    ref.append([f"{system}/ref", frame, frame / 200])
                    pred.append([f"{system}/pred", frame, frame / 200 + shift])
            columns = ["trajectory_file", "frame_index", "pressure_GPa"]
            pd.DataFrame(ref, columns=columns).to_csv(folder / "references" / f"{model}.csv", index=False)
            pd.DataFrame(pred, columns=columns).to_csv(folder / (model + build.hist.PER_FRAME_SUFFIX), index=False)
        build.build_pressure(self.root, self.out)
        pressure = self.out / "pressure"
        main = json.loads((pressure / "pressure_4.json").read_text())["panels"][-1]["tiers"]
        supplement = json.loads((pressure / "pressure_si.json").read_text())["panels"][-1]["tiers"]
        self.assertIsNone(main[0]["mean"])
        self.assertEqual(main[1]["lines"][0]["role"], "worst")
        self.assertEqual(main[1]["mean_label"], "2.00 GPa")
        self.assertEqual(supplement[0]["mean"], 100)
        self.assertEqual(supplement[1]["lines"], [])
        self.assertEqual(supplement[0]["reference"], "f1_ref")
        self.assertEqual([r["n_valid"] for r in supplement], [0, 1, 1, 0])
        for filename in ["pressure_4.npz", "pressure_si.npz"]:
            with np.load(pressure / filename) as curves:
                for curve in curves.values():
                    self.assertEqual(curve.shape, (2, 162))
                    self.assertAlmostEqual(build.vdos.trapz_integral(curve[1], curve[0]), 1.0)


if __name__ == "__main__":
    unittest.main()
