"""Execution labels must reflect the physical run, not only its cohort."""

from pathlib import Path
import unittest

from model_display_names import (
    MODEL_DISPLAY_NAMES,
    display_model_name,
    model_execution_label,
    normalize_display_key,
)


class ModelExecutionLabelsTest(unittest.TestCase):
    def test_only_eager_execution_is_labeled_for_all_registered_models(self):
        categories = {"compile", "eager", "ASE eager"}
        for source in ("mlip-trajs-torchsim-eager", "mlip-trajs-torchsim-accelerated",
                       "mlip-trajs-ase", "mlip-trajs-ase-accelerated"):
            for model in MODEL_DISPLAY_NAMES:
                with self.subTest(source=source, model=model):
                    execution = model_execution_label(model, source)
                    self.assertIn(execution, categories)
                    label = display_model_name(model, source)
                    if execution == "compile":
                        self.assertFalse(label.endswith((
                            " (compile)", " (turbo)", " (TorchScript)", " (AOT)", " (XLA)",
                        )))
                    else:
                        self.assertTrue(label.endswith(f" ({execution})"))

    def test_source_specific_labels(self):
        cases = [
            ("orb-v2-force-only", "mlip-trajs-torchsim-eager", "orb-v2 (eager)"),
            ("orb-v2-force-only", "mlip-trajs-torchsim-accelerated", "orb-v2"),
            ("orb-v3-direct-omat", "mlip-trajs-ase-accelerated", "orb-v3-direct-20-omat"),
            ("nequip-oam-l-force-only", "mlip-trajs-torchsim-accelerated", "NequIP-OAM-L"),
            ("nequip-oam-l-force-only", "mlip-trajs-torchsim-eager", "NequIP-OAM-L (eager)"),
            ("grace-oam", "mlip-trajs-torchsim-eager", "GRACE-2L-OAM-L (eager)"),
            ("grace-oam", "mlip-trajs-ase-accelerated", "GRACE-2L-OAM-L"),
            ("grace-mp", "mlip-trajs-torchsim-eager", "GRACE-2L-MPtrj"),
            ("pet-oam-xl-ase", "mlip-trajs-ase-accelerated", "PET-OAM-XL"),
            ("mace-mpa-0", Path("results/torchsim/md_accelerated"), "MACE-MPA-0"),
        ]
        for model, source, expected in cases:
            with self.subTest(model=model, source=source):
                self.assertEqual(display_model_name(model, source), expected)

    def test_hybrid_accelerated_cohort_preserves_eager_provenance(self):
        for source in ("mlip-trajs-torchsim-eager", "mlip-trajs-torchsim-accelerated"):
            with self.subTest(source=source):
                self.assertEqual(display_model_name("chgnet-ase", source), "CHGNet (ASE eager)")
                self.assertEqual(display_model_name("eq-v2-m-omat", source), "EquiformerV2 (eager)")
                self.assertEqual(display_model_name("esen-30m-oam", source), "eSEN-30M-OAM (eager)")

    def test_explicit_variants_and_unknown_models(self):
        self.assertEqual(display_model_name("uma-m-omat-turbo"), "UMA-M-P1")
        self.assertEqual(display_model_name("uma-s-omat-turbo-force-only"), "UMA-S-P1")
        self.assertEqual(display_model_name("mace-mh-omat-compile-force-only"), "MACE-MH-1-OMAT")
        self.assertEqual(display_model_name("pet-omat-xl-force-only-torchscript"), "PET-OMAT-XL")
        self.assertEqual(display_model_name("custom-model", "mlip-trajs-torchsim-accelerated"), "custom-model")
        self.assertEqual(normalize_display_key("mace-mh-omat-compile-force-only"), "mace-mh-omat-compile")


if __name__ == "__main__":
    unittest.main()
