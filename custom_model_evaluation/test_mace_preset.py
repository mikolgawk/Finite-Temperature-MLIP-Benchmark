"""MACE preset selection checks without torch, external packages or downloads."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .presets.mace import make_calculator


class MacePresetTests(unittest.TestCase):
    def setUp(self):
        self.network = Mock()
        self.calculator = SimpleNamespace(models=[self.network], head="omat_pbe",
                                          available_heads=["omat_pbe"],
                                          implemented_properties=["energy", "forces", "stress"])
        self.package = SimpleNamespace(MACECalculator=Mock(return_value=self.calculator),
                                       mace_mp=Mock(return_value=self.calculator))
        self.enterContext(patch.dict(sys.modules, {"mace.calculators": self.package}))

    def test_named_variants_and_pressure(self):
        for preset, model, head in (("mace-mp-0", "medium", None),
                                    ("mace-mpa-0", "medium-mpa-0", None),
                                    ("mace-mh-omat", "mh-1", "omat_pbe")):
            with self.subTest(preset=preset):
                calc = make_calculator(preset=preset, device="cuda:0", compute_stress=True)
                self.package.mace_mp.assert_called_with(model=model, head=head,
                                                        device="cuda:0", default_dtype="float32")
                self.assertIn("stress", calc.implemented_properties)
        self.network.register_forward_pre_hook.assert_not_called()
        self.package.MACECalculator.assert_not_called()

    def test_local_checkpoint_uses_literal_path_and_suppresses_stress_in_md(self):
        path = Path(__file__)
        calc = make_calculator(preset="mace", checkpoint=path, head="omat_pbe")
        self.package.MACECalculator.assert_called_once_with(
            model_paths=path, head="omat_pbe", device="cpu", default_dtype="float32")
        self.package.mace_mp.assert_not_called()
        self.assertNotIn("stress", calc.implemented_properties)
        hook, = self.network.register_forward_pre_hook.call_args.args
        _, kwargs = hook(self.network, (), {"compute_stress": True, "compute_force": True})
        self.assertTrue(kwargs["compute_force"])
        self.assertFalse(kwargs["compute_stress"])
        self.assertFalse(kwargs["compute_virials"])

    def test_refuses_mistyped_heads_and_missing_checkpoints(self):
        with self.assertRaisesRegex(ValueError, "Unknown MACE head"):
            make_calculator(preset="mace", checkpoint=Path(__file__), head="omta")
        with self.assertRaises(FileNotFoundError):
            make_calculator(preset="mace", checkpoint=Path(__file__).parent)
        self.package.mace_mp.assert_not_called()
