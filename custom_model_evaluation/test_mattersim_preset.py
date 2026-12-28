"""Offline checks for MatterSim checkpoint selection and ASE stress handling."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .presets.mattersim import make_calculator


class MatterSimPresetTests(unittest.TestCase):
    def setUp(self):
        self.factory = Mock(side_effect=lambda **_: SimpleNamespace(
            implemented_properties=["energy", "free_energy", "forces", "stress"]))
        package = SimpleNamespace(MatterSimCalculator=self.factory)
        self.enterContext(patch.dict(sys.modules, {"mattersim.forcefield": package}))

    def test_pretrained_weights_and_stress_switch(self):
        for size in ("1M", "5M"):
            for stress in (False, True):
                with self.subTest(size=size, stress=stress):
                    calculator = make_calculator(preset=f"mattersim-v1-{size.lower()}",
                                                 device="cuda:0", compute_stress=stress)
                    self.factory.assert_called_with(load_path=f"MatterSim-v1.0.0-{size}.pth",
                                                    device="cuda:0", compute_stress=stress,
                                                    dtype="float32", compile=False)
                    self.assertEqual("stress" in calculator.implemented_properties, stress)

    def test_local_checkpoint_and_invalid_combinations(self):
        path = Path(__file__)
        make_calculator(preset="mattersim", checkpoint=path)
        self.assertEqual(self.factory.call_args.kwargs["load_path"], str(path.resolve()))
        with self.assertRaises(FileNotFoundError):
            make_calculator(preset="mattersim")
        with self.assertRaises(ValueError):
            make_calculator(preset="mattersim-v1-5m", checkpoint=path)
        with self.assertRaises(ValueError):
            make_calculator(preset="mattersim-v1-2m")
        self.factory.assert_called_once()
