"""Check the ORB calculator contract without installing ORB or downloading weights."""

import sys
import unittest
from unittest.mock import Mock, patch

from .presets.orb import make_calculator


class OrbPresetTests(unittest.TestCase):
    def test_eager_loaders_and_separate_stress(self):
        for key, factory, precision in (
            ("orb-v2", "orb_v2", "float32-highest"),
            ("orb-v3-direct-omat", "orb_v3_direct_20_omat", "float32-high"),
            ("orb-v3-omat", "orb_v3_conservative_inf_omat", "float32-highest"),
        ):
            for stress in (False, True):
                with self.subTest(preset=key, stress=stress):
                    model, adapter = Mock(), object()
                    loader = Mock(return_value=(model, adapter))
                    calculator = Mock(implemented_properties=["energy", "grad_forces", "forces", "stress"])
                    constructor = Mock(return_value=calculator)
                    modules = {
                        "orb_models.forcefield": Mock(pretrained=Mock(**{factory: loader})),
                        "orb_models.forcefield.inference.calculator": Mock(ORBCalculator=constructor),
                    }
                    with patch.dict(sys.modules, modules):
                        result = make_calculator(preset=key, compute_stress=stress, device="cuda:1")
                    self.assertIs(result, calculator)
                    loader.assert_called_once_with(device="cuda:1", precision=precision, compile=False)
                    constructor.assert_called_once_with(model, device="cuda:1", atoms_adapter=adapter)
                    if stress:
                        model.disable_stress.assert_not_called()
                        self.assertIn("stress", result.implemented_properties)
                    else:
                        model.disable_stress.assert_called_once_with()
                        if key == "orb-v3-direct-omat":
                            self.assertEqual(result.implemented_properties, ["energy", "free_energy", "forces"])
                        if key == "orb-v3-omat":
                            self.assertIn("grad_forces", result.implemented_properties)

    def test_unknown_key_fails_before_import(self):
        with self.assertRaisesRegex(ValueError, "Unknown ORB"):
            make_calculator(preset="orb-v3-typo")
