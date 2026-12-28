"""Check raw prediction values and ensure ASE timing does real work."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator

from .preflight import _predict_ms


class _Counter(Calculator):
    implemented_properties = ("energy", "forces")
    calls = 0

    def calculate(self, atoms, properties, system_changes):
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}
        if self.calls == 2:
            self.results.update(self.second)


class PreflightValuesTests(unittest.TestCase):
    def measure(self, **second):
        self.calc = _Counter()
        self.calc.second = second
        adapter = SimpleNamespace(model=self.calc, runtime_device="cpu", torchsim=False)
        return _predict_ms(adapter, Atoms("Ag2"), "test", {}, True)

    @patch("custom_model_evaluation.preflight.synchronize_accelerator")
    @patch("custom_model_evaluation.preflight.perf_counter", side_effect=[2.0, 2.125])
    def test_timing_uses_a_fresh_prediction_in_milliseconds(self, timer, sync):
        self.assertEqual(self.measure(), 125)
        self.assertEqual(self.calc.calls, 2)
        self.assertEqual(sync.call_count, 2)

    @patch("custom_model_evaluation.preflight.synchronize_accelerator")
    def test_invalid_second_prediction_fails_after_valid_warmup(self, sync):
        for result in (dict(energy=np.ones(1)), dict(energy=np.nan),
                       dict(forces=np.ones((1, 3))), dict(forces=np.full((2, 3), np.inf))):
            with self.subTest(result=result), self.assertRaises(ValueError):
                self.measure(**result)
