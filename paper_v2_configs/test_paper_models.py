"""Paper selection must not conflate UMA execution variants or MD sources."""

from pathlib import Path
import unittest

import pandas as pd

from model_display_names import display_model_name
from paper_models import filter_paper_models, include_paper_model


class PaperModelSelectionTest(unittest.TestCase):
    def test_accelerated_uma_uses_only_turbo(self):
        for size in ("s", "m"):
            for source in (
                "mlip-trajs-torchsim-accelerated", "mlip-trajs-ase-accelerated",
                Path("results/torchsim/md_accelerated"), "ase:md_accelerated",
            ):
                with self.subTest(size=size, source=source):
                    self.assertFalse(include_paper_model(f"uma-{size}-omat", source))
                    self.assertFalse(include_paper_model(f"uma-{size}-omat-compile-force-only", source))
                    self.assertTrue(include_paper_model(f"uma-{size}-omat-turbo-force-only-ase", source))
            self.assertEqual(display_model_name(f"uma-{size}-omat-turbo"), f"UMA-{size.upper()}-P1")

    def test_mixed_sources_preserve_eager_runs_and_numerical_identity(self):
        original = pd.DataFrame({
            "model": ["uma-s-omat", "uma-s-omat", "uma-s-omat-compile", "uma-s-omat-turbo", "pet-omat-xl"],
            "source": ["mlip-trajs-torchsim-eager"] + ["mlip-trajs-torchsim-accelerated"] * 4,
            "error": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        selected = filter_paper_models(original)
        self.assertEqual(selected.index.tolist(), [0, 3, 4])
        self.assertEqual(selected["error"].tolist(), [1.0, 4.0, 5.0])
        self.assertEqual(selected.iloc[1]["model"], "uma-s-omat-turbo")
        self.assertEqual(len(original), 5)
        pd.testing.assert_frame_equal(
            filter_paper_models(original, source=Path("/tmp/copied-metrics.csv")),
            selected,
        )


if __name__ == "__main__":
    unittest.main()
