"""Check progress accounting with a simulated clock and real CLI checkpoints."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from . import progress, test_cli
from .cli import parse_args


class Terminal(StringIO):
    def isatty(self):
        return True


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        timer = patch.object(progress, "monotonic", side_effect=lambda: self.now)
        timer.start()
        self.addCleanup(timer.stop)
        self.log = StringIO()

    def display(self, *flags):
        args = parse_args(["--model", "chgnet", "--metrics", "energy-force", *flags])
        with redirect_stderr(self.log):
            return progress.Progress(args, {"A": ({"n_frames": 20}, None), "B": ({"n_frames": 60}, None)})

    def test_terminal_step_count_elapsed_and_eta_ignore_warmup(self):
        self.log = Terminal()
        with patch.dict("os.environ", COLUMNS="100"):
            with self.display().stage("md") as update:
                self.now = 10
                update(1, 101)
                self.now = 15
                update(51, 101)
                self.assertIn("[######------]", self.log.getvalue())
                self.assertIn("elapsed 00:15  ETA 00:05", self.log.getvalue())
                self.now = 20
                update(101, 101)
        self.assertIn("101/101 steps 100%", self.log.getvalue())
        self.assertTrue(self.log.getvalue().endswith("elapsed 00:20\n"))

    def test_redirected_updates_are_infrequent_and_plain(self):
        with self.display().stage("energy-force") as update:
            for i in range(1, 701):
                self.now = i / 10
                update(i, 700)
        text = self.log.getvalue()
        self.assertNotIn("\r", text)
        self.assertNotIn("\033", text)
        self.assertEqual(len(text.splitlines()), 3)
        self.assertIn("ETA 01:05", text)
        self.assertIn("700/700 frames 100%  elapsed 01:10", text)

    def test_no_fake_completion_or_estimate_on_interruption(self):
        with self.assertRaises(KeyboardInterrupt), self.display().stage("energy-force") as update:
            self.now = 8
            update(4, None)
            raise KeyboardInterrupt
        self.assertIn("4 frames", self.log.getvalue())
        self.assertNotIn("ETA", self.log.getvalue())
        self.assertNotIn("100%", self.log.getvalue())

    def test_estimate_uses_remaining_lengths_and_ignores_cached_or_failed_work(self):
        display = self.display()
        self.now = 10
        display.system_done(1, True)
        self.assertIn("ETA 00:30", self.log.getvalue())
        for options, success in ((["--resume"], True), ([], False)):
            self.log = StringIO()
            self.display(*options).system_done(1, success)
            self.assertNotIn("ETA", self.log.getvalue())

    def test_disabled_or_closed_log(self):
        with self.display("--no-progress").stage("md") as update:
            self.assertIsNone(update)
        self.assertEqual(self.log.getvalue(), "")
        with self.display().stage("md") as update:
            update(1, 100)
            self.log.close()
            self.now = 20
            update(2, 100)
            update(100, 100)

    def test_real_scoring_and_resume_do_not_replay_progress(self):
        fixture = test_cli.CommandTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.reference()
        with redirect_stdout(StringIO()), redirect_stderr(self.log):
            self.assertEqual(fixture.invoke(), 0)
        text = self.log.getvalue()
        for stage in ("MD  12/12 steps", "E/F  12/12 frames", "Stress  13/13 frames", "Systems  1/1"):
            self.assertIn(stage, text)
        manifest = (fixture.output / "run.json").read_bytes()
        with redirect_stdout(StringIO()) as events, redirect_stderr(StringIO()) as log:
            self.assertEqual(fixture.invoke("--resume", "--no-progress"), 0)
        self.assertIn("Reusing md", events.getvalue())
        self.assertNotIn("elapsed", log.getvalue())
        self.assertEqual(manifest, (fixture.output / "run.json").read_bytes())
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as log:
            self.assertEqual(fixture.invoke("--resume"), 0)
        self.assertIn("Systems  1/1", log.getvalue())
        self.assertNotIn("steps", log.getvalue())
        self.assertNotIn("frames", log.getvalue())
