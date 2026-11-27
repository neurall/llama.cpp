"""run.py ram_settled: a cell starts once RAM available stopped rising (the last server's pin given back), 2026-11-27.
run: python3 fork/tests/test_ram_settled.py   (no GPU; imports run.py)"""
import importlib.util, os, unittest

RUN_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run.py")
_spec = importlib.util.spec_from_file_location("run_mod", RUN_PY)
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


class RamSettled(unittest.TestCase):
    def test_rising_is_not_settled(self):
        self.assertFalse(run.ram_settled([108.0, 140.0, 190.0]))

    def test_flat_is_settled(self):
        self.assertTrue(run.ram_settled([108.0, 140.0, 210.0, 210.4, 210.5]))

    def test_needs_three_samples(self):
        self.assertFalse(run.ram_settled([210.0, 210.0]))


if __name__ == "__main__":
    unittest.main()
