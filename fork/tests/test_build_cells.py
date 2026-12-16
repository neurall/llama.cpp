"""run.py: build cells of a list (run_build_list, user 2026-12-16 "i want build runs be stopable measured and logged runs like any other"): the expected
time of a build cell (build_cell_expect), the targets of `run build` (build_target_archs) and when one more build starts beside the running ones (build_more).
run: python3 fork/tests/test_build_cells.py   (no GPU; imports run.py; RUN_PY=path tests another copy)"""
import importlib.util
import os
import unittest

RUN_PY = os.environ.get("RUN_PY") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run.py")
_spec = importlib.util.spec_from_file_location("run_mod", RUN_PY)
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)
E = run.build_cell_expect


class Expect(unittest.TestCase):
    def test_same_archs_and_machine_median(self):
        past = [("89-real", "pc1", 600, 0), ("89-real", "pc1", 800, 0), ("89-real", "pc1", 700, 0), ("89-real", "pc3", 3000, 0)]
        self.assertEqual(E("89-real", "pc1", past), 700)
        self.assertEqual(E("89-real", "pc3", past), 3000)

    def test_alone_rows_win_over_overlapped(self):
        past = [("89-real", "pc1", 600, 0), ("89-real", "pc1", 900, 400)]
        self.assertEqual(E("89-real", "pc1", past), 600)
        self.assertEqual(E("89-real", "pc1", [("89-real", "pc1", 900, 400)]), 900)   # only overlapped rows: they count

    def test_same_kind_on_machine(self):
        past = [("89-real", "pc1", 600, 0), ("75-virtual", "pc1", 400, 0), ("120a-real", "pc3", 5000, 0)]
        self.assertEqual(E("103-real", "pc1", past), 600)
        self.assertEqual(E("90-virtual", "pc1", past), 400)

    def test_scaled_from_this_list(self):
        self.assertIsNone(E("75-virtual", "pc1", []))
        self.assertAlmostEqual(E("75-virtual", "pc1", [], [("89-real", 1000)]), 1000 * run.BUILD_VIRTUAL_X)
        self.assertAlmostEqual(E("89-real", "pc1", [], [("75-virtual", 650)]), 650 / run.BUILD_VIRTUAL_X)
        past = [("86-real", "pc3", 1000, 0), ("75-virtual", "pc3", 500, 0)]   # pc3 measured the ratio: 0.5
        self.assertAlmostEqual(E("75-virtual", "pc1", past, [("89-real", 800)]), 400)
        self.assertAlmostEqual(E("80-virtual", "pc1", [("86-real", "pc1", 1300, 0), ("89-real", "pc1", 700, 0)]), 1000 * run.BUILD_VIRTUAL_X)   # no PTX build yet: the real ones scaled


class Targets(unittest.TestCase):
    def test_nv_per_machine_and_skip(self):
        self.assertEqual(run.build_target_archs("nv", "pc1")[-2:], ["103-real", "70-real"])
        self.assertEqual(run.rel_image("70-real"), "llama-rel-el8-cu12"); self.assertEqual(run.rel_image("75-virtual"), "llama-rel-el8")   # CUDA 13 builds 7.5 and up
        self.assertNotIn("103-real", run.build_target_archs("nv", "pc1", "103"))
        self.assertNotIn("103-real", run.build_target_archs("nv", "pc1", "sm103"))
        self.assertEqual(len(run.build_target_archs("nv", "pc1", "103-real,sm75")), 8)
        self.assertNotIn("121a-real", run.build_target_archs("nv", "pc3"))
        self.assertNotIn("75-real", run.build_target_archs("nv", "pc1", "75"))   # a bare number drops both kinds
        self.assertFalse(any("virtual" in a for a in run.build_target_archs("nv", "pc1") + run.build_target_archs("nv", "pc3")))   # no PTX module: drivers JIT only PTX of their own CUDA version

    def test_one_module(self):
        self.assertEqual(run.build_target_archs("sm86", "pc1"), ["86-real"])
        self.assertEqual(run.build_target_archs("sm75ptx", "pc3"), ["75-virtual"])
        self.assertEqual(run.build_target_archs("120a-real", "pc1"), ["120a-real"])
        self.assertEqual(run.cuda_module_suffix("75-virtual"), "sm75ptx")
        self.assertIsNone(run.build_target_archs("rdna9", "pc1"))


class More(unittest.TestCase):
    W = run.BUILD_IDLE_WINDOW_S

    def test_starts_only_after_a_quiet_window(self):
        idle = [(t, 0.4) for t in range(100, 100 + self.W + 1, 5)]
        now = 100 + self.W
        self.assertTrue(run.build_more(idle, 100, now, 200, 30)[0])
        self.assertFalse(run.build_more(idle, now - 10, now, 200, 30)[0])   # the last start is too recent
        self.assertFalse(run.build_more([(t, 0.95) for t, _ in idle], 100, now, 200, 30)[0])   # saturated
        self.assertTrue(run.build_more(idle + [(now, 1.0)], 100, now, 200, 30)[0])   # one busy sample in a quiet window
        go, why = run.build_more(idle, 100, now, 20, 30)
        self.assertFalse(go); self.assertIn("MemAvailable", why)


if __name__ == "__main__":
    unittest.main()
