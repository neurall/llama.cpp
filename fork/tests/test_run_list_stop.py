"""run.py: a list stops at its first failed cell (exit code not 0, no row stored, a row with ok=0; a loop row alone is the cell's own retry)
and names the cells to run again: the failed one first, then the ones not run. 2026-11-26: a list ran 18 cells on past a server that died
of CUDA out of memory at start, about 30 min of the box.
run: python3 fork/tests/test_run_list_stop.py   (no GPU; imports run.py)"""
import importlib.util
import os
import unittest

RUN_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run.py")
_spec = importlib.util.spec_from_file_location("run_mod", RUN_PY)
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

ORDER = ["stock-hy4-i", "ours-hy4-i", "stock-hy4-io", "ours-hy4-io"]
OK = (0, [("1", "0"), ("1", "0")])


class ListStop(unittest.TestCase):
    def test_stock_cell_skipped_as_recorded_is_no_fail(self):
        out = "stock cell skipped: 4 runs of stock-b12760-official edit4c on Hy4.gguf already recorded\n\nHy4.gguf  edit4c  pc1\n"
        self.assertIsNone(run.list_stop(ORDER, {"stock-hy4-i": (0, run.skipped_rows([], out))}))
        self.assertEqual(run.list_stop(ORDER, {"stock-hy4-i": (0, run.skipped_rows([], "server exited"))})[0], "stock-hy4-i")
        self.assertEqual(run.list_stop(ORDER, {"stock-hy4-i": (1, run.skipped_rows([], out))})[0], "stock-hy4-i")
        self.assertEqual(run.skipped_rows([("0", "0")], out), [("0", "0")])

    def test_all_ok_goes_on(self):
        self.assertIsNone(run.list_stop(ORDER, {"stock-hy4-i": OK, "ours-hy4-i": OK}))

    def test_row_ok0_stops_and_names_the_rest(self):
        res = {"stock-hy4-i": OK, "ours-hy4-i": (0, [("0", "0")], "server exited: CUDA error: out of memory", "ours-hy4-i")}
        self.assertEqual(run.list_stop(ORDER, res), ("ours-hy4-i", ["ours-hy4-i", "stock-hy4-io", "ours-hy4-io"]))

    def test_exit_code_or_no_row_stops(self):
        self.assertEqual(run.list_stop(ORDER, {"stock-hy4-i": (1, [("1", "0")])})[0], "stock-hy4-i")
        self.assertEqual(run.list_stop(ORDER, {"stock-hy4-i": (0, [])})[0], "stock-hy4-i")

    def test_loop_retry_that_recovered_goes_on(self):
        self.assertIsNone(run.list_stop(ORDER, {"stock-hy4-i": (0, [("0", "1"), ("1", "0")])}))

    def test_resume_names_exactly_those_rows(self):
        a = run.resume_argv(["-b", "s,o", "-onl", "hy4-i,hy4-io", "-ns"], ["hy4-i", "hy4-io", "hy4-io"])
        self.assertEqual(a, ["-b", "s,o", "-ns", "-onl", "hy4-i$,hy4-io$"])


if __name__ == "__main__":
    unittest.main()
