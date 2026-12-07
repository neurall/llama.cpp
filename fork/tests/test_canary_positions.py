"""run.py canary_positions / pass_plan / canary_note: a canary row names the real prompt tokens of its wrong records and the request's prompt passes, on the local
and the remote path alike (user 2026-12-07: the 3.8-characters-per-token estimate put Inkling's records 1.4x too early). run: python3 fork/tests/test_canary_positions.py"""
import importlib.util, os, sys, unittest

RUN_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run.py")
sys.argv = ["run.py"]
_spec = importlib.util.spec_from_file_location("run_mod", RUN_PY)
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

LOG = """0.15 W DECISION ubatch: 8192 (experts stream from RAM)
0.16 I slot launch_slot_: id 0 | task 0
0.17 W DECISION ubatch: 4192 (4 passes for 16759 tokens (planner: 4), trying)
0.18 W DECISION ubatch: 4192 (4 passes for 16759 tokens (planner: 4), best | 4p 567 t/s)
1.00 I slot launch_slot_: id 0 | task 820
1.01 W DECISION ubatch: 6880 (3 passes for 17148 tokens (planner: 3), best)
"""


class CanaryPositions(unittest.TestCase):
    def test_pass_plan_per_request(self):
        self.assertEqual(run.pass_plan(LOG, 0), "passes 4192+4192+4192+4183 (start at 4192,8384,12576)")
        self.assertEqual(run.pass_plan(LOG, 1), "passes 6880+6880+3388 (start at 6880,13760)")
        self.assertEqual(run.pass_plan(LOG), run.pass_plan(LOG, 1))
        self.assertEqual(run.pass_plan("no fork lines"), "")

    def test_positions_scale_by_measured_tokens(self):
        src = open(run.config.prompt_path("src12k")).read()
        text, want = run.canary_text(src, 12000, 60)
        at = run.canary_positions(text, want, [0, 30, 59], 16759)
        self.assertTrue(all(a is not None for a in at))
        self.assertTrue(at[0] < at[1] < at[2] < 16759)
        self.assertAlmostEqual(at[1] / 16759, 30.5 / 60, delta=0.03)   # records sit at (i + 0.5) / K of the text

    def test_note(self):
        self.assertEqual(run.canary_note(60, {"a": 1}, [], [], True, "one pass of 100"), "canary 60/1; one pass of 100")
        n = run.canary_note(1, {"a": 1, "b": 2}, [1], [9032], True, "passes 2+2 (start at 2)")
        self.assertIn("wrong at prompt tokens 9032", n)
        self.assertIn("passes 2+2", n)


if __name__ == "__main__":
    unittest.main()
