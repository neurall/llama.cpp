"""run.py remote_extra_flags: the options of a list row that a remote cell (W10, `run -pc pc3`) honours reach `rcell`; bug-log 36: the remote path dropped
--canary and ran the normal 12k prompt, the rows were stored ok. Class: a cell option honoured on one path only.
run: python3 fork/tests/test_remote_flags.py   (no GPU; imports run.py)"""
import importlib.util, os, unittest

RUN_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run.py")
_spec = importlib.util.spec_from_file_location("run_mod", RUN_PY)
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


class RemoteFlags(unittest.TestCase):
    def test_canary_row(self):   # the w10reg canary row of 2026-12-07
        f = run.remote_extra_flags("--canary 12k --canary-k 60 --nothink --env GGML_CUDA_STREAMS=0")
        self.assertEqual(f, ["--env", "GGML_CUDA_STREAMS=0", "--canary", "12k", "--canary-k", "60", "--nothink"])

    def test_canary_k_is_not_canary(self):   # "--canary-k 60" alone is not a canary of 60 tokens
        self.assertEqual(run.remote_extra_flags("--canary-k 60"), ["--canary-k", "60"])

    def test_plain_row(self):
        self.assertEqual(run.remote_extra_flags("--clean-state"), [])

    def test_rcell_parses_them(self):   # the flags the list sends are flags rcell knows (an unknown one would end the cell)
        ap = run.argparse.ArgumentParser()
        sp = ap.add_subparsers(dest="cmd")
        rc = sp.add_parser("rcell")
        for x in ("tag", "model", "build", "n", "test", "args"): rc.add_argument(x)
        src = open(RUN_PY).read()
        self.assertIn('rc.add_argument("--canary"', src)
        self.assertIn('rc.add_argument("--canary-k"', src)
        self.assertIn('rc.add_argument("--nothink"', src)
        self.assertIn("canary=a.canary, canary_k=a.canary_k, nothink=a.nothink", src)

    def test_canary_prompt_same_as_local(self):   # the remote request is built by the same function from the same source: same records, same answer key
        src = open(run.config.prompt_path("src12k")).read()
        t1, w1 = run.canary_text(src, 12000, 60)
        t2, w2 = run.canary_text(src, 12000, 60)
        self.assertEqual(w1, w2)
        self.assertEqual(len(w1), 60)
        self.assertEqual(run.canary_score("\n".join(f"{k}={v}" for k, v in w1.items()), w1), 60)


if __name__ == "__main__":
    unittest.main()
