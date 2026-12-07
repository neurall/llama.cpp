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
        self.assertIn("WRONG VALUE at prompt tokens 9032", n)
        self.assertIn("passes 2+2", n)

    # bug-log 39, class: a test verdict over an answer the token limit cut. The W10 Inkling rows listed 32 of 60 records inside their reasoning and hit
    # 1024 tokens; the 28 records never reached were reported as "wrong at tokens ~6500..11100" and read as KV damage from prompt token ~9032 on
    def test_cut_answer_is_not_wrong_records(self):
        src = open(run.config.prompt_path("src12k")).read()
        text, want = run.canary_text(src, 12000, 60)
        keys = list(want)
        lines = [f'{i + 1}. "// note for the reader: record {k} holds code {want[k]}." -> {k}={want[k]}' for i, k in enumerate(keys[:32])]
        cut_out = "<|content_thinking|>The user wants me to extract...\n" + "\n".join(lines) + f"\n33. \"// note for the reader: record {keys[32]}"
        got, miss, cut = run.canary_verdict(cut_out, want, 1024, True)
        self.assertEqual(cut, (1024, 33))           # record 33 is named (cut inside its line): reached
        self.assertEqual(miss, [32])               # the one reached without its code; 33-59 not reached, not wrong
        note = run.canary_note(got, want, miss, [9240], True, "", cut)
        self.assertIn("CUT at 1024 tokens with 33 of 60 records reached", note)
        self.assertNotIn(",".join(str(x) for x in range(33, 40)), note)
        # the same answer that ended by itself (not at the limit): every missing record is wrong
        got2, miss2, cut2 = run.canary_verdict(cut_out, want, 800, False)
        self.assertIsNone(cut2)
        self.assertEqual(miss2, list(range(32, 60)))
        # a record skipped inside the reached part stays wrong (a skip is no cut)
        skip = cut_out.replace(f"{keys[12]}", "R-0000")
        _, miss3, cut3 = run.canary_verdict(skip, want, 1024, True)
        self.assertEqual(cut3, (1024, 33))
        self.assertEqual(miss3, [12, 32])
        # a complete answer at exactly the limit is no cut
        full = "\n".join(f"{k}={want[k]}" for k in keys)
        self.assertEqual(run.canary_verdict(full, want, 1024, True), (60, [], None))

    # bug-log 35, class: a skipped record read as a damaged one. Qwen4 MTP 58/60 (row 43494) named no value for 2 records; every value it named was right
    def test_omitted_is_not_wrong_value(self):
        want = {"R-1111": "2222", "R-3333": "4444", "R-5555": "6666"}
        out = "R-1111=2222\nR-5555=6660"   # R-3333 skipped, R-5555 wrong value
        miss = []
        run.canary_score(out, want, miss)
        self.assertEqual(miss, [1, 2])
        self.assertEqual(run.canary_omitted(out, want, miss), [1])
        n = run.canary_note(1, want, miss, [100, 200], True, "", None, run.canary_omitted(out, want, miss))
        self.assertIn("WRONG VALUE at prompt tokens 200", n)
        self.assertIn("omitted (named nowhere", n)
        self.assertNotIn("WRONG VALUE at prompt tokens 100", n)

    def test_budget_from_tokenizer(self):
        """bug-log 39 class 2: the answer budget is counted by the model's tokenizer from what the answer must hold, never a fixed count"""
        tb = run.w10cell_fn("token_budget")   # the copy W10 runs (w10cell.py), loaded without starting a cell
        want = {"R-1111": "2222", "R-3333": "4444"}
        spec = run.canary_budget(want)
        body = {"max_tokens": 5, "_tokens_for": spec}
        words = lambda t: t.split()   # a whitespace "tokenizer"
        n = tb(body, words)
        self.assertEqual(n, sum(len(words(t)) for t, _ in spec))
        self.assertIn('1. "// note for the reader: record R-1111 holds code 2222." -> R-1111=2222', spec[1][0])   # the numbered, quoted restatement
        self.assertEqual(body["max_tokens"], n)
        self.assertNotIn("_tokens_for", body)
        body2 = {"max_tokens": 4096, "_tokens_for": spec}
        tb(body2, lambda t: t.split())
        self.assertEqual(body2["max_tokens"], 4096)   # never lower than the cell asked
        # with the slot's context known: the room the model has (context less the prompt's tokens), whatever the model restates
        body4 = {"max_tokens": 5, "_tokens_for": spec, "messages": [{"role": "user", "content": "a b c d"}]}
        self.assertEqual(tb(body4, words, 10), 6)   # the slot's room (10 less 4 prompt words) bounds it
        body5 = {"max_tokens": 5, "_tokens_for": spec, "messages": [{"role": "user", "content": "a b c d"}]}
        self.assertEqual(tb(body5, words, 1048576), n)   # a 1M slot: the texts decide, not the room
        self.assertEqual(run.w10cell_fn("slot_ctx")({"default_generation_settings": {"n_ctx": 32768}}), 32768)
        body3 = {"max_tokens": 5, "_tokens_for": spec}
        self.assertIsNone(tb(body3, None))   # no tokenizer (Strata): as sent, key gone
        self.assertEqual(body3, {"max_tokens": 5})

    def test_lost_tail_is_damage(self):
        """bug-log 29 row 43530: 18 records named, then the answer ended by itself: the 42 missing are the prompt lost from there, not skips"""
        want = {f"R-{1000 + i}": str(2000 + i) for i in range(6)}
        out = "\n".join(f"R-{1000 + i}={2000 + i}" for i in range(3))
        miss = []; run.canary_score(out, want, miss)
        om = run.canary_omitted(out, want, miss)
        n = run.canary_note(3, want, miss, [400, 500, 600], True, "", None, om)
        self.assertIn("LOST from prompt tokens 400 on (records 4-6", n)
        self.assertNotIn("recall skip", n)
        gap = "\n".join(f"R-{1000 + i}={2000 + i}" for i in (0, 1, 3, 4, 5))   # record 3 skipped, later ones named: a skip
        miss2 = []; run.canary_score(gap, want, miss2)
        n2 = run.canary_note(5, want, miss2, [300], True, "", None, run.canary_omitted(gap, want, miss2))
        self.assertIn("recall skip", n2)

    def test_garbage_at_limit_is_not_cut(self):
        """row 43531: 2980 tokens of "record=100", "record=101" ... and no record of the prompt, at the limit: LOST from the start, not CUT"""
        want = {f"R-{1000 + i}": str(2000 + i) for i in range(4)}
        out = "\n".join(f"record={100 + i}" for i in range(50))
        got, miss, cut = run.canary_verdict(out, want, 2980, True)
        self.assertIsNone(cut)
        n = run.canary_note(got, want, miss, [10, 20, 30, 40], True, "", cut, run.canary_omitted(out, want, miss))
        self.assertIn("LOST from prompt tokens 10 on (records 1-4", n)

    def test_stored_w10_answer(self):
        """the stored rows of bug 39 (runs.db outputs, W10 rel_ergo_t14_w10 / pkg_mtp_w10, 2026-12-07 17:25-17:28) judged again: cut, every reached record right"""
        import sqlite3, zlib
        db = "/p/bw/data/runs.db"
        if not os.path.exists(db): self.skipTest("no runs.db")
        rows = sqlite3.connect(db).execute("select rowid, text from outputs where hw='pc3' and test='pf12k' and ts between '2026-12-07 17:25' and '2026-12-07 17:29'").fetchall()
        src = open(run.config.prompt_path("src12k")).read()
        _, want = run.canary_text(src, 12000, 60)
        seen = 0
        for rid, blob in rows:
            try: t = zlib.decompress(blob).decode("utf-8", "replace")
            except Exception: t = blob.decode("utf-8", "replace") if isinstance(blob, bytes) else str(blob)
            if "record R-" not in t: continue
            got, miss, cut = run.canary_verdict(t, want, 1024, True)
            self.assertIsNotNone(cut, rid)
            self.assertLessEqual(len(miss), 2, rid)   # at most the record cut inside its line and one the model skipped (row 23882)
            seen += 1
        if seen == 0: self.skipTest("rows not in this runs.db")

    def test_every_nothink_site_uses_reasoning_off(self):
        """--nothink means reasoning off for every template: no request path sets enable_thinking alone under it (Inkling 2 reads reasoning_effort only)"""
        src = open(RUN_PY).read()
        self.assertEqual(run.reasoning_off(), {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"})
        for i, line in enumerate(src.splitlines()):
            code = line.split("#", 1)[0]
            if "nothink" in code and '"enable_thinking": False' in code and "help=" not in code:
                self.fail(f"run.py:{i + 1}: --nothink sets enable_thinking alone; use reasoning_off(): {line.strip()[:120]}")
        # every other literal is a reviewed site (a new one fails until reviewed: does it mean "reasoning off" for every template? then reasoning_off()):
        # reasoning_off itself; chatv in run_one and cmd_prompt (short chat answers, also sent to other engines); gen_prompt and cmd_ctl (judge and warm-up asks)
        REVIEWED = 5
        n = src.count('"enable_thinking": False')
        self.assertLessEqual(n, REVIEWED, f"{n} enable_thinking literals in run.py, {REVIEWED} reviewed: route the new one through reasoning_off()")


if __name__ == "__main__":
    unittest.main()
