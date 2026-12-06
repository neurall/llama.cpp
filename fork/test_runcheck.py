import os, sqlite3, tempfile
import runcheck as rc

assert rc.flags({"ok": "1", "uniq4": "0.9", "n_gen": 1024, "out_chars": 4000}) == []
assert rc.flags({"ok": "0", "note": "boom"})[0].startswith("FAILED boom")
assert rc.flags({"ok": 1, "uniq4": "0.58"}) == ["repeats itself (uniq4 0.58)"]
assert rc.flags({"ok": 1, "note": "short: 51 of 1024 tokens | x"}) == ["short: 51 of 1024 tokens"]
assert rc.flags({"ok": 1, "n_gen": 64.0, "out_chars": "0"}) == ["no answer text stored"]
assert rc.flags({"ok": 1, "n_gen": None, "out_chars": "0"}) == []   # perplexity rows have no answer
assert rc.short_note(51, 1024) == "short: 51 of 1024 tokens" and rc.short_note(1024, 1024) == "" and rc.short_note(1, 1024) == "" and rc.short_note(None, 5) == ""
d = tempfile.mkdtemp(); db = os.path.join(d, "r.db"); c = sqlite3.connect(db)
c.execute("create table runs(ts text, build text, campaign text, ok text, note text, uniq4 text, n_gen real, out_chars text, tps real, pp real, judge text)")
c.execute("insert into runs values ('2026-01-02 10:00:00','b','b-cell-pf1k','1','',  '0.9', 64, '200', 1, 1, null)")
c.execute("insert into runs values ('2026-01-02 10:01:00','b','b-cell-pf1k','0','died',null, null,'0', null, null, null)")
c.execute("insert into runs values ('2026-01-02 10:02:00','b','b-other-pf1k','0','x',  null, null,'0', null, null, null)")
c.commit(); c.close()
open(os.path.join(d, "1.txt"), "w").write("the answer ends here")
lines, n = rc.report(db, d, "2026-01-02 00:00:00", ["cell"])
assert n == 1 and any("ends here" in l for l in lines) and not any("other" in l for l in lines), lines
assert len(rc.pending(db, "2026-01-02 00:00:00")) == 2
rc.ack(db, [2, 3], "known")
assert rc.pending(db, "2026-01-02 00:00:00") == [] and rc.report(db, d, "2026-01-02", ["cell"])[1] == 0
assert rc.unread(db, "2026-01-02") == [1]
assert any(f.startswith("judge:") for f in rc.flags({"ok": "1", "judge": "nonsense 1: loop", "n_gen": 2, "out_chars": "20", "uniq4": 1}))
assert not any(f.startswith("judge:") for f in rc.flags({"ok": "1", "judge": "good 4: fine", "n_gen": 2, "out_chars": "20", "uniq4": 1}))
assert rc.flags({"ok": "1", "note": "boxed: pp 19 tok whole | short: 972 of 1024 tokens", "n_gen": 972, "out_chars": "0"}) == []
assert rc.flags({"ok": "0", "note": "boxed: pp 19 tok", "n_gen": 0, "out_chars": "0"})
assert rc.cap_row("100+100", (280, 280)) and rc.cap_row("200+100", (280, 280)) and rc.cap_row("200/100", (280, 280))
assert not rc.cap_row("280+280", (280, 280)) and not rc.cap_row(None, (280, 280)) and not rc.cap_row("", (280, 280)) and not rc.cap_row("x", (280, 280))
# a boxed row (measured by the clock, cut by design) is a good row when its decode rate was measured, with or without a prompt rate or answer text
assert rc.box_ok("boxed: pp 0 tok, 8.4 s from the first token; t 0 tok bp2=b14k1k-qwen36 prompt_n=0", 162.1)
assert rc.box_ok("short: 705 of 1024 tokens | boxed: pp 0 tok, 8.5 s", "31.0")
assert not rc.box_ok("boxed: pp 0 tok", 0.0) and not rc.box_ok("boxed: pp 0 tok", None)
assert not rc.box_ok("short: 705 of 1024 tokens", 31.0) and not rc.box_ok("", 31.0) and not rc.box_ok(None, 31.0)
# the SQL for a boxed note matches it behind a "short: ..." or "no answer: ..." prefix too (stock_row took only a prefix: recovered rows were skipped, 2026-12-02)
_c = sqlite3.connect(":memory:"); _c.execute("create table runs(note text)")
for _n in ("boxed: pp 0 tok", "short: 705 of 1024 tokens | boxed: pp 0 tok", "no answer: 0 of 1024 tokens | boxed: pp 0 tok", "short: 705 of 1024 tokens", "bp2=b12k1k-mimo prompt_n=1", None):
    _c.execute("insert into runs values (?)", (_n,))
assert [r[0] for r in _c.execute("select note from runs where " + rc.BOXED_SQL)] == ["boxed: pp 0 tok", "short: 705 of 1024 tokens | boxed: pp 0 tok", "no answer: 0 of 1024 tokens | boxed: pp 0 tok"]
# a best-prompt cell feeds its stored length within a few tokens (the chat template's own tokens: ERNIE counted 12588 for 12587); a pass more or a cached prompt (0) is still refused
assert rc.prompt_len_ok(12587, 12588) and rc.prompt_len_ok(12587, 12587) and rc.prompt_len_ok(12587, 12590)
assert not rc.prompt_len_ok(12587, 12600) and not rc.prompt_len_ok(12562, 0) and not rc.prompt_len_ok(12562, 13074) and not rc.prompt_len_ok(12562, None)
# a settle row cut once its prompt rate settled counts only the part seen (8448 of 12562): no feed error; a clocked request with no prompt measured is "no prompt rate"
# (K3.1 2026-12-02: the server stopped answering, settle returned 0 tokens and the guard called it a feed error); a cut past the asked length and a plain mismatch stay feed errors
assert not rc.prompt_len_ok(12562, 8448) and rc.prompt_feed_fault(12562, 8448, 21.5, True, True) is None
assert rc.prompt_feed_fault(12562, 0, 0.0, True, False) == "no prompt rate" and rc.prompt_feed_fault(12562, 0, 0.0, True, True) == "no prompt rate"
assert rc.prompt_feed_fault(12562, 8448, 0.0, True, True) == "no prompt rate" and rc.prompt_feed_fault(12562, 13074, 21.5, True, True) == "feed"
assert rc.prompt_feed_fault(12562, 12563, 21.5, True, False) is None and rc.prompt_feed_fault(12562, 8448, 21.5, True, False) == "feed"
assert rc.prompt_feed_fault(12562, 12562, 300.0, False, False) is None and rc.prompt_feed_fault(12562, 0, 0.0, False, False) == "feed" and rc.prompt_feed_fault(12587, 12600, 9.0, False, False) == "feed"
# a whole stock cell gets -c for its prompt + answer
assert rc.stock_full_ctx(12562, 1024) == 17408 and rc.stock_full_ctx(1024, 1024) == 3072 and rc.stock_full_ctx(12000, 1024) == 16384 and rc.stock_full_ctx(None, 1024) is None and rc.stock_full_ctx(0, 1024) is None
# the table suffix of a cut run, from the stored note: settle cut once settled -stl, other cuts -cut, a whole run none
assert rc.cut_suffix("boxed: settle: pp 8448 tok settled; answer 64 out (settled 2.20/s after 64 tok, rate for 1024 incl. the start) prompt_n=8448") == "-stl"
assert rc.cut_suffix("boxed: settle: pp 12562 tok whole; answer 1024 out prompt_n=12562") == ""
assert rc.cut_suffix("boxed: settle: pp 12562 tok whole; answer 300 out (out budget 60 s, average 5.00/s over 300 tok, rate for 1024 incl. the start)") == "-cut"
assert rc.cut_suffix("short: 705 of 1024 tokens | boxed: pp 0 tok, 8.5 s from the first token; t 40 tok, 9.0 s") == "-cut"
assert rc.cut_suffix("boxed: two-phase: pp 12562 tok whole; t 30 tok, 60 s from a short prompt") == "-cut"
assert rc.cut_suffix("bp2=b14k1k prompt_n=12562 prompt_s=40.1") == "" and rc.cut_suffix(None) == ""
assert rc.cut_suffix_of(["prompt_n=1", "boxed: pp 3 tok, 1.0 s"]) == "-cut" and rc.cut_suffix_of([None, "boxed: settle: pp 9 tok settled; answer 1 out"]) == "-stl" and rc.cut_suffix_of([None, ""]) == ""
assert rc.cut_suffix("bp2=b1168-o357 prompt_n=1168 prompt_s=800.7") == "-cut" and rc.cut_suffix("bp2=b13k1k-k31 prompt_n=12562 prompt_s=146.1") == ""   # clipped (-scl) is cut, a named best prompt is not
# by default tables and lookups take whole rows only; -cut / -stl add those rows; the SQL picks what cut_suffix says
_notes = ["bp2=b13k1k-k31 prompt_n=12562", "prefill decision: staging_slots=6 mode=one-card", "bp2=b1168-o357 prompt_n=1168", "boxed: pp 1872 tok, 27.8 s from the first token; t 0 tok",
          "boxed: settle: pp 8448 tok settled; answer 64 out (settled 2.20/s after 64 tok)", "boxed: settle: pp 12562 tok whole; answer 1024 out",
          "boxed: settle: pp 12562 tok whole; answer 300 out (out budget 60 s, average 5.00/s over 300 tok)", "boxed: two-phase: pp 12562 tok whole; t 30 tok", None,
          "prompt_n=8000 prompt_s=40.1 slotrun=0.1/6", "boxed: settle: pp 8448 tok settled; answer 64 out slotrun=1.0/6"]
_c = sqlite3.connect(":memory:"); _c.execute("create table runs(note text)")
for _n in _notes: _c.execute("insert into runs values (?)", (_n,))
for _spec in ("", "cut", "stl", "cut,stl", "slots", "cut,stl,slots"):
    _got = [r[0] for r in _c.execute("select note from runs where 1" + rc.cut_sql(_spec))]
    assert _got == [n for n in _notes if rc.cut_suffix(n) in rc.cut_show(_spec)], (_spec, _got)
assert rc.cut_sql("") != "" and rc.cut_sql("cut,stl") != "" and rc.cut_sql("cut,stl,slots") == "" and rc.cut_suffix("prompt_n=1 slotrun=0.0/6") == "-slots" and rc.cut_show("") == {""} and rc.cut_show("stl") == {"", "-stl"}
print("runcheck: all passed")
