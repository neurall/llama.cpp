"""The rows nobody may pass over (2026-11-30: 11 rows with no answer stayed ok, the quality judge had written no verdict, and the answers went unread).
flags() says why a row needs a look; report() prints every row of a list with the end of its answer; a flagged row stays open until `run.py check --ack ID --cause ..`
records why, and `run.py publish --name` refuses while a row of the day is open."""
import runsdb   # runs.db as a chain of files under 100 MB (runsdb.py)
import os, re, sqlite3, time

LOOP_UNIQ4 = 0.7   # below it an answer repeats itself (this day's good rows: 0.8-1.0, its loops: 0.58-0.67)


def num(v):
    try: return float(v)
    except (TypeError, ValueError): return None


def short_note(n_gen, asked):
    """the note of an answer that ended before the asked length, '' when it did not"""
    n = num(n_gen)
    return f"short: {n:.0f} of {asked} tokens" if asked > 1 and n is not None and 1 < n < asked else ""


def flags(r):
    """why this row (a dict of runs.db columns) needs a look; [] when nothing does"""
    f = []
    note = str(r.get("note") or "")
    if str(r.get("ok")) not in ("1", "True"): f.append("FAILED " + note[:90])
    if "short: " in note: f.append(note[note.index("short: "):].split(" |")[0])
    u = num(r.get("uniq4"))
    if u is not None and u < LOOP_UNIQ4: f.append(f"repeats itself (uniq4 {u:.2f})")
    n, c = num(r.get("n_gen")), num(r.get("out_chars"))
    if n is not None and n > 1 and c == 0: f.append("no answer text stored")
    m = re.search(r"canary (\d+)/(\d+)", note)
    if m and m.group(1) == m.group(2) and "CUT" not in note:   # a canary answer that named every record ended where its task ended: short by design, not cut
        f = [x for x in f if not x.startswith("short: ")]
    if "boxed: " in note:   # a stock cell measured by the clock (PERF_BOX, the default for stock): cut short and without text by design
        f = [x for x in f if not x.startswith(("short: ", "no answer text"))]
    if str(r.get("judge") or "").startswith("nonsense"):
        f.append("judge: " + str(r["judge"])[:60])
    return f


def answer_end(outdir, rid, width=150):
    for name in (f"{rid}.txt", f"{rid}s.txt"):
        p = os.path.join(outdir, name)
        if os.path.exists(p):
            return " ".join(open(p, errors="replace").read().split())[-width:]
    return ""


def _open(db):
    con = runsdb.connect(db, timeout=30)
    con.execute("create table if not exists review(run_id integer primary key, cause text, ts text)")
    con.row_factory = sqlite3.Row
    return con


def open_rows(db, since, cells=None):
    """[(row dict with id, flags, cause)] of the rows since `since`; cells: only the rows of these list cell names"""
    con = _open(db)
    q = ("select r.rowid as id, r.ts, r.build, r.campaign, r.ok, r.note, r.uniq4, r.n_gen, r.out_chars, r.tps, r.pp, r.judge, v.cause "
         "from runs r left join review v on v.run_id = r.rowid where r.ts >= ? order by r.rowid")
    out = []
    for r in con.execute(q, (since,)):
        d = dict(r)
        if cells is not None and not any(f"-{c}-" in f"{d['campaign']}-" for c in cells): continue
        out.append((d, flags(d), d["cause"]))
    con.close()
    return out


def report(db, outdir, since, cells):
    """the lines of a finished list's CHECK block and the number of rows still open"""
    lines, n = ["CHECK: read every answer end below; a flagged row needs `run.py check --ack ID --cause \"...\"`"], 0
    for d, f, cause in open_rows(db, since, cells):
        n += bool(f) and not cause
        lines.append(f"  {d['id']} {d['campaign']}" + ("  !! " + "; ".join(f) if f else "  ok") + (f"  [acked: {cause}]" if f and cause else "")
                     + f"  judge: {str(d.get('judge') or 'not read yet')[:60]}")
        end = answer_end(outdir, d["id"])
        if end: lines.append(f"      ...{end}")
    lines.append(f"CHECK: {n} rows open")
    return lines, n


def unread(db, since):
    """ids of the rows since `since` with an answer the judge has not read"""
    con = _open(db)
    ids = [r[0] for r in con.execute("select rowid from runs where ts >= ? and cast(out_chars as int) >= 16 and (judge is null or judge like 'none%') order by rowid", (since,))]
    con.close()
    return ids


def ack(db, ids, cause):
    con = _open(db)
    for i in ids:
        con.execute("insert or replace into review values (?,?,?)", (int(i), cause, time.strftime("%F %T")))
    con.commit(); con.close()


def pending(db, since):
    return [(d, f) for d, f, cause in open_rows(db, since) if f and not cause]


def cap_row(pl, day):
    """a row measured below the day power limits (its `pl`, e.g. '100+100' or '200/100', against day = POWER_DAY): its speeds are night-cap speeds,
    no best to store (onepass --write wrote qwen36's 48g bestpp from a 100 W row: 9018 -> 1634 prompt t/s, 2026-12-02). Unknown power: not a cap row."""
    try:
        w = [int(x) for x in str(pl or "").replace("/", "+").split("+") if x.strip()]
    except ValueError:
        return False
    return bool(w) and min(w) < min(day)


def box_ok(note, tps):
    """a row measured by the clock (note "boxed: ...": PERF_BOX / PERF_SETTLE, cut by design, no answer text) is a good row when its decode rate was measured: its prompt rate may be
    missing (the prompt did not settle in its budget) and its answer is short or empty. Until 2026-12-02 ok needed a prompt rate and an answer: every boxed stock row of gainers2 was
    stored failed (ok=0) with a real decode rate, and stock_row (ok=1 only) never saw it."""
    t = num(tps)
    if "boxed: cut: " in str(note or ""): return "boxed: cut: decided at" in str(note)   # PERF_CUT: ok only when the decision line showed (none = an engine bug, user 2026-12-04)
    # no decoded token counted in the box ("t 0 tok"): its rate is no measurement (stock-b12921 Inkling 82.8 o/s and Qwen3.6 162 o/s stored ok=1, 2026-12-02)
    if re.search(r"(?:^|[;:]\s*)t 0 tok\b", str(note or "")): return False
    return "boxed: " in str(note or "") and t is not None and t > 0


BOXED_SQL = "coalesce(note,'') like '%boxed: %'"   # a row measured by the clock, behind any "short: ..." / "no answer: ..." prefix of its note (box_ok)


def prompt_len_ok(want, got):
    """a best-prompt cell must feed its stored length (PERF_PTOK): within a few tokens, the chat template's own (ERNIE 5.5 counted 12588 for 12587, 2026-12-02: the cell stopped, no row);
    a pass more (512 tokens) or a prompt answered from the cache (counted 0) is another prompt"""
    w, g = num(want), num(got)
    return w is not None and g is not None and w > 0 and abs(g - w) <= max(4, w // 4000)


def prompt_feed_fault(want, got, rate, clocked, cut):
    """the fault of a best-prompt cell's prompt (PERF_PTOK = want), None when it is fine. clocked: a two-phase or settle request (PERF_TWO / PERF_SETTLE); cut: the
    settle disconnected the prompt once its rate settled, so got is the part seen so far. A clocked request that measured no prompt (0 tokens or no rate: the server
    stopped answering, K3.1 2026-12-02 'counted 0') is "no prompt rate", no row; a cut one is a feed error only past the asked length (shortcut: a short feed is not
    caught on a cut row, /slots counts only the tokens batched so far; upgrade when the server reports the task's whole length); else the whole length (prompt_len_ok)"""
    g, r = num(got), num(rate)
    if clocked and (not g or g <= 0 or not r or r <= 0):
        return "no prompt rate"
    if cut:
        w = num(want)
        return None if w and g <= w + max(4, w // 4000) else "feed"
    return None if prompt_len_ok(want, got) else "feed"


def stock_full_ctx(prompt_tokens, answer_tokens):
    """-c of a whole stock request: prompt + answer + 256 (the chat template's tokens) rounded up to 1024 (stock's --fit cut big models to 4096 and refused a 13k prompt); None when the prompt length is unknown"""
    p, a = num(prompt_tokens), num(answer_tokens) or 0
    # the prompt size is nominal (prompts.ini "12k"): tokenizers differ, Qwen4 makes 13757 tokens of the 12k code review (stock refused it at -c 13312, 2026-12-06), so 25% room
    return -(-int(p * 1.25 + a + 256) // 1024) * 1024 if p and p > 0 else None


def cut_suffix(note):
    """the suffix a table puts on a cell name whose numbers come from a cut run (user 2026-12-02), from the row's stored note: "-stl" a settle run whose prompt was
    disconnected once its rate settled ("settle: pp N tok settled"); "-cut" any other cut (stock time box, two-phase or timed answer, a settle answer stopped when
    settled or at its budget); "" a run that ran whole (a settle whose prompt and answer both ran whole too)"""
    n = str(note or "")
    if "slotrun=" in n: return "-slots"   # run --slots (user 2026-12-03): cells side by side on a shared card and RAM, never mixed with solo rows unless asked
    if re.search(r"bp2=b\d+-o\d+", n): return "-cut"   # -scl: a clipped request (stock_scaled_request), shorter prompt and answer than the cell's
    if "boxed: " not in n: return ""
    if "settle: pp " in n:
        if re.search(r"settle: pp \d+ tok settled", n): return "-stl"
        return "-cut" if re.search(r"\((settled [\d.]+/s|out budget)", n) else ""
    return "-cut"


def cut_suffix_of(notes):
    """one suffix for a table line that shows several rows (ours and stock): -slots before -stl before -cut before none"""
    s = {cut_suffix(n) for n in notes}
    return "-slots" if "-slots" in s else "-stl" if "-stl" in s else "-cut" if "-cut" in s else ""


CUT_SFX_SQL = ("(case when coalesce(note,'') like '%slotrun=%' then '-slots' when coalesce(note,'') glob '*bp2=b[0-9]*-o[0-9]*' then '-cut' when coalesce(note,'') not like '%boxed: %' then '' "
               "when note like '%settle: pp %' then (case when note glob '*settle: pp [0-9]* tok settled*' then '-stl' "
               "when note like '%(settled %' or note like '%(out budget%' then '-cut' else '' end) else '-cut' end)")   # cut_suffix in SQL


def cut_show(spec):
    """the cut suffixes a table or a lookup takes rows of (user 2026-12-02: "cut or stl switch and optional on demand not default, so we dont have chaos comparing
    apples to apples"): spec = PERF_SHOW_CUT ("", "cut", "stl", "cut,stl"); whole rows always"""
    w = {x.strip() for x in str(spec or "").split(",")}
    return {""} | {"-" + x for x in ("cut", "stl", "slots") if x in w}


def cut_sql(spec):
    """the SQL condition (with its leading " and ") that keeps only the rows cut_show(spec) takes; "" when every row is taken"""
    sh = cut_show(spec)
    return "" if sh >= {"", "-cut", "-stl", "-slots"} else " and " + CUT_SFX_SQL + " in (" + ",".join("'%s'" % x for x in sorted(sh)) + ")"


# bug-log 20 (class silent-fallback): a row whose args ask for a draft while the server says it serves without one is a no-draft row stored as a draft
# row (HY4: "the MTP block is not supported yet", 0.79x "draft" against no draft). Any engine fallback that drops what the row asked for belongs here.
DRAFT_MISSING = ("serving without the MTP draft", "failed to create MTP context", "failed to load draft model", "serving without the draft",
                 "speculative decoding would be slower here, not loading it")
def draft_asked(args):
    a = " " + (args or "") + " "
    # --moe spec-auto=1 asks the server to pick a draft itself (specauto_w10 cells: rows 43389/43390 were failed as unasked)
    return " -md " in a or " --model-draft " in a or "--spec-type draft" in a or re.search(r"--moe\s+\S*\bspec-auto=1\b", a) is not None
def draft_unasked(args, log_text):
    """the server's own draft pick on a row that asked for none (bug-log 31: spec-auto loaded a 1.8 GiB MTP head on a W10 no-draft row), or ''"""
    if draft_asked(args) or not log_text:
        return ""
    i = log_text.find("DECISION spec_auto: ")
    if i < 0 or log_text.startswith("none ", i + len("DECISION spec_auto: ")):
        return ""
    return log_text[i:log_text.find("\n", i) if log_text.find("\n", i) >= 0 else None][:200]


def refused_pass_ran(log_text):
    """a pass size the KV slot refused that a layer-major call ran all the same (bug-log 29, class two-fits: the chunk came from another fit than the
    slot's; NaN or an illegal address followed in 2 of 3 such runs), or '' """
    import re
    for m in re.finditer(r"kv-tail \S+: a (\d+)-token pass ending at \d+ cells is refused", log_text or ""):
        j = log_text.rfind("chunks of at most ", 0, m.start())
        k = log_text.find("decode: layer-major: ", m.end())
        nxt = log_text.find("is refused", m.end())
        if j >= 0 and k >= 0 and (nxt < 0 or k < nxt) and log_text[j + 18:j + 18 + len(m.group(1))] == m.group(1):
            return log_text[log_text.rfind("\n", 0, m.start()) + 1:m.end()][-150:]
    return ""


SPLIT_OFF = "dense split needs two GPUs"

def split_missing(args, log_text):
    """the log line that says a split the row forced (--moe dense-split=1) was turned off at load, or '' (2026-12-16: a probe left CUDA0 out, so every
    forced GLM split cell ran one card and its off/auto A/B compared one card with one card)"""
    if not re.search(r"dense-split=1\b", args or "") or not log_text:
        return ""
    i = log_text.find(SPLIT_OFF)
    if i < 0:
        return ""
    j = log_text.rfind("\n", 0, i) + 1
    k = log_text.find("\n", i)
    return log_text[j:k if k >= 0 else None][:200]

def draft_missing(args, log_text):
    """the log line that says the draft the row asked for is not running, or '' (a row without draft args: '')"""
    if not draft_asked(args) or not log_text:
        return ""
    for k in DRAFT_MISSING:
        i = log_text.find(k)
        if i >= 0:
            j = log_text.rfind("\n", 0, i) + 1
            return log_text[j:log_text.find("\n", i) if log_text.find("\n", i) >= 0 else None][:200]
    return ""


def repeat_parts_early(first, out, vary=False):
    """character where a repeat of the cell's first answer parts from it when that is in the first 2% (a prompt computed differently: bug-log 29, Ergo
    layer-major request 2 parting at char 8-12 of ~1000), else -1. Late parting is the expert cache's normal numeric drift. --vary (another prompt each run): -1"""
    if vary or not first or not out or first == out:
        return -1
    k = next((i for i, (x, y) in enumerate(zip(first, out)) if x != y), min(len(first), len(out)))
    # first 24 characters (about 5 tokens) only (user 2026-12-09 "less paranoid"): a damaged prompt parts at 8-12 (Ergo, bug-log 29); a near tie in the
    # first sentence parts at the same place every run, 34-80 of ~3500 (DeepSeek 54, Qwen4 34-68, K31 80), with a coherent answer: not a failure
    return k if k < REPEAT_EARLY_CHARS and k * 50 < len(first) else -1


REPEAT_EARLY_CHARS = 24
