#!/usr/bin/env python3
"""hotglobal.py: one hot-expert map per (model, prompt), shared by every build's dev runs (user 2026-11-18: "to compare apples to apples and spot reg
instead of hot moe drift ... one global hotmoe file loaded and updated per prompt", "option to stop one run each per prompt model when hot moes stop
changing and settle", "this will finally give us if its reg or moe drift").

The engine preloads its expert cache at server start from the lifetime use counts of the model's section in the state file (hot.<layer> = uses per expert).
Those counts differ by build and by run: a clean-state cell starts from none, every other run from whatever the runs before it left. So two builds on the same
prompt start with different experts cached, and a speed difference can be the map, not the code.

run.py -gh (RUN_GLOBAL_HOT=1): before a server starts, the map of its (model, test) is written into the state file that start reads; after each run the
counts the server stored are read back, and while the map is not settled it is replaced by them. Settled = the hottest experts of the map before the run (two cuts:
10% and 35% of a layer) cover the new counts within SETTLE (0.5%) of what the new map's own hottest cover, twice in a row; a settled map is frozen: every later run of that prompt and model, on any
build, starts from the same counts. --hot-settle repeats a cell until its map is settled. Nothing here needs engine support: the hot.<layer> lines are the
state file's own, old builds and releases read them too.

Files: <RUN_HOT_DIR or /p/bw/data/hot-global>/<model file>/<test>.ini, line 1 "# meta <json>" (runs, changes, settled, the state section's name), then
the hot.<layer> lines. Delete a file to learn its map again.  Self-check: python3 fork/hotglobal.py --selftest"""
import os, re, json, time, math

DIR = os.environ.get("RUN_HOT_DIR", "/p/bw/data/hot-global")
SETTLE = float(os.environ.get("RUN_HOT_SETTLE_AT", "0.005"))   # share of the uses the last map's hottest experts may miss against the new map's own
CUTS = (0.10, 0.35)

def _base(model):
    return re.split(r"[\\/]", model)[-1]   # W10 cells pass N:\m\x.gguf, which Linux os.path.basename leaves whole

def path(model, test):
    return os.path.join(DIR, _base(model), re.sub(r"[^A-Za-z0-9._-]", "_", test) + ".ini")

def _sections(lines):
    """[(name, first line of its body, line after its body)]"""
    heads = [(i, l.strip()[1:-1]) for i, l in enumerate(lines) if l.startswith("[") and l.strip().endswith("]")]
    return [(n, i + 1, heads[k + 1][0] if k + 1 < len(heads) else len(lines)) for k, (i, n) in enumerate(heads)]

def _find(lines, model, name=None):
    base = _base(model)
    secs = _sections(lines)
    for s in secs:
        if name and s[0] == name: return s
    for s in secs:
        if s[0].startswith(base + " "): return s   # "<model file> <bytes>": not "GLM-5.3-Flash 117..." for "GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf"
    return None

def read_state(state_file, model, name=None):
    """(section name, {layer: [uses]}) of the model in a state file; (None, {}) when it has none"""
    if not state_file or not os.path.exists(state_file): return None, {}
    lines = open(state_file, errors="replace").read().split("\n")
    s = _find(lines, model, name)
    if not s: return None, {}
    hot = {}
    for l in lines[s[1]:s[2]]:
        m = re.match(r"hot\.(\d+)\s*=\s*(.*)$", l)
        if m: hot[int(m.group(1))] = [int(x) for x in m.group(2).split()]
    return s[0], hot

SIDE = re.compile(r"((?:[dp]hot|dhead)\.\d+|sparse\.overlap)\s*=\s*(.*)$")   # the engine's decode-only and prompt-only counts (dhot./phot., 2026-12-03) and the sparse gate's measured list overlap (sparse.overlap, 2026-12-12): carried beside the map, never part of its settling

def read_side(state_file, model, name=None):
    """{"dhot.<layer>": "uses ...", "phot.<layer>": ...} of the model's section; {} when none"""
    if not state_file or not os.path.exists(state_file): return {}
    lines = open(state_file, errors="replace").read().split("\n")
    s = _find(lines, model, name)
    return {m.group(1): m.group(2).strip() for l in (lines[s[1]:s[2]] if s else []) for m in [SIDE.match(l)] if m}

def write_state(state_file, name, hot, side=None):
    """the section's hot.<layer> lines replaced by `hot` (the section appended when the file has none), and its dhot./phot. lines by `side` when given;
    written beside the file and renamed over it"""
    lines = open(state_file, errors="replace").read().split("\n") if os.path.exists(state_file) else []
    new = [f"hot.{l} = " + " ".join(map(str, hot[l])) for l in sorted(hot)] + [f"{k} = {v}" for k, v in sorted((side or {}).items())]
    s = next((x for x in _sections(lines) if x[0] == name), None)
    if s:
        body = [l for l in lines[s[1]:s[2]] if not re.match(r"hot\.\d+\s*=", l) and not (side is not None and SIDE.match(l))]
        while body and body[-1] == "": body.pop()
        lines = lines[:s[1]] + body + new + [""] + lines[s[2]:]
    else:
        while lines and lines[-1] == "": lines.pop()
        lines += ([""] if lines else []) + [f"[{name}]"] + new + [""]
    os.makedirs(os.path.dirname(state_file) or ".", exist_ok=True)
    tmp = state_file + ".hotglobal.tmp"
    open(tmp, "w").write("\n".join(lines))
    os.replace(tmp, state_file)

def load(model, test):
    p = path(model, test)
    if not os.path.exists(p): return None
    meta, hot, side = {}, {}, {}
    for l in open(p):
        if l.startswith("# meta "): meta = json.loads(l[7:])
        m = re.match(r"hot\.(\d+)\s*=\s*(.*)$", l)
        if m: hot[int(m.group(1))] = [int(x) for x in m.group(2).split()]
        m = SIDE.match(l)
        if m: side[m.group(1)] = m.group(2).strip()
    return {"meta": meta, "hot": hot, "side": side} if hot else None

def save(model, test, meta, hot, side=None):
    p = path(model, test); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p + ".tmp", "w").write("# meta " + json.dumps(meta) + "\n" + "\n".join([f"hot.{l} = " + " ".join(map(str, hot[l])) for l in sorted(hot)] + [f"{k} = {v}" for k, v in sorted((side or {}).items())]) + "\n")
    os.replace(p + ".tmp", p)

def change(a, b):
    """what starting from map a instead of map b costs: over the layers the mean share of b's uses that b's own hottest experts cover and a's hottest do not,
    the larger of the cuts. Experts of about equal use trading places at the cut cost nothing, as in the cache; a layer a does not know costs everything"""
    worst = 0.0
    for cut in CUTS:
        tot, n = 0.0, 0
        for l, cb in b.items():
            ca = a.get(l); n += 1
            if not ca or len(ca) != len(cb) or sum(cb) == 0: tot += 1.0 if sum(cb) else 0.0; continue
            k = max(1, math.ceil(cut * len(cb)))
            top = lambda c: sorted(range(len(c)), key=lambda e: (-c[e], e))[:k]
            own, old = sum(cb[e] for e in top(cb)), sum(cb[e] for e in top(ca))
            tot += (own - old) / own if own else 0.0
        worst = max(worst, tot / max(1, n))
    return worst

def is_settled(model, test):
    g = load(model, test)
    return bool(g and g["meta"].get("settled"))

def note(model, test):
    """what a row records of the map its server started from"""
    g = load(model, test)
    if not g: return "none"
    ch = g["meta"].get("changes") or []
    return f"{os.path.basename(path(model, test))} runs={g['meta'].get('runs', 0)} {'settled' if g['meta'].get('settled') else 'learning'}" + (f" last={100 * ch[-1]:.1f}%" if ch else "")

def before_start(state_file, model, test):
    """puts the (model, test) map into the state file the server is about to read; the line for the run log"""
    g = load(model, test)
    if not g: return f"hot map {test}: none yet, this start reads the state's own counts; its run starts the map"
    name = g["meta"].get("section") or read_state(state_file, model)[0]
    if not name: return f"hot map {test}: no section name known for {_base(model)}: not written"
    write_state(state_file, name, g["hot"], g.get("side") or None)   # no side lines in the map: the state's own stay
    return f"hot map {test}: {len(g['hot'])} layers written into {state_file}{' with decode/prompt-only lines' if g.get('side') else ''} ({note(model, test)})"

def after_run(state_file, model, test):
    """reads the counts the server stored and, while the map is not settled, replaces the map by them; the line for the run log"""
    g = load(model, test)
    side = read_side(state_file, model, g["meta"].get("section") if g else None)
    if g and g["meta"].get("settled"):   # the map stays frozen; the decode-only and prompt-only counts learn on (they never settle a map)
        if side and side != g.get("side"): save(model, test, g["meta"], g["hot"], side)
        return f"hot map {test}: settled after {g['meta'].get('runs', 0)} runs, frozen" + (f"; {len(side)} decode/prompt-only lines updated" if side else "")
    name, hot = read_state(state_file, model, g["meta"].get("section") if g else None)
    if not hot: return f"hot map {test}: the state file holds no counts for {_base(model)} yet"
    meta = dict(g["meta"]) if g else {"runs": 0, "changes": []}
    ch = change(g["hot"], hot) if g else 1.0
    meta["runs"] = meta.get("runs", 0) + 1
    meta["changes"] = (meta.get("changes") or [])[-15:] + [round(ch, 4)]
    meta["section"] = name
    meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["settled"] = len(meta["changes"]) >= 3 and all(c < SETTLE for c in meta["changes"][-2:])
    save(model, test, meta, hot, side or (g or {}).get("side"))
    hist = " ".join(f"{100 * c:.2f}%" for c in meta["changes"][-4:])
    return f"hot map {test}: run {meta['runs']}, the map before it misses {100 * ch:.2f}% of the uses its update covers (last: {hist}){': settled, frozen from now' if meta['settled'] else ''}"

def ship(dest, state=None, known=None):
    """the release's hot maps (user 2026-11-28: they ship in the archives and the engine reads <exe dir>/hotmaps/<state section>.ini, src/llama-moecache-fork.cpp
    shipped_hot_path): per model the settled maps of every test summed per layer (a general-use start, no single prompt's), in the engine's file name (the state
    section, characters other than letters, digits, '-', '.', '_' as '_'). Maps of different layer counts or expert counts are not mixed. Returns the files written."""
    out = []
    os.makedirs(dest, exist_ok=True)
    for mdir in sorted(os.listdir(DIR)) if os.path.isdir(DIR) else []:
        full = os.path.join(DIR, mdir)
        if not os.path.isdir(full): continue
        sec, tot, ovs = None, {}, []
        for f in sorted(os.listdir(full)):
            if not f.endswith(".ini"): continue
            meta, hot = {}, {}
            for l in open(os.path.join(full, f)):
                if l.startswith("# meta "): meta = json.loads(l[7:])
                mm = re.match(r"hot\.(\d+)\s*=\s*(.*)$", l)
                if mm: hot[int(mm.group(1))] = [int(x) for x in mm.group(2).split()]
                mo = re.match(r"sparse\.overlap\s*=\s*([0-9.]+)", l)
                if mo: ovs.append(float(mo.group(1)))   # the sparse gate's measured overlap of each prompt's map: the release starts from their mean
            if not hot or not meta.get("settled") or not meta.get("section"): continue
            if sec is None: sec = meta["section"]
            if meta["section"] != sec: continue
            if tot and (set(tot) != set(hot) or any(len(tot[k]) != len(hot[k]) for k in hot)): continue
            for k, v in hot.items():
                tot[k] = [a + b for a, b in zip(tot[k], v)] if k in tot else list(v)
        if not tot: continue
        name = re.sub(r"[^A-Za-z0-9._-]", "_", sec) + ".ini"
        with open(os.path.join(dest, name), "w") as fo:
            fo.write(f"# shipped hot map of {mdir}: settled maps summed\n" + "\n".join(f"hot.{l} = " + " ".join(map(str, tot[l])) for l in sorted(tot)) + "\n"
                     + (f"sparse.overlap = {sum(ovs) / len(ovs):.4f}\n" if ovs else ""))
        out.append(name)
    return out + _ship_lifetime(dest, out, state, known)

def _ship_lifetime(dest, done, state, known):
    """a model of models.ini with no settled map ships its lifetime counts, the model's section of the user's own state file, which every plain run updates
    (user 2026-12-11: Ling had run all day and shipped none)"""
    state = state or os.path.expanduser("~/.cache/llama.cpp/moe-state.ini")
    if known is None:
        ini = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.ini")
        known = {_base(l.split("=", 1)[1].strip()) for l in open(ini) if re.match(r"path\s*=", l)} if os.path.exists(ini) else set()
    if not os.path.exists(state): return []
    lines = open(state, errors="replace").read().split("\n")
    out = []
    for sec, a, b in _sections(lines):
        model = sec.rsplit(" ", 1)[0]
        name = re.sub(r"[^A-Za-z0-9._-]", "_", sec) + ".ini"
        if model not in known or name in done or name in out: continue
        hot = [l for l in lines[a:b] if re.match(r"hot\.\d+\s*=", l)]
        if not hot: continue
        os.makedirs(dest, exist_ok=True)
        with open(os.path.join(dest, name), "w") as fo:
            fo.write(f"# shipped hot map of {model}: lifetime counts (no settled map)\n" + "\n".join(hot) + "\n")
        out.append(name)
    return out

def _selftest_ship():
    import tempfile
    global DIR
    d = tempfile.mkdtemp(); DIR = os.path.join(d, "hot")
    st = os.path.join(d, "state.ini")
    open(st, "w").write("[A.gguf 1]\nhot.1 = 5 6\ndhot.1 = 1 1\n\n[B.gguf 2]\nhot.1 = 7 8\n\n[Old.gguf 3]\nhot.1 = 1 2\n")
    os.makedirs(os.path.join(DIR, "A.gguf"))
    open(os.path.join(DIR, "A.gguf", "t.ini"), "w").write('# meta {"settled": true, "section": "A.gguf 1"}\nhot.1 = 100 200\n')
    got = ship(os.path.join(d, "out"), state=st, known={"A.gguf", "B.gguf"})
    assert got == ["A.gguf_1.ini", "B.gguf_2.ini"], got
    assert "hot.1 = 100 200" in open(os.path.join(d, "out", "A.gguf_1.ini")).read(), "the settled map wins over the lifetime counts"
    assert open(os.path.join(d, "out", "B.gguf_2.ini")).read().endswith("hot.1 = 7 8\n")

def _selftest():
    import tempfile, random
    global DIR
    d = tempfile.mkdtemp(); DIR = os.path.join(d, "hot")
    st = os.path.join(d, "state.ini"); model = "/m/x/Model-A.gguf"; sec = "Model-A.gguf 123"
    open(st, "w").write("[Model-A 99]\nhot.1 = 9 9 9 9\n\n[gpu 0]\nx = 1\n")
    assert read_state(st, model) == (None, {}), "the shorter name's section is another model's"
    assert before_start(st, model, "t1").endswith("starts the map")
    rnd = random.Random(1); base = [[1000 - 10 * e + rnd.randint(0, 5) for e in range(64)] for _ in range(3)]
    def server_run(k):   # what a server leaves: its section with the counts so far plus this run's, other keys kept
        name, hot = read_state(st, model, sec)
        hot = {l + 1: [(hot.get(l + 1) or [0] * 64)[e] + base[l][e] + rnd.randint(0, 40 if k == 0 else 3) for e in range(64)] for l in range(3)}
        write_state(st, sec, hot)
        lines = open(st).read().split("\n"); i = lines.index(f"[{sec}]"); lines.insert(i + 1, f"place.k{k} = 1"); open(st, "w").write("\n".join(lines))
    notes = []
    for k in range(8):
        before_start(st, model, "t1"); server_run(k); notes.append(after_run(st, model, "t1"))
        if is_settled(model, "t1"): break
    assert is_settled(model, "t1") and 3 <= len(notes) <= 6, notes
    frozen = load(model, "t1")["hot"]
    lines = open(st).read().split("\n"); i = lines.index(f"[{sec}]"); lines.insert(i + 1, "dhot.1 = 3 2 1"); open(st, "w").write("\n".join(lines))
    assert "updated" in after_run(st, model, "t1") and load(model, "t1")["side"] == {"dhot.1": "3 2 1"} and load(model, "t1")["hot"] == frozen, "decode-only lines learn on a settled map"
    st3 = os.path.join(d, "clean3.ini"); before_start(st3, model, "t1")
    assert read_side(st3, model) == {"dhot.1": "3 2 1"}, "the decode-only lines reach a clean state"
    server_run(9); assert "frozen" in after_run(st, model, "t1") and load(model, "t1")["hot"] == frozen, "a settled map never changes"
    st2 = os.path.join(d, "clean.ini")   # a clean-state cell: no file yet
    assert "written" in before_start(st2, model, "t1") and read_state(st2, model) == (sec, frozen), "the map reaches an empty state under the section's own name"
    txt = open(st).read()
    assert "[Model-A 99]\nhot.1 = 9 9 9 9" in txt and "[gpu 0]\nx = 1" in txt and "place.k0 = 1" in txt, "other sections and keys stay as they were"
    assert change({1: [5, 4, 3, 2, 1, 0, 0, 0, 0, 0]}, {1: [5, 4, 3, 2, 1, 0, 0, 0, 0, 0]}) == 0.0
    assert change({1: [9, 0, 0, 0, 0, 0, 0, 0, 0, 0]}, {1: [0, 9, 0, 0, 0, 0, 0, 0, 0, 0]}) == 1.0
    assert change({1: [5, 5, 4, 0, 0, 0, 0, 0, 0, 0]}, {1: [5, 4, 5, 0, 0, 0, 0, 0, 0, 0]}) < 0.11, "equal experts trading places at the cut cost next to nothing"
    assert note(model, "t1").startswith("t1.ini runs=") and "settled" in note(model, "t1") and note(model, "none") == "none"
    print("hotglobal: all passed")

if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv: _selftest_ship(); _selftest()
    else:
        for root, _, files in sorted(os.walk(DIR)):
            for f in sorted(files):
                if f.endswith(".ini"):
                    m = json.loads(open(os.path.join(root, f)).readline()[7:])
                    print(f"{os.path.basename(root)[:44]:44}  {f[:-4]:12}  runs {m.get('runs', 0):3}  {'settled ' if m.get('settled') else 'learning'}  changes " + " ".join(f"{100 * c:.1f}%" for c in (m.get('changes') or [])[-5:]))
