#!/usr/bin/env python3
"""runs.db as a chain of plain SQLite files under GitHub's 100 MB file limit (user 2026-12-17: "split to n 100mb db files and keep
updating last one", "query all", "let all sites use 1 query func"). The chain is runs.001.db, runs.002.db, ... beside the real runs.db
(on PC1 /p/bw/data; in a clone fork/). The last file is the live one: every write goes there. When it passes PART_MAX the next write
starts a new last file (roll()): it gets the schema, a copy of the small tables and the newest row of each growing table (FROZEN), so
rowids go on from there and stay unique over the chain; nothing else moves. The files before it no longer change, so a publish uploads
only the new or changed files.
connect() is the one way every site opens runs.db: main = the last file, the others attached, and a view under each growing table's own
name (UNION ALL over the chain, rowid kept), so a query sees every row. The connection's execute, executemany, executescript and
cursors send writes of a growing table to the live file (INSERT/UPDATE/DELETE/ALTER on runs become main.runs; the sites' SQL is unchanged)
and rebuild the views after an ALTER TABLE. Without a chain it is sqlite3.connect on runs.db. Every file opens in any SQLite tool as it is.
  split(src, dir)   the one-time cut of one big runs.db into a chain; switch() does it to PC1's runs.db (run.py db split)
  publish(dst)      the chain into a tree's fork/ for run.py publish (only new or changed files)"""
import glob, os, re, shutil, sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "runs.db")
FROZEN = ("runs", "outputs", "prompt_passes", "seq", "xo_calls", "slice")   # the tables that grow (89, 78, 69, 24, 9, 3 MB on 2026-12-17)
PART_MAX = 90 << 20
_CREATE = r"^(CREATE (?:UNIQUE )?(?:TABLE|INDEX) (?:IF NOT EXISTS )?)"


def _path(database):
    return re.sub(r"^file:|\?.*$", "", database)


def parts(database=DB):
    p = _path(database)
    d = os.path.dirname(os.path.realpath(p)) if os.path.exists(p) else os.path.dirname(os.path.abspath(p))
    return sorted(glob.glob(os.path.join(d, "runs.[0-9][0-9][0-9].db")))


def connect(database=DB, **kw):
    kw["uri"] = True
    ps = parts(database)
    if ps and (os.path.basename(_path(database)) == "runs.db" or os.path.realpath(_path(database)) in ps):
        if "mode=ro" not in database and os.path.getsize(ps[-1]) > PART_MAX:
            roll(ps[-1]); ps = parts(database)
        database = f"file:{ps[-1]}" + ("?mode=ro" if "mode=ro" in database else "")
    else:
        ps = []
    kw.setdefault("factory", Con)
    con = sqlite3.connect(database, **kw)
    views(con, ps[:-1])
    return con


_WRITE = re.compile(r'\b(INSERT(?:\s+OR\s+\w+)?\s+INTO|UPDATE(?:\s+OR\s+\w+)?|DELETE\s+FROM|ALTER\s+TABLE)\s+("?)(' + "|".join(FROZEN) + r')\b(?!"?\s*\.)', re.I)

_INDEX = re.compile(r'\b(CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?)(?!main\.)("?\w+"?\s+ON\s+"?(?:' + "|".join(FROZEN) + r')\b)', re.I)

_DROPVIEW = re.compile(r'\b(DROP\s+VIEW\s+(?:IF\s+EXISTS\s+)?)(?!main\.|temp\.|IF\b)("?\w+"?)', re.I)


def qualify(sql):
    """the writes of a growing table go to the live file: INSERT INTO runs -> INSERT INTO main.runs (also on a plain file: main is always there)"""
    sql = _DROPVIEW.sub(lambda m: f"{m.group(1)}main.{m.group(2)}", sql)   # a stored view, not its temp copy (views() remakes that)
    sql = _INDEX.sub(lambda m: f"{m.group(1)}main.{m.group(2)}", sql)   # an index names its schema on the index: CREATE INDEX main.i ON slice
    return _WRITE.sub(lambda m: f"{m.group(1)} main.{m.group(2)}{m.group(3)}", sql)

assert qualify('INSERT OR IGNORE INTO runs (a) VALUES (1); update "outputs" set a=1; DELETE FROM slice WHERE id=?; alter table runs add column x') == \
    'INSERT OR IGNORE INTO main.runs (a) VALUES (1); update main."outputs" set a=1; DELETE FROM main.slice WHERE id=?; alter table main.runs add column x'
assert qualify('DROP VIEW IF EXISTS cells; drop view main.x; DROP VIEW IF EXISTS temp."runs"') == 'DROP VIEW IF EXISTS main.cells; drop view main.x; DROP VIEW IF EXISTS temp."runs"'
assert qualify("CREATE INDEX IF NOT EXISTS i_slice ON slice (id); CREATE INDEX i_b ON best (id); UPDATE runs_old SET a=1; INSERT INTO best VALUES (1); UPDATE main.runs SET a=1; SELECT * FROM runs") == \
    "CREATE INDEX IF NOT EXISTS main.i_slice ON slice (id); CREATE INDEX i_b ON best (id); UPDATE runs_old SET a=1; INSERT INTO best VALUES (1); UPDATE main.runs SET a=1; SELECT * FROM runs"


class Cursor(sqlite3.Cursor):
    def execute(self, sql, *a):
        r = super().execute(qualify(sql), *a)
        if re.match(r"\s*(ALTER\s+TABLE|CREATE\s+VIEW)", sql, re.I): views(self.connection)
        return r

    def executemany(self, sql, *a):
        return super().executemany(qualify(sql), *a)

    def executescript(self, sql):
        r = super().executescript(qualify(sql))
        if re.search(r"\b(ALTER\s+TABLE|CREATE\s+VIEW)", sql, re.I): views(self.connection)
        return r


class Con(sqlite3.Connection):
    def cursor(self, factory=Cursor):
        return super().cursor(factory)

    def execute(self, sql, *a):
        return self.cursor().execute(sql, *a)

    def executemany(self, sql, *a):
        return self.cursor().executemany(sql, *a)

    def executescript(self, sql):
        return self.cursor().executescript(sql)


def backup(con, dst):
    """the whole chain as one plain file DST (a consistent copy of each file): the live file's backup, then the older files' rows"""
    out = sqlite3.connect(dst); con.backup(out); out.close()
    older = [r[2] for r in con.execute("PRAGMA database_list") if re.match(r"p\d+$", r[1])]
    if not older: return
    o = sqlite3.connect(dst, isolation_level=None)
    for p in older:
        o.execute("ATTACH ? AS src", (p,)); o.execute("BEGIN")
        for t in FROZEN:
            cols = ", ".join(f'"{c}"' for c in _cols(o, "src", t))
            if cols: o.execute(f'INSERT INTO main."{t}" (rowid, {cols}) SELECT rowid, {cols} FROM src."{t}"')
        o.execute("COMMIT"); o.execute("DETACH src")
    o.close()


def _cols(con, schema, t):
    return [r[1] for r in con.execute(f'PRAGMA {schema}.table_info("{t}")')]


def views(con, older=None):
    """attaches the files before the last one and builds the views; views(con) again after an ALTER TABLE main.<t>"""
    if older is None: older = [r[2] for r in con.execute("PRAGMA database_list") if re.match(r"p\d+$", r[1])]
    if not older: return
    have = {r[1] for r in con.execute("PRAGMA database_list")}
    for i, p in enumerate(older):
        if f"p{i}" not in have: con.execute(f"ATTACH ? AS p{i}", (f"file:{p}?mode=ro",))
    q = lambda c: f'"{c}"'
    for t in FROZEN:
        names = _cols(con, "main", t)
        if not names: continue
        sel = []
        for i in range(len(older)):
            pc = set(_cols(con, f"p{i}", t))
            if pc: sel.append(f'SELECT {", ".join(q(c) if c in pc else "NULL AS " + q(c) for c in names)}, rowid AS rowid FROM p{i}."{t}"')
        sel.append(f'SELECT {", ".join(map(q, names))}, rowid FROM main."{t}"')
        con.execute(f'DROP VIEW IF EXISTS temp."{t}"')
        con.execute(f'CREATE TEMP VIEW "{t}" AS ' + " UNION ALL ".join(sel))
    grow = re.compile(r"\b(" + "|".join(FROZEN) + r")\b")
    for name, sql in con.execute("SELECT name, sql FROM main.sqlite_master WHERE type='view'").fetchall():   # a stored view (cells) reads its own file only:
        if grow.search(sql):                                                                                 # its temp copy reads the chain
            con.execute(f'DROP VIEW IF EXISTS temp."{name}"')
            con.execute(re.sub(r"^\s*CREATE\s+VIEW\s+(IF\s+NOT\s+EXISTS\s+)?", "CREATE TEMP VIEW ", sql, flags=re.I))


def roll(last):
    """a new last file after LAST (one process at a time: a lock file); the small tables copied, the newest row of each growing table
    moved, so the next rowid goes on from it. Returns the new file."""
    import fcntl
    d = os.path.dirname(last)
    with open(os.path.join(d, "runs.roll.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if parts(last)[-1] != last: return parts(last)[-1]   # another process rolled meanwhile
        new = os.path.join(d, f"runs.{int(last[-6:-3]) + 1:03d}.db")
        if os.path.exists(new + ".new"): os.remove(new + ".new")
        con = sqlite3.connect(last, timeout=600, isolation_level=None)
        con.execute("ATTACH ? AS np", (new + ".new",))
        con.execute("BEGIN IMMEDIATE")
        for (t, ) in con.execute("SELECT name FROM main.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
            for (s, ) in con.execute("SELECT sql FROM main.sqlite_master WHERE tbl_name=? AND sql IS NOT NULL ORDER BY type DESC", (t,)).fetchall():
                con.execute(re.sub(_CREATE, r"\1np.", s))
            cols = ", ".join(f'"{c}"' for c in _cols(con, "main", t))
            if t in FROZEN:
                top = con.execute(f'SELECT max(rowid) FROM main."{t}"').fetchone()[0]
                if top is None: continue
                con.execute(f'INSERT INTO np."{t}" (rowid, {cols}) SELECT rowid, {cols} FROM main."{t}" WHERE rowid = ?', (top,))
                con.execute(f'DELETE FROM main."{t}" WHERE rowid = ?', (top,))
            else:
                con.execute(f'INSERT INTO np."{t}" (rowid, {cols}) SELECT rowid, {cols} FROM main."{t}"')
        con.execute("COMMIT"); con.execute("DETACH np"); con.close()
        os.replace(new + ".new", new)
        link = os.path.join(d, "runs.db")
        if os.path.islink(link):   # PC1: runs.db names the live file for tools that open it directly
            os.symlink(os.path.basename(new), link + ".new"); os.replace(link + ".new", link)
        return new


def _vacuum(con):
    """VACUUM that keeps every rowid: SQLite renumbers the rows of a table without an index (3.45: rowid 100 alone becomes 1), and
    rowids are references (xo_calls.run_rowid, slice.id); the old ids are put back in order, highest first so none collides"""
    tabs = [t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    tabs = [t for t in tabs if not any(r[5] and r[2].upper() == "INTEGER" for r in con.execute(f'PRAGMA table_info("{t}")'))]   # an INTEGER PRIMARY KEY is kept anyway
    before = {t: [r for (r,) in con.execute(f'SELECT rowid FROM "{t}" ORDER BY rowid')] for t in tabs}
    con.execute("VACUUM")
    for t, old in before.items():
        new = [r for (r,) in con.execute(f'SELECT rowid FROM "{t}" ORDER BY rowid')]
        assert len(new) == len(old), t
        for o, n in reversed([(o, n) for o, n in zip(old, new) if o != n]):
            con.execute(f'UPDATE "{t}" SET rowid = ? WHERE rowid = ?', (o, n))


def split(src, d, part_max=PART_MAX):
    """the one-time cut: a copy of SRC (a consistent one, VACUUM INTO) becomes runs.001.db ... in D: the growing tables' rows in rowid
    order fill files of at most part_max; the last file holds the small tables and the newest row of each growing table. Returns the files."""
    work = os.path.join(d, "runs.split.db")
    if os.path.exists(work): os.remove(work)
    c = sqlite3.connect(src, timeout=600); c.execute("VACUUM INTO ?", (work,)); c.close()
    con = sqlite3.connect(work, isolation_level=None)
    schema = {t: [s for (s,) in con.execute("SELECT sql FROM sqlite_master WHERE tbl_name=? AND sql IS NOT NULL ORDER BY type DESC", (t,))] for t in FROZEN}
    size = lambda: con.execute("PRAGMA np.page_count").fetchone()[0] * con.execute("PRAGMA np.page_size").fetchone()[0]
    made = []

    def open_part():
        p = os.path.join(d, f"runs.{len(made) + 1:03d}.db"); made.append(p)
        con.execute("ATTACH ? AS np", (p,))
        for t in FROZEN:
            for s in schema[t]: con.execute(re.sub(_CREATE, r"\1np.", s))
        con.execute("BEGIN")
    open_part()
    for t in FROZEN:
        if not schema[t]: continue
        cols = ", ".join(f'"{c}"' for c in _cols(con, "main", t))
        lo, top = con.execute(f'SELECT min(rowid), max(rowid) FROM main."{t}"').fetchone()
        while top is not None and lo < top:
            hi = con.execute(f'SELECT rowid FROM main."{t}" WHERE rowid >= ? AND rowid < ? ORDER BY rowid LIMIT 1 OFFSET 1999', (lo, top)).fetchone()
            hi = min(hi[0] + 1 if hi else top, top)
            con.execute(f'INSERT INTO np."{t}" (rowid, {cols}) SELECT rowid, {cols} FROM main."{t}" WHERE rowid >= ? AND rowid < ?', (lo, hi))
            con.execute(f'DELETE FROM main."{t}" WHERE rowid >= ? AND rowid < ?', (lo, hi))
            lo = hi
            if lo < top and size() > part_max - (8 << 20):   # the next batch of 2000 rows (a few MB at most) stays under the limit
                con.execute("COMMIT"); con.execute("DETACH np"); open_part()
    con.execute("COMMIT"); con.execute("DETACH np")
    _vacuum(con); con.close()   # the rest: the small tables and the newest row of each growing table
    last = os.path.join(d, f"runs.{len(made) + 1:03d}.db"); os.replace(work, last); made.append(last)
    for p in made: assert os.path.getsize(p) < 100 * 1000 * 1000, p
    return made


def switch(db=DB):
    """the one-time change of PC1's single runs.db into a chain beside it: split a consistent copy, keep the old file as runs.db.presplit,
    point runs.db (a symlink) at the last file, then copy the rows other processes added meanwhile (rowid past the chain's)"""
    real = os.path.realpath(db); d = os.path.dirname(real)
    assert not parts(db), "already a chain"
    made = split(real, d)
    os.replace(real, real + ".presplit")
    os.symlink(os.path.basename(made[-1]), real)
    con = connect(db, timeout=600); con.execute("ATTACH ? AS old", (real + ".presplit",))
    for t in FROZEN:
        cols = ", ".join(f'"{c}"' for c in _cols(con, "old", t))
        top = con.execute(f'SELECT max(rowid) FROM "{t}"').fetchone()[0] if cols else None
        if top is not None: con.execute(f'INSERT INTO main."{t}" (rowid, {cols}) SELECT rowid, {cols} FROM old."{t}" WHERE rowid > ?', (top,))
    con.commit(); con.close()
    return made


def publish(dst, db=DB):
    """the chain into DST (a tree's fork/): the older files copied when they differ, the live one by SQLite's backup (consistent while rows
    go in), files no longer in the chain removed. Returns the names that changed."""
    import filecmp
    ps = parts(db); assert ps, "runs.db is one file over GitHub's limit: python3 fork/run.py db split first"
    changed = []
    for p in ps[:-1]:
        q = os.path.join(dst, os.path.basename(p))
        if not (os.path.exists(q) and filecmp.cmp(p, q, shallow=False)):
            shutil.copyfile(p, q + ".new"); os.replace(q + ".new", q); changed.append(os.path.basename(p))
    q = os.path.join(dst, os.path.basename(ps[-1]))
    src = sqlite3.connect(f"file:{ps[-1]}?mode=ro", uri=True, timeout=60); out = sqlite3.connect(q + ".new"); src.backup(out); out.close(); src.close()
    if os.path.exists(q) and filecmp.cmp(q + ".new", q, shallow=False): os.remove(q + ".new")
    else: os.replace(q + ".new", q); changed.append(os.path.basename(q))
    for q in glob.glob(os.path.join(dst, "runs.[0-9][0-9][0-9].db")):
        if os.path.basename(q) not in {os.path.basename(p) for p in ps}: os.remove(q); changed.append(os.path.basename(q))
    for q in [os.path.join(dst, n) for n in changed if os.path.exists(os.path.join(dst, n))]: assert os.path.getsize(q) < 100 * 1000 * 1000, q
    return changed
