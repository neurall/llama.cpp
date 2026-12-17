#!/usr/bin/env python3
"""runs.db in the repository (user 2026-12-17: "runs.db part of release branch and replaced on publish"; a clone on another PC works at
once). run.py publish packs it as fork/runs.db.xz (xz: 251 MB to about 26 MB, one file under GitHub's 100 MB limit) and commits it to the
branch it pushes; a clone without runs.db unpacks it on first use (ensure()). The token times are tables of runs.db (evlog.py).
  python3 fork/run.py db load     runs.db from fork/runs.db.xz (replaces the local file)"""
import lzma, os, sqlite3, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "runs.db")
PACK = "runs.db.xz"


def pack(dst_dir, refresh=None):
    """runs.db as DST_DIR/runs.db.xz: a consistent copy (VACUUM INTO, while runs write to it) without the local stats logs"""
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.realpath(DB))) as d:
        out = os.path.join(d, "runs.db")
        c = sqlite3.connect(DB, timeout=60)
        if refresh: refresh(c)
        c.execute("VACUUM INTO ?", (out,)); c.close()
        o = sqlite3.connect(out); [o.execute(f"DROP TABLE IF EXISTS {t}") for t in ("stats", "sources", "ppev")]; o.commit(); o.execute("VACUUM"); o.close()   # stats logs: local only
        dst = os.path.join(dst_dir, PACK)
        with open(out, "rb") as f, lzma.open(dst + ".new", "wb", preset=6) as g:
            while b := f.read(1 << 24): g.write(b)
        os.replace(dst + ".new", dst)
    return dst


def load():
    target = os.path.realpath(DB)
    with lzma.open(os.path.join(HERE, PACK)) as f, open(target + ".loading", "wb") as g:
        while b := f.read(1 << 24): g.write(b)
    os.replace(target + ".loading", target)


def ensure(name="runs.db"):
    """a clone without runs.db: unpacked from fork/runs.db.xz before first use"""
    if (not os.path.exists(DB) or os.path.getsize(DB) == 0) and os.path.exists(os.path.join(HERE, PACK)):
        print(f"dbsync: runs.db from fork/{PACK}", file=sys.stderr)
        load()


def main(argv):
    if argv[:1] != ["load"]: sys.exit(__doc__)
    load(); print(f"db load: runs.db {os.path.getsize(DB) >> 20} MB")


if __name__ == "__main__":
    main(sys.argv[1:])
