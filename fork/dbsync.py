#!/usr/bin/env python3
"""The bench data a clone needs (user 2026-12-17: "tokentimes and runs db must be in repo"; a clone on another PC works at once):
runs.db (with the token times) and the hot maps (hotmaps.tar.gz) are assets of the latest release of neurall/llama.cpp. run.py publish
attaches them to the new release and removes them from the one before ("replace on release only": no history of binary versions,
nothing uploaded between releases); up to 2 GB a file, so no parts. A clone without them downloads them on first use (ensure()).
  python3 fork/run.py db load     download them from the latest release (replaces the local files)"""
import io, os, sqlite3, subprocess, sys, tarfile, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "neurall/llama.cpp"
DBS = {"runs.db": os.path.join(HERE, "runs.db")}   # the token times are tables of runs.db (evlog.py)
HOTMAPS = os.path.join(HERE, "hotmaps")
ASSETS = list(DBS) + ["hotmaps.tar.gz"]


def _gh(*args, check=True):
    return subprocess.run(["gh", *args, "-R", REPO], capture_output=True, text=True, check=check)


def save(tag, prev=None, refresh=None):
    """the assets onto release TAG (made by run.py publish), then off PREV; refresh(con): the statistics made current first"""
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        files = []
        for name, db in DBS.items():
            if not os.path.exists(db) or os.path.getsize(db) == 0: continue
            out = os.path.join(d, name)
            c = sqlite3.connect(db, timeout=60)
            if refresh and name == "runs.db": refresh(c)
            c.execute("VACUUM INTO ?", (out,)); c.close()   # consistent while runs write to it
            if name == "runs.db":   # the kept stats logs are local only (47 MB on 2026-11-08)
                o = sqlite3.connect(out); [o.execute(f"DROP TABLE IF EXISTS {t}") for t in ("stats", "sources", "ppev")]; o.commit(); o.execute("VACUUM"); o.close()
            files.append(out)
        if os.path.isdir(HOTMAPS):
            hm = os.path.join(d, "hotmaps.tar.gz")
            with tarfile.open(hm, "w:gz") as t:
                for f in sorted(os.listdir(HOTMAPS)):
                    if f.endswith(".hotmap"): t.add(os.path.join(HOTMAPS, f), f"hotmaps/{f}")
            files.append(hm)
        _gh("release", "upload", tag, *files, "--clobber")
    if prev and prev != tag:
        for name in ASSETS: _gh("release", "delete-asset", prev, name, "-y", check=False)
    return [os.path.basename(f) for f in files]


def load(names=None):
    for name in names or ASSETS:
        target = os.path.realpath(DBS[name]) if name in DBS else HERE
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            _gh("release", "download", "-p", name, "-D", d)   # no tag: the latest release
            if name in DBS: os.replace(os.path.join(d, name), target)
            else:
                with tarfile.open(os.path.join(d, name)) as t: t.extractall(HERE)


def ensure(name):
    """a clone without the database: downloaded before first use (offline or without gh: the tools start an empty one)"""
    db = DBS[name]
    if os.path.exists(db) and os.path.getsize(db) > 0: return
    try:
        load([name]); print(f"dbsync: {name} downloaded from the latest release", file=sys.stderr)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"dbsync: {name} not downloaded ({e}): an empty database", file=sys.stderr)


def main(argv):
    if argv[:1] != ["load"]: sys.exit(__doc__)
    load(); print("db load: " + ", ".join(f"{n} {os.path.getsize(p) >> 20} MB" for n, p in DBS.items() if os.path.exists(p)))


if __name__ == "__main__":
    main(sys.argv[1:])
