"""bug-log 38 class (one source of truth: the KV zone changed by a writer the region map was not told about): the zone's place and size (kv_start, kv_h,
kv_fixed, kv_row), the records' views (attach) of a card's pool are written only by kv_zone_commit (llama-moecache-fork.cpp), which also sets the blocks under
it, the epoch and the checks from them; rows are copied (kv_move_bytes) only by the reviewed movers, which announce the move to the map (pool_move_begin; the
engine aborts on a copy outside one). A new writer fails here until it goes through kv_zone_commit or is reviewed into ALLOW with its reason.
User 2026-12-07: "if mechanism for growing shrinking is not using single source of truth poolmap fix it", "central functions", "moves changes that pool map
doesnt know about is big problem and shall not happen".
ENGINE_TREE: the engine tree (default /p/bw/build-tmp/k31ds). run: python3 fork/tests/test_kvzone_writer_lint.py"""
import os, re, sys

TREE = os.environ.get("ENGINE_TREE", "/p/bw/build-tmp/k31ds")
FN = re.compile(r"^(?:static |extern \"C\" |GGML_API )*[A-Za-z_][\w:<>\*& ]*?\b([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?\{\s*(//.*)?$")
FN2 = re.compile(r"^(?:static |inline |extern \"C\" )*[A-Za-z_][\w:<>\*& ]*?\b([A-Za-z_]\w*)\s*\(")
FIELD = re.compile(r"(?:\.|->)(kv_start|kv_h|kv_fixed|kv_row)\s*=(?!=)")
ATTACH = re.compile(r"\.attach\(")
MOVE = re.compile(r"\bkv_move_bytes\(")
WRITER = "kv_zone_commit"
ALLOW = {   # function: why it may do what only the writer does
    "kv_arena_start": ("attach", "the arena is a buffer of its own for records no pool took (a draft's), never a pool's zone"),
    "kv_layout": ("move", "the zone mover: pool_move_begin over the old and the new place, then kv_zone_commit"),
    "kv_convert_run": ("move", "the retype's conversion; llama_moe_cache_kv_retype_fork announces the move (zone and staging) before it runs"),
    "kv_move_bytes": ("move", "the copy itself (its declaration)"),
}


def scan(path):
    fn, hits = "?", []
    for i, l in enumerate(open(path, errors="replace")):
        m = FN.match(l) or (FN2.match(l) if not l.rstrip().endswith(";") else None)   # a signature over several lines starts at column 0
        if m: fn = m.group(1)
        code = l.split("//", 1)[0]
        for kind, rx in (("field", FIELD), ("attach", ATTACH), ("move", MOVE)):
            if rx.search(code): hits.append((fn, kind, i + 1, l.strip()[:120]))
    return hits


def main():
    hits = scan(f"{TREE}/src/llama-moecache-fork.cpp")
    bad = [h for h in hits if h[0] != WRITER and not (h[0] in ALLOW and ALLOW[h[0]][0] == h[1])]
    for fn, kind, ln, txt in bad:
        print(f"FAIL: {fn} (line {ln}) {kind} of the KV zone outside {WRITER}: {txt}")
    if not any(h[0] == WRITER and h[1] == "field" for h in hits): print(f"FAIL: {WRITER} not found (renamed?)"); sys.exit(1)
    if bad: sys.exit(1)
    print(f"test_kvzone_writer_lint: {len(hits)} zone writes, all in {WRITER} or a reviewed mover")


if __name__ == "__main__":
    main()
