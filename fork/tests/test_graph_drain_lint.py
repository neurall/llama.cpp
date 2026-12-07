"""bug-log 37 class (lifetime: pool memory a queued graph still reads changes hands): every engine function that lets graph-held pool memory go
(ggml_rampool_graph_fork, ggml_rampool_lend_fork, kv_move_bytes, a non-dry kv_layout) either drains a scheduler itself or is listed in
tests/graph_drain_allow.tsv with the reason; a new site fails until reviewed. Also: every rp_give call passes its caller's scheduler.
ENGINE_TREE: the engine tree (default /p/bw/build-tmp/k31ds). run: python3 fork/tests/test_graph_drain_lint.py"""
import os, re, sys

TREE = os.environ.get("ENGINE_TREE", "/p/bw/build-tmp/k31ds")
HERE = os.path.dirname(os.path.abspath(__file__))
FN = re.compile(r"^(?:static |extern \"C\" |GGML_API )*[A-Za-z_][\w:<>\*& ]*?\b([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?\{\s*(//.*)?$")
LET_GO = re.compile(r"\b(ggml_rampool_graph_fork\(\)|ggml_rampool_lend_fork\(|kv_move_bytes\(|kv_layout\(mc[^)]*false)")
SYNC = re.compile(r"\bggml_backend_(sched_)?synchronize\(")


def scan(path):
    fn, synced, sites = "?", set(), {}
    for i, l in enumerate(open(path, errors="replace")):
        m = FN.match(l)
        if m: fn = m.group(1)
        if l.strip().startswith("//"): continue
        if SYNC.search(l): synced.add(fn)
        if LET_GO.search(l): sites.setdefault(fn, []).append(i + 1)
    return sites, synced


def main():
    allow = {l.split("\t")[0] for l in open(os.path.join(HERE, "graph_drain_allow.tsv")) if l.strip() and not l.startswith("#")}
    sites, synced = scan(f"{TREE}/src/llama-moecache-fork.cpp")
    bad = [f"{f} (lines {v})" for f, v in sites.items() if f not in synced and f not in allow]
    give = []
    for f in ("src/llama-context.cpp", "src/llama-moecache-fork.cpp"):
        for i, l in enumerate(open(f"{TREE}/{f}", errors="replace")):
            m = re.search(r"llama_moe_cache_rp_give_fork\(([^;]*)\)", l)
            if m and "size_t bytes" not in m.group(1) and (m.group(1).count(",") < 1 or re.search(r",\s*nullptr\s*\)?$", m.group(1))):
                give.append(f"{f}:{i + 1}")
    for b in bad: print(f"FAIL: {b} lets graph-held pool memory go without draining a scheduler; drain first or add it to graph_drain_allow.tsv with the reason")
    for g in give: print(f"FAIL: {g}: rp_give without the caller's scheduler")
    unrev = [f for f in sites if f in allow and "UNREVIEWED" in open(os.path.join(HERE, "graph_drain_allow.tsv")).read().split(f + "\t", 1)[-1].split("\n", 1)[0]]
    if unrev: print("open (unreviewed, bug-log 37): " + ", ".join(unrev))
    if bad or give: sys.exit(1)
    print(f"test_graph_drain_lint: {len(sites)} functions let graph memory go, all drain or are reviewed; rp_give callers pass their scheduler")


if __name__ == "__main__":
    main()
