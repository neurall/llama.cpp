"""run.py fusewhy: the unfused gaps per model, from the servers' fuse-why log (GGML_CUDA_FUSE_WHY=1, on in every run).

Each server log holds, per graph size and card, the fused groups, the nodes that ran alone, and the runs of lone small ops. The decode graph of a model is
the largest graph whose token count is at most --max-tokens (from the shapes). Ranked per model: lone nodes and lone-op runs by count, the gaps the
autofuser has left.

  python3 run.py fusewhy [--build B] [--model M] [--since YYYY-MM-DD] [--top N] [--patterns]
"""
import argparse, collections, glob, os, re, time

Q5 = "/p/bw/data/q5h"
LINE = re.compile(r"fuse why: (.*)$")


def parse_log(path):
    """[(device, n_nodes, {'fused': [(n, what)], 'lone': [...], 'runs': [...]})]"""
    graphs, cur, sec = [], None, None
    with open(path, errors="replace") as f:
        for l in f:
            m = LINE.search(l)
            if not m:
                continue
            t = m.group(1)
            g = re.match(r"device (\d+) graph of (\d+) nodes", t)
            if g:
                cur = {"fused": [], "lone": [], "runs": [], "ctx": {}}
                graphs.append((int(g.group(1)), int(g.group(2)), cur))
                sec = None
                continue
            if cur is None:
                continue
            if t.startswith("fused groups"):
                sec = "fused"
            elif t.startswith("lone nodes"):
                sec = "lone"
            elif t.startswith("runs of lone"):
                sec = "runs"
            elif t.strip().startswith("next to "):   # a lone kind's first node and the nodes after it (op(name)/uses type)
                k, _, c = t.strip()[len("next to "):].partition(": ")
                cur["ctx"][k] = c
            else:
                r = re.match(r"\s*(\d+) x (.*)$", t)
                if r and sec:
                    cur[sec].append((int(r.group(1)), r.group(2).strip()))
    return graphs


def tokens_of(g):
    """the token count of a graph: the most common ne1 of its matvecs and norms ([n_out, tokens, 1]); other ops put heads or rows there"""
    c = collections.Counter()
    for sec in ("fused", "lone"):
        for n, w in g[sec]:
            s = re.search(r"\[(\d+),(\d+),(\d+)\]", w)
            if s and int(s.group(3)) == 1 and re.match(r"(MUL_MAT|RMS_NORM)[+ ]", w):
                c[int(s.group(2))] += n
    return c.most_common(1)[0][0] if c else 0


EW = {"ADD", "SUB", "MUL", "DIV", "SCALE", "SQR", "SQRT", "LOG", "EXP", "SIN", "COS", "CLAMP", "SIGMOID", "SILU", "GELU", "TANH", "RELU", "SOFTPLUS",
      "NEG", "ABS", "SGN", "STEP", "SWIGLU", "GEGLU"}


def ew_chains(run):
    """the maximal runs of 2+ elementwise ops in a lone-op run (other ops cut it)"""
    out, cur = [], []
    for op in run.split() + ["|"]:
        if op in EW:
            cur.append(op)
            continue
        if len(cur) >= 2:
            out.append(" ".join(cur))
        cur = []
    return out


def model_of(log):
    b = os.path.basename(log)
    return b[: -len(".server.log")]


def main(argv):
    ap = argparse.ArgumentParser(prog="run.py fusewhy")
    ap.add_argument("--build", default=None, help="substring of the log name (the build)")
    ap.add_argument("--model", default=None, help="substring of the log name (the cell / model)")
    ap.add_argument("--since", default=time.strftime("%Y-%m-%d"), help="logs changed since this day (default today)")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=4, help="decode graphs: at most this many tokens")
    ap.add_argument("--tokens", type=int, default=0, help="the decode graph's token count (default: 1 for a cell without a draft, the largest up to --max-tokens with one)")
    ap.add_argument("--ctx", action="store_true", help="per lone kind, its first node and the nodes after it (the order or shape a fuser missed)")
    ap.add_argument("--patterns", action="store_true", help="the lone-op runs summed over all models (the reusable fusions to write)")
    ap.add_argument("--sigs", action="store_true", help="elementwise chain signatures inside the lone runs, over all models (the op lists to compile)")
    a = ap.parse_args(argv)
    t0 = time.mktime(time.strptime(a.since, "%Y-%m-%d"))
    logs = [p for p in glob.glob(os.path.join(Q5, "*.server.log")) if os.path.getmtime(p) >= t0 and
            (not a.build or a.build in os.path.basename(p)) and (not a.model or a.model in os.path.basename(p))]
    total = collections.Counter()
    sigs = collections.Counter()                    # elementwise chains (2+ ops) cut out of the lone runs: the epilogue/prologue op lists by frequency
    sig_models = collections.defaultdict(set)
    hot = collections.Counter()                     # lone nodes by op kind (shape dropped), summed over models: the hot ops no fusion covers
    hot_models = collections.defaultdict(set)
    seen = 0
    for p in sorted(logs):
        gs = [(dev, n, g, tokens_of(g)) for dev, n, g in parse_log(p) if 0 < tokens_of(g) <= a.max_tokens]
        if not gs:
            continue
        # the token count decode runs at: 1 without a draft; with one, the verify call's (the largest); per card its largest graph of that count
        drafted = "draft" in model_of(p) and "nodraft" not in model_of(p)
        nt = a.tokens or (max(t for *_, t in gs) if drafted else min(t for *_, t in gs))
        best = {}
        for dev, n, g, t in gs:
            if t == nt and (dev not in best or n > best[dev][0]):
                best[dev] = (n, g)
        seen += 1
        nodes = sum(n for n, _ in best.values())
        lone = sum(c for _, g in best.values() for c, _ in g["lone"])
        fused = sum(c for _, g in best.values() for c, _ in g["fused"])
        print(f"== {model_of(p)}: decode graph of {nt} token(s), {nodes} nodes on {len(best)} card(s), fused groups {fused}, lone nodes {lone} "
              f"({100.0 * lone / max(nodes, 1):.0f}% of nodes)")
        lc, rc = collections.Counter(), collections.Counter()
        for _, g in best.values():
            for c, w in g["lone"]:
                lc[w] += c
            for c, w in g["runs"]:
                rc[w] += c
        print("   lone nodes:      " + "; ".join(f"{c} x {w}" for w, c in lc.most_common(a.top)))
        print("   lone-op runs:    " + "; ".join(f"{c} x {w}" for w, c in rc.most_common(a.top)))
        if a.ctx:
            for w, _ in lc.most_common(a.top):
                c = next((g["ctx"][w] for _, g in best.values() if w in g["ctx"]), None)
                if c:
                    print(f"   next to {w}: {c}")
        for w, c in rc.items():
            total[w] += c
            for sg in ew_chains(w):
                sigs[sg] += c
                sig_models[sg].add(model_of(p))
        for w, c in lc.items():
            hot[w.split(" [")[0]] += c
            hot_models[w.split(" [")[0]].add(model_of(p))
    if hot:
        print("== hot lone ops over all models (decode graph nodes that ran alone, by op kind; models)")
        for w, c in hot.most_common(a.top * 2):
            print(f"  {c:6d}  {w:28s} {len(hot_models[w])} model(s)")
    if a.patterns and total:
        print("== lone-op runs over all models (sum of counts): the reusable fusions")
        for w, c in total.most_common(a.top * 3):
            print(f"  {c:6d}  {w}")
    if a.sigs and sigs:
        print("== elementwise chain signatures over all models (count; models): one compiled op list each, the rest interpreted")
        for w, c in sigs.most_common(a.top * 2):
            print(f"  {c:6d}  {w:40s} {len(sig_models[w])} model(s)")
    if not seen:
        print("no decode graph in the fuse-why logs (GGML_CUDA_FUSE_WHY=1 runs, builds with the log)")
