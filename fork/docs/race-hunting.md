# Finding races, overwrites and stale reads

The cards, their copies and the CPU threads all work at the same time on one pool of memory. A mistake in that shows as a wrong answer that comes and goes. This page lists the switches that find such a mistake, in the order
that narrows it fastest. `--env` and `-r` are options of `fork/run.py`; without it, set the environment variable yourself.

## 1. See it in the numbers

| check | what it catches |
|---|---|
| the same request twice at temperature 0: the second text parts from the first | a cache, a replayed graph or a state that needs a warm request |
| an answer with far fewer characters than its number of tokens should give | the model writes tokens that print nothing |
| `draft acceptance = ...` in the server log | a draft whose target went wrong falls to a few percent |

Ask for at least 256 tokens. Two texts can also differ without a bug: see the known limits in [features.md](features.md#known-limits).

## 2. Race or layout? (minutes each, no build)

| switch | if the bug disappears |
|---|---|
| `--env GGML_CUDA_DISABLE_GRAPHS=1` | a replayed CUDA graph uses something that changed since its capture (an address, a size). |
| `--env GGML_SCHED_NAN_CHECK=2` (every node alone, very slow) | a race between streams or threads: draining after every node closes the window |
| `--env GGML_SCHED_NAN_CHECK=2 --env GGML_SCHED_NAN_CHECK_ONLY=word` | only the splits whose first node's name holds the word run node by node, so a report goes to the node you are after. A bad MUL_MAT_ID also names its bad columns and the experts and blocks behind them. No fusion in this mode |
| `--env GGML_SCHED_NAN_CHECK=1` (every split drained) | still there: the fault is inside one split; it names the first tensor with a NaN |
| `--moe sync=1` (off by default) | the cache's step runs beside the end of the graph; with it the cache waits for the card |
| `--moe upload-now=0` | uploads inside a token race the graph |
| `--env GGML_CUDA_DISABLE_FUSION=1`, then `--moe fuse-off=GLU+MUL_MAT_ID` (a `+` list of the ops a fusion starts at) | a fused kernel: the first switch parts all of them and changes the allocation, the second names the one |

## 3. Name the bytes and the writer

| switch | gives |
|---|---|
| `--moe poison=3,ledger=1` + `--env GGML_SCHED_NAN_CHECK=1 --env PERF_LEDGER=1` | unwritten bytes are NaN with the writer's tag; the first NaN dumps every pool (per MiB the byte that fills it and the writers named in it) and stops |
| `--moe ledger=1` (`PERF_LEDGER=1`) | a csv file with one line per access to the pool: t_us, thread, card, kind, rw, state, lo, hi, bytes, who; flushed every 2 s |
| `--env GGML_CUDA_SCRATCH_DEBUG=1` | every scratch region set, and every CUDA graph captured again because the region moved |
| `--moe ledger=2` | on top of the writers: what the graphs touch. `node-w` and `node-r` per pool range a node writes or reads (split, node, op, tensor names), `mix-read` per expert a home card reads by its table, `chain-up` and `jit-up` for the uploads inside a graph. Sorted by address it shows everyone who touched a byte, in order. 5-10 thousand lines per new graph |
| `--moe verify=1` (2: every graph of 64+ tokens, 3: every graph) | every cached expert read back and compared with the host's copy, before a graph of the prompt mix or chain. A bad block is named and goes into the ledger. Clean means the experts are right and the fault is in a kernel or its inputs |
| table check (always every 64th step, every step with ledger or poison) | an expert table entry pointing at a block its layer does not own |

A switch that clears a bug proves nothing until the log shows that the same path ran: compare the size of the pool, the way each prompt took and the text of both answers. Many switches change the timing or the layout and only hide the bug.

## 4. Make a rare race happen every time

| switch | does |
|---|---|
| `--moe race-stress=N` | upload workers sleep 0..N ms before each copy and before reporting it done |
| `--moe pp-path=stream\|mix\|chain\|dec` | every prompt call takes this path: the planner picks by time, so a path may run once in a long request or never. |
| a shorter `-c` (8192) and a prompt whose length puts a pad boundary (256 cells) inside the answer | the lend and the zone change mid-answer |

## 5. What to look for in a ledger

* a write of another thread into the bytes of a graph while it runs, or an upload into them;
* a graph that is replayed with working memory outside the memory it is lent now;
* two copies into one range at the same time, or a copy that never ended;
* rows of the KV cache that moved while a copy into them was on its way.

Most mistakes of this kind were found where memory changes hands: the graph memory lent from the pool, the KV zone, uploads and their tables, the copies for two cards, and drafts. New code there writes to the ledger,
and a cheap check that always runs is better than a switch.
