# Pool door: one coordinator for every access to pool memory

Status: design, 2026-12-08. Tree: `/p/bw/build-tmp/k31ds`, branch `pool_door` (from `robust` 786fe4c5f). Line numbers below are from that commit.

## 1. Why

Five of the last bugs are one class: two actors touch the same pool bytes from different ordering domains (host thread, a context's
compute streams, an upload stream, the evict stream, CUDA's allocator, a RAM pool reader) without a happens-before edge.

| bug | first actor | second actor | missing edge |
|---|---|---|---|
| 29a | host rewrites a graph's input memory | async upload of that memory | settle before set_inputs (fixed, engine) |
| 38 | KV copies outside an announced move | uploads, graphs | moving_covers abort (fixed) |
| 41 | evict stream copies a card block to RAM | ring upload still writing that block | copy_out_ready (fixed t20, a patch) |
| 29b | zone move (host, sync copy) | a graph still on the KV rows (layer-major, request 2) | open |
| 42 | ring/JIT upload from a RAM block taken with `use_fork` (no hold) | RAM pool evicts and refills that block before the DMA runs | open, suspected (request 2 only: warm RAM pool) |

Each fix so far closed one pair. The coordination today is spread over seven mechanisms (section 4). This design replaces the
pairwise patches with one rule applied in one place.

## 2. Memory

**VRAM pool**, one buffer per card (`moe_cache::alias_pool`, `ap.buf`), from its start:

| region | bytes | written by | read by |
|---|---|---|---|
| draft area | `[0, draft_c)` | draft context graphs | draft context graphs |
| dense mirror | `mirror_b` | dsplit mirror place (host copy) | target graphs |
| lend | `[base_off, want_b)` | target graphs (compute buffers, CUDA scratch, staging slots) | target graphs |
| expert blocks | class segments `segs[]`; pool-v2: heap (main, land) | upload workers, ring streams, JIT, keep-hot, swap, pv2 device allocator | graphs (through the tables), evict stream, verify |
| tables | dev_table, jit_table, pred tensors (per layer) | flush_tables, mapsync, ring snapshots, init | graphs |
| KV zone | `[kv_start, kv_end)`: fixed rings, then growing rows | graphs (KV writes), zone moves, pad zeroing, retype, state load/clear, seq ops | graphs, state save, checkpoints, kv dump |
| ring reserve | behind `floor_end` (staging=0) | ring streams | graphs |
| dense region | lm-dense-stream | dense take/give | graphs |
| CUDA's room | `[room_lo, tail_real)` | CUDA's allocator (kernels' temp) | same |
| zero blocks | one per class | init, restore | graphs (reads past a slice) |

**RAM pool** (`ggml-rampool-fork.cpp`): blocks per size class, each the RAM copy of one expert slice; plus the pool heap lent as
pinned host buffers (`ggml_backend_host_ask_fork`).

## 3. Ordering domains (the actors)

| id | domain | how its work is ordered | how others learn it finished |
|---|---|---|---|
| A | target context graphs | its scheduler's streams (one or more per card) | `ctx->synchronize()` / `ggml_backend_sched_synchronize`, `graph_ev[k]` at the next step |
| B | draft / MTP context graphs (`ctx_other`) | its own scheduler and streams | `ctx_other->synchronize()` at some sites only |
| C | upload workers (one per card) | blocking copies on CUDA's per-thread stream; no-sync copies (`ns`) | the copy returned / `nosync` join |
| D | ring streams (`ring_be[link]`) | queued copies, `ring_ev`, `cs_done_ev`, `cs_start_ev` | events |
| E | evict streams (`evict_be(dev)`) | queued copy-outs | `g_fences` events |
| F | host-thread blocking copies (moves, zeroing, retype, state, verify, dumps) | CUDA's per-thread stream: ordered with the host only, not with A-E | returns |
| G | CUDA's allocator in the room | CUDA's own | room shrink |
| H | RAM pool readers (threads) | file reads into blocks | `RP_READING` -> `RP_IN`, `done_cv` |
| I | CPU kernels (CPU splits, bell) reading RAM blocks | the host thread of the split | graph counter stamps |
| J | RAM pool management (rehot, shrink, evict, free, repay, lend) | under `p->mu` | none for async readers |
| K | host inputs and pinned host buffers | host writes, async H2D | hazard map (29a) |

## 4. Coordination today

1. Scheduler sync by the caller (`ctx->synchronize`, `ggml_backend_sched_synchronize(sched)`, `ctx_other->synchronize`), at each mover
   site, for the one scheduler the caller knows (room_apply 9312, kv grow 7918, kv plan 7848, draft area 1816/1847/1887, decode 6371).
2. `g_ranges` (llama-poolalloc-fork.h `poolx_ranges`): `use` (worker blocking writes enter/leave), `async` (ring DMAs with fences),
   `moving` (zone moves, keep-hot), `read_after_writes` (bug 41).
3. `g_fences` (evict copy-outs): `pool_set` / `pool_copy` / `pool_memset` wait on them (`pool_fence_wait`).
4. Ring events: compute waits `ring_ev` before a layer, the ring waits `cs_done_ev` / `cs_start_ev` before reusing blocks.
5. Block flags: `slot_in_flight`, pins, `is_stream`, owners -2/-3/-4 (lent, zone, other class), the pool guard write gate.
6. RAM pool: `p->mu`, `holds`, `claimed`, graph-counter stamps (`rp_evictable`).
7. Host hazard map for graph inputs (`ggml-hazard-fork.h`, 29a).

Graphs (A, B) enter none of 2-3: a mover knows about a graph only if its caller synchronized the right scheduler.

## 5. Sites

`m` = src/llama-moecache-fork.cpp. R read, W write, M move (R+W of two ranges).

### 5.1 Expert blocks

| site | op | domain | region | coordinated by | gap |
|---|---|---|---|---|---|
| m:15192-15296 upload worker (`take_fork` RAM, pinned, direct read, staging, bounce, mapping, `ns`) | W | C | blocks | `g_ranges.use` via try_enter, `pool_fence_wait` (since t20 also before `ns`) | the block's last graph reader: via pick/pins only |
| m:15951, 16022, 16026 JIT path (`pool_set(be, ...)`, source `use_fork`) | W | D/A stream `be` | blocks | `pool_fence_wait` | **RAM block not held until the DMA lands (G2)** |
| m:17848 `pool_copy(rb)`, 17946, 17957, 17968 cs_copy ring | W | D | blocks, shadows | `pool_dma_hold` + `arm_job`, `pool_fence_wait` (t20) | **RAM source `use_fork` not held (G2, 17901 "shortcut")** |
| m:18962, 18967 pp_upload (`be`), 19068, 19073 pp-ahead (`rb`) | W | D | blocks | pool_dma_hold (19068), `pool_fence_wait` | **RAM source not held (G2, 19067 "shortcut")** |
| m:5788 expert_past_view, 5827 upload_slice | W | C | blocks | pool_set | as worker |
| m:7064 keep_hot_move | M | F | blocks | room/lend move_begin over the source range | graphs: by the caller's sync only |
| m:19835, 19879, 19884 swap_layers | R/W | F | blocks | context sync (llama-context 1565) | B not synced |
| m:2873, 2875 evict_to_ram, 2892 swap_out_victim | R (card) / W (RAM) | E, C | blocks -> RAM | `copy_out_ready` (t20), g_fences | the RAM side: put_begin claims, ok |
| m:3829 pool_fill, 5113 resource_probe | W | F | blocks | boot only | - |
| m:18611 verify readback, 4213 pool_dump_all | R | F | blocks | full sync first | - |
| poolmap-fork.cu (pool-v2 device allocator) | M (places) | A stream | heap | pins, `PM_PIN`, held masks | outside g_ranges |

### 5.2 Tables

| site | op | domain | coordinated by |
|---|---|---|---|
| m:6086, 6091 mapsync_flush; 6121, 6136 flush_tables | W | F / mapsync stream | step_graph_join (graph_ev) when a table changed |
| m:18007 cs_copy ring snapshot | W | D | ring order; the layer's compute waits ring_ev |
| m:14807-14814 init, 16196 shadow tables, 4803/4830/15589/15591/20527 pred tensors | W | F | init / step order |

### 5.3 KV zone

| site | op | domain | coordinated by | gap |
|---|---|---|---|---|
| m:7551, 7552 kv_layout -> kv_move_bytes 7332 (pool_copy(nullptr)) | M | F | `pool_move_begin` (DMAs), scheduler sync by caller (7848, 7918), none at 23702 ("between requests") | **graphs not in the map; layer-major chunk graphs, other schedulers (G1, 29b)** |
| m:8287 kv_cv_rot, 8457 retype zero | M/W | F | caller sync | as above |
| m:7560 zero after a move, 9041 kv_tail_pad_zero (callers 7844, 7857, 7921, 9447, 9464) | W | F | 7844 runs without a sync | **pad rows zeroed under a running graph (G3)** |
| m:8576, 8639 kv_parts (RAM part of the KV) | R/W | F | caller | as above |
| m:7890, 7902 kv_dump, 9073 kvb_take | R | F | debug | - |
| llama-kv-cache.cpp:1288, 1291 update (stream copies) | M | F | context | B |
| llama-kv-cache.cpp:3574, 3575 state_read_data; 3764-3805 state_clear | W | F | `llama_state_*` call `ctx->synchronize()` (llama-context 10377-10450) | **draft context not synced (G4)** |
| llama-context.cpp:8592, 8669, 8759, 8812, 8918, 9018, 9093 state copy paths (get_n, set_n, copy_n) | R/W/M | F | ctx sync | G4 |
| graphs: every KV write and read | R/W | A, B | ring and sched order inside one context | G1 |

### 5.4 Lend, draft area, mirror, room, dense

| site | op | domain | coordinated by | gap |
|---|---|---|---|---|
| alias apply / lend (m:9727 ledger "lend") and graph-done (m:20279) | graph window | A | ledger lines only | **G1** |
| llama-context.cpp:1816, 1847, 1887 draft area take/grow/shrink | M | F | `ctx_other->synchronize()` | covered by hand |
| llama-dsplit-fork.cpp:246, 486 mirror build/place | W | F | caller | graphs reading the mirror (G1) |
| m:9303 room_apply (+ keep-hot), 9383 room_shrink | M | F/G | `ggml_backend_sched_synchronize(sched)` of one scheduler | B; CUDA kernels' temp in the room: synchronize of that sched only |
| dense take/give (`poolx_dense_take/give`) | M | F | caller | G1 |

### 5.5 RAM pool

| site | op | domain | coordinated by | gap |
|---|---|---|---|---|
| readers (ggml-rampool-fork.cpp rp_reader, fill) | W | H | claimed, RP_READING | - |
| m:919, 922 src_expert_ptr, 11310, 11317 rp_cpu_ptr, 24605 bell (`get_fork`, no lock) | R | I/C | graph stamp | noted race (stamp store vs forced demand) |
| m:15191 worker `take_fork` (holds++) | R | C | holds | - |
| m:5781, 15947, 16018, 17877, 17901, 18961, 19067 `use_fork` (no hold) | R by an async DMA | D | graph stamp only | **G2: the stamp is the host's graph counter, not the DMA's fence** |
| ggml-backend.cpp:3603 `weight_up_bytes_fork` (`use_fork` in the scheduler's upload path) | R by an async DMA | A | none | **G2** |
| m:15199, 15954, 16029, 18969, 19075 `free_fork` after the copy is queued | free | J | on_card list, freed when the stamp ages | **G2** |
| m:2864, 2890 `put_begin`/`put_end` (copy-outs into RAM) | W | E | claimed | - |
| m:20831 rehot, 12755/12838/18194/20226/24908/14938/14940 shrink, 11814 trim_idle, 13610 lend, 13656 repay | M/free | J | `rp_evictable` (holds, stamps), `idle` mode ignores stamps | async DMAs readers not seen (G2) |
| ggml-backend.cpp:267, 274 host ask door; common.cpp checkpoints; rowread page_alloc | heap | K | bug 40 door | - |

## 6. Gaps found

- **G1 (29b):** graphs are not in any map. A move or zero fill over the KV zone, the lend or a published block waits for a graph
  only if its caller synchronized that graph's scheduler. Layer-major queues chunk graphs back to back; a draft or MTP context runs
  on its own scheduler.
- **G2 (42, suspected):** async uploads read RAM pool blocks that are not held (`use_fork`). The block may be evicted, refilled by a
  reader or moved by a shrink before the DMA runs: the card then gets another expert's bytes. The code assumes "no pool eviction
  while it fits in RAM"; Ergo does not fit. Request 1 reads from the file (RAM pool cold), request 2 from RAM: request 2 only.
- **G3:** `kv_tail_pad_zero` at m:7844 runs without a sync: it zeroes pad rows a running graph may read (masked, so likely
  harmless, but unordered).
- **G4:** `llama_state_*` and the KV state paths synchronize the calling context only.
- **G5:** two fence systems (g_ranges.async and g_fences) with different rules.

## 7. Design

### 7.0 What is built (2026-12-08, engine `pool_door`), and what of the plan below is not

The plan below (7.1) puts every access into one object. What is built is the part that closes every hole found, with the
structures that already existed; the rest of the plan is listed at the end with the reason it waits.

**One rule.** A byte range of a pool gets a new owner, or a write from anyone but its owner's own stream, only after the
accesses still in flight over exactly those bytes have ended. Nothing waits for a whole card.

**Two records of accesses in flight, one per direction** (both exact ranges, both with an event behind the access):

| record | holds | asked by |
|---|---|---|
| `g_ranges` (`poolx_ranges`) | async uploads into expert blocks (the ring), movers, the workers' entries | a copy-out before it reads a block (`copy_out_ready`), a move before it starts (`move_begin`), the lend (`cs_drain`, the busy loop) |
| `g_fences` | copies card -> RAM of evicted experts | every writer, through one function: `pool_fence_wait(be, bytes)` |

**`pool_fence_wait(be, bytes)`** waits for the copies over exactly these bytes. With a stream (`be`) the stream waits on the GPU
and the host goes on; without one the host waits and the copy is retired at once. No lock is taken when no copy is in flight.
Its three kinds of caller cover every writer of pool VRAM:

| writer | stream it writes on | call |
|---|---|---|
| a new owner: the lend (graph, scratch, staging, copies), a take (KV zone, room, staging, draft area), a move | the graph's stream; the host | `pool_hand_over` |
| an upload into an expert slot: `pool_set`, `pool_copy`, `pool_memset`, the worker's no-sync copy, the ring | its own stream, or the host | `pool_fence_wait` directly |
| ggml's own host-side writes: `tensor_set`, `tensor_copy`, memset, CUDA's padding clear | the calling thread's stream, at once | the hook `pool_door_access` (ggml calls it before every such write) |

Writes ggml queues on a backend's own stream (`*_async`) need no wait of their own: one of the three made that stream wait.
Moves also join the other contexts' graphs (`other_join`), because `g_ranges` counts this context's users only.

**RAM side.** A RAM pool block an upload still reads is held (`holds`) until the upload has landed: an event behind the copies,
one per card per graph on the compute stream (the scheduler's flush), one per job on the ring; a blocking copy holds for its own
time, a worker job until its sync. Every eviction, shrink, lend and free already checked `holds`, so the graph-stamp rule stays as
it was for the CPU kernels.

**Cost.** No copy in flight: one atomic load per write. A lend that evicted experts: the graph's stream starts after their copies
(the bytes it would overwrite), the host goes on. The host itself waits only in layout changes and for synchronous writes, and
that time is printed at each request's end (`pool-door: ...: ... on the host for Z ms`). `--moe door=0` turns the VRAM waits off
for a pair on one binary.

**Checks.** Lints in `tests/test-pool-fork.cpp` (every bare RAM pool read, every take, every move, the scheduler's flush);
`tests/test-rampool-fork.cpp` (a held block survives free, ticks and a lend); `--moe verify=4` compares every landed copy-out with
the file; `--moe race-stress=N` keeps copy-outs in flight; list `racestress`.

**Not built from 7.1, and why:**
- *Graphs as entries of the range map.* The graph's own stream order and the lend's wait on that stream give the same protection
  without an entry per graph. It becomes worth building when the callers' whole-scheduler syncs before moves are to be replaced by
  waits on the moved range only (performance rule 6): that is a gain, measured first, not a fix.
- *One merged record.* `g_ranges` and `g_fences` answer opposite questions and each has its tests; merging them changes no wait.
- *Per-block epochs for published blocks (rule 2).* No hole found needs it.

### 7.1 The full plan (2026-12-08 morning; parts not built are named above)

One object, the door, per process: `pool_door` (extends `poolx_ranges` in llama-poolalloc-fork.h; header-only, unit-testable).

**Entries.** `{pool, lo, hi, kind, domain, job, fence}`; pool = a card's alias pool or the RAM pool; kind = R, W or M (M = R and W);
domain = which stream or context does it; fence = an event recorded behind the access on its stream, or none while it is queued,
or "done" for a blocking host access (no entry kept).

**Rule.** Two entries conflict when their ranges overlap, their domains differ, and at least one writes. Before an access starts,
for every conflicting entry still in the door:
1. it has a fence: the new access's stream waits for it on the GPU (`ggml_backend_event_wait`); a blocking host access
   synchronizes it;
2. it has no fence yet (queued): a graph -> its domain's flush hook (the scheduler of that context is synchronized: the door keeps
   one hook per registered scheduler, so the second scheduler is no longer forgotten); a DMA job being queued -> wait until it is
   armed, if the caller holds no lock that job needs; otherwise the access is refused (a copy-out skips, a move retries after the
   caller's lock is dropped).

**Graphs enter.** At launch (the scheduler's fork hook around `ggml_backend_sched_graph_compute_async`, every context): one entry of
kind M for the graph's lend, its KV zone ranges, its draft area; kind R for the tables and for the expert blocks published in its
tables at launch (the published set is what the graph can route to; free and unpublished blocks stay writable, so uploads keep
overlapping compute). Armed with an event recorded on each of its streams after the graph is queued. Retired when that event is
seen passed (at the next step, a sync, or a query).

**Moves.** A move (zone move, keep-hot, room grow/shrink, lend change, KV retype, draft-area change, dense take/give, pool-v2
compaction) is an M entry over both ranges: it waits for every graph, DMA and copy-out over either range by the rule above. The
callers' own `sched_synchronize` calls become unnecessary; they are removed only after the door's measuring lines show the door
waited where they did.

**Copy-outs and uploads.** `copy_out_ready` and `pool_fence_wait` become door queries; `g_fences` becomes door entries of kind R
(the publish of a landed copy-out stays where it is).

**RAM pool.** Same door, pool = RAM pool. An async upload from a RAM block enters kind R on that block, armed with its DMA's fence;
the block may not be evicted, refilled, moved or freed while such an entry is in the door (one predicate `rp_block_free(b)` used
by take_block, rehot, shrink (also the idle path), free_on_card, trim, lend). CPU kernels keep the graph stamps (their reads end
when the split returns on the host).

**Performance rules (user 2026-12-08: "dont make it slow, limit locking or blocking to just needed region and time"):**
1. *Exact ranges, never whole regions.* A graph enters only what it touches: its own lend `[base_off, want_b)`, the KV rows it
   reads and writes (each record's `[0, n_kv)` cells, the rows of its ubatch), the tables of its layers, and the published blocks
   of its layers only (a layer-major chunk graph touches one layer: one layer's blocks, not the cache). An upload enters its one
   block, a copy-out its one block, a move its source and destination runs.
2. *Expert blocks by per-block state, not by range lists.* Each block keeps two words: the fence of the write in flight into it,
   and the graph epoch that last published it. A writer checks the block's epoch against the last finished epoch: O(1), no list
   scan; it waits only when it overwrites a block a running graph can read (the case that must wait today too: pins, cs_done_ev).
   Free and unpublished blocks never wait, so uploads keep overlapping compute.
3. *Short time.* An entry lives until its fence passes, not until the next sync: the door retires passed fences by a non-blocking
   query (`cudaEventQuery` through a fork call) when it scans. A graph's entries end when its event passes, not at the next step.
4. *Waits on the GPU, not on the host.* A stream that must wait (ring, upload stream, evict stream, compute) gets
   `ggml_backend_event_wait` on the earlier fence: the host thread queues on and keeps feeding the cards. The host blocks only for
   a blocking host copy (a move) over an unfinished range, the same place it blocks today (a whole `sched_synchronize`) but now on
   that range's fences only.
5. *No waits under the lock.* The door's mutex is held for a lookup and an insert (a per-pool interval index sorted by start for
   the non-block regions); never while waiting. No new lock on the decode token path: a decode step with no move and no eviction of
   a published block costs one lookup per upload.
6. *Narrower than today.* The callers' whole-scheduler syncs before moves (room_apply, kv plan, kv grow, draft area) are replaced
   by waits on the fences over the moved range only, once the door's lines show it covers them: fewer and shorter waits than now.
7. *Budget, measured.* Door counters (waits by kind, host us, GPU waits, refusals, lock us) in the stats log. Before the merge: a
   token-time pair against t20 in one list (`e2g-passes-split`, `e2g-lm-canary`, Qwen4 1-GPU decode, Qwen3.8 MTP, K3.1 prompt);
   no cell slower beyond noise, door lock time under 0.5% of the step. A cell that is slower blocks the merge until its waits are
   explained and narrowed.

**API (all callers go through these, nothing else touches pool bytes):**

```
ticket door_begin(pool, const range * r, int n, kind, domain, job, flags);   // the rule above; flags: may_refuse, under_lock
void   door_arm(ticket, fence);                                                 // queued behind its fence
void   door_end(ticket);                                                        // a blocking access returned
void   door_graph(sched, ranges, published blocks, events);                     // the scheduler hook
bool   door_block_free(pool, block);                                            // RAM pool and card blocks: nothing in flight on it
```

## 8. Tests and lints

- `test-pool-fork`: a multi-actor simulation with a byte-owner oracle: two contexts' graphs (queued back to back, slow), a ring
  stream, an upload worker, an evict stream, a mover, a RAM pool with readers and eviction. Every read checks the byte's expected
  owner. The old rules fail it (each gap G1-G3 as its own scenario); the door passes with zero wrong reads, and no deadlock in 10^5
  steps.
- Unit cases for the rule: every kind pair, armed or queued, same or other domain, refusal under a lock.
- Lint (source scan): no `ggml_backend_tensor_set/get/copy/memset` on pool tensors in fork code outside the door's wrappers;
  no `ggml_rampool_use_fork` result passed to an async copy without a door entry; every graph launch passes the hook; every mover
  calls door_begin with kind M.

## 9. Verification

- One build (t21) of `pool_door`. Run list on one binary: `e2g-lm-canary` x6 (29b, day power), `e2g-passes-split` x6 and
  `e2g-ps-canary` x2 (41, 42), `e2g-off-canary`, `qwen4-1gpu-8g-ram32g-canary-nodraft` x2, Qwen3.8 MTP draft cell (context B),
  then the same at -pl 100 for the night-only crashes, two cards as the failing rows.
- Measuring lines: `pool-door: graph waits N (us), DMA waits, copy-outs refused, RAM blocks kept for a DMA`; token time per cell
  against t20 in one list (`e2g-passes-split`, `e2g-lm-canary`, Qwen4 1-GPU decode): not slower beyond noise.

## 10. Order of work

1. Door core + the simulation test (header only), old rules shown failing.
2. Graph entries (scheduler hook, both contexts) and movers through the door (G1).
3. RAM pool: DMA reads enter, `rp_block_free` everywhere (G2).
4. Fold g_fences and copy_out_ready into the door (G5), pad zeroing (G3), state paths (G4).
5. Lints. Build t21, run list, then remove the callers' redundant syncs only where the door's lines show it covered them.
