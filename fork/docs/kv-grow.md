# The growing KV cache

How the context (the KV cache) gets its video memory. Settings for users: [fork-knobs.md](fork-knobs.md#context-and-kv-cache).

## What and why

llama.cpp reserves the KV cache of the whole context at the start. With a large context and a short prompt most of that memory is never used, and on a model
with experts it is missing where it helps most: in the cache of experts.

Here the KV cache has no memory of its own. It lives inside the pool, the one large buffer that each card gets at the start, and it takes only the rows
that a request needs. The rest of the pool holds experts, or the layers of a dense model. When a request needs more rows, the coldest experts leave. When it ends,
the blocks go back.

## Layout of the pool of one card

    0                                                                      end of the pool
    [ graph memory: L bytes ][ KV record 1: H cells ][ KV record 2 ] ... [ experts, coldest .. hottest ]

* **Graph memory** (the *lend*): the buffers of the graph that runs now, lent from the start of the pool.
* **KV zone**: directly behind it. One *record* holds one row per cell, and a row holds K and V of every layer on this card. Cell `c` is row `c`. The number of
  cells `H` is the only thing that grows. A model with two kinds of KV cache has two records.
* Records that do not grow with the context (states of recurrent layers) and the rings of sliding-window layers are part of the zone too. A ring grows with
  the request up to its full size.
* **Experts**: everything behind the zone.

The zone starts on a block edge, because the blocks under it are taken whole.

## The rules

1. **Grow at the start of a call, by what the call needs.** `H` = cells in use + tokens of the call, rounded up to whole pads of 256 cells, because the attention
   reads whole pads. An answer may round up further (up to 2048 cells) where building its graph again costs more than reading the spare cells. The size is set before the
   cache looks for free cells, so a call never finds the zone too small in the middle.
2. **Nothing is allocated or freed.** Taking or giving back rows changes the owner of blocks in a table. There is no call to the card's allocator while a request runs.
3. **The coldest experts leave first, down to a floor.** For every size of expert, the pool keeps room for one layer's experts behind the zone. Without that a prompt pass could
   not run.
4. **A larger graph moves the zone.** If a graph needs more than `L` bytes, the rows are copied up by the difference (on the card) and the graph is built again
   with the new addresses. A graph that was built for the old addresses never runs.
5. **Nothing writes into the zone but the KV cache.** An upload into a block that the zone takes is dropped or awaited first. All code that places experts skips the
   blocks of the zone and of the graph memory.
6. **Rows that can be read hold finite numbers.** The rows between the last used cell and the pad are masked, but the attention still reads them, and
   0 x NaN is NaN. Before that they held experts, so they are set to zero.
7. **The zone shrinks only when the bytes have a taker.** A shrink changes addresses, so graphs must be built again. While the pool still has enough free blocks,
   the zone stays as it is.

Without `-c` a request may use what the model was trained for, or what the free video memory holds, whichever is less. For models with experts `-c` is not
used, because a reserve does not exist (`--moe kv-auto-ctx=0` makes it a limit).

## When the KV cache does not fit

The planner picks the first step that holds the request (`--moe kv-fallback=LIST` names the steps that are allowed):

| step | K and V | where |
|---|---|---|
| 1 | f16 | pool |
| 2 | q8_0 | pool |
| 3 | q4_0 | pool |
| 4 | as in the step before | RAM, layer by layer |

Steps 2 and 3 convert the rows in place. A request that fills up moves down the list, never back. A later, shorter request goes back to f16. With experts, each step is taken when the experts
are already at their floor. A pass that is refused although the numbers say that the request fits is tried in smaller pieces first.

Q8_0 and q4_0 lose a little precision. `--moe kv-fallback=none` allows f16 only; a request that does not fit is then refused with the numbers.

## Several users

With `-np N` all users share one record. The zone counts cells, not owners. A user who leaves makes free cells between those of the others; the next call fills these
first, so the zone grows only by what they cannot hold. The attention of a user masks the cells of the others.

Separate caches of a fixed size for each user (`--no-kv-unified`) cannot grow in the pool.

## Dense models

A dense model uses the same pool and the same zone. In place of experts the pool holds the weights of whole layers, and a layer moves to RAM when the KV cache needs its place
and step 3 was not enough.

## When it is not used

The KV cache gets its usual fixed reserve when flash attention is off (V is then stored in another order), when K and V have different types, when the KV cache is not on a
graphics card, or with `--moe kv-tail=0`. The server log says which reason applies.

## Where it is in the code

| file | what |
|---|---|
| `src/llama-kvzone-fork.h` | where the zone lies, how many cells it has, the checks of the layout |
| `src/llama-kvtier-fork.h` | the steps f16, q8_0, q4_0, RAM and which one a request gets |
| `src/llama-kvpad-fork.h` | how many cells the graph of an answer reads |
| `src/llama-kvborder-fork.h` | finds writes outside a graph's own rows (`--moe kv-border`) |
| `src/llama-moecache-fork.cpp` | `llama_moe_cache_kv_tail_grow_fork` and the functions named `kv_*`: the zone in the pool |
| `src/llama-kv-cache.cpp` | the record and its views |

## How it is tested

These tests need no card and no model. They run the same functions as the engine.

* `test-kvtier-fork`: every step can be reached, only allowed steps are used, a running request never goes back up.
* `test-kvpad-fork`: the number of cells a graph reads, for one user and for several.
* `test-kvborder-fork`: finds a write outside the rows of a graph, a change between two graphs and a pad row that is not zero.
* `test-kvrot-fork`: a row that went through the conversions reads back as it was written, up to the precision of its types.
* `test-ctx-grow-fork`: the sizes that are tried for a request longer than the context.
* `test-pool-fork`: blocks taken and given back by many threads at once, on random pools.

On a card, `--moe verify=1` compares every cached expert with its original, and `--moe poison=3` fills free bytes with NaN so that a read of an unwritten row shows. See
[race-hunting.md](race-hunting.md).
