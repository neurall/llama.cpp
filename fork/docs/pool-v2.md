# The expert pool

How the experts of a model share the video memory of a card, and the newer way to place them (`--moe pool-v2=1`, off by default).

## What the pool is

A model with experts (mixture of experts) uses only a few experts per token. The pool keeps the ones that are used most on the card, and
the others stay in RAM or on the drive.

Each card has one pool: one buffer, made once at the start from the free video memory less a reserve for the driver. Nothing is allocated or freed after that.
Three users share it:

    [ graph memory ][ KV cache ][ experts ]

The graph memory and the KV cache take blocks from the experts and give them back. How the KV cache does it is in [kv-grow.md](kv-grow.md).

## Blocks and size classes (the default)

An expert has up to three parts (its *up*, *gate* and *down* matrices). They lie next to each other in one block. Experts of the same size form a *class*, and every
class is a row of equal blocks, so an expert's address is `start of the class + number of the block x size of the block`.

Rules (`src/llama-poolalloc-fork.h`):

* A table names the owner of every block: a layer, free, lent to a graph, KV cache, or a user of its own such as the driver's reserve. A change of owner is all that happens
  when memory changes hands.
* A new expert takes a free block of its class. If there is none, it takes the block of the coldest expert that may leave.
* An expert may not leave while a running graph can read it or while its upload is on the way.
* A block also holds the few bytes that a matrix kernel reads behind the last row.
* A graph's memory and the KV zone end on block edges, so a block is never half taken.

### The cost of classes

Many models mix quantizations, so their experts have many sizes (Qwen3.8 IQ3_S has 7). During a long prompt every layer passes through the pool. A layer that finds
no free block in its own class takes the bytes of another class, and hot experts leave although colder ones exist elsewhere. They must be uploaded again when the answer
starts.

## Pool v2: one heap, no classes

`--moe pool-v2=1` replaces the classes with one heap per card, ordered by heat:

    low end                                                                     high end
    [ graph memory ][ KV cache ][ coldest experts ........................ hottest experts ]

The graph memory and the KV cache grow from the low end, so what they take is always the coldest.

### Addresses

The kernels step through experts by a fixed distance. In v2 that distance is not a block but a small *unit*: the least common multiple of 16 bytes and the block sizes of
the expert's quantizations (`pv2_shape_of`), a few kilobytes at most. The table on the card holds each expert's start in units, `-1` for an expert that is not on the card. So
experts of any size can lie next to each other. Layers with float experts keep whole blocks as their unit.

### Where an expert goes

The *target* of an expert is the place it would have if every hotter expert lay above it. A new expert takes, in this order (`pv2_place`):

1. the free gap nearest to its target, within reach of it;
2. the place of the coldest expert that is colder than the new one and whose place, with the free bytes beside it, is large enough;
3. a window over several colder experts.

A hotter or equally hot expert never leaves for a colder one. An expert whose upload is on the way, or that a running graph can read, never leaves.

### During a prompt and after it

* While a prompt runs, an expert with no place near its target takes the place of the coldest expert of the whole heap.
* When the answer starts, the free places are filled with the hottest experts that are not on the card.
* The graph memory and the KV zone hold stretches of bytes, not blocks. An expert that reaches into such a stretch leaves first, or moves to the place of a colder one.

### Limits

It works on one card, and only where the kernels can step by units (the CUDA and HIP backends say so; Vulkan does not). Elsewhere the switch does nothing, and the
log gives the reason (`pool-v2=1 is off: ...`). The default is still the pool with classes.

## Heat

Heat says how soon an expert will be needed again. It comes from

* counts from earlier use, kept beside the model's settings, or a map that ships with the program for known models;
* what this request used in its last tokens.

At the start of an answer the uses of the request itself count more.

## How it is tested

* `test-pool-fork`: the rules of the pool with classes, on random pools, with many threads and a shadow copy of the memory.
* `test-poolv2-fork`: every placement of v2 is compared with a brute-force search. With `--sim` it replays recorded heat and prints how many experts were lost and how much of
  the memory is stuck in gaps.
* `test-backend-ops -o MUL_MAT_ID -p unit`: experts at unit offsets with gaps between them, for every quantization in use.
* `--moe verify=1` on a card: every expert is read back and compared with its original.
