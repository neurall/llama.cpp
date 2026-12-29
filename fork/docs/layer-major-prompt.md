# Layer by layer: long prompts on models larger than RAM

How a long prompt is computed so that the experts come from the drive once. Setting: `--moe layer-major` (the planner decides by itself).

## The problem

A long prompt does not fit into one graph, so it runs in passes of some thousand tokens. Each pass goes through all layers. When the experts do not all fit into RAM, every
pass reads the missing ones from the drive again. With three passes the drive does the same work three times, and the drive is the slowest part.

## The idea

Swap the two loops:

    passes:           for each pass      for each layer   compute
    layer by layer:   for each layer     for each chunk   compute

All tokens of the prompt go through layer 1, then all of them through layer 2. The experts of a layer are read once and used for every chunk.

The result is the same calculation. A layer needs the K and V of earlier tokens *of its own layer* only, and these are ready because the chunks of a layer run in order.

## What has to be kept

* **Hidden states.** Between two layers the state of every token of the prompt is parked: one row per token, in pinned RAM. Models with hyper-connections have several rows per token. The
  space comes from the [RAM pool](rampool.md) and goes back when the answer starts.
* **KV cache.** It is made for the whole prompt at once, as in [kv-grow.md](kv-grow.md).
* **The view of each chunk.** The first layer finds the cells for each chunk. Later layers must see the same cells again, so the memory keeps the view of each chunk and
  replays it. A kind of memory that cannot do that uses passes.

## Groups

* A **group** is one or more layers in a row on one card that run together. When a layer's experts fit on the card with room for the next layer's, they are uploaded once and the
  next layer's follow while it computes. When they fit alone, the next upload waits. When a layer is larger than the free space, its experts pass through for every chunk, from RAM.

There is also a variant that runs each layer in two **halves**: first the attention for all chunks, then the experts in larger chunks, so that the experts are uploaded fewer times. It is off (`--moe
lm-experts=1` turns it on), because it still fails on some models.

## When it is used

The planner compares the two ways for each prompt and takes the faster one:

1. A prompt that fits into one pass uses that pass.
2. If all experts are in video memory and RAM, or if the RAM pool can keep all that the drive delivers, passes are used. They need fewer graphs.
3. Otherwise two estimates are compared:
   * **layer by layer** (`estimate_layermajor_time`): for each group the longest of drive, upload and compute, plus the fixed cost of each graph;
   * **passes** (`lm_passes_time`): the same parts for each pass, with the experts that push each other out of RAM and are read again.
4. Both estimates are corrected by what earlier prompts really took. One prompt changes a correction by a limited amount.

With no graphics card and a model larger than RAM, the prompt always runs layer by layer.

The log has one line per prompt that starts with `DECISION layer_major`. It gives the rule, both estimates in ms per token, the bytes on the drive and the way that was taken.

## Models

The graph code of a model must be able to run a part of its layers. The list is in `llm_arch_caps_fork` (`src/llama-arch.cpp`, `FORK_CAP_LAYERS`), and a test compares it with the model files.
Three kinds are used only when `--moe layer-major` is given: DeepSeek V4.1, GLM 5 Next with a shared indexer, and Kimi K3.1. Their output is not yet confirmed to match.

## Settings

| `--moe` key | meaning |
|---|---|
| `layer-major` not given | the planner decides, as above |
| `layer-major=0` | always passes |
| `layer-major=N` | always layer by layer, N layers in a group |
| `layer-major=auto` | the planner decides from its estimates, also for the models that need the setting |
| `lm-chunk=N` | at most N tokens in a chunk (for tests) |
| `lm-experts=1` | the two halves described above |
| `lm-check=2` | each prompt takes the next way in turn, to compare them (for tests) |

## Where it is in the code

| file | what |
|---|---|
| `src/llama-layermajor-fork.h` | groups, chunks, both estimates, the order of the steps |
| `src/llama-lmhalf-fork.h`, `src/models/lm-half-fork.h` | a layer in two halves, and the dense part over two cards |
| `src/llama-lmcarry-fork.h` | rows that a later layer reads from an earlier one |
| `src/llama-context.cpp` | `decode`: the decision and the loop |

## How it is tested

These tests need no card and no model.

* `test-layermajor-fork`: the groups, the drive read once, the estimates, and the order: every layer sees every chunk once and in order, and each state that is read was written before.
* `test-lmhalf-fork`, `test-lmcarry-fork`: the halves and the carried rows.
* `test-rampool-walk-fork`: the RAM pool reads each expert once during such a prompt.

On a real model: `llama-perplexity` with `--moe layer-major=0` and with `=1` must give the same number.
