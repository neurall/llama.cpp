# The planner

Before a prompt or an answer runs, the program decides how: on which cards, in which passes, and where the experts are computed. This page gives the rules.

## Principles

1. **Decide by total time.** Every way to run a prompt has an estimate in milliseconds. The lowest wins.
2. **Measure, do not assume.** The speed of each card, link and drive and of the RAM is measured on the computer it runs on. A value that was not measured is
   *missing*. It never counts as zero, because a free upload would always win.
3. **What really happened counts more than the estimate.** The time of a way at this prompt size replaces its estimate for later prompts of about that size.
4. **A refused pass is made smaller, never repeated as it was.** Later prompts know the limit.
5. **Say why.** Every decision is one line in the log: `DECISION <name>: ...` with the numbers it used.
6. **Pure functions.** The formulas are in header files with no card and no model in them. The tests call the same functions as the engine.

## At the start

| decision | rule |
|---|---|
| placement (`DECISION placement`) | Does the model fit into video memory? Then the choice is between one card, whole layers on each card, and every matrix cut over the cards. If it does not fit: the expert cache for a model with experts, or whole layers in RAM for a dense model. |
| pass size (`ubatch`) | The largest pass whose graph fits beside the KV cache. |
| RAM (`dense_ram`, RAM pool) | What is pinned, and whether the [RAM pool](rampool.md) is needed. |
| features (`features`) | Each optional feature makes a bid: the time it would save and what it needs for that. The best bid is taken, its saving is subtracted, and the others are asked again. A feature with no measurement behind it makes no bid. |

## For each prompt: where the experts are computed

A pass can treat the experts that are not on the card in several ways:

| way | what happens | good for |
|---|---|---|
| full stream | all missing experts are uploaded while the layers compute | long passes: nearly every expert is needed |
| router path | each layer waits until its experts are chosen, then uploads only those | medium passes |
| decode chain | missing experts are computed on the CPU or uploaded, side by side | short prompts |
| prediction | likely experts are uploaded before they are chosen | medium passes with a good guess |
| mix | a slower card computes the experts that it holds, the others are streamed | several cards |
| layer parallel | every card computes its own layers in turn | several cards that hold most of their experts |

The estimates (`src/llama-estimate-fork.h`) use the same few numbers: bytes to upload, bytes only on the drive, link and drive speed, compute per token, CPU speed. Work that runs side by side
counts as the longer part, work that must wait is added.

A way that pushes experts off the card is charged for bringing them back, as far as they will be needed again.

## For each prompt: how many passes

* The size of a graph is a straight line: a fixed part plus bytes per token, fitted to the sizes measured so far (`src/llama-passplan-fork.h`).
* The largest pass is the one whose graph fits in front of the KV cache *at the end of the prompt*.
* Passes are equal in size. A nearly empty last pass would upload all experts for a few tokens.
* The length is rounded to 128 tokens, where the kernels fill the card best, if that does not cost another pass.
* If a layer's experts do not fit beside the graph, the layer is cut into parts. More parts allow longer passes but cost time; the planner picks the fewest within 1% of the best time.
* If the estimate leaves only the smallest pass but a larger one ran under the same conditions, the larger one is used.
* If the experts are on the drive, passes are compared with [layer by layer](layer-major-prompt.md).

## Several cards

Three ways to share a prompt (`src/llama-splitplan-fork.h`, `src/llama-dsplit-fork.cpp`):

* **Tokens.** Every card computes the dense part of a layer for its own range of tokens. The experts of all tokens are computed by the card with the fastest link, or shared by number.
* **Experts.** Each card computes a part of the experts of a layer.
* **Layers.** Each card computes its own layers, and the passes overlap when nothing has to be moved.

The shares are set so that the cards finish at the same time. For card *i* with fixed cost *k* and cost *a* per token:

    k_i + tokens_i x a_i = the same time for every card

*a* holds the card's compute and what must cross its link for each token. A card gets nothing if even a small share would make it the last to finish. The shares start from the measured speeds, and
each pass corrects them by its real times. When the cards are within the noise of each other, nothing moves.

The split needs copies of dense weights in the pool. The time to fill these copies is part of its estimate. It is used only when it is faster than one card at this prompt size.

## For the answer

* **CPU threads.** The start value is the number of real cores. The program then compares it with half as many, token by token, and changes only when the difference is larger than the noise. Reads from
  the drive and tokens during a refill of the cache are left out.
* **CPU or upload.** For each layer the missing experts are shared between the CPU and an upload so that both finish at the same time.
* **Speculative answers.** A draft or copying from the prompt is used while it saves time, and stops when too many guesses are rejected.

## How it is tested

| test | what it checks |
|---|---|
| `test-estimate-fork` | each estimate from numbers made by hand, and whole simulated computers |
| `test-pp-decide-fork` | the real decision on simulated computers: prompts from 16 to 64k tokens, where the best way changes and whether the planner changes with it |
| `test-planner-ppdi-fork` | recorded decisions of real runs, replayed through the present code. A pick that is clearly slower than the best measured way fails the test |
| `test-planner-replay-fork` | recorded requests in their order, from an empty state |
| `test-estimate-replay-fork` | the estimates against the measured times in a server log |
| `test-split-fork`, `test-passbalance-fork` | the shares of the cards |
| `test-pass-fork` | pass sizes, limits and refusals |
| `test-featbid-fork` | the bids of the features |

After a change to a formula, run these first. They take seconds and need no card.

To compare the ways on your own computer: `--moe pp-check=2` runs each prompt size on the planner's choice and on each other way in turn, `--moe pp-path=NAME` forces one way (`stream`, `mix`, `chain`, `dec`),
and `--moe dense-split=0|1` forces one card or the split.
