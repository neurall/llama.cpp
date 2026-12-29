# The RAM pool

How a model that is larger than video memory and RAM together is run from the drive. Setting: `--moe rampool` (on by itself when it is needed).

## What and why

Without it the operating system decides what stays in RAM. It keeps whole parts of the file in the order they were read, so cold experts of the first layers fill
the RAM and hot experts of the last layers are read from the drive again and again.

With it there are three places, and heat decides who is where:

| place | what it holds |
|---|---|
| video memory | the hottest experts ([the expert pool](pool-v2.md)) |
| RAM pool | the next hottest |
| drive | everything; the file is never changed |

The pool is made of memory that is *pinned*: the cards can copy from it directly at full speed. The experts are read past the system's file cache, so no second copy fills the
RAM.

## When it is on

It is on when a model with experts is larger than the RAM that can be pinned and the expert cache is used. The weights that are not experts are pinned first. The rest of the RAM, less a reserve
for the system, becomes the pool. `--moe rampool=0` leaves the experts to the system's file cache. The start log shows the size of the pool, how long it took to fill, and the
speed of the drive.

## Parts

* An **element** is one matrix of one expert. Its record holds the file, the position in the file and its block.
* A **block** holds one element. Blocks of the same size and quantization form a class.
* A **table** per tensor gives the block of each element, or nothing when it is not in RAM.
* **Readers** are threads that read from the drive. At the start the program measures which request size and how many requests at once the drive likes best.

## The rules

1. **Load before use.** Before a kernel runs, all elements that it needs are asked for in one call. The ones that are missing are read side by side, then the kernel starts.
   No kernel waits for the drive in the middle.
2. **Every element that is needed gets a block.** To refuse one would mean a slow read through the system instead.
3. **Who leaves.** The pool looks at 64 blocks of the class and takes the one that is expected back last. The estimate uses the last visits of each expert (the median of the gaps between them)
   and how often it was used in all runs.
4. **Who may not leave.** An element that this graph or the one before it asked for, and one that a copy to a card still reads.
5. **One place per expert.** When a card has an expert, its block in RAM becomes free. When the card drops it, the bytes are copied back to RAM. So the drive is not asked
   for something the computer already had.
6. **One writer.** One function writes into blocks, and only into the block that it owns.
7. **Bytes behind the last row.** Some kernels read a little past a matrix. The block holds those bytes too, the same ones as in the file.

### Reading ahead

* **Prompt:** the order of the layers is known, so the readers fetch the next layers while a layer computes. A long prompt runs layer by layer so that each expert is
  read once and not once per pass: [layer-major-prompt.md](layer-major-prompt.md).
* **Answer:** the program guesses which experts the next layer will use and reads them early. A guess is on *probation*: its block can be taken again before those of experts
  that were really used.
* **Neighbours in the file** are read with one request when that is faster than several small ones.

### Filling at the start

The pool reads the experts that are expected first, in the order of the file, because that is the fastest order for a drive. Experts that go to a card right away
are left out. The server can already answer while the pool fills; the first request is then slower.

### Growing and shrinking

The pool grows when the computer has more free RAM than at the start and gives memory back when other programs need it.

## What the log shows

Lines that begin with `rampool:` give, for each request: how many elements were asked for, how many were in RAM, how many bytes came from the drive, how long the
kernels waited, and how many elements were read a second time and why. Many second reads mean that the pool is too small for this prompt.

`GET /moe/stats` shows the same for the running server.

## Where it is in the code

| file | what |
|---|---|
| `ggml/src/ggml-rampool-fork.h`, `.cpp` | the pool: records, blocks, readers |
| `ggml/src/ggml-rampool-tune-fork.h` | how many readers, which elements the fill picks |
| `ggml/src/ggml-read-fork.h` | direct reads from the drive |
| `src/llama-readruns-fork.h` | joins neighbours in the file into one read |
| `src/llama-moecache-fork.cpp` | heat (`vis_next`), budget (`rp_setup`), reading ahead |

## How it is tested

No card and no model is needed; the tests make a small file whose bytes name their element.

* `test-rampool-fork`: grows and shrinks the pool; every element still holds its own bytes.
* `test-rampool-fill-fork`: which elements the fill picks.
* `test-rampool-walk-fork`: a prompt that walks through the layers reads each element from the drive once.
* `test-rampool-answer-fork`: reading ahead during an answer never pushes out an element that is in use.
* `test-readruns-fork`, `test-rowread-fork`: small reads become large ones and nothing is missed.
