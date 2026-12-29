# Features, internals and known limits

What `sparky` can do and how to use it. Every switch with its default is in [fork-knobs.md](fork-knobs.md). The second half of this
page keeps the measurements that were made when each feature was added; they are older than the current release and are marked so.

- [One program](#one-program)
- [Commands in a chat](#commands-in-a-chat)
- [Pictures and clips](#pictures-and-clips)
- [Speech](#speech)
- [A context that sizes itself](#a-context-that-sizes-itself)
- [Several users at once](#several-users-at-once)
- [Stored prompts](#stored-prompts)
- [Draft models and copying](#draft-models-and-copying)
- [Expert models larger than the card](#expert-models-larger-than-the-card)
- [Dense models](#dense-models)
- [Kernel files](#kernel-files)
- [Turning things off](#turning-things-off)
- [How the parts work, with the measurements of their time](#how-the-parts-work-with-the-measurements-of-their-time)
- [Known limits and next steps](#known-limits-and-next-steps)

## One program

`sparky` is the server and the command line in one file.

```sh
sparky                                      # a server without a model: it prints its address, models are loaded from the chat
sparky -m model.gguf --port 9931            # a server with this model, OpenAI-compatible, with a chat page
sparky -m model.gguf                        # a chat in the terminal
sparky -m model.gguf -p "hello"             # an answer in the terminal
sparky -sint --models-dir /models --port 9931   # a server for a folder of models, with chat commands
```

- **`--port`, `--host`, `--models-dir`, `--models-preset` or `-sint` makes it a server.** Without one of them, and without the word `serve`, options start the command line. With no
  options at all it is a server.
- The default address is `127.0.0.1`, port 9931. Only your own computer reaches it. `--host 0.0.0.0` opens it to others.
- **`-m` takes several files** with commas between them: a text model and the file that lets it see or hear, or all files of a picture
  model. The order does not matter.
- `sparky help` lists the other commands (`serve`, `cli`, `download`, `version`, ...), `sparky help all` also the tools (`bench`,
  `quantize`, `perplexity`, ...).
- **Old names still work.** A link called `llama-server`, `llama-cli`, `llama-bench`, `llama-completion`, `llama-perplexity` or
  `llama-quantize` behaves like that program: `ln -s sparky llama-server`.

## Commands in a chat

A server started with `-sint` carries out commands that stand at the start of a chat message. It is off by default, and on when `sparky` is
started without options. The commands work from the built-in page and from every program that can chat.

A command stands between two separators. The separator is `..`; `-ssep "::"` changes it. More than one command can follow each other. The
rest of the message goes to the model, which never sees the commands. A setting holds for the rest of that chat.

| message | what happens |
|---|---|
| `.. models ..`, `.. loras ..` | lists the models or LoRAs in the folder, with their short names |
| `.. gemma-4 .. Hello` | loads the model with this short name. It gets the whole chat so far |
| `.. -m /models/a.gguf .. Hello` | the same with a file name |
| `.. sdxl pixel balloon .. a fox` | a model and two LoRAs by their short names |
| `.. --lora pixel ..`, `.. reload ..` | adds a LoRA; loads the model again without LoRAs |
| `.. https://huggingface.co/….gguf .. Hello` | downloads a model or a LoRA, shows the progress in the chat and gives it a short name |
| `.. stats ..` | free RAM and VRAM, and which models are loaded |
| `.. unload gemma-4 ..` | takes a model out of memory. A name is needed |
| `.. --temp 0.2 -n 500 ..` | settings of this chat: `--temp`, `--top-p`, `--top-k`, `--min-p`, `--repeat-penalty`, `--seed`, `-n`; for pictures `-W`, `-H`, `--steps`, `--cfg-scale`, `--flow-shift`, `--sampling-method`, `--scheduler`, `--negative-prompt`, `--video-frames`, `--fps` |
| `.. --image /pictures/a.png .. What is this?` | gives a file to a model that reads it; also `--audio` and `--video` |
| `.. --mask FILE .. a red hat` | changes only a part of the picture. White in the mask is drawn again. Instead of a file: a box `left,top,right,bottom` in pixels or percent, or `auto` with an editing model |
| `.. extract 3 .. What changed?` | the first, middle and last frame of the last clip. `25%` is every fourth frame, `100%` all |
| `.. frame 45 ..`, `.. s ..` | shows one frame (the first is 1), or the frame that the last answer named |
| `.. set audio ..`, `.. append audio ..` | puts the last sound of the chat on its last clip, or mixes it in. Makes a new clip; needs ffmpeg |
| `@olmo how much is 1+1` | this message goes to another model |
| `ask @olmo how much is 1+1` | the model of the chat gets olmo's answer and replies |
| `.. teach rules @qwen .. make a picture book` | tells a text model which models are here. The commands it writes in its answer then run, in their order |
| `.. add oai https://api.example.com/v1 TOKEN gpt ..` | adds a model of another server with an OpenAI-compatible interface; `none` for no token. Then `@gpt ...` talks to it. `.. remove gpt ..` takes it out |

- **What one model made reaches the next one.** Let one model draw and another describe the picture.
- **Several models stay loaded** when they fit in the free memory. When a new one does not fit, the one used longest ago goes first.
- **Remote models.** The token is stored as plain text in `models.ini` in the models folder. On Linux and macOS the file is set so that only you
  can read it. The remote server gets the messages meant for it.
- **Safety.** Commands are taken from the server's own page and from programs, not from other web sites. When other computers can reach the server,
  a chat can use only files of `--models-dir` and `--media-path`; downloads and adding remote models are refused. A model that was taught the
  commands may name models and settings only: no files, no addresses.

## Pictures and clips

```sh
sparky -m network.gguf,text-encoder.gguf,vae.safetensors -W 1024 -H 1024 -p "a red fox in the snow" -o fox.png
sparky -m network,text-encoder,vae --port 9931 --media-path /pictures
```

| model | makes |
|---|---|
| FLUX.2 klein, FLUX.3 klein, Krea 2 | pictures |
| Stable Diffusion 1.5, 2.1, XL | pictures |
| Wan 2.2 14B | clips from text or from a picture |
| LTX 2.3, LTX 2.5 | clips, without sound |

The licences are the models' own. Read them before commercial use.

- **Files:** give every file of the model in `-m`. Of the two Wan networks (high and low noise) one name is enough when the other file lies beside it.
- **Output:** `-o FILE`; without it the file is named after the date. Clips need ffmpeg to become `.mp4`; without it the command line
  keeps the single frames.
- **Server:** a chat message is answered with the picture or with a link to the clip. The files stay in `--media-path DIR`, else in the
  working folder. Size, steps and the other picture options at the start of the server are the defaults of its requests. Requests run one after another.
- **From a picture:** `-i FILE` starts from a picture (`--strength`, default 0.75) and is the first frame of a Wan clip.
- **Masks:** `--mask FILE` draws only the white part again; everything outside stays as it was.
- **LoRAs:** `--lora A,B` mixes one or more LoRAs into the weights while they load. `--lora-scaled A:0.8,B:1` sets their strength.
  LoHa, LoKr and DoRA files are refused with a message.
- **Step reuse:** from 10 steps on, a step that would change little is taken from the step before. `--moe stepreuse=0` turns it off; the number is the allowed
  difference in percent (default 10).
- **Several cards** share a step when that is faster. **Small cards:** weights that do not fit wait in RAM and are sent when their turn comes.

All options of the command line: `sparky -m FILES --help`, and [fork-knobs.md](fork-knobs.md#pictures-clips-and-speech).

## Speech

```sh
sparky -m Kokoro-82M-F32.gguf,mmproj-Kokoro-82M-F16.gguf -p "Hello" -o hello.wav
```

On the server: `/v1/audio/speech` makes speech from text, `/v1/audio/transcriptions` makes text from speech, with a model that can do it.

## A context that sizes itself

- **No `-c` is needed.** The KV cache (the memory of the conversation) starts small and grows with each request, also in the middle of an answer.
  After the request the room goes back to the weights.
- **When the card gets full** the KV cache is packed to Q8 in place, then to Q4. RAM is the last step.
- `-c N` is a limit for dense models. For expert models it is ignored; `-ccap N` limits the automatic context of every model.
- `--prefer quality` never packs to Q4. `--moe kv-fallback=LIST` names the steps that are allowed.
- It needs flash attention (the default), the same type for K and V, and a GPU. Otherwise the context has a fixed size, as in llama.cpp.

## Several users at once

- `-np N` serves N requests at the same time. The default is 1.
- **One KV cache for all of them, and it grows.** Each user can use the model's full context as long as the memory holds what all of
  them really use. No fixed share is set aside.
- **Each user's attention reads only that user's part.** `--moe kv-rows=0` turns this off.
- **The same start is computed once.** Requests that run at the same time and begin with the same text share it from 256 tokens on. Put the
  shared text (system prompt, tool list, document) first and the date, the user's name or the question last.
- `--no-kv-unified` gives every user a fixed part again.
- `--moe answer-pause=MS` reads a long prompt in pieces, so that the answers of other users stop for about MS milliseconds at most. Everybody
  finishes a little later, so it is off by default.

## Stored prompts

The server keeps finished prompts in RAM and starts the next request from the longest one that fits.

- **A system prompt that many chats share is stored once.** Prompts are stored in parts, and prompts with the same start use the same parts.
- **The limit is automatic:** RAM that nothing else needs. Experts that need the RAM get it back. `--cache-ram N` sets a fixed limit in MiB, `0` turns the store off.
- `--cache-disk DIR` saves prompts that leave the RAM and loads them again, also after a restart (experimental).

## Draft models and copying

A draft model proposes the next tokens and the big model checks several of them in one pass. Copying proposes text that already stands in the
prompt or in an answer. Both can work in the same answer.

- **Copying is on by default** (`--moe spec-copy=0` turns it off).
- **A draft model beside the model is found by itself**, measured, and unloaded when it does not pay (`--moe spec-auto=0` turns this off).
  `-md FILE` names one yourself.
- The number of proposed tokens follows the measured speed. `--moe spec-depth=N` fixes it.
- A draft can slow long prompts. `--prefer input` puts the prompt's time first.

## Expert models larger than the card

Expert (MoE) models use only a few of their experts for each token. The experts in use live in the VRAM, the CPU computes the others at the same time,
and a long prompt sends the missing ones to the cards in large passes.

- **Experts that do not fit in RAM either** stay on the SSD. The often used ones are kept in a pool in RAM (`--moe rampool`, automatic).
- **Several SSDs:** `--multissd DIR,...` names folders on other drives with copies of the model's files. Reads are shared between the drives (Linux).
- **The first runs of a model are slower.** Which experts are used most is learned and kept in the state file. Maps that come with the release
  in `hotmaps/` give a warm start.

## Dense models

Dense models (without experts) use the same memory pool. They get the growing context, copying, drafts and large prompt passes too.

- **A model that does not fit the card:** weights of its card layers leave the card while a long prompt is read, so that the passes can be larger, and come
  back for the answer. This needs enough free RAM for the whole model; otherwise the layers stay where they are and the log says so.
  `--moe dense-layers=stay` keeps the layers fixed.
- **Weights that wait in RAM are sent ahead** of their use (`--moe dense-prefetch=0` turns it off).
- **Several cards:** the server measures at the start whether whole layers on each card or every matrix cut over the cards is faster for answers. It
  can read the prompt one way and write the answer the other way. `--moe dense-halves=0` never cuts.
- `--moe dense-pool=0` gives dense models the fixed memory layout of llama.cpp.

## Kernel files

The compiled GPU programs of all supported NVIDIA and AMD cards are packed in one file, `kernels/kernels.zst`. The first start on a card unpacks only that
card's part, beside the file or in your cache folder when that place is not writable. The log says `first start on this card`. Later starts
use the unpacked files.

## Turning things off

`--fork off` gives the behaviour of llama.cpp for text models: no cache of experts, no pool, no copying, no automatic draft and no tuning.
The switches for single parts are in [fork-knobs.md](fork-knobs.md#which-switch-do-i-want).

# How the parts work, with the measurements of their time

The numbers below were measured when each part was new, with the release named in the text. They show what a part brings, not the speed
of the current release. Newer tables: [perf-history.md](perf-history.md).

### Pinned weights (automatic when the model fits in RAM)

Added in release b11341. When a part of the model stays in RAM and the model fits in the RAM that is
free at startup, the weights are loaded into pinned (page-locked) memory instead of memory-mapping
the file (`--load-mode mmap` turns it off).
The GPUs then read experts straight from RAM by DMA, for prompt processing and for the cache's
uploads during decode. At first only the server did this; now the command line and the tools do it too.

| 2x RTX 3090, model in RAM | mmap | pinned |
|---|---|---|
| GLM-5.3-Flash: 12k prompt processing t/s | 180 | **262 (+45%)** |
| GLM-5.3-Flash: 12k decode t/s | 15.6 | 16.3 (+5%) |
| GLM-5.3-Flash: chat decode t/s | 20.4 | same (decode isn't limited by uploads) |
| Qwen3.8-Flash-Next: 12k prompt processing t/s | 372 | **538 (+45%)** |
| Qwen3.8-Flash-Next: 12k decode t/s | 38.4 | 42.3 (+10%) |
| GLM-5.3-Flash: startup until the server answers (model in page cache) | 38 s | ~100 s |

**Why it is the default:** the extra startup is paid once, every request after it is
faster. On GLM-5.3-Flash it costs ~60 s more at startup and saves ~22 s on every 12k-token
prompt (12,302 tokens at 179 vs 261 t/s) plus a few seconds per chat reply, so it pays back
after about 3 long prompts; a server usually runs for hours. To keep mmap
(faster startup, RAM stays free for other programs):

```sh
sparky -m model.gguf --port 9931 --load-mode mmap
```

Pros: much faster prompt processing, slightly faster decode, and no page-fault stalls on the
first requests (the whole model is read once at startup).
Cons: startup takes longer (pinning ~100 GB runs at the NVIDIA driver's speed, ~2.5 GB/s),
and the model's RAM stays locked while the server runs (other programs can't use it).
Models bigger than the free RAM are pinned as far as the RAM reaches. Their other experts are read from the
SSD into a RAM pool when they are needed (`--moe rampool`, see [rampool.md](rampool.md)).

### Persistent hot experts

Added in release b11391. The expert cache saves how often each expert was
used (lifetime activation counts, ~50 KB per model) in the state file (`~/.cache/llama.cpp/moe-state.ini`); the next start
preloads each layer's most-used experts into VRAM before the first request, instead of warming up
over the first answers. Measured on GLM-5.3-Flash, first request after a restart: decode +4-6%
(20.5-20.9 -> 21.8 t/s), cache hits +2-4 points, short-prompt processing ~3x (5.6 -> 17 t/s, its
experts are already on the GPU). Steady-state speed is unchanged.

- `--moe state=FILE` uses another state file, `--moe state=0` turns it off.
- A GGUF can carry the counts itself (u32 array `moe_cache.expert_usage`, n_layer x n_expert);
  it is used when there is no local profile yet. The model file is never written to.
- `--moe recent=N` sets how many recent tokens the cache scores by (default 64). `--moe stay-bonus`
  (a bonus for experts already in the cache) is off by default: +1.6% measured at 0.3, within noise.
- Tried and dropped: uploading a long prompt's hot experts right after it. It raised the hit
  rate (67% -> 72%) but the extra uploads compete with decode (32-token answers -6% to -20%);
  the prefill preheat below does it device-to-device instead.

### Prefill preheat

Added in release b11397. While a long prompt is processed, the experts it uses are copied to the
GPU anyway (for the offloaded matmuls). The expert cache now keeps the prompt's most-used ones
from those copies, device-to-device (no extra PCIe traffic), in place of cached experts the prompt
used less. Decode after the prompt then starts with the prompt's experts in VRAM. GLM-5.3-Flash,
12k-token code prompt then 256 tokens, 1 GPU: decode 13.5 -> **15.3 t/s (+12.7%)**, cache hits
43% -> 55%; prompt processing -1%; short answers and chat unchanged.
`--moe adopt=F` = share of a layer's slots that one prompt batch may replace (default 1.0, 0 = off).

### Global expert pool

The expert cache used to give every layer the same fixed number of slots. Some layers spread their traffic over many experts, others use a few very often, so part of every layer's share held cold experts while busier layers missed. Now the cache of a GPU is one pool of blocks per expert size (one block = one expert's up, gate and down weights). No block belongs to a layer: a missed expert takes a free block, or the block of the lowest-scored cached expert of any layer with the same expert size. Layers end up with as many experts as earn their place (OLMoE, 35% of the experts in VRAM: 17 to 26 per layer instead of 22 each). Scores of different layers are compared on one scale (the busiest expert of any layer); per-layer scales starved layers with a few hot experts.

It helps most where VRAM is tight, which is where 8 and 16 GB cards are. Same binary, `--moe pool=0` (fixed slots per layer) vs the default pool, 400-500 generated tokens, n=3-4:

| model, share of experts that fit in VRAM | t/s fixed slots | t/s pool | cache hits fixed slots | cache hits pool |
|---|---|---|---|---|
| Qwen3.8-Flash-Next (12-layer test copy), 20% | 132.5 | 137.3 (+3.6%) | 80.2% | 83.1% |
| Qwen3.8-Flash-Next (12-layer test copy), 25% | 138.6 | 141.5 (+2.1%) | 83.6% | 85.5% |
| MiMo-V2.6-Flash 3-bit (12-layer test copy), 25% | 94.9 | 97.8 (+3.1%) | 71.7% | 73.4% |
| OLMoE-1B-7B, 35% | 177.5 | 181.7 (+2.4%) | 78.3% | 79.3% |
| GLM-5.3-Flash 3.0-bit, all free VRAM (2x RTX 3090), n=2 | 20.31 | 20.23 (same) | 72.9% | 73.3% |
| MiMo-V2.6-Flash 3-bit, all free VRAM (2x RTX 3090), n=2 | 32.70 | 32.44 (same) | 83.6% | 83.8% |

With most of the model in VRAM there is little to gain and nothing is lost within noise. The test copies keep the first 12 layers of the real model so a run takes minutes. `--moe pool=0` turns the pool off; with the predictor on (`--moe predict=1`) the fixed slots are used.

### Hot layers on the GPU with the slower link

With two GPUs where one sits in a slower slot (here x4 at 6.4 GB/s next to x16 at 25.5 GB/s), every cache miss on the slow card costs four times as long to upload. `--moe layer-heat=1` puts the layers whose experts are used most unevenly (their caches hit most) on the slower card and the rest on the faster one, with the same number of layers per card. It reads the usage counts saved by earlier runs (`~/.cache/llama.cpp/moe-state.ini`), so the first run of a model is placed as before. GLM-5.3-Flash 3.0-bit, 2x RTX 3090, n=2: 20.44 -> 20.62 t/s, cache hits 74.1% -> 75.6%. Off by default; for research only.

### MTP (multi-token prediction)

Added in release b11327: Qwen3.8-Flash-Next MTP from PR [#28243](https://github.com/ggml-org/llama.cpp/pull/28243)
([@danielhanchen](https://github.com/danielhanchen)), GLM-5.3-Flash MTP from PR
[#27917](https://github.com/ggml-org/llama.cpp/pull/27917) (timkhronos).

A draft head beside the model is found by itself now. `-md` names one, and the depth is chosen for you:

```sh
sparky --port 9931 -m Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf \
    -md mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf --spec-type draft-mtp
sparky --port 9931 -m GLM-5.3-Flash-GSQ-RCO-3.0bit-q4kattn.gguf \
    -md GLM-5.3-Flash-MTP-Q4_K.gguf --spec-type draft-mtp
```

- MTP heads: Qwen3.8-Flash-Next from [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)
  (`MTP/`, the `shared` files reuse the main model's embeddings); GLM-5.3-Flash from
  [neuralll/GLM-5.3-Flash-MTP-GGUF](https://huggingface.co/neuralll/GLM-5.3-Flash-MTP-GGUF)
  (4.3 GiB, works with any `glm5-next` GLM-5.3-Flash GGUF). We made it: no GLM MTP GGUF
  existed, so `fork/bench/gguf_remote.py` pulls just the MTP tensors out of unsloth's
  UD-Q4_K_XL GGUF with HTTP range requests (~4.3 GiB instead of the whole model) and writes
  them as a draft file; see [`fork/bench/`](../bench/) to rebuild it.
- **Why depth is automatic:** every drafted token has to be verified, and each token picks
  its own experts. Experts that miss the VRAM cache run on the CPU at the same cost per
  drafted token as per generated one, so the best depth depends on how much of the model the
  GPUs hold, not only on how often drafts are accepted. The fork starts from a guess (model
  size vs free VRAM: up to 1x → 3, up to 2x → 2, more → 0; a separate `-md` draft is then not
  loaded at all, built-in MTP layers are kept and measured from depth 0), then measures real
  generation speed and moves the depth up or down in doubles, then by 1, re-checking every
  4096 tokens. The max depth is 2 when the model is bigger than VRAM (the rollback buffers of
  hybrid models are sized by it and cost cache VRAM), 5 when it fits.
- Measured here: Qwen3.8-Flash-Next (1.9x VRAM, 95% cache hits) **57.0 t/s with MTP vs 47.1 without (1.21x)**
  at depth 2. GLM-5.3-Flash (2.3x VRAM, ~70% hits) is slower with MTP (17.6 vs 20.2 t/s), so
  the fork doesn't load the draft there (a warning says so; `--spec-draft-n-max N` forces it).
  More VRAM should make GLM MTP worth it: with 3x 24 GB, GLM is ~1.5x VRAM (less than
  Qwen's 1.9x here), cache hits should reach 90%+ and verifying drafts would cost little CPU
  work (estimate ~1.2-1.3x from MTP); with 4 cards nearly all experts fit. A third card on
  a chipset x4 slot slows cache uploads and prompt processing, not decode.
- Since release b11367: built-in MTP (MiMo-V2.6) is loaded on models bigger than VRAM too, and the
  tuner decides; on MiMo here it keeps depth 0 (no measurable gain).
- The depth tuner keeps its current depth (at first the model-size guess) unless another depth is
  at least 5% faster: early in a reply (the model's reasoning) depths measure near-tied, and
  without that margin noise sometimes picked depth 1 on Qwen (~51 instead of ~60 t/s).
- `--moe spec-depth=N` pins the depth for benchmarks.

## What was in the first releases

The list as it stood then. The parts are still there unless the text says otherwise.

- The GPU expert cache from PR [#27861](https://github.com/ggml-org/llama.cpp/pull/27861)
  (csantiago78), extended with: VRAM-filling auto-size; usage tracking with decay;
  swaps only when the upload pays back; an adaptive swap budget from measured upload
  and token times; the cache published every step (+16% decode on long prompts);
  CPU/GPU overlap within a layer; small batches up to 31 tokens (short prompts,
  speculative verify) through the cache.
- Prefill: experts the prompt selects warm the cache before the first token
  ([@sdroege](https://github.com/sdroege) explored the same idea in the PR thread);
  in big prefill batches, cached experts are copied GPU-to-GPU instead of over PCIe.
- Pinned weights when the model fits in RAM: experts are uploaded by direct
  DMA (prompt processing GLM +45%, Qwen +45%); `--load-mode pin` / `mmap` to choose.
- Persistent hot experts: the cache's usage is saved at shutdown and preloaded at the next start.
- Prefill preheat: a long prompt's hot experts stay in the cache (device-to-device, no extra PCIe).
- Automatic defaults for MoE models bigger than free VRAM (see Run): experts in RAM,
  cache, no repack, prompt passes sized by VRAM. (The fixed 32k context of that time is gone: it grows per request.)
- Startup upload-bandwidth probe that sends prompt processing to the fastest-link GPU.
- Lookahead expert prefetch from PR [#28414](https://github.com/ggml-org/llama.cpp/pull/28414)
  ([@leshchukandrej](https://github.com/leshchukandrej)), `--prefetch-experts-slots N`,
  off by default (slower with the cache on this box; may help without it).
- Scheduler fixes (no host barrier between GPU splits that don't read host memory,
  splits inserted exactly where another GPU's result is needed), fused CUDA gate
  kernels, repacked CPU experts stay cacheable, `GGML_SCHED_PROF=1` profiling.
- MTP: Qwen3.8-Flash-Next MTP from PR [#28243](https://github.com/ggml-org/llama.cpp/pull/28243)
  ([@danielhanchen](https://github.com/danielhanchen)); GLM-5.3-Flash MTP from PR
  [#27917](https://github.com/ggml-org/llama.cpp/pull/27917) (timkhronos), plus loading GLM's
  MTP head as a separate small file; the expert cache stays with the main model (the draft
  never builds or frees it, and the cache sizes itself after the draft is loaded); automatic
  draft depth from measured speed.
- GLM-5.3-Flash support from PRs [#27773](https://github.com/ggml-org/llama.cpp/pull/27773)
  and [#27917](https://github.com/ggml-org/llama.cpp/pull/27917) (timkhronos).
- Every change is benchmarked against the previous release binary on fixed inputs
  before it ships.
- Regressions and missing optimisations found in upstream along the way, and how they were
  solved (the host barrier of #29943 that cost GLM 9.5% decode, the shared-expert fusion of
  #29184 that slows the fused MMVQ kernel for models without a shared expert, an AVX2/AVX-512
  Q2_0 kernel, a GLM-5 graph that was rebuilt every token): the table in
  [`fork/PATCHES.md`](../PATCHES.md#upstream-regressions-and-bugs-found-and-how-they-were-fixed).

## Known limits and next steps

- **Speech and pictures:** LTX clips have no sound. Clips on the server need ffmpeg.
- **Hardware:** machines with three or more cards, or with cards of different makers, are untested.
- **Output can differ between runs** even at temperature 0: a cached expert runs on the GPU, a missed one on the CPU, and
  they round differently. `--moe fixed=1,upload-now=0` makes runs repeat.
- Older measurement: prompt processing with `--load-mode mmap` was ~20% below stock. Both cards' links and pinning
  what fits are in use since then.
- GPU order, older research (b113xx). Today the card with the fastest link takes the first layers when an expert
  model does not fit (`--moe split=dec`, see [fork-knobs.md](fork-knobs.md)). At that time, on this box decode is ~7% faster (tetris 28.6 vs
  26.7 t/s, cache hits 90% vs 87%, same cache size) when the layers stay in bus order
  (x4 GPU first) than when the x16 GPU takes the first layers, while prompt processing
  wants the x16 GPU. So from that release on prompt processing goes to the fastest-link
  GPU and layers keep bus order, which gets both. Why the layer order matters is not
  known yet: the two cards differ (x16: Gainward 3-slot 370 W with partly blocked
  airflow, x4: Dell OEM 2-slot 350 W; a budget build, these were the cards available
  at a good price). Thermals are ruled out: logged every 5 s through a 12-minute
  128k-token run and the pinned tests (30+ minutes), neither GPU ever hit a thermal or
  hardware slowdown (x16 card peaked at ~79 °C, clocks steady at 1860-1890 MHz; CPU and
  DIMMs also stayed below throttling). So the difference comes from where the layers sit
  relative to the links and cards, not from heat.
- MTP on models much bigger than VRAM (GLM-5.3-Flash here) is slower: verifying drafts
  multiplies the CPU's expert work. A draft that does not pay is unloaded.
