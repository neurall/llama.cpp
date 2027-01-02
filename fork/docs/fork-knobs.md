# Options: command line flags, `--moe` settings, environment variables, state file

Everything this fork adds to llama.cpp. A setting you give is used as given and is never changed by the tuner. Most people need none of them.

- [Which switch do I want?](#which-switch-do-i-want)
- [Command-line flags](#command-line-flags)
- [`--moe` settings for users](#--moe-settings-for-users)
- [Turn the fork off](#turn-the-fork-off-and-run-stock)
- [Context and KV cache](#context-and-kv-cache)
- [Faster loading](#faster-loading-of-pinned-weights-huge-pages-the-pool-and-the-cache)
- [The state file](#the-state-file)
- [For developers](#for-developers): settings for tests and tuning

## What the fork does, in one minute

A mixture-of-experts (MoE) model has many small "experts" in every layer and uses only a few of them (for example 8 of 256) for each token. When the model is
bigger than the GPU's memory, upstream llama.cpp ("stock") keeps some layers on the GPU and computes the others on the CPU. This fork instead keeps the
experts in RAM and turns the free VRAM into a **cache**: the GPU computes the experts that are in the cache, the CPU the others at the same time, and an
expert that keeps being used replaces one that is not. An expert that is needed and cached is a **hit**; the **hit rate** is the share of such experts.

The cache, the KV cache and the working memory of the prompt share one **pool** of VRAM per card. Dense models (without experts) use the pool too. With no switches at
all the sizes are taken from the free memory, and the fork measures token speeds and tunes itself (**autotune**). What it learns is kept in the state file.

### Which switch do I want?

| I want | type |
|---|---|
| the behaviour of upstream llama.cpp, nothing of the fork | `--fork off` |
| a shorter context | `-ccap N` (all models) or `-c N` (dense models) |
| the best KV quality | `--prefer quality` |
| the prompt as fast as possible, even if answers get slower | `--prefer input` |
| no draft model picked by itself | `--moe spec-auto=0` |
| no copying of text that was there before | `--moe spec-copy=0` |
| VRAM left free for other programs | `--moe vram-reserve-mb=N` (MiB on each card), or `--moe vram-frac=0.5` for half of the card |
| RAM left free for other programs | `--moe ram-margin-mb=N`, `--cache-ram N` for stored prompts, `--moe unpin-freed=1` |
| a faster start and free RAM, but slower prompts | `-lm mmap` |
| the cache, but no self-tuning | `-at off` |
| a benchmark that repeats | `--moe state=0,fixed=1,upload-now=0`; change one thing per run |
| the cache even where the fork would choose stock (or the other way) | `--moe mode=cache` (or `mode=stock`) |
| the fork to forget what it learned | delete `~/.cache/llama.cpp/moe-state.ini`, or run once with `--moe mode=retest` |
| to check whether the fork is what slows my machine down | run the same command with `--fork off` and compare |
| big pinned models to start faster | the section on [loading](#faster-loading-of-pinned-weights-huge-pages-the-pool-and-the-cache) |

## Command-line flags

All flags of llama.cpp are there too. Without a command, `--port`, `--host`, `--models-dir`, `--models-preset` or `-sint` starts the server and anything else the command line; see [features.md](features.md#one-program).

### Server and chat

| flag | default | what it does |
|---|---|---|
| `--port N`, `--host ADDR` | 9931, `127.0.0.1` | where the server listens. `--host 0.0.0.0` lets other computers in |
| `-sint`, `--chat-commands` | off; on when `sp` starts without options | commands at the start of a chat message are carried out ([list](features.md#commands-in-a-chat)). As many models stay loaded as fit |
| `-ssep TEXT`, `--chat-separator` | `..` | what stands before and after a command. No spaces, no quotes, not a `-` at the start |
| `--models-dir DIR` | none | folder of models for a server that is started without `-m` |
| `-m NAME` | | a short name of `models.ini` instead of files, when no file has that name. With `-p` or `-img` what is missing is downloaded |
| `dl = PROGRAM`, `dlv = PROGRAM` in `config.ini`, above the sections | `curl -fsSL`, else `wget -nv`, else Sparky itself | what `-dl` and `-dlv` fetch files and clips with: it is started as `PROGRAM WHAT -o FILE`, options may stand behind its name. A page that is dropped on the chat goes to `dlv` too when it is set |
| `[NAME]` with `path = FOLDER, FOLDER` in `config.ini` | none | folders of a model that does not lie in the models folder; they are looked in too |
| `--models-max N` | 4; no limit with `-sint` | most models loaded at the same time; `0` = no limit |
| `--media-path DIR` | off | folder for pictures, clips and sounds that the server makes, and for files that requests name |
| `-np N`, `--parallel` | 1 | requests served at the same time |
| `--no-kv-unified` | shared | every user gets a fixed part of the context instead of one shared KV cache that grows |
| `-cram N`, `--cache-ram` | automatic: RAM that nothing else needs | limit in MiB for stored prompts; `0` = none are stored, `-1` = no limit. |
| `-cdisk DIR`, `--cache-disk` | off | experimental: prompts that leave the RAM are saved here and loaded again, also after a restart |
| `--cache-disk-max-size N`, `--cache-disk-min-tokens N` | no limit, 1024 | limit of that folder in MiB; the shortest prompt that is saved, in tokens |

### Memory, context and speed

| flag | default | what it does |
|---|---|---|
| `-ccap N`, `--ctx-cap` | none | limits the automatic context to N tokens |
| `-c N`, `--ctx-size` | automatic | a limit for dense models; ignored for expert models |
| `-ub N`, `--ubatch-size` | automatic | the largest prompt pass of a dense model; ignored for expert models |
| `-ubold N`, `--ubatch-old` | none | limits the prompt pass of every model to N tokens; never makes it larger |
| `--prefer WORDS` | from the last requests | `speed` or `quality` (quality never packs the KV cache to Q4), `input` or `output` (the time of the prompt or of the answer first). Two can be combined: `speed,output` |
| `-lm MODE`, `--load-mode` | `auto` | how weights are loaded. By default they are pinned in RAM when a part of the model stays there; a model larger than the free RAM is pinned as far as it reaches. `mmap`: faster start, slower prompts. `dio`: direct reads. `pin`: pinning asked for by name |
| `--multissd DIR[:SHARE],...` | off | more folders, on other drives, with copies of the model's files. Expert reads are shared between the drives. Linux |
| `--refresh-ssd` | off | writes the model's files again in place before loading. Many SSDs read old data slowly. The content stays the same. Takes the time of writing the whole file. Linux |
| `-md FILE`, `--spec-type draft-mtp` | found beside the model | names a draft model yourself |
| `-t N`, `-tb N` | tuned | fixed number of CPU threads for answers and for prompts |

### The fork itself

| flag | default | what it does |
|---|---|---|
| `--fork on\|off` | on | `off` = behaviour of llama.cpp, whatever the other fork options say |
| `-at on\|off`, `--autotune` | on | self-tuning. `off` = fixed settings, nothing is measured or saved (same as `--moe autotune=0`) |
| `--moe on\|off\|KEY=VAL,...` | automatic | `on` = expert cache even when the model fits in VRAM, `off` = no expert cache; else the settings below |
| `--moe-expert-cache on\|off\|N` | automatic | the same switch; `N` = a fixed number of experts per layer. `off` and `0` also turn the self-tuning off |
| `--prefetch-experts-slots N` | automatic | for developers: staging slots for prompts (same as `--moe pf-slots=N`) |
| `-cold N`, `--ctx-old` | off | for debugging only: a fixed context of N tokens, reserved at the start |

### Pictures, clips and speech

For `sp -m FILES -p "..."` when FILES are those of a picture model. Size, steps and the other settings given to a server are the defaults of its requests.

| flag | default | what it does |
|---|---|---|
| `-m A,B,...` | | all files of the model in any order. Of two Wan networks one is enough, the other is found by its name |
| `-p TEXT`, `--negative-prompt TEXT` | | what the result shows, and what it does not show (needs a guidance scale other than 1) |
| `-o FILE` | `picture-DATE-TIME.png`, `clip-DATE-TIME.mp4` | the result |
| `-W N`, `-H N` | | width and height in pixels |
| `--steps N`, `-g F` / `--cfg-scale`, `-S F` / `--flow-shift`, `--scheduler NAME` | from the model file | number of steps, guidance scale (1 = off), shift and schedule of the steps |
| `--sampling-method NAME` | `euler` | sampling method |
| `--sigmas F,F,...` | | your own noise levels instead of steps, schedule and shift |
| `--eta F` | | new noise in each step, for methods that add noise |
| `-s N`, `--seed` | random | the same seed gives the same picture |
| `--rng cuda\|std_default` | `cuda` | random number generator |
| `--lora A,B`, `--lora-scaled A:0.8,B:1` | | LoRAs, and LoRAs with a strength |
| `-img FILE`, `--image` | | a picture for the model, or several with commas between them: FLUX.2 and the models that edit change one or put several together, LTX 2.5, LTX 2.3 and Wan 2.2 make a clip from the first to the second one. The others start from the last one |
| `-img A,B`, `-fromto A,B` | | `-img`: pictures for the model. One that edits changes them or puts them together, a clip starts from one. `-fromto`: a clip that goes from the first picture to the second; a model that cannot do that starts from the first one and warns. In brackets: `NAME(fromto=a;b, text)`. The ending may be left out here and after `-o`: `fox` finds `fox.png`, `fox.jpg`, `fox.jpeg` or `fox.webp` |
| `-edit "WORDS"` | | changes the last picture, or the one given with `-img`, as the words say, with the model named in the command. `ed` is the short name of a model that does it. FLUX.2, FLUX.3, Ideogram and Qwen-Image 2.1 can; another picture model says that it cannot |
| several `-p` or `-m` in one line | | several commands, one after the other: `sp -m fl2 -p cat,dog -m ltx25 -fromto cat,dog -p "the cat becomes the dog"`. `-p cat,dog` is two prompts, as `-p cat -p dog`. Behind a short name `-p` may be left out: `-m fl2 cat,dog`. A clip without a picture starts from the pictures that the command before it made (two of them: from the first to the second). A comma with a space behind it belongs to the text. Without `-o` a file is named by the command, its number in the line and its prompt: `img1_cat.png`, `img2_dog.png`, and behind a digit `fl2_1_cat.png`. A switch (`-wh 512x768`, `-w`, `-h`, `-steps`, `-seed`, `-seconds`, `-fps`, `-scale`, `-strength`, `-cfg` ...) is for the model in front of it; with a g, `-gw 512`, `-gseed 3`, for every model of the line that has none of its own. `-h` without a number is the help, and so is `-hold`. `-dl ADDRESS [NAME]` fetches a file into this folder before the line starts, `-dlv WHAT [NAME]` a clip; without an ending the name gets the one of the address, and a command behind it that has neither a file nor a prompt takes it: `sp -dl ADDRESS cat -m upscale`. One with a prompt names it: `sp -dl ADDRESS cat -m fl2 -img cat -p "make it white"`. What is written wrong is told with its place before anything runs. `-img` and `-fromto` find a file by its prompt (`cat`), by command and number (`fl2_2`), by its `-o` or by a word in its name, first in this line and then in the folder. Each command sees only what it is given. One without a prompt and a file, `-m upscale`, goes on with what the commands before it made. The first that fails ends the line |
| `-i FILE`, `--strength F` | 0.75 | a picture to start from (for a clip its first frame), and how far it is changed, 0 to 1 |
| `--mask M` | | the part of the picture that is drawn again: a picture (white = again), a box `left,top,right,bottom` in pixels or %, or `auto` with an editing model |
| `-r FILE`, `--ref-image` | | a picture to edit; the model needs its vision file in `-m` |
| `-f N`, `--fps N` | , 24 | frames of a clip (4n+1; LTX 8n+1), and frames per second |
| `-b N`, `--batch-count` | 1 | number of results, each with the next seed |
| `--cpu` | off | runs the picture model on the CPU |
| `--tts-speed F` | 1 | speech: speaking speed, for models that know it |

## `--moe` settings for users

`--moe` takes `name=value` pairs with commas between them. Case does not matter and `_` equals `-`. A name that does not exist is **not** reported, so check the spelling.

| key | default | what it does |
|---|---|---|
| **Memory** | | |
| `slots=N` | automatic | experts per layer in VRAM; `-1` sizes them from the free VRAM, `0` = no cache |
| `vram-reserve-mb=N` | measured; 484 until then | MiB kept free on each card |
| `vram-frac=F` | all | this program uses at most this share of a card (0 to 1), for several programs on one card |
| `ram-margin-mb=N` | 4096 | MiB of RAM left to the system |
| `unpin-freed=1` | `0` | the text model's RAM goes back to the system after each picture, for people who run other programs beside Sparky; `0` = it stays pinned for the next one, which is faster |
| `object-steps=N` | 15 | Direct3D: steps of each of its finer shapes and of its colours. Fewer are faster and less exact |
| `object-cut=N` | automatic | 3D objects: how the background of the picture is removed. Automatic = by BiRefNet, without its file by colour with a limit calculated from the picture; `0` = not at all; above 0 = by colour with this limit (about 1 to 8, higher cuts more) |
| `rampool=0\|1` | automatic | experts of a model larger than the free RAM: the often used ones are kept in a RAM pool, the others are read from the SSD |
| `one-card=0` | automatic | uses all cards although one alone would be faster for a dense model |
| **Context** | | |
| `kv-fallback=LIST` | `f16,k8v8,k4v4` | the types the KV cache may use, see [below](#context-and-kv-cache) |
| `kv-start=TYPE` | planned | the type it starts with: `f16`, `k8v8` |
| `kv-auto-ctx=0` | on | `-c` is a limit for expert models too |
| `kv-rows=0` | on with several users | each user's attention reads only that user's part of the KV cache |
| `answer-pause=MS` | `0` (off) | long prompts are read in pieces so that the answers of others stop for about MS milliseconds at most |
| **Drafts and copying** | | |
| `spec-auto=0` | on | no draft model is picked by itself |
| `spec-copy=0` | on | no copying of text that is already in the prompt or the answer |
| `spec-copy-past=0` | on | no copying from earlier requests |
| `spec-copy-file=PATH` | off | keeps what can be copied over a restart. **The file holds text of your prompts and answers** |
| `spec-depth=N` | tuned | a fixed number of drafted tokens |
| `draft-unload=0` | on | a draft that does not pay stays loaded |
| **Dense models** | | |
| `dense-pool=0` | on | the fixed memory layout of llama.cpp for dense models |
| `dense-layers=stay\|N\|0` | automatic | `stay`: no layer leaves the card for a prompt. `N`: N layers per card stay for a prompt, `0`: none of the layer moving |
| `dense-prefetch=0` | on | weights that wait in RAM are not sent ahead (pictures too) |
| `dense-halves=0\|1` | automatic | every matrix cut over the cards: `0` never, `1` whenever it fits |
| `split-by-pass=0\|1` | planned | with cut matrices: `1` = the prompt runs on whole layers and the answer on the cut matrices, `0` = both on the cut ones |
| `dense-ram=cpu\|sent\|cut` | planned | where layers that wait in RAM are computed in an answer: on the CPU, on a card they are sent to, or cut over the cards |
| `dense-split=auto\|1\|0` | `auto` | several cards share a prompt by tokens; `0` = one card at a time |
| `dense-type=TYPE`, `dense-q8=0` | `q6_k`, on | the type that BF16 dense weights on the cards are converted to while loading (`q8_0`, `q5_k`, `q4_k`, `off`); `dense-q8=0` = no conversion |
| `dense-cache=0` | on | does not keep the converted weights in a file beside the model |
| **Pictures and clips** | | |
| `stepreuse=P` | `10` | from 10 steps on: a step may reuse the one before when it differs by at most P percent; `0` = off |
| `lora-bits=8\|16` | off | weights that a LoRA changes are kept in 8 or 16 bits, when the LoRA is too weak in a small packed network |
| `media-split=0\|1\|2` | automatic | several cards for one step: `0` = one card, `1` = matrices cut, `2` = parts of the picture |
| `mmproj-vram=1` | off | keeps the weights that see pictures on the card instead of in RAM |
| **Learning and tuning** | | |
| `state=PATH\|0` | `~/.cache/llama.cpp/moe-state.ini` | another state file; `0` = nothing is read or saved |
| `hotmaps=DIR\|0` | your cache folder | where learned maps of the most used experts are kept |
| `mode=cache\|stock\|retest` | measured | fixes the placement, or measures it again |
| `fixed=1` | off | placement of the experts that repeats from run to run, slower; add `upload-now=0` |
| `autotune=0` | on | no self-tuning |

## Turn the fork off and run stock

| you want | pass | effect |
|---|---|---|
| plain stock behaviour | `--fork off` | no expert cache, nothing tuned, measured or saved; the same placement and kernels as upstream llama.cpp |
| the cache, but no self-tuning | `-at off` (or `--moe autotune=0`) | the cache works with fixed defaults, nothing is measured or saved |
| stock placement chosen by the fork | `--moe mode=stock` | skips the cache-or-stock measurement and uses stock |
| the cache forced on | `--moe mode=cache` | skips the measurement and uses the cache |
| a fresh start | `--moe state=0`, or delete `~/.cache/llama.cpp/moe-state.ini` | ignore the learned state, write nothing |
| the hand-tuned stock baseline | `--fork off --n-cpu-moe N` (or `-ot`) | keep the first layers' experts in VRAM, the rest on the CPU, as in upstream; the fair comparison for the cache |

`--fork off` wins over every other fork option. A draft model is used only when you name one. Changes that are no options (the loader, merged upstream commits) stay.

## Context and KV cache

The KV cache lives in the pool of each card (layout: [img/vram-layout.svg](img/vram-layout.svg)) for expert models and for dense models, with one user and with
several (`-np N`). Nothing is reserved at the start: a request takes the room it needs, and gives it back at its end. This needs flash attention (the default), the same
type for K and V, KV on the GPU, and no `--no-kv-unified`. Otherwise the context has a fixed size.

| setting | default | meaning |
|---|---|---|
| `-c N`, `-ccap N` | none: the model's trained maximum | `-c` limits the context of dense models and is ignored for expert models (`--moe kv-auto-ctx=0` makes it their limit too). `-ccap` limits the automatic context of every model. Neither reserves memory |
| `-n N` / `max_tokens` | unlimited | limits the answer |
| `--moe kv-tail=0` | on (`1`) with the pool | the normal KV cache: a static context, sized when no `-c` is given as the largest one whose KV and context-scaled buffers take at most 30% of the expert-cache VRAM (capped at the model maximum). Also used without flash attention, or with different K and V types |
| `--moe kv-fallback=LIST` | `f16,k8v8,k4v4` | the types that the KV cache may use, tried in this order: `f16`, `k8v8` (Q8), `k4v4` (Q4). A type that is not in the list is not used. RAM is the last step of every list. `ram` alone keeps the KV cache in RAM from the start, `none` allows only f16 |

A request picks its tier at its start from its length (prompt + `max_tokens`); a KV that fills up during the answer moves up a tier inside the same request.
A later, shorter request converts the rows it keeps back down to f16 (layers moved to RAM stay there for now). q8_0 holds about 1.9x the tokens of f16, q4_0 about 3.6x.

Perplexity of quantized K and V, OLMoE-1B-7B IQ4_XS, CPU, 10 chunks: f16 2.1946, q8_0/q8_0 2.1926, q8_0 K + q4_0 V 2.1969,
q4_0 K + q8_0 V 2.2016, q4_0/q4_0 2.2073 (+0.58%). K is the sensitive tensor; `k8v8,ram` keeps the KV at q8_0.

## Several GPUs and MTP

- The cache is sized per GPU from its free VRAM and the experts spread over all GPUs; each GPU keeps its own slots and upload  
  link. A card on a slow slot (x4) helps less, its uploads take 4 to 7 times longer, and prompt processing goes to the fastest  
  link. `-ts`, `-dev` and `-sm` work as in stock; see [multi-GPU usage](../../docs/multi-gpu.md).
- Drafts work together with the cache. A draft head beside the model is found by itself; `-md FILE --spec-type draft-mtp` names one. Its VRAM comes out of the  
  cache, and goes back when the draft does not pay and is unloaded.

## Faster loading of pinned weights: huge pages, the pool and the cache

With `--load-mode pin` (the default when the model fits in the free RAM) the weights are read into pinned host memory so the GPU  
can copy them directly. Pinning 100 GiB is slow with ordinary 4 KiB pages. The loader has three levels, tried in this order; each falls through  
to the next without an error, so nothing here is required.

| level | needs | what it does |
|---|---|---|
| **1. Cache file** (`GGML_CUDA_HUGEFS`) | the pool and the mount below, set up once with root | the weights of a model are kept in a file in RAM that outlives the process; a later start maps it and skips the disk read |
| **2. Reserved pool pages** | the pool below | the buffer is placed on free 1 GiB (then 2 MiB) huge pages of the pool, no page-by-page work |
| **3. Hybrid** (default, no setup) | nothing | the part of the buffer the kernel can back with 2 MiB transparent huge pages (70% of the free 2 MiB blocks in `/proc/buddyinfo`) uses them, the rest 4 KiB pages; one `cudaHostRegister` call over everything |

### Measured (GLM-5.3-Flash 3.0-bit, 109.4 GiB, `--load-mode pin`, cold page cache, Ryzen 7 3700X, 125 GB DDR4-3200, 2x RTX 3090, kernel 7.1.5, driver 580.173.02)

| comparison | time to ready | runs |
|---|---|---|
| plain 4 KiB pinning (16 read threads) | 91.3 s median (87.8 to 92.7) | ABBA, n=4 each |
| hybrid (level 3) | 72.8 s (69.4 to 75.9), the pin step 60.5 s down to 44.1 s | same runs |
| warm cache file (level 1) against the pool path (level 2), one-chunk perplexity run, `--moe state=0` | 34.5 s (34.3 to 35.7) against 56.6 s (55.6 to 60.8); the whole run 41.1 s against 62.9 s | ABBA, n=4 each |

The perplexity was identical in every run of the cache comparison (3.7227), and a cold fill, two warm loads and a no-cache load on a  
longer text all gave the same value (6.6026): the cache returns the same weights. One model, one machine, one kernel and driver: how much you gain elsewhere  
depends on how fragmented your free memory is and how fast your RAM is. The first load of a model still reads the disk (about 47 s here); only  
later starts are fast. Loading the pinned weights also holds that much RAM for as long as the process runs.

### One-time setup: `resident_pin.sh`

Linux only (Windows uses the old path). The kernel needs 1 GiB huge pages (`CONFIG_CONTIG_ALLOC`, the CPU flag `pdpe1gb`); tested on kernel 7.1.5 only.

```sh
sudo fork/resident_pin.sh mount              # the most the machine can spare: total RAM minus a margin (default max(24 GiB, 20% of RAM), HUGEFS_MARGIN_GIB=N to change)
sudo fork/resident_pin.sh 100g               # exactly that many GiB (a number with G), or --pages N, or the path of a model file to size it for that model
sudo fork/resident_pin.sh unmount            # delete the cached models, unmount, give the pages back
```

It reserves the 1 GiB pages (it drops the page cache and compacts memory first so nothing has to be migrated), and mounts a hugetlbfs at  
`/mnt/huge1g` owned by you. Root is only needed to change the pool or the mount; with a big enough pool and the mount in place it runs as a normal user.  
The pool stays reserved until `unmount` (or a reboot), so that RAM is not available to other programs meanwhile: this is a setup for a machine  
that serves one model, not for a desktop. Reserve once; the loader never grows or shrinks it. For a model that only partly sits in host memory  
(layers on the GPUs) the cache holds just that part, so give the size by hand if the model's file size exceeds the limit.

Then start the fork with the cache on:

```sh
GGML_CUDA_HUGEFS=/mnt/huge1g sp -m model.gguf --port 9931 --load-mode pin
```

The first load of a model creates `<key>.w.part`, fills it while reading the weights and renames it to `<key>.w` when complete. The key is made  
from the model file (device, inode, size, modification time) and the layout of the tensors in the buffer, so a changed file or a different  
split of layers between GPU and RAM gets its own cache file. When the pool is full, the next fill deletes the least recently used cache file  
that no process has mapped (a running process holds a lock on its file, so a model in use is never evicted); if there is still no room it  
silently uses level 2 or 3.

### Do not boot with `hugetlb_cma=`

Huge pages taken from a CMA area cannot be pinned for the GPU: the NVIDIA driver pins with `pin_user_pages(FOLL_LONGTERM)`, the kernel refuses  
that for CMA pages unless it can migrate them, and a 1 GiB page inside the area has nowhere to go. `cudaHostRegister` then fails with  
`invalid argument` (we measured this for every flag and chunk size). `resident_pin.sh mount` refuses to run if that option is on the kernel command  
line. Allocate the pool at run time, as the script does, from ordinary memory.

### Environment variables for loading

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_HUGEFS` | off | mount point of the cache (`/mnt/huge1g`); unset or without a mount the loader uses level 2 or 3 |
| `GGML_CUDA_THP_SHARE` | `0.7` | share of the free 2 MiB blocks used for transparent huge pages in level 3. `0.9` was faster (70 s) in five runs but once froze a load for more than 13 minutes while memory was heavily used; `0` is plain 4 KiB pages |
| `GGML_CUDA_REG_CHUNK_MB` | whole buffer | register the buffer in chunks of this many MiB. **Do not use:** a tensor that straddles two registrations makes `cudaMemcpyAsync` fail with `invalid argument` at the first prompt batch (measured: perplexity crashed with 4 GiB chunks, ran with one registration) |
| `GGML_CUDA_NO_PINNED` | off | never pin the weights |
| `GGML_CUDA_NO_REGISTERED` | off | pin big weight buffers with plain `cudaMallocHost` instead of registering the loaded pages (diagnostic) |
| `LLAMA_LOAD_THREADS` | half the CPU threads, at most 16 | threads that read the model file into the buffer; `1` keeps the sequential reader |

### If the pin fails: no silent mmap fallback

With `--load-mode pin` (the default when the model fits in RAM) a failed `cudaHostRegister` is reported and never replaced by an mmap load, because that would only make the run slow without saying why.  
The log says `weights NOT pinned: mmap / page cache` when the weights are mmap'd (`--load-mode mmap`) and `pinned` otherwise.  
If the registration stalls or fails, the message says that **a reboot defragments memory**; the process exits after the third failure (exit code 75 on a stall).  

### If something goes wrong

- `only N of M pages could be allocated`: memory is too fragmented or too full; stop other programs, run `resident_pin.sh unmount`, mount again with a smaller size, or reboot.
- No `hugetlbfs cache` line in the log: the mount is missing, the pool is too small for the file, or another process is filling the same model; the load used level 2 or 3.
- A load that stalls for minutes while the machine is swapping: lower `GGML_CUDA_THP_SHARE` (or set it to `0`), and do not load a second large model while a cache file holds most of the RAM.

## The state file

`~/.cache/llama.cpp/moe-state.ini` (`--moe state=PATH` moves it, `--moe state=0` ignores it and never writes) holds one  
`[model name + size]` section per model:

| line | content |
|---|---|
| `hot.N = c0 c1 ...` | lifetime use count of every expert of layer N. At start the most used experts are loaded into the cache first, so the first prompt is already warm |
| `tuned.lK = NAME=value ...` | what the self-tuner settled on, for K upload links (GPUs) |
| `place.g<gpus>.<GPU hash>.v3.cache`, `.stock`, `.decided` | measured prompt and decode speed of cache and stock placement for this GPU set, and which one won |
| `place.g<gpus>.<GPU hash>.v3.link<k>` | the link bandwidth (GB/s, rounded to half octaves) seen when the placement was measured; a later probe that differs by a factor of 2 or more drops this hardware's placement records |
| `place.g<gpus>.<GPU hash>.v3.pp_c_us` | compute of one prompt token on the offload card, all layers, in microseconds (measured on one-card passes): a new start plans its first prompt from it (pass sizes, and whether a second card pays for the split) instead of running it on one card to measure |

Counts only seed the start; during a run the cache scores by recent use. It is plain text, safe to edit or delete.

# For developers

Settings for tests, tuning and the search for errors. Users do not need them. Settings that were tried and brought nothing are off and can disappear in any release; some are listed at the
[end](#off-by-default-no-gain-measured). A setting that you give is never changed by the tuner. When you compare, change one at a time and use `--moe state=0`, or learned values mix into the result.

How the parts work: [the expert pool](pool-v2.md), [the KV cache](kv-grow.md), [the RAM pool](rampool.md), [long prompts](layer-major-prompt.md), [the planner](planner-rules.md), [CPU kernels](cpu-kernels.md),
[finding races](race-hunting.md).

## Which experts are in the cache

A missing expert is computed by the CPU, or it is uploaded so that it is there the next time. An upload costs time on the link, RAM bandwidth and the place of another expert.

| key | default | what it does |
|---|---|---|
| `policy=add\|window\|hybrid\|halve\|lru\|crf\|slru` | `add` | how experts are ranked. `add`: uses in the last tokens plus a share for all uses so far. `window`: only the last tokens. `lru`: the last use |
| `recent=N` | `64` | tokens that count as recent |
| `global-weight=N` | `16` | weight of all uses so far, for `policy=add` |
| `swap-lead=N` | `-1` | a missing expert must have this many more recent uses than the one it replaces. `-1` = 0, `-2` = calculated from the speeds. GLM-5.3-Flash 3.0-bit on two RTX 3090: 21.3 t/s with 0, 19.9 with `-2` |
| `swap-lead-per-link=0` | on | the same lead for all cards, whatever their link |
| `admit=N`, `admit-slow=N`, `admit-jit=N` | `2`, `0`, `0` | uses in the recent tokens before a missing expert may come in; the same for cards on a slower link (`0` = as `admit`) and for uploads inside a token |
| `admit-boot=N`, `admit-boot-steps=N` | `6`, `128` | the stricter number while the cache is still cold, and for how many tokens |
| `up-max=N` | `2` | most uploads per layer and token |
| `swaps-per-step=N` | `-1` | most uploads per token; `-1` = from the measured upload time |
| `upload-now=0` | on | no uploads inside a token |
| `adopt=F` | `1` | share of a layer's places that may keep experts from the prompt |
| `reheat=0` | on | places that a prompt borrowed stay empty until they are needed |
| `count-prompt=0` | on | experts of the prompt do not count as recent uses |
| `observe=0`, `observe-steps=N` | on, `512` | counting of uses when the expert cache is off, and for how many calls |
| `pool-v2=1` | off | one heap without size classes: [pool-v2.md](pool-v2.md) |

## Uploads and RAM

The CPU and the uploads read the same RAM. An upload at the wrong moment slows the CPU, and the token waits for the CPU.

| key | default | what it does |
|---|---|---|
| `upload-wait=0\|3` | `3` | `3`: uploads wait while the CPU computes. `0`: they run at any time. GLM-5.3-Flash 3.0-bit, short chat: 22.1 t/s with `3`, 20.9 with `0` |
| `upload-wait-max-us=N` | `-1` | longest wait; `-1` = the measured time of a layer |
| `upload-chunk-kb=N` | `-1` | uploads in pieces of this size; `0` = whole |
| `cpu-ram-gbs=F`, `ram-ceiling-gbs=F` | measured at the start | RAM speed in GB/s of the CPU alone, and of the CPU and uploads together |
| `probe=0` | on | nothing is measured at the start |
| `upload-threads=N` | 1 per link | threads that upload |
| `wait-swaps=0` | on | a token does not wait for finished uploads |
| `sync=1` | off | the cache waits for the card between two graphs |
| `load-threads=N` | automatic | threads that read the model |
| `thread-tune=0`, `batch-tune=1` | on, off | the search for the best number of CPU threads, for answers and for prompts |

## Prompts

| key | default | what it does |
|---|---|---|
| `max-batch=N` | calculated at the first token | the largest batch that is treated like an answer |
| `staging=1` | `0` | experts of a prompt go into separate places instead of the blocks of the pool; `pf-slots=N` sets how many |
| `pp-path=NAME` | planned | `stream`, `mix`, `chain` or `dec` for every prompt |
| `pp-check=2`, `ds-check=2`, `lm-check=2` | off | each prompt takes the next way in turn: where experts are computed, one card or several, passes or layer by layer |
| `pp-mix=0`, `pp-chain=0`, `pp-k=0` | on | removes one of the ways from the choice |
| `pass-plan=0` | on | equal passes up to `-ub`, nothing planned |
| `pass-bias=N` | `0` | passes N tokens longer or shorter than planned |
| `layer-major=0\|N\|auto` | planned | long prompts [layer by layer](layer-major-prompt.md) |
| `pp-only=1` | off | measures only the prompt. Ask for one token |
| `alias=0` | on | the memory of the graph is not lent from the pool |
| `pf-resident=0` | on | a pass uploads also the experts that are on the card |

## Several cards

| key | default | what it does |
|---|---|---|
| `split=mem\|dec\|bw` | `dec` when an expert model does not fit, else `mem` | how layers are shared: by free memory; the same, but the card with the fastest link gets the first layers; by the speed of the links |
| `dense-split-min=N`, `dense-split-share=F` | `64`, planned | the smallest pass that is shared, and the other cards' share of the tokens |
| `dense-split=one` | | the copies are made, but every pass runs on one card |
| `split-experts=0\|1` | automatic | the other cards compute experts too |
| `split-f16=0\|in\|1` | `0` | what crosses between the cards: 32-bit numbers, or 16-bit ones in one or both directions |
| `split-plan=0` | on | only measured times decide, not the plan |
| `pass-price=0` | on | how long the prompt's passes are and whether several cards share them is decided by two different prices, as in earlier releases; on: one price for both, calculated from this machine's measured speeds and corrected by the passes that ran |
| `split-experts-share=F` | planned | the other cards' share of every layer's experts |
| `ds-check=3`, `4`, `5`, `6` | off | for measuring: the ways in turn, or always one card, always shared tokens, always shared tokens and experts |
| `split-by-layer=0` | on | the experts' shares are set from the totals instead of layer by layer |
| `split-send-first=0` | on | a card sends its rows to the other one after its own part of the next step instead of before it |
| `split-sums-first=1\|2\|3` | `0` | the expert sums of the other cards' tokens are computed and sent first |
| `cs-early=0` | on | a layer's upload waits for the whole layer before it instead of only for the memory blocks it overwrites |
| `pp-ahead-pred=MB` | `0` | up to this much of the next layer's most likely experts is sent ahead in a prompt |
| `pipe-stock=0\|1` | automatic | passes overlap on the cards as in llama.cpp |
| `prefill-d2d=0` | on | experts are not copied from card to card |

## KV cache

| key | default | what it does |
|---|---|---|
| `kv-tail=0` | on | a KV cache of a fixed size, outside the pool |
| `kv-token-major=1` | on with `kv-tail` | one row per token for all layers of a card |
| `kv-tier-rot=0` | on | rows are not rotated before they are packed to Q8 or Q4 |
| `kv-ram-attn=cpu` | card | the CPU computes the attention of layers whose KV cache is in RAM |
| `mask-tail=0` | on | masks cover all cells |
| `fattn-rows=0` | on | a sparse attention unpacks all rows and not only the ones it reads |
| `fattn-kernel=vec\|tile\|mma` | by rule | the attention kernel for one or two tokens |
| `kv-border=1` | off | checks that a graph writes only its own rows |

## Checks and logs

| key | default | what it does |
|---|---|---|
| `verify=1\|2\|3` | off | compares cached experts with their originals |
| `poison=3`, `ledger=1\|2`, `race-stress=N`, `fuse-off=OP+OP` | off | see [race-hunting.md](race-hunting.md) |
| `sim-vram=N`, `sim-ram=N` | off | behaves like a computer with less memory (MiB) |
| `sim-moe-repeat=N`, `sim-dense-repeat=N` | `1` | repeats matrix work on the card, so that a small model behaves like a large one |
| `log=LETTERS`, `logdir=DIR`, `tag=NAME` | off | logs for research: [the letters](../bench/research/README.md) |
| `tokheat=DIR` | off | keeps for each token which experts it used. **The folder shows which tokens were in your prompts** |
| `ctl=FILE` | off | reads settings from a file again while the server runs |
| `gpu-shape=1` | off | the CPU adds numbers in the order of the card, so both give the same bits. Needs a build with `GGML_CUDA_DET_MATH` |
| `tensor-file=FILE,...` | off | tensors of these GGUF files replace those of the model with the same name and shape |

Environment variables, because the backends cannot read `--moe`:

| variable | what it does |
|---|---|
| `GGML_SCHED_PROF=1` | prints where the time of each graph goes |
| `GGML_MOE_LOG=FILE` | writes the experts of every layer to a file. It gets large |
| `GGML_CUDA_NO_GATE_FUSE`, `GGML_CUDA_DISABLE_FUSION` | no joined kernels |
| `GGML_SCHED_D2H_ASYNC=0` | copies from the card wait |
| `GGML_FIRST_CARD=CUDA1` | this card stands first: a model that computes on one card takes it. The server sets it for a model that starts beside others |
| `GGML_FULL_CARDS=CUDA1,CUDA2` | these cards are not used. The server sets it when the models that are loaded have filled them |
| `GGML_MOE_CCX_SPLIT` | rows of an expert are shared out by the parts of the CPU that have a common cache |

## What the server reports

Every automatic choice is one line in the log that begins with `DECISION` and gives the choice and the numbers behind it, for example `DECISION placement`, `DECISION ubatch`, `DECISION layer_major`,
`DECISION dense_split`, `DECISION pass_count` and `DECISION spec_auto`. `GET /moe/stats` shows the pools of the running server, `GET /status` what it is doing.

## Off by default, no gain measured

| key | what was tried |
|---|---|
| `pred-top=M`, `train-every=N`, `pred-*`, `predict-*` | a small network guesses the experts of the next layers and uploads them early. More hits, but no more speed |
| `ev-cld`, `pin-hot`, `slow-min-stay`, `stay-bonus`, `own-layer`, `req-reset`, `prompt-victim` | other rules for which expert leaves |
| `upload-share`, `pread`, `bounce-kb`, `pinr` | other ways and limits for uploads |
| `jit-pool`, `jit-pool-all` | extra places for uploads inside a token. Slower |
| `idle-up`, `l3-pf`, `l3-auto`, `auto-place` | work in the gaps between tokens, and threads tied to parts of the CPU |
| `drop` | gives back the RAM of experts that are on a card. Slower |
| `defer` | computes some experts one layer late. Faster, but the answers change |
| `layer-heat`, `swap-test`, `split-order`, `split-slow-share`, `split-chunks`, `one-range`, `split-auto` | other ways to share layers and experts between cards |
| `attn-split=1\|2` | the attention of a layer on several cards |
| `lm-experts=1` | a layer in two halves. Fails on some models |
