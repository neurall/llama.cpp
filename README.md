# Sparky

**Run big AI models on the hardware you already have, with no switches to learn.** Sparky keeps the busy parts of a model on your graphics cards, computes the rest on the processor at the same time, and decides by itself what goes where. It writes text, makes pictures and video clips, speaks and listens, all in one program.

![Best gains against stock llama.cpp and stable-diffusion.cpp](fork/docs/img/gains.svg)

## Text models: Sparky against stock llama.cpp

| model | hardware | reading the prompt, tokens/s: stock → Sparky | answering, tokens/s: stock → Sparky | the answers |
|---|---|---|---|---|
| Kimi K3.1 Pro IQ1_S † | 2x RTX 3090 | 1.49 → 67.5 (**45x**) | 0.31 → 2.88 (**9.3x**) | [ours](fork/outputs/31920.txt), [stock](fork/outputs/29437s.txt) |
| DeepSeek 4.1 Flash IQ2_XXS | 2x RTX 3090, Ryzen 7 | not measured | 1.47 → 32.95 (**22.4x**) | [ours](fork/outputs/24094.txt), [stock](fork/outputs/19818s.txt) |
| MiMo 2.6 Flash 3-bit ‡ | 2x RTX 3090 | 115.6 → 2562.8 (**22.2x**) | 30.01 → 47.90 (1.6x) | [ours](fork/outputs/59294.txt), [ours 2](fork/outputs/38640.txt), [stock](fork/outputs/26475s.txt) |
| Ling 3.2 Flash 189G | 2x RTX 3090 | 36.6 → 781.9 (**21.4x**) | 5.51 → 19.17 (3.5x) | [ours](fork/outputs/45432.txt), [stock](fork/outputs/45118s.txt), [stock 2](fork/outputs/45125s.txt) |
| GLM 5.4 IQ2_XXS † | 2x RTX 3090 | 24.3 → 515.4 (**21.2x**) | 6.69 → 13.65 (**2.0x**) | [ours](fork/outputs/59487.txt), [stock](fork/outputs/59199s.txt) |
| GLM 5.3 Flash 3.5-bit | 2x RTX 3090, Ryzen 7 | 34.3 → 614.9 (**17.9x**) | 10.72 → 15.18 (1.4x) | [ours](fork/outputs/24296.txt), [stock](fork/outputs/18275s.txt) |
| Ergo IQ2_XXS (265 GiB) | 2x RTX 3090 | 25.5 → 377.7 (**14.8x**) | 0.84 → 10.54 (12.5x) | [ours](fork/outputs/44325.txt), [stock](fork/outputs/44313s.txt) |
| ERNIE 5.5 Flash IQ3_XXS/IQ4_XS ‡ § | 2x RTX 3090 | 116.3 → 1549.4 (**13.3x**) | 18.05 → 32.22 (1.8x) | [ours](fork/outputs/59297.txt), [ours 2](fork/outputs/37969.txt), [stock](fork/outputs/36687s.txt) |
| Qwen3.8 Flash Next IQ4_XS | 2x RTX 3090, Ryzen 7 | 176.8 → 1934.1 (**10.9x**) | 29.14 → 52.31 (1.8x) | [ours](fork/outputs/23477.txt), [ours 2](fork/outputs/23510.txt), [stock](fork/outputs/23452s.txt) |
| NemoChonk Flash 422B IQ1_S † | 2x RTX 3090 | 145.9 → 1204.0 (8.3x) | 3.43 → 36.39 (**10.6x**) | [ours](fork/outputs/54775.txt), [stock](fork/outputs/53669s.txt) |
| Inkling 2 Mini IQ4_XS | RTX 4060 laptop, 8 GB | 196.7 → 556.2 (2.8x) | 3.78 → 36.59 (**9.7x**) | [ours](fork/outputs/44066.txt), [ours 2](fork/outputs/43879.txt), [stock](fork/outputs/37377s.txt) |
| Qwen3-Next 80B IQ4_XS | one RTX 3090 | 617.3 → 5207.9 (**8.4x**) | 83.58 → 146.69 (1.8x) | [ours](fork/outputs/54683.txt), [stock](fork/outputs/54679s.txt) |
| Hy 4.1 Flash Q3_K_M | 2x RTX 3090 | 251.7 → 1727.5 (**6.9x**) | 30.90 → 51.27 (1.7x) | [ours](fork/outputs/59256.txt), [stock](fork/outputs/59167s.txt) |
| NemoChonk Nano 95B IQ2_M | RTX 4060 laptop, 8 GB | 122.2 → 534.8 (**4.4x**) | 17.63 → 25.00 (1.4x) | [ours](fork/outputs/58902.txt), [stock](fork/outputs/54750s.txt) |
| Qwen3.6 35B-A3B 2-bit | RTX 4060 laptop, 8 GB | 874.6 → 2336.2 (**2.7x**) | 42.84 → 62.26 (1.5x) | [ours](fork/outputs/37331.txt), [stock](fork/outputs/37351s.txt) |

Same machine for both, stock with its default settings. In the newest rows Sparky ran with drafts and copying switched off. One row per model; every machine, test and build is in the [full tables](fork/docs/perf-history.md#full-tables).
† stock read a prompt of another length: 1,200 tokens (Kimi), 8,192 (GLM 5.4, ours 11,461), 16,000 (NemoChonk Flash). With a second copy of the model on another SSD, Sparky reads Kimi's prompt at 86.0 tokens/s. ‡ the two speeds come from two runs. § stock cannot load ERNIE yet, so this is stock with an open pull request.

## Download and start

**Download:** the [latest release](https://github.com/neurall/llama.cpp/releases/latest) is one zip for Linux and Windows x64 with the CPU, CUDA, Vulkan and HIP backends. NVIDIA cards also need the `cudart-` archive for their system if CUDA 13 is not installed.

```sh
sparky -m MODEL.gguf              # a server with a chat page at http://127.0.0.1:9931, also for programs that speak the OpenAI API
sparky -m MODEL.gguf -p "hello"   # an answer in the terminal
```

Sparky stands on the shoulders of two giants: [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors, and [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) by leejet and contributors. Without them it would not exist.

## What you get

- **Models larger than your graphics memory run fast.** A 580 GB model answers on a machine with 256 GB of RAM.
- **Nothing to set.** The context grows as the chat grows, and the memory is free again after each request.
- **The same start is read once.** A system prompt, a tool list or a document that comes again is not computed again. An earlier chat with Qwen3.8 27B goes on after 0.4 instead of 8.4 seconds.
- **Several users at once** share the memory, each with the model's full context length as long as it fits.
- **Pictures, clips and speech** beside the chat. Change the model in the middle of a chat with `.. name ..`.
- **All your graphics cards work together,** on a prompt, an answer, a picture or a clip.

## Models that fit the card, against stock llama.cpp

With a draft model and copying, on RTX 3090 cards: a code review of 12,700 to 15,800 tokens, 1,024 tokens answered. Stock is b13515, on two cards the faster of its two modes.

| model | cards | answer o/s: stock → ours | whole request: stock → ours |
|---|---|---|---|
| Qwen3.8 27B | 1 | 44.3 → 89.7 (**2.0x**) | 32.4 → 20.6 s (**1.57x**) |
| Qwen3.8 27B | 2 | 60.9 → 81.5 (**1.3x**) | 24.6 → 18.1 s (**1.36x**) |
| Muse Glimmer 30B | 1 | 46.2 → 54.7 (**1.2x**) | 30.7 → 27.7 s (**1.11x**) |
| Muse Glimmer 30B | 2 | 65.9 → 67.0 (**1.0x**) | 22.4 → 21.2 s (**1.06x**) |

Muse Glimmer 30B on an RTX 4060 laptop with 8 GB reads a prompt of about 13,000 tokens at **447 tokens/s**, stock at 269 (**1.65x**).

## Pictures and clips against stable-diffusion.cpp

Same model files, steps and seed, RTX 3090 cards, seconds from the prompt to the finished picture or clip, without the program's start. stable-diffusion.cpp is build 1352.

| model | size, steps | stable-diffusion.cpp, one GPU | ours, one GPU | ours, two GPUs |
|---|---|---|---|---|
| FLUX.2 klein 4B | 1024x1024, 4 | 4.9 s | **2.4 s** (**2.0x**) | **1.7 s** (**2.9x**) |
| Stable Diffusion 1.5 | 512x512, 20 | 3.3 s | **1.7 s** (**1.9x**) | not measured |
| Stable Diffusion 2.1 | 768x768, 20 | 5.1 s | **3.1 s** (**1.6x**) | not measured |
| FLUX.3 klein | 1024x1024, 16 | 13.0 s | **8.4 s** (**1.5x**) | not measured |
| Stable Diffusion XL | 1024x1024, 20 | 10.8 s | **7.2 s** (**1.5x**) | not measured |
| Wan 2.2 14B, picture to clip | 832x480, 33 frames, 4 | 49.0 s | **34.7 s** (**1.4x**) | **18.6 s** (**2.6x**) |
| Krea 2 Turbo | 1024x1024, 8 | 15.4 s | **11.3 s** (**1.4x**) | **5.9 s** (**2.6x**) |

Wan 2.2 14B also runs with 2 GB of graphics memory, see the [small-card table](fork/docs/perf-history.md#wan-22-14b-on-small-cards). [Every picture, clip and speech model we tested](fork/docs/perf-history.md#every-picture-clip-and-speech-model-we-tested).

## Switches, if you want them

| switch | effect |
|---|---|
| `--fork off` | behaves like stock llama.cpp |
| `--port 8080` | another port (9931 unless set) |
| `-md DRAFT.gguf` | a draft model you choose yourself |

More: [fork/docs/fork-knobs.md](fork/docs/fork-knobs.md).

## Good to know

- **Tested on** RTX 3090 (one and two), RTX 5090, an RTX 4060 laptop with 8 GB and a Radeon 780M. Three or more cards, and cards of different makers together, are not tested.
- **The first runs of a model are slower:** Sparky learns which parts are busy and remembers them.
- **Answers can differ a little between runs,** also at temperature 0, because the cards and the processor round differently. The quality matches stock ([measured](fork/docs/perf-history.md#quality)).

## Credits and thanks

- **leejet and every contributor to [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)**: its model files, its networks as reference and its speed as the mark to beat made our pictures and clips possible. Thank you.
- **Georgi Gerganov ([ggerganov](https://github.com/ggerganov)) and every contributor to [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml**: this fork is a small layer on a fantastic project that has given so much to so many people for so many years. Thank you.
- **[@csantiago78](https://github.com/csantiago78)** and their pull request [#27861](https://github.com/ggml-org/llama.cpp/pull/27861) ("GPU-resident LRU cache for host-offloaded MoE expert weights"), the starting point of this fork's expert cache. It has since diverged (window and admission instead of LRU, one global pool instead of fixed slots per layer), but the idea and the first working version are theirs.
- **People who tried this fork and reported back**: [@MichaelDietzel](https://github.com/MichaelDietzel) (tested on a 2080 Ti and asked for documentation of the `--moe` keys and of multi-GPU use), [@Volunteer-1](https://github.com/Volunteer-1) (Windows build report and the same documentation questions; the flags are now documented in [fork/docs/fork-knobs.md](fork/docs/fork-knobs.md)), [@homeofe](https://github.com/homeofe) (the small-VRAM data point where the cache was slower than stock, and the AVX2 dot products for IQ3_S and IQ3_XXS in `ggml-cpu`, merged into this fork, MIT license) and [@yuffx](https://github.com/yuffx) (the PCIe-bound explanation of that result).
- **[Strata](https://github.com/Niko1221/Strata) by [@Niko1221](https://github.com/Niko1221) and contributors:** thanks for sharing ideas.

## Support this work

I build this fork alone, on my own hardware, and I'm looking for work. Donations pay for test hardware (AMD cards, SSDs, RAM), electricity bills and rent: [paypal.me/neuralll](https://paypal.me/neuralll). For jobs or contract work, write to me on [LinkedIn](https://www.linkedin.com/in/neuralll/).

Built by **Ladislav Nevery** ([LinkedIn](https://www.linkedin.com/in/neuralll/)). Open to work: LLM inference, CUDA, C++.

*Sparky is built on llama.cpp. Its own documentation: [README of llama.cpp](https://github.com/ggml-org/llama.cpp#readme), [how to build](docs/build.md).*
