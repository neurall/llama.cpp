# Rocket LLama

Built by **Ladislav Nevery** ([LinkedIn](https://www.linkedin.com/in/neuralll/)). Open to work: LLM inference, CUDA, C++.



A fork of llama.cpp for MoE models larger than your VRAM. The free VRAM of every GPU becomes a cache of the experts that are in use, the CPU computes the rest in parallel, and long prompts stream the missing experts to the GPUs in large passes. On the same machine with the same request: up to **58x the prompt speed** (Kimi K3.1 with 2 SSDs; 45x with 1 SSD) and **10.4x the decode speed** (DeepSeek 4.1 Flash) of stock llama.cpp.

```sh
llama-server -m MiMo-V2.6-Flash-RL-GSQ-RCO-3bit.gguf
```

No `-c`, `-ub`, `-ngl` or `--moe` flags: the context, the micro-batch, the expert placement and the threads are sized per request.

**Download:** the [latest release](https://github.com/neurall/llama.cpp/releases/latest) is one zip for Linux and Windows x64 with the CPU, CUDA, Vulkan and HIP backends. NVIDIA cards also need the `cudart-` archive for their system if CUDA 13 is not installed.

## Best gains against stock llama.cpp

One row per model and machine: our best valid run against the official stock binary, on the same machine and with the same request, each build on its own defaults (`-np 1` only). **i/s** = prompt tokens per second, **o/s** = generated tokens per second. Both answers are linked (ours, then stock). Sorted by the bigger of the two gains.

| model | machine | test | prompt i/s: stock → ours | decode o/s: stock → ours | ours | stock | answers |
|---|---|---|---|---|---|---|---|
| Kimi K3.1 Pro IQ1_S, 2 SSDs | TR | 13k/1k§ | 1.49 → 86.0 (**58x**, the model on both drives, `--multissd`) | 0.31 → 2.74 (8.8x) | b16028 | b12426 | [31951](fork/outputs/31951.txt), [29437s](fork/outputs/29437s.txt) |
| Kimi K3.1 Pro IQ1_S, 1 SSD | TR | 13k/1k§ | 1.49 → 67.5 (**45x**) | 0.31 → 2.88 (**9.3x**) | b16019 | b12426 | [31920](fork/outputs/31920.txt), [29437s](fork/outputs/29437s.txt) |
| Kimi K3.1 Pro IQ1_S | TR | 4k edit/1k§§ | 1.58 → 48.1 (**30x** with 1 SSD) | 0.30 → 2.70 (**9.0x**) | b19611 | b13171 | [54624](fork/outputs/54624.txt), [47887s](fork/outputs/47887s.txt) |
| MiMo 2.6 Flash 3-bit | R7 | 12k/1k | 49.4 → 1241.1 (**25.1x**) | 13.99 → 25.71 (1.8x) | b14965 | b11829 | [24369](fork/outputs/24369.txt), [18221s](fork/outputs/18221s.txt) |
| DeepSeek 4.1 Flash IQ2_XXS | R7 | short/1k | - | 1.47 → 32.95 (**22.4x**) | b14939 | b11887 | [24094](fork/outputs/24094.txt), [19818s](fork/outputs/19818s.txt) |
| Ling 3.2 Flash 189G | TR | 12k/1k | 36.6 → 781.9 (**21.4x**) | 5.51 → 19.17 (3.5x) | b18571 | b13146 | [45432](fork/outputs/45432.txt), [45118s](fork/outputs/45118s.txt), [45125s](fork/outputs/45125s.txt) |
| MiMo 2.6 Flash 3-bit | 5090 | 12k/1k | 141.3 → 3016.3 (**21.3x**) | 6.83 → 36.13 (5.3x) | b13348 | b11799 | [14701](fork/outputs/14701.txt), [14700s](fork/outputs/14700s.txt) |
| GLM 5.3 Flash 3-bit | R7 | 16k/1k† | 41.7 → 869.6 (**20.9x**) | 12.53 → 19.56 (1.6x†) | b14939 | b11887 | [24065](fork/outputs/24065.txt), [19572s](fork/outputs/19572s.txt) |
| GLM 5.3 Flash 3.5-bit | R7 | 12k/1k | 34.3 → 614.9 (**17.9x**) | 10.72 → 15.18 (1.4x) | b14954 | b11829 | [24296](fork/outputs/24296.txt), [18275s](fork/outputs/18275s.txt) |
| Ergo IQ2_XXS (265 GiB) | TR | 12k/1k | 25.5 → 377.7 (**14.8x**) | 0.84 → 10.54 (12.5x) | b18088 | b13086 | [44325](fork/outputs/44325.txt), [44313s](fork/outputs/44313s.txt) |
| MiMo 2.6 Flash 3-bit | TR | 12k/1k | 115.6 → 1699.9 (**14.7x**) | 30.01 → 47.90 (1.6x) | b15463, b17365 | b12317 | [28397](fork/outputs/28397.txt), [38640](fork/outputs/38640.txt), [26475s](fork/outputs/26475s.txt) |
| Qwen3.8 Flash Next IQ4_XS | R7 | 15k/1k | 176.8 → 1934.1 (**10.9x**) | 29.14 → 52.31 (1.8x) | b13845, b14705 | b12131 | [23477](fork/outputs/23477.txt), [23510](fork/outputs/23510.txt), [23452s](fork/outputs/23452s.txt) |
| NemoChonk Flash 422B IQ1_S, 2 cards | TR | 12k/1k (stock 16k) | 145.9 → 1204.0 (8.3x) | 3.43 → 36.39 (**10.6x**) | b19618 | b13515 | [54775](fork/outputs/54775.txt), [53669s](fork/outputs/53669s.txt) |
| DeepSeek 4.1 Flash IQ2_XXS | TR | 2k/1k | 81.0 → 427.2 (5.3x) | 5.02 → 52.09 (**10.4x**) | b18613 | b12317 | [46069](fork/outputs/46069.txt), [26797s](fork/outputs/26797s.txt) |
| Inkling 2 Mini IQ4_XS | 4060L | 12k/1k | 196.7 → 556.2 (2.8x) | 3.78 → 36.59 (**9.7x**) | b18096, b18077 | b12833 | [44066](fork/outputs/44066.txt), [43879](fork/outputs/43879.txt), [37377s](fork/outputs/37377s.txt) |
| Qwen3-Next 80B IQ4_XS, 1 card at 370 W | TR | 12k/1k | 617.3 → 5207.9 (**8.4x**) | 83.58 → 146.69 (1.8x) | b19611 | b13515 | [54683](fork/outputs/54683.txt), [54679s](fork/outputs/54679s.txt) |
| NemoChonk Flash 422B IQ1_S | TR | 3k/1k | 159.6 → 687.0 (4.3x) | 3.76 → 29.81 (**7.9x**) | b19510 | b13515 | [53664](fork/outputs/53664.txt), [53673s](fork/outputs/53673s.txt) |
| Qwen3.8 Flash Next IQ4_XS | TR | 14k/1k | 443.2 → 2769.1 (**6.2x**) | 50.42 → 80.67 (1.6x) | b17509 | b12499 | [40135](fork/outputs/40135.txt), [30903s](fork/outputs/30903s.txt) |
| Qwen3.8 Flash Next IQ3_S | R7 | 3k/1k | 387.2 → 1777.2 (**4.6x**) | 44.59 → 56.18 (1.3x) | b14939 | b11829 | [24122](fork/outputs/24122.txt), [18270s](fork/outputs/18270s.txt) |
| ERNIE 5.5 Flash IQ3_XXS/IQ4_XS | TR | 12k/1k | 116.3 → 466.3 (**4.0x**) | 18.05 → 32.22 (1.8x) | b17365 | stock + PR‡ | [37968](fork/outputs/37968.txt), [37969](fork/outputs/37969.txt), [36687s](fork/outputs/36687s.txt) |
| NemoChonk Nano 95B IQ2_M | 4060L | 12k/1k | 122.2 → 484.8 (**4.0x**) | 17.63 → 24.73 (1.4x) | b19611 | b13515 | [54754](fork/outputs/54754.txt), [54750s](fork/outputs/54750s.txt) |
| NemoChonk Nano 95B IQ2_M, 1 card at 370 W | TR | 12k/1k | 631.6 → 2425.0 (**3.8x**) | 61.26 → 72.60 (1.2x) | b19611 | b13515 | [54677](fork/outputs/54677.txt), [54675s](fork/outputs/54675s.txt) |
| Qwen3.8 Flash Next IQ3_S | TR | 16k/1k (stock 14k) | 754.5 → 2797.3 (**3.7x**) | 58.22 → 89.36 (1.5x) | b16851 | b12499 | [35023](fork/outputs/35023.txt), [30905s](fork/outputs/30905s.txt) |
| Hy4 Flash IQ2_AH | TR | 4k edit | 329.4 → 1104.6 (**3.4x**) | 28.2 → 39.37 (1.4x) | b16907, b16923 | b12804 | [36108](fork/outputs/36108.txt), [36465](fork/outputs/36465.txt), [36475s](fork/outputs/36475s.txt) |
| Qwen3.6 35B-A3B 2-bit | 4060L | 12k/1k | 874.6 → 2336.2 (**2.7x**) | 42.84 → 62.26 (1.5x) | b17210 | b12833 | [37331](fork/outputs/37331.txt), [37351s](fork/outputs/37351s.txt) |
| NemoChonk Nano 95B IQ2_M, 2 cards | TR | 12k/1k | 1655.7 → 2530.8 (**1.5x**) | 82.47 → 83.94 (1.0x) | b19611 | b13515 | [54665](fork/outputs/54665.txt), [54663s](fork/outputs/54663s.txt) |
| Qwen4 35B-A3B IQ4_XS, 1 card at 370 W | TR | 12k/1k | 3928.5 → 6049.5 (**1.5x**) | 122.20 → 148.63 (1.2x) | b19611 | b13515 | [54688](fork/outputs/54688.txt), [54686s](fork/outputs/54686s.txt) |
| Qwen3.6 35B-A3B 2-bit, 1 card at 370 W | TR | 12k/1k | 5188.7 → 7401.7 (**1.4x**) | 164.92 → 168.23 (1.0x) | b19611 | b13515 | [54698](fork/outputs/54698.txt), [54696s](fork/outputs/54696s.txt) |

**Tests:** 12k/1k = 12.4k-13.8k-token code-review prompt, 1024 tokens out (13k-16k: the same review, longer); 2k/1k and 3k/1k = a 2k-3k-token source file to review or edit; 4k edit = a 4k-token source file plus an edit instruction; short/1k = one-line prompt, 1024 tokens out (too short to time the prompt).
**Machines:** **TR** = Threadripper PRO 3975WX (32 cores), 256 GB DDR4-3200 in 8 channels, 2x RTX 3090 (both PCIe 4.0 x16); **R7** = Ryzen 7 3700X, 128 GB DDR4-3200, 2x RTX 3090 (x16 + x4); **5090** = a rented server with one RTX 5090 (PCIe 5.0 x16); **4060L** = laptop, Ryzen 9 8945HS (8 cores), 32 GB RAM, RTX 4060 Laptop 8 GB, Windows 10.
§§ stock read a 4.6k-token review prompt, ours a 4k-token source file with an edit instruction; both wrote 1024 tokens. † stock was asked for 64 tokens there, so that decode gain is for information. ‡ stock has no ERNIE 5.5 support yet: stock b12220 plus upstream PR #31925 and our model loader. NemoChonk (Mistral): the Xylolabs GGUF has no chat template, both builds ran with `--jinja --chat-template-file models/templates/mistralai-NemoChonk.jinja --special`. Two-card runs on TR were capped at 280 W a card because the Dell card overheats above that; the one-card rows ran on the other card at 370 W. The b19611 one-card rows and NemoChonk Nano ran without the automatic draft (`--moe spec-auto=0`). Dense models, and most models that fit in VRAM, run at stock speed and are left out. Older tables, the per-feature gains and perplexity: [fork/docs/perf-history.md](fork/docs/perf-history.md), [fork/docs/features.md](fork/docs/features.md). § stock got a 1.2k-token prompt and 357 tokens out there; with a 4.6k-token prompt and 1024 out (b13171) it reads 1.58 i/s and writes 0.30 o/s.

## Draft models and copying: gains at full power

A draft model proposes the next tokens and the big model checks several in one pass. Copying does the same without a draft model: it proposes text that already stands in the prompt, the answer or an earlier request, and it is on by default. One row per model, the fastest setup we measured. **TR** with both RTX 3090 at 280 W, first request, one run each.

| model | test | without (o/s) | fastest (o/s) | how | prompt i/s: without → fastest | answers |
|---|---|---|---|---|---|---|
| Qwen3.6 35B-A3B 2-bit | repeat a file | 174.8 | **361.7** (**2.07x**) | MTP draft + copying | 5514 → 4579 | [55168](fork/outputs/55168.txt), [55172](fork/outputs/55172.txt) |
| NemoChonk Nano 95B IQ2_M | repeat a file | 86.7 | **168.4** (**1.94x**) | MTP draft + copying | 2122 → 1668 | [55145](fork/outputs/55145.txt), [55147](fork/outputs/55147.txt) |
| Qwen3.8 Flash Next IQ4_XS | repeat a file | 77.1 | **137.3** (**1.78x**) | MTP draft + copying | 1878 → 1669 | [55148](fork/outputs/55148.txt), [55150](fork/outputs/55150.txt) |
| NemoChonk Flash 422B IQ1_S | 12k/1k | 33.9 | **44.3** (**1.31x**) | MTP draft | 1118 → 833 | [54785](fork/outputs/54785.txt), [54790](fork/outputs/54790.txt) |

**Repeat a file** = explain a 3k-token source file, then write it out again with comments: the best case for copying. On new text the draft does most of the work. The draft slows prompts; it held 1 % (Qwen3.6) and 4 % (Nano, Qwen3.8) of the expert cache here, and a small card gives up a bigger share. For long prompts with short answers leave out `-md`. First three rows b19694, last row b19618 and a development build after it. Each setup on its own: [fork/docs/perf-history.md](fork/docs/perf-history.md).

## Where it wins

- **Wins:** MoE models that do not fit in VRAM. The less of the model fits, the bigger the gain, down to models larger than RAM (Kimi K3.1, DeepSeek), which run partly from the SSD.
- **Same as stock:** models that fit in VRAM, and dense models.
- **8 GB cards:** Qwen3.8 Flash Next and Inkling 2 Mini run on 8 GB GPUs from b17211 (on b17220 both failed there).
- **Little free RAM (Windows laptops):** the RAM pool fills at the SSD's speed (Inkling 2 Mini on a 31 GiB laptop with 12 GB left for the pool: 5.2 GiB in 3.4 s, decode 20-28 o/s; before: 65 s and 5-6 o/s). Needs the release after b17488.
- **MiniMax M3.1 Flash** (block-sparse attention with an indexer in every layer) loads and answers; stock llama.cpp b13515 refuses the file (it expects no indexer in the first three layers).
- **Draft models (MTP heads, DSpark)** take their VRAM from the expert cache, never beside it. A draft that does not pay is unloaded once after a request, and its VRAM goes back to the experts: NemoChonk Nano on the 8 GB laptop, 22.0 o/s with its draft in the first request, 26.8 o/s in the second.

<img src="fork/docs/img/vram-layout.svg" alt="One VRAM buffer per GPU: compute graph, KV and expert cache share it" width="100%">

## Against Strata on an 8 GB laptop

Same session, 2026-12-18, **4060L** (ASUS GA403UV: RTX 4060 Laptop 8 GB, Ryzen 9 8945HS, 32 GB RAM, Windows), Qwen4-35B-A3B UD-IQ4_XS (about twice the card), 13.8k-token code-review prompt, 1024 tokens out, two runs each. Ours is b18904, a development build (layer_time_w10).

| engine | drafting | prompt i/s | decode o/s | answers |
|---|---|---|---|---|
| **ours b18904** | MTP (`--spec-type draft-mtp`) | 1714 / 1747 | **65.2 / 68.8** | [50894](fork/outputs/50894.txt), [50895](fork/outputs/50895.txt) |
| **ours b18904** | none | **1470 / 1828** | 54.9 / 54.5 | [50890](fork/outputs/50890.txt), [50891](fork/outputs/50891.txt) |
| Strata 0.2.29 | its default | 1222 / 1297 | 54.5 / 60.3 | [50885](fork/outputs/50885.txt), [50886](fork/outputs/50886.txt) |
| Strata 0.2.29 | no draft model, its suffix copying still on (`--drafting off --mtp off`) | 758 / 950 | 52.7 / 52.3 | [50887](fork/outputs/50887.txt), [50888](fork/outputs/50888.txt) |

With drafting on in both: prompt +35-43%, decode +8-26%.

Strata also drafts by copying repeats from the text (suffix drafts), in both of its rows. Ours ran without any copying.

## Quick start

```sh
llama-server -m MODEL.gguf                 # OpenAI-compatible server, everything automatic
llama-cli    -m MODEL.gguf -p "hello"
```

The fork's defaults apply only when a MoE model is larger than the free VRAM of all GPUs; other models, and every setting you pass yourself, behave as in upstream. The chosen values are printed at startup (`-lv 5` prints all of them).

| switch | effect |
|---|---|
| `--fork off` | upstream behaviour for everything |
| `-at off` | no automatic tuning (the fork's other defaults stay) |
| `--moe fixed=1` | repeatable output for benchmarks |
| `--moe dense-split=0` / `=1` | force one card / the dense split over the cards |
| `--moe-expert-cache 0` | expert cache off |
| `GET /status` | server phase (loading, prefill, generation) with live ms per token |

Every `--moe` key and its default: [fork/docs/fork-knobs.md](fork/docs/fork-knobs.md). How a row is reproduced: [fork/docs/perf-history.md](fork/docs/perf-history.md#reproduce).

## Known limits

- **Measured hardware:** two machines with 2x RTX 3090, a rented RTX 5090, an RTX 4060 laptop (8 GB) and a Radeon 780M (Vulkan, HIP). 3+ GPUs and mixed vendors are untested.
- **The first runs of a model are slower:** the hot-expert map is learned from use and kept in `moe-state.ini`; the release ships pre-learned maps in `hotmaps/`.
- **Output can differ between runs** even at temperature 0: a cached expert runs on the GPU, a missed one on the CPU, and they round slightly differently (`--moe fixed=1` fixes the placement). Perplexity matches stock within noise ([table](fork/docs/perf-history.md#quality)).

## Credits and thanks

- **Georgi Gerganov ([ggerganov](https://github.com/ggerganov)) and every contributor to [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml**: this fork is a small layer on a fantastic project that has given so much to so many people for so many years. Thank you.
- **[@csantiago78](https://github.com/csantiago78)** and their pull request [#27861](https://github.com/ggml-org/llama.cpp/pull/27861) ("GPU-resident LRU cache for host-offloaded MoE expert weights"), the starting point of this fork's expert cache. It has since diverged (window and admission instead of LRU, one global pool instead of fixed slots per layer), but the idea and the first working version are theirs.
- **People who tried this fork and reported back**: [@MichaelDietzel](https://github.com/MichaelDietzel) (tested on a 2080 Ti and asked for documentation of the `--moe` keys and of multi-GPU use), [@Volunteer-1](https://github.com/Volunteer-1) (Windows build report and the same documentation questions; every flag is now documented in [fork/docs/fork-knobs.md](fork/docs/fork-knobs.md)), [@homeofe](https://github.com/homeofe) (the small-VRAM data point where the cache was slower than stock, and the AVX2 dot products for IQ3_S and IQ3_XXS in `ggml-cpu`, merged into this fork, MIT license) and [@yuffx](https://github.com/yuffx) (the PCIe-bound explanation of that result).
- **[Strata](https://github.com/Niko1221/Strata) by [@Niko1221](https://github.com/Niko1221) and the Strata contributors**: ideas for a few of this fork's later decode tweaks, worth up to about a fifth more decode speed on some models, on top of the lead over stock shown in the table above: a dedicated per-core thread pool for the experts the CPU computes (the fork computed them through the CPU backend before), split kernels for the hyper-connection mix, and overlapping the parts of a decode token on the card. We reimplemented these ideas in our own code and carried some of them over to models Strata does not support yet, GLM 5.3 and MiMo 2.6, with Kimi K3.1 next; the gains there are still small. Strata's speeds are a benchmark target we measure against.

## Support this work

I build this fork alone, on my own hardware, and I'm looking for work. Donations pay for test hardware (AMD cards, SSDs, RAM), electricity bills and rent: [paypal.me/neuralll](https://paypal.me/neuralll). For jobs or contract work, write to me on [LinkedIn](https://www.linkedin.com/in/neuralll/).

---

*The original llama.cpp README follows below.*

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
