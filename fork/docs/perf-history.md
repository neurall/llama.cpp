# Performance history

Older measurements, newest first. The newest table is in the [README](../../README.md).

**Reading the tables.** *Stock* is the official llama.cpp binary with its own settings, *ours* is this program with its own settings, on the same computer with the same request. *Prompt* (`pp`, `i/s`) is the speed
at which the prompt is read, *decode* (`t/s`, `o/s`) the speed at which the answer is written, both in tokens per second. `b12345` is a build number. **12k/1k** means a prompt of about 12 thousand tokens and an answer of about one thousand. `-` is not
measured. A number in the column of answers links to the stored answers of the two runs.

- [Draft models and copying](#draft-models-and-copying)
- [Threadripper PRO, two RTX 3090 on full links](#threadripper-pro-two-rtx-3090-on-full-links)
- [Release b16046](#release-b16046)
- [Two cards for one prompt](#two-cards-for-one-prompt)
- [What each feature contributes](#what-each-feature-contributes)
- [Build b13180 and earlier](#build-b13180-and-earlier)
- [Small cards and CPU only](#small-cards-and-cpu-only)

<a id="reproduce"></a>
**Measure it yourself.** Download the release and an official [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases), start each with the same model, and send the same request twice. The requests are in
[fork/prompts](../prompts/) (`req-12k-1k.json`, `req-3k-1k-a.json`, `req-short-1k.json`). The answer holds `prompt_per_second` and `predicted_per_second`. [How to compare fairly](../bench/README.md#what-makes-a-comparison-fair).

<a id="quality"></a>
**Quality.** The program computes the same model as llama.cpp: [perplexity.md](perplexity.md).

## Draft models and copying

A draft model proposes the next tokens and the big model checks several in one pass. Copying does the same without a draft model: it proposes text that already stands in the prompt, the answer or an earlier request. Copying is on by default, and both work together. Threadripper PRO 3975WX, both RTX 3090 at 280 W, first request.

| model | test | build | without (o/s) | with (o/s) | gain | answers |
|---|---|---|---|---|---|---|
| NemoChonk Flash 422B IQ1_S, MTP draft | 12k/1k | b19618, b19619* | 33.9 | **44.3** | **1.31x** (prompt 1118 → 833 i/s) | [54785](../outputs/54785.txt), [54790](../outputs/54790.txt) |
| NemoChonk Nano 95B IQ2_M, MTP draft | 12k/1k | b19618, b19619* | 85.6 | **94.3** | **1.10x** | [54792](../outputs/54792.txt), [54800](../outputs/54800.txt) |

**Draft and copying apart**, b19694, 3k-token prompt: explain a source file, then repeat it with comments, 2000-3000 tokens out. One run each; copying gains this much because the answer repeats the file, on new text it gains little.

| model | neither (o/s) | draft only (o/s) | draft + copying (o/s) | prompt (i/s): neither → draft → both | draft's share of the expert cache | answers |
|---|---|---|---|---|---|---|
| Qwen3.6 35B-A3B 2-bit, MTP draft | 174.8 | 219.6 (1.26x) | **361.7** (**2.07x**) | 5514 → 4919 → 4579 | 0.8 % (0.3 of 44 GiB) | [55168](../outputs/55168.txt), [55171](../outputs/55171.txt), [55172](../outputs/55172.txt) |
| NemoChonk Nano 95B IQ2_M, MTP draft | 86.7 | 115.4 (1.33x) | **168.4** (**1.94x**) | 2122 → 1672 → 1668 | 4 % (1.7 of 41 GiB) | [55145](../outputs/55145.txt), [55146](../outputs/55146.txt), [55147](../outputs/55147.txt) |
| Qwen3.8 Flash Next IQ4_XS, MTP draft | 77.1 | 110.3 (1.43x) | **137.3** (**1.78x**) | 1878 → 1664 → 1669 | 4 % (1.8 of 41 GiB) | [55148](../outputs/55148.txt), [55149](../outputs/55149.txt), [55150](../outputs/55150.txt) |

The draft slows prompts: by 11 % (Qwen3.8), 11 to 17 % (Qwen3.6) and 21 % (Nano) at the shares above. On smaller cards it takes a bigger share of the cache, so measure there. It also makes more experts travel to the cards: 2.9x the copied data for Nano, 1.5x for Qwen3.8 over the whole request.

\* a development build between two releases. The draft makes NemoChonk Flash's prompts slower; for long prompts with short answers leave out `-md`.

## Threadripper PRO, two RTX 3090 on full links

Threadripper PRO 3975WX (32 cores), 256 GB DDR4-3200 in 8 channels, 2x RTX 3090 on PCIe 4.0 x16, power-limited to 280 W each. Against the older computer below this has 4x the memory bandwidth and the full PCIe link on the second card.

| model | test | stock decode (t/s) | ours decode (t/s) | stock prompt (t/s) | ours prompt (t/s) | decode gain | prompt gain | stock build | ours build | answers (ours, stock) |
|---|---|---|---|---|---|---|---|---|---|---|
| MiMo-V2.6-Flash 3-bit | 12k/1k | 30.01 | **36.65** | 115.6 | **1458.0** | 1.22x | **12.6x** | b12317 | b15065 | [26477](../outputs/26477.txt), [26475s](../outputs/26475s.txt) |
| MiMo-V2.6-Flash 3-bit | 3k/1k | - | 37.96 | - | 660.7 | - | - | - | b15065 | [26479](../outputs/26479.txt) |
| MiMo-V2.6-Flash 3-bit | short/1k | - | 41.19 | - | - | - | - | - | b15065 | [26481](../outputs/26481.txt) |

Measured 2026-11-12, two runs per cell, the faster one shown; `-` = not measured on this machine yet. Stock gained the most from this machine: it computes the experts on the CPU, so the 8-channel memory made it 2.1x faster in decode and 2.3x in prompt processing than on the older computer (MiMo 12k/1k: 13.99 to 30.01 t/s, 49.4 to 115.6 prompt t/s); ours gained 1.38x and 1.42x (26.6 to 36.65 t/s, 1025 to 1458 prompt t/s).

## Release b16046

Each row: the official upstream binary (stock, its own defaults, `-np 1`) against this fork, same machine, same request, same day. **12k/1k** = 12.4k-13.8k-token code-review prompt, 1024 tokens out; **3k/1k** = about 3k-token source file plus an edit instruction, answer up to 1024 tokens; **short/1k** = one-line prompt, 1024 tokens out (too short to time the prompt). Decode = generated tokens/s, prompt = prompt tokens/s. Every answer is stored in [fork/outputs](../outputs) (`<id>.txt` ours, `<id>s.txt` stock).

One run of ours (the best valid run among our builds; the build column names it) against the official stock run of the same cell closest to stock's median (the stock column names its version; stock binaries are pulled, never built). Every number is from those two runs, whose answers are in the output column (ours on top, stock below, so you can open both). Sorted by the bigger gain; rows where neither gain reaches +10% are left out (models that fit in VRAM and the dense 27B models run at stock speed). Upper number stock, lower ours. **12k/1k** = 12.4k-13.8k-token code-review prompt, 1024 tokens out; **15k/1k** = the same review at 15.5k tokens; **16k/1k** = the same review at 16k tokens; **3k/1k** = ~3k-token source file plus an edit instruction, answer up to 1024 tokens; **short/1k** = one-line prompt, 1024 tokens out (no prompt speed: too short to time). t/s = decode, pp = prompt processing, ppl = perplexity on b13600 (details below; - = not measured for that build). Valid = same power limits as stock (x4 card 220 W, x16 card 280 W), answer not looped, decode only from answers of 256+ tokens. 2x RTX 3090 (x16 + x4), Ryzen 7 3700X, 128 GB DDR4-3200.

| model | test | t/s | pp | gain t | gain pp | ppl | build | stock | output |
|---|---|---|---|---|---|---|---|---|---|
| MiMo 2.6F 3-bit | 12k/1k | 13.99<br>25.71 | 49.4<br>1241.1 | +84% | +2412% 25.1x | -<br>- | **b14965** | b11829 | [24369](../outputs/24369.txt)<br>[18221s](../outputs/18221s.txt) |
| MiMo 2.6F 3-bit | 16k/64† | 13.73<br>26.67 | 48.6<br>1123.9 | +94% 1.94x† | +2212% 23.12x | -<br>- | b13954 | b11887 | [19204](../outputs/19204.txt)<br>[19571s](../outputs/19571s.txt) |
| DeepSeek 4.1 IQ2_XXS* | short/1k | 1.47<br>32.95 | -<br>- | +2141% 22.4x | - | -<br>- | b14939 | b11887 | [24094](../outputs/24094.txt)<br>[19818s](../outputs/19818s.txt) |
| MiMo 2.6F 3-bit, 1× RTX 5090 | 12k/1k | 6.83<br>36.13 | 141.3<br>3016.3 | +429% 5.3x | +2035% 21.3x | -<br>- | b13348 | b11799 | [14701](../outputs/14701.txt)<br>[14700s](../outputs/14700s.txt) |
| GLM 5.3 3-bit | 16k/1k† | 12.53<br>19.56 | 41.7<br>869.6 | +56%† | +1985% 20.9x | -<br>- | b14939 | b11887 | [24065](../outputs/24065.txt)<br>[19572s](../outputs/19572s.txt) |
| DeepSeek 4.1 IQ2_XXS* | 3k/1k | 1.46<br>26.25 | 39.1<br>336.4 | +1698% 18.0x | +760% 8.6x | -<br>- | b14939 | b11887 | [24092](../outputs/24092.txt)<br>[19814s](../outputs/19814s.txt) |
| GLM 5.3 3.5-bit* | 12k/1k | 10.72<br>15.18 | 34.3<br>614.9 | +42% | +1693% 17.9x | -<br>- | b14954 | b11829 | [24296](../outputs/24296.txt)<br>[18275s](../outputs/18275s.txt) |
| GLM 5.3 3-bit | 12k/1k | 12.8<br>19.8 | 43<br>689 | +55% | +1518% 16.2x | 1.7626<br>1.7578 | b13838 | b11829 | [18209](../outputs/18209.txt)<br>[18232s](../outputs/18232s.txt) |
| MiMo 2.6F 3-bit | 3k/1k | 14.1<br>31.6 | 48<br>754 | +124% 2.2x | +1460% 15.6x | 1.8758<br>1.8758 | b13838 | b11829 | [18199](../outputs/18199.txt)<br>[18223s](../outputs/18223s.txt) |
| GLM 5.3 3-bit | 3k/1k | 12.7<br>20.2 | 40<br>617 | +59% | +1443% 15.4x | 1.7626<br>1.7578 | b13838 | b11829 | [18211](../outputs/18211.txt)<br>[18235s](../outputs/18235s.txt) |
| GLM 5.3 3.5-bit* | 3k/1k | 10.70<br>17.05 | 32.5<br>465.7 | +59% | +1333% 14.3x | -<br>- | b14940 | b11829 | [24158](../outputs/24158.txt)<br>[18277s](../outputs/18277s.txt) |
| DeepSeek 4.1 IQ2_XXS* | 16k/1k | 1.46<br>18.60 | 42.5<br>347.9 | +1174% 12.7x | +719% 8.2x | -<br>- | b14563 | b11887 | [22095](../outputs/22095.txt)<br>[19809s](../outputs/19809s.txt) |
| Qwen 3.8 Next IQ4_XS | 15k/1k | 29.14<br>52.31 | 176.8<br>1934.1 | +80% | +994% 10.9x | -<br>- | b13845, b14705 | b12131 | [23477](../outputs/23477.txt), [23510](../outputs/23510.txt)<br>[23452s](../outputs/23452s.txt) |
| Qwen 3.8 Next IQ4_XS | 16k/1k† | 31.98<br>50.98 | 207.9<br>1907.5 | +59%† | +818% 9.2x | -<br>- | b14939 | b11887 | [24059](../outputs/24059.txt)<br>[19568s](../outputs/19568s.txt) |
| Qwen 3.8 Next IQ4_XS | 12k/1k | 32.6<br>52.7 | 213<br>1902 | +62% | +793% 8.9x | 1.4101<br>1.4101 | b13838, b14020 | b11829 | [18203](../outputs/18203.txt), [19588](../outputs/19588.txt)<br>[18227s](../outputs/18227s.txt) |
| Qwen 3.8 Next IQ4_XS | 4k/64† | 30.22<br>53.92 | 209.5<br>1705.0 | +78% 1.78x† | +714% 8.14x | -<br>- | b13964 | b11887 | [19270](../outputs/19270.txt)<br>[19567s](../outputs/19567s.txt) |
| Qwen 3.8 Next IQ4_XS | 3k/1k | 32.1<br>54.9 | 209<br>1339 | +71% | +542% 6.4x | 1.4101<br>1.4101 | b13842 | b11829 | [18381](../outputs/18381.txt)<br>[18228s](../outputs/18228s.txt) |
| Qwen 3.8 Next IQ3_S | 3k/1k | 44.59<br>56.18 | 387.2<br>1777.2 | +26% | +359% 4.6x | -<br>- | b14939 | b11829 | [24122](../outputs/24122.txt)<br>[18270s](../outputs/18270s.txt) |
| Qwen 3.8 Next IQ3_S | 12k/1k | 43.8<br>53.6 | 372<br>1477 | +22% | +297% 4.0x | 1.3927<br>1.3927 | b13586 | b11742 | [16719](../outputs/16719.txt)<br>[17094s](../outputs/17094s.txt) |
| MiMo 2.6F 3-bit | short/1k | 14.1<br>34.8 | -<br>- | +147% 2.5x | - | 1.8758<br>1.8758 | b13838 | b11829 | [18201](../outputs/18201.txt)<br>[18225s](../outputs/18225s.txt) |
| Qwen 3.8 Next IQ4_XS | short/1k | 30.9<br>55.1 | -<br>- | +78% | - | 1.4101<br>1.4101 | b13586 | b11742 | [16788](../outputs/16788.txt)<br>[17114s](../outputs/17114s.txt) |
| GLM 5.3 3-bit | short/1k | 12.7<br>21.6 | -<br>- | +69% | - | 1.7626<br>1.7578 | b13838 | b11829 | [18213](../outputs/18213.txt)<br>[18236s](../outputs/18236s.txt) |
| GLM 5.3 3.5-bit* | short/1k | 10.7<br>17.1 | -<br>- | +59% | - | 1.6326<br>1.6265 | b13842 | b11829 | [18431](../outputs/18431.txt)<br>[18279s](../outputs/18279s.txt) |
| Qwen 3.8 Next IQ3_S | short/1k | 43.5<br>56.9 | -<br>- | +31% | - | 1.3927<br>1.3927 | b13563 | b11742 | [16766](../outputs/16766.txt)<br>[17102s](../outputs/17102s.txt) |

† Rows with a 64-token answer (/64): stock was asked for 64 tokens, below the 256 tokens a decode speed is taken from, so the decode gain of these rows is for information; the prompt gain stands. The new rows show the best decode speed and the best prompt speed among the runs of the cell (what the run list prints, two decimals); the linked answer is one of those runs, so its header can show a slower speed than the table.  
16k/1k†: ours answered 1024 tokens, stock was asked for 64 there, so the decode gain of those rows is for information too.  
Rows marked **1× RTX 5090**: a rented cloud server (2× EPYC 9J14, 760 GB RAM, one RTX 5090 at PCIe 5 x16), 2026-10-21, stock and ours minutes apart. All other rows: Ryzen 7 3700X, 128 GB DDR4, 2× RTX 3090 (the second at x4).  
\* GLM 3.5-bit (127.7 GiB) is larger than this machine's 128 GB RAM, so part of it runs from the SSD and the system swaps (up to about 4 GiB of swap in use during runs). Ours is faster than stock despite that.  
\* DeepSeek 4.1 IQ2_XXS (232 GiB) is far larger than the 128 GB RAM: stock reads it through the page cache at about 1.5 t/s; ours keeps the hot experts in VRAM and a pinned RAM pool and reads the rest from the SSD (O_DIRECT).  

Our builds in the table: b14965, b14939-b14954 (2026-11-08), b14563 (2026-11-02), and older rows from b13563-b14020 that newer builds did not beat by 5% or more. b13348 (2026-10-21) is the 1× RTX 5090 row, against stock b11799 of the same day; b13845 and b14705 (2026-11-05/06) are the 15k/1k row, against stock b12131 (2026-11-05). Stock versions differ per row (stock column): b11742 (2026-10-20), b11829 (2026-10-23), b11866 and b11887 (2026-10-24/26), each the newest official stock on the day of its row.

### What each part brought

| part | what it does | measured |
|---|---|---|
| **Prompt passes on the GPUs** | Experts the GPU does not hold are streamed to it during the prompt, in passes of up to 16k tokens, so every upload serves many tokens; stock computes them on the CPU | 16x-23x prompt speed on GLM and MiMo on the previous machine (stock 42-49 prompt t/s, ours 700-1150), 12.6x on the current one (MiMo 12k: 115.6 to 1458 prompt t/s); micro-batch 1024 to 4096 alone: 2.1x (GLM 12k: 176.6 to 370.1 prompt t/s) |
| **Expert cache in free VRAM (VRAM hot map)** | All free VRAM becomes one pool of expert blocks shared by all layers; the experts the tokens use most stay there, misses run on the CPU in parallel | decode +20% to +150% against stock on models that do not fit (table above); global pool against fixed slots per layer +2-4% |
| **Learned hot map kept between runs** | Each expert's lifetime use is saved per model (`moe-state.ini`) and preloaded at the next start; after a prompt, the blocks it borrowed are refilled with the hottest experts | first request after a restart +4-6% decode; decode after a 12k prompt +12.7% (cache hits 43% to 55%) |
| **RAM pool with direct SSD reads (RAM hot map)** | Experts live in a pinned RAM pool sized from free memory; experts outside it are read from the SSD with direct I/O, never through the page cache or a file mapping | DeepSeek generation +29-31%, first short prompt after a start 3-5x, MiMo edit prompt +28% (b14965 against b14929); models larger than RAM run at all |
| **Dynamic context and KV in the same pool** | No context is reserved: each request claims the KV it needs from the same VRAM as the experts and gives it back; if it does not fit, the KV converts in place to q8_0, then q4_0, then moves layers to RAM | no `-c` to guess; prompts that stock refuses at its automatic context (30k, 60k) run at full speed; MiMo 200k-token prompt 794 prompt t/s, 400k 363 prompt t/s; Qwen3.6-35B 200k 3259 prompt t/s; q8_0 KV perplexity within noise of f16 |
| **Compute buffer lent per pass** | The large prompt micro-batch borrows expert-cache blocks only for the pass and returns them for generation | +6.6% decode after a long prompt at the same prompt speed |
| **Dense split over several GPUs** | Tensor-parallel split of the dense (attention, shared) layers over the cards for long prompts, experts streamed to each card, chosen per request by a planner from measured link and compute speed | prompt speed at 60k tokens: Qwen3.6-35B +44% (2890 to 4169 prompt t/s), Qwen3.8 IQ3_S +25%, GLM-5.3 3.0-bit +23-25%; GLM 12k +35-70% (b14965); MiMo 200k +39% |
| **Expert split over several GPUs** | Each card computes its share of every layer's experts (MoE tensor parallelism), for models that do not fit the cards' memory | Qwen3.8 IQ4_XS 12k on 8 GiB cards: +19-23% prompt speed over one card (development build, next release) |
| **Next-layer prediction** | The next layer's router runs early on the current layer's input, so the upload of its experts starts while the current layer computes | 79% of the next layer's experts found in its predicted top 8, 94% in its top 16 |
| **Faster start** | Weights read with direct I/O at the drive's measured queue depth while earlier buffers are pinned | GLM-5.3 3.0-bit 69 s to 37 s until the server answers, DeepSeek-V4.1 71 s to 49.5 s (b15065) |

### What gain to expect

The gain depends on how much of the model fits in VRAM. Measured on the previous machine (2x RTX 3090, 48 GiB of VRAM, 128 GB RAM); *VRAM share* is 48 GiB divided by the model file. Prompt speed from the 12k prompt, decode speed from the short prompt, against stock b11742.

| model | file | VRAM share | prompt speed | decode speed |
|---|---|---|---|---|
| OLMoE-1B-7B Q4_K_M | 3.9 GiB | fits | - | +1% |
| Qwen3.6-35B-A3B | 11.4 GiB | fits | 1.0x | +1% |
| Qwen3.8 27B IQ4_NL (dense) | 15.2 GiB | fits | 1.0x | +0.3% |
| Qwen3.8 Next IQ1_M | 54.4 GiB | 88% | 1.04x | -0.5% |
| Qwen3.8 Next IQ3_S | 77.8 GiB | 62% | 3.9x | +31% |
| Qwen3.8 Next IQ4_XS | 87.2 GiB | 55% | 7.1x | +78% |
| MiMo-V2.6-Flash 3-bit | 107.7 GiB | 45% | 19.4x | +131% (2.3x) |
| GLM-5.3-Flash 3.0-bit | 109.4 GiB | 44% | 14.8x | +62% |
| GLM-5.3-Flash 3.5-bit* | 127.7 GiB | 38% | 6.7x | +37% |

- **Models that fit in VRAM, and dense models, run at stock speed.** The gains come from caching and streaming experts.

## Two cards for one prompt

Ryzen 7 3700X, 128 GB DDR4-3200 in two channels, RTX 3090 on x16 and RTX 3090 on x4.

**Where the two-card dense split starts to pay.** Per prompt, the planner measures one card and two cards and takes the faster; it does not use a fixed size. The medians of all runs since 2026-10-20 (220 + 280 W, answers not looped; each cell has 2 to 50 runs from several builds, so differences under 10% are noise) show where it wins:

| model | prompt | one card (pp t/s) | two cards (pp t/s) | official stock (pp t/s, build) | one card vs stock | two cards vs stock | best of our builds |
|---|---|---|---|---|---|---|---|
| Qwen3.8 Next IQ4_XS | 4k | 1684 | 1350 | 209, b11887 | 8.1x | 6.5x | pre7 |
|  | 8k | 1663 | 1513 | 213 (9k prompt), b11829 | 7.8x | 7.1x | pre9 |
|  | 11k | 1581 | 1824 | 211 (10k prompt), b11829 | 7.5x | 8.6x | rc5 |
|  | 12k | 1498 | 1648 | 213, b11829 | 7.0x | 7.7x | spass15 |
|  | 16k | 1543 | 1115 | 208, b11887 | 7.4x | 5.4x | pre9 |
|  | 30k | 1553 | 1554 | fail: context too small | - | - | ncard6 |
|  | 60k | 1600 | 1668 | fail: context too small | - | - | pre10 |
| Qwen3.8 Next IQ3_S | 12k | 1443 | - | 379, b11829 | 3.8x | - | relfx1 |
|  | 60k | 1546 | 1864 | fail: context too small | - | - | um6g |
| GLM-5.3-Flash 3.0-bit | 4k | 703 | 639 | 42 (5k prompt), b11829 | 16.7x | 15.2x | pre9 |
|  | 12k | 658 | 609 | 43, b11829 | 15.3x | 14.2x | ceil1 |
|  | 16k | 660 | 775 | 42, b11887 | 15.7x | 18.4x | pre10 |
|  | 30k | 557 | 686 | 42, b11887 | 13.3x | 16.3x | ncard6 |
|  | 60k | 566 | 694 | - | - | - | pre10 |
| MiMo-V2.6-Flash 3-bit | 4k | 905 | 903 | 48 (3.4k prompt), b11866 | 18.9x | 18.8x | pre13 |
|  | 8k | 1062 | 999 | 50, b11866 | 21.2x | 20.0x | relmf1 |
|  | 12k | 988 | 1150 (1 run) | 49, b11829 | 20.2x | 23.5x | rc5 |
|  | 16k | 906 | 1094 | 49, b11887 | 18.5x | 22.3x | pre9 |
|  | 60k | 846 | 841 | - | - | - | pre12 |

Stock cells: official ggml-org binaries with their own defaults (`-np 1` only, micro-batch and context auto); where the stock prompt size differs from the row it is named. **fail: context too small** = stock sizes its context itself (32768 tokens at 30k, 63488 at 60k on Qwen) and refuses a prompt that does not fit (a 30k prompt is 33.6k tokens, a 60k prompt 68.3k): `request (68337 tokens) exceeds the available context size (63488 tokens)`. It needs `-c` set by hand, which was not done here, so stock cannot serve these prompts as shipped; ours sizes the context per request. Stock is CPU-bound, so its prompt speed is nearly the same at every size (GLM 42-43, MiMo 48-50, Qwen IQ4_XS 208-213). "-" = not measured (stock at 60k would take 20 minutes or more per cell on GLM and MiMo; GLM 30k took 12 minutes).

- **The split starts to pay at about 11k-16k prompt tokens**: Qwen3.8 Next from 11k, GLM and MiMo from 16k (MiMo possibly 12k, one run). Below about 8k one card is as fast or faster (the second card sits in a x4 slot and the hand-offs between cards cost more than the shorter pass saves). The auto setup takes one card there.
- **Largest gains: GLM +18% to +26% (16k to 60k), MiMo +21% at 16k, Qwen3.8 Next +15% at 11k.** Qwen3.6 and OLMoE fit in VRAM and show no split gain.
- **Big contexts at full speed are one of the main benefits of this fork.** Stock sizes the context once at start from the free memory (32768 and 63488 tokens on the Qwen IQ4_XS and IQ3_S cells above); a longer prompt is refused. Ours claims the KV it needs per request from the same buffer as the experts and gives it back at the end of the request, so no `-c` has to be guessed and a big context costs nothing while it is not in use. Measured prompts, prompt speed (pp t/s), on this machine: Qwen3.8 Next IQ4_XS 60k 1600-1668 (stock: refused with its own context), Qwen3.6-35B 200k 3259 (decode 72.2 t/s), MiMo 200k 794 (decode 17.3 t/s) and 400k 363; the 200k cells with the antiloop sampler (repeat penalty 1.15) so the answers are real text, the speed is not touched by it. How it works: [kv-grow.md](kv-grow.md).
- The split is chosen by the planner and needs no switch; `--moe dense-split=0` forces one card, `=1` forces the split.

## What each feature contributes

Each row is one paired A/B on the same binary and settings, measured when the feature was added (2x RTX 3090 unless noted; older builds, one A/B each, so read them as the size of the effect, not as additive shares of the table above).

| feature | test | without | with | change |
|---|---|---|---|---|
| Expert cache in free VRAM | decode, models that do not fit | stock (no expert cache) | the table of b16046 above | +20% to +130% decode |
| Pinned weights (server default) | GLM 12k prompt, prompt speed | 180 pp t/s | 262 pp t/s | +45% |
| | Qwen 3.8 Next 12k prompt, prompt speed | 372 pp t/s | 538 pp t/s | +45% |
| Big micro-batch (`-ub` 1024 to 4096) | GLM 12k prompt, prompt speed | 176.6 pp t/s | 370.1 pp t/s | 2.1x |
| Micro-batch buffer lent to the prompt pass only | GLM 12k prompt then decode, `-ub` 4096 | 17.81 t/s (static buffer) | 18.99 t/s | +6.6% decode, same prompt speed (368.9 vs 367.6) |
| Prefill preheat | GLM 12k prompt then 256 tokens, 1 GPU, decode | 13.5 t/s (cache hits 43%) | 15.3 t/s (55%) | +12.7% |
| Learned hot experts kept between runs | GLM first request after restart, decode | 20.5-20.9 t/s | 21.8 t/s | +4-6% |
| Global expert pool (vs fixed slots per layer) | decode with 20-35% of the experts in VRAM | 132.5-177.5 t/s | 137.3-181.7 t/s | +2.1% to +3.6% (no change when most of the model fits) |
| Dense split over two cards (forced path) | Qwen 3.8 Next 4k prompt, prompt speed, 180+220 W | 1065 and 1113 pp t/s | 1274 and 1275 pp t/s | +17% (held back by the second card sitting in a slow x4 slot, 6 GB/s against 13 GB/s on the x16 card; cards on equal links gain more) |

Which features drive which number: the **expert cache** is what lifts decode over stock; **pinned weights and the big micro-batch** (with its buffer lent only to the prompt pass, so decode keeps its cache) are what lift prompt speed. The rest are smaller, single-digit effects.

**Pinned weights against memory mapping**, 2x RTX 3090, model in RAM, release b11341:

| test | mmap | pinned |
|---|---|---|
| GLM-5.3-Flash: 12k prompt, prompt t/s | 180 | **262 (+45%)** |
| GLM-5.3-Flash: 12k prompt, decode t/s | 15.6 | 16.3 (+5%) |
| GLM-5.3-Flash: chat, decode t/s | 20.4 | same |
| Qwen3.8-Flash-Next: 12k prompt, prompt t/s | 372 | **538 (+45%)** |
| Qwen3.8-Flash-Next: 12k prompt, decode t/s | 38.4 | 42.3 (+10%) |
| GLM-5.3-Flash: start until the server answers (model in page cache) | 38 s | ~100 s |

**One pool against fixed slots per layer**, 400-500 generated tokens, 3 or 4 runs (the last two rows 2 runs). The test copies hold the first 12 layers of the model:

| model, share of the experts that fit in VRAM | t/s fixed slots | t/s pool | cache hits fixed slots | cache hits pool |
|---|---|---|---|---|
| Qwen3.8-Flash-Next (12-layer test copy), 20% | 132.5 | 137.3 (+3.6%) | 80.2% | 83.1% |
| Qwen3.8-Flash-Next (12-layer test copy), 25% | 138.6 | 141.5 (+2.1%) | 83.6% | 85.5% |
| MiMo-V2.6-Flash 3-bit (12-layer test copy), 25% | 94.9 | 97.8 (+3.1%) | 71.7% | 73.4% |
| OLMoE-1B-7B, 35% | 177.5 | 181.7 (+2.4%) | 78.3% | 79.3% |
| GLM-5.3-Flash 3.0-bit, all free VRAM (2x RTX 3090) | 20.31 | 20.23 (same) | 72.9% | 73.3% |
| MiMo-V2.6-Flash 3-bit, all free VRAM (2x RTX 3090) | 32.70 | 32.44 (same) | 83.6% | 83.8% |

**Draft heads (MTP)**, 2x RTX 3090, release b11367: Qwen3.8-Flash-Next (1.9x the VRAM) **57.0 t/s with the draft, 47.1 without (1.21x)**. GLM-5.3-Flash (2.3x the VRAM) 17.6 with, 20.2 without, so
the draft is not used there.

## Build b13180 and earlier

### Build b13180 against upstream (2026-10-15)

Each build on its own defaults (auto against auto), `-np 1` only, 3 runs per cell, no warm-up run. Stock over ours, gain in brackets. **i** = long prompt, prompt speed; **io** = 1k in and 1k out, prompt speed and token speed; **o** = short prompt, long answer, token speed.  

| Model | i: prompt t/s | io: prompt t/s | io: tokens t/s | o: tokens t/s |
|---|---|---|---|---|
| MiMo-V2.6-Flash 3-bit | 54<br>**1074**&nbsp;<sub>(19.81x)</sub> | 48<br>**587**&nbsp;<sub>(12.29x)</sub> | 14.1<br>**33.7**&nbsp;<sub>(2.39x)</sub> | 14.1<br>**36.6**&nbsp;<sub>(2.60x)</sub> |
| GLM-5.3-Flash 3.0-bit | 43<br>**660**&nbsp;<sub>(15.43x)</sub> | 40<br>**393**&nbsp;<sub>(9.94x)</sub> | 12.5<br>**22.9**&nbsp;<sub>(1.83x)</sub> | 12.6<br>**22.5**&nbsp;<sub>(1.78x)</sub> |
| Qwen3.8-Flash-Next UD-IQ4_XS | 212<br>**1376**&nbsp;<sub>(6.50x)</sub> | 201<br>**801**&nbsp;<sub>(3.99x)</sub> | 30.7<br>**28.7**&nbsp;<sub>(0.93x)</sub> | missing |
| Qwen3.8-Flash-Next IQ3_S (78 GB) | 359<br>**1410**&nbsp;<sub>(3.92x)</sub> | 359<br>**643**&nbsp;<sub>(1.79x)</sub> | 42.5<br>**30.7**&nbsp;<sub>(0.72x)</sub> | 44.4<br>**40.4**&nbsp;<sub>(0.91x)</sub> |
| Qwen3.8-27B MTP Q5_K_M (both with MTP) | 1573<br>**1131**&nbsp;<sub>(0.72x)</sub> | 1378<br>**1040**&nbsp;<sub>(0.75x)</sub> | 34.5<br>**45.5**&nbsp;<sub>(1.32x)</sub> | 35.2<br>**32.3**&nbsp;<sub>(0.92x)</sub> |
| OLMoE-1B-7B Q4_K_M (fits VRAM) | missing | 13653<br>**15097**&nbsp;<sub>(1.11x)</sub> | 359.9<br>**359.1**&nbsp;<sub>(1.00x)</sub> | 486.6<br>**498.2**&nbsp;<sub>(1.02x)</sub> |
| Qwen3.6-35B-A3B hybrid (fits VRAM) | 5257<br>**4727**&nbsp;<sub>(0.90x)</sub> | 3762<br>**3445**&nbsp;<sub>(0.92x)</sub> | 146.6<br>**148.6**&nbsp;<sub>(1.01x)</sub> | 150.4<br>**152.4**&nbsp;<sub>(1.01x)</sub> |
| Qwen3.8-Flash-Next IQ1_M | 1247<br>**915**&nbsp;<sub>(0.73x)</sub> | 1212<br>**618**&nbsp;<sub>(0.51x)</sub> | 61.2<br>**60.9**&nbsp;<sub>(1.00x)</sub> | 62.3<br>**62.7**&nbsp;<sub>(1.01x)</sub> |
| Qwen3.8-27B IQ4_NL (dense) | 1748<br>**1562**&nbsp;<sub>(0.89x)</sub> | 1482<br>**1340**&nbsp;<sub>(0.90x)</sub> | 42.4<br>**42.5**&nbsp;<sub>(1.00x)</sub> | 43.3<br>**43.3**&nbsp;<sub>(1.00x)</sub> |
| GLM-5.3-Flash 3.5-bit (137 GB) | missing | missing | missing | missing |

### Best gains until 2026-10-14

Two RTX 3090 24 GB, one on x16 and one on x4, and a laptop with an 8 GB RTX 4060 where marked.

`pp` = prompt processing tokens/s, `t/s` = generated tokens/s. Perplexity: lower is better; `missing` is a run that was not made. In every `pp`, `t/s` and `ppl` cell the stock value is on top and the fork value below it, with the gain in brackets. Every measured run of our builds passes `--load-mode pin` (pinned weights). Sorted by the larger of the two gains. Same prompts as below, each build on its own defaults (only `-np 1`, `-c` for stock). "stock" is the newest upstream build that was measured on that cell (build in the last column); the fork rows are the best measured build of this release line (builds are given by build number, the commit is in the release notes and `fork/bench`; the published b12844 is being re-measured the same way, see the known-issue note).

| model | cell | builds stock fork | pp: stock / **fork** (gain) | t/s: stock / **fork** (gain) | ppl: stock / fork |
| --- | --- | --- | --- | --- | --- |
| GLM-5.3-Flash 3.0-bit (106 GB) | <sub>12k prompt, `-c 16384` (best pp)</sub> | <sub>b11381 b12719</sub> | 42.8<br>**756**&nbsp;<sub>(17.7x)</sub> | 11.5<br>**15.9**&nbsp;<sub>(1.38x)</sub> | **1.4191**<br>1.4234\* |
| GLM-5.3-Flash 3.0-bit | <sub>1k edit, 128 out</sub> | <sub>b11452 b12825</sub> | 41.5<br>**495**&nbsp;<sub>(11.9x)</sub> | 12.4<br>**19.0**&nbsp;<sub>(1.53x)</sub> | **1.4191**<br>1.4234\* |
| Qwen3.6-35B-A3B hybrid (11.4 GiB) on an 8 GB laptop (4060) | <sub>17-token prompt, 100 out</sub> | <sub>b11514 b12843</sub> | 20.2<br>**98.0**&nbsp;<sub>(4.9x)</sub> | 15.6<br>**56.5**&nbsp;<sub>(3.6x)</sub> | **1.5242**<br>1.5252 |
| Qwen3.8-Flash-Next UD-IQ4_XS (88 GB) | <sub>1k edit (best pp)</sub> | <sub>b11452 b12364</sub> | 160<br>**599**&nbsp;<sub>(3.7x)</sub> | 30.6<br>**45.8**&nbsp;<sub>(1.50x)</sub> | - |
| Qwen3.6-35B-A3B Q2_0 (CPU only, Ryzen 5 3600) | <sub>short prompt, 100 out (CLI)</sub> | <sub>b11302 b11648</sub> | 10.2<br>**37.6**&nbsp;<sub>(3.7x)</sub> | 6.3<br>**11.3**&nbsp;<sub>(1.79x)</sub> | - |
| Qwen3.6-35B-A3B hybrid on an 8 GB laptop | <sub>12k prompt, 32 out</sub> | <sub>b11514 b12843</sub> | 687<br>**918**&nbsp;<sub>(1.34x)</sub> | 13.6<br>**45.6**&nbsp;<sub>(3.4x)</sub> | **1.5242**<br>1.5252 |
| Qwen3.6-35B-A3B hybrid on an 8 GB laptop | <sub>40k prompt, 32 out</sub> | <sub>b11514 b12843</sub> | 584<br>**726**&nbsp;<sub>(1.24x)</sub> | 11.7<br>**35.9**&nbsp;<sub>(3.1x)</sub> | **1.5242**<br>1.5252 |
| Qwen3.8-Flash-Next UD-IQ4_XS | <sub>12k prompt</sub> | <sub>b11381 b11707</sub> | 201<br>**553**&nbsp;<sub>(2.8x)</sub> | 29.6<br>**45.9**&nbsp;<sub>(1.55x)</sub> | - |
| Qwen3.6-35B-A3B hybrid on an 8 GB laptop | <sub>125k prompt, 32 out</sub> | <sub>b11514 b12843</sub> | 448<br>**557**&nbsp;<sub>(1.24x)</sub> | 9.2<br>**25.2**&nbsp;<sub>(2.7x)</sub> | **1.5242**<br>1.5252 |
| MiMo-V2.6-Flash IQ3_XXS (132 GB) | <sub>1k edit (best pp)</sub> | <sub>b11381 b12250</sub> | 30.0<br>**73.6**&nbsp;<sub>(2.5x)</sub> | 4.8<br>**9.0**&nbsp;<sub>(1.88x)</sub> | 1.5717<br>missing |
| Qwen3.6-35B-A3B Q2_0 on an 8 GB laptop (4060) | <sub>short prompt, 100 out (CLI)</sub> | <sub>b11261 b11648</sub> | 41.5<br>**101.9**&nbsp;<sub>(2.5x)</sub> | 28.9<br>**58.6**&nbsp;<sub>(2.0x)</sub> | - |
| GLM-5.3-Flash 3.0-bit | <sub>game, 600 out (best t/s)</sub> | <sub>b11381 b12209</sub> | - | 11.7<br>**27.8**&nbsp;<sub>(2.4x)</sub> | **1.4191**<br>1.4234\* |
| MiMo-V2.6-Flash IQ3_XXS | <sub>chat, short prompt (best t/s)</sub> | <sub>b11381 b11707</sub> | - | 4.9<br>**10.5**&nbsp;<sub>(2.1x)</sub> | 1.5717<br>missing |
| Qwen3.8-Flash-Next UD-IQ4_XS | <sub>chat, short prompt (best t/s)</sub> | <sub>b11381 b11365</sub> | 41.8<br>**63.3**&nbsp;<sub>(1.51x)</sub> | 30.9<br>**60.9**&nbsp;<sub>(1.97x)</sub> | - |
| GLM-5.3-Flash 3.5-bit (137 GB) | <sub>1k edit (best pp)</sub> | <sub>b11381 b12250</sub> | 26.2<br>**49.0**&nbsp;<sub>(1.87x)</sub> | 9.7<br>**9.9**&nbsp;<sub>(1.02x)</sub> | - |
| Qwen3.8-Flash-Next IQ3_S (78 GB) | <sub>1k edit (best pp)</sub> | <sub>b11381 b12128</sub> | 376<br>**683**&nbsp;<sub>(1.82x)</sub> | 42.7<br>**54.2**&nbsp;<sub>(1.27x)</sub> | **1.1113**<br>1.1151 |
| Qwen3.6-35B-A3B hybrid (fits VRAM) | <sub>game, 600 out</sub> | <sub>b11381 b12824</sub> | 85.0<br>**145**&nbsp;<sub>(1.71x)</sub> | 153<br>**155**&nbsp;<sub>(1.01x)</sub> | **1.5242**<br>1.5252 |
| GLM-5.3-Flash 3.5-bit | <sub>game (best t/s)</sub> | <sub>b11381 b11707</sub> | 3.7<br>**5.4**&nbsp;<sub>(1.46x)</sub> | 6.9<br>**10.5**&nbsp;<sub>(1.52x)</sub> | - |
| OLMoE-1B-7B Q4_K_M (fits VRAM) | <sub>game, 600 out</sub> | <sub>b11574 b12824</sub> | 213<br>**315**&nbsp;<sub>(1.48x)</sub> | 466<br>**472**&nbsp;<sub>(1.01x)</sub> | 2.1489<br>**2.1482** |
| Qwen3.8-Flash-Next IQ3_S | <sub>game (best t/s)</sub> | <sub>b11381 b11707</sub> | 26.5<br>**29.9**&nbsp;<sub>(1.13x)</sub> | 42.1<br>**56.2**&nbsp;<sub>(1.33x)</sub> | - |
| Qwen3.8-Flash-Next IQ1_M | <sub>1k edit</sub> | <sub>b11381 b12128</sub> | 1165<br>**1409**&nbsp;<sub>(1.21x)</sub> | 65.0<br>**65.9**&nbsp;<sub>(1.01x)</sub> | 1.1741<br>missing |
| Qwen3.8-27B MTP Q5_K_M (dense, fits 24 GB), both with MTP | <sub>1k edit</sub> | <sub>b11381 b12193</sub> | 1531<br>**1616**&nbsp;<sub>(1.06x)</sub> | 62.5<br>**64.4**&nbsp;<sub>(1.03x)</sub> | - |
| Qwen3.8-27B MTP Q5_K_M, both with MTP | <sub>game, 600 out</sub> | <sub>b11381 b12193</sub> | 32.4<br>**34.1**&nbsp;<sub>(1.05x)</sub> | 74.9<br>**65.7**&nbsp;<sub>(0.88x)</sub> | - |
| Qwen3.8-27B IQ4_NL (dense, fits 24 GB) | <sub>1k edit</sub> | <sub>b11381 b11707</sub> | 1714<br>**1730**&nbsp;<sub>(1.01x)</sub> | 44.3<br>**44.3**&nbsp;<sub>(1.00x)</sub> | - |

\* `pplb` (batched perplexity, 1024-token batches over the same text) because the 1-token `ppl` took hours on this model.

On smaller cards the gain grows, see the next section (an 8 GB laptop: decode 2.7-3.6x; a simulated 16 GB card: GLM 6.5x decode, Qwen3.8-Flash-Next 3.4x on two cards).

**Q2_0 rows:** the 2-bit Qwen3.6 file (`qwen36.gguf`) was last measured on 2026-09-30 (build b11648).

**Decode right after a long prompt (GLM-5.3-Flash 3.0-bit, 12k prompt):** the decode rates in the table above are the average of the first 32 generated tokens, while the pool is still refilling the blocks the prompt borrowed. With a short prompt and a 600-token answer (cache warm, nothing to refill) b12825 decodes at 15.6 t/s against 18.5 t/s for b12686, so part of the slowdown is not the refill.

**Slower answers in b12844:** after a 12k prompt, Qwen3.8-Flash-Next decodes at 35 t/s where b12686 gives 50 t/s, and GLM-5.3-Flash at 14.3 vs 16.2 t/s (the prompt itself is 1.3-1.4x faster).

**Results, 2x RTX 3090 (one AM4 CPU PCIe 4.0 x16, one X570 chipset x4 slot) + Ryzen 7 3700X + 125 GB DDR4,
CPU frequency governor `performance`, single stream, temp 0.** Short = 1500-token chat reply to "write smallest html tetris game". Long =
12k-token code prompt (llama.cpp sources): prompt processing, then decode. The prompts are in [fork/prompts](../prompts/).

## Small cards and CPU only

Release of 2026-10-14.

Each build runs on **its own defaults**: only `-np 1` (and `-c` for stock, whose 4096 default rejects long prompts). No thread, batch or `--moe` settings on either side.
`prompt` = prompt processing t/s, `gen` = generation t/s. Single stream, temperature 0. Multipliers are fork / stock.

**An 8 GB laptop** (RTX 4060 Laptop 8 GB, 31 GB RAM, Windows 10, `llama-cli`). Stock = upstream b11514 (`de7fa0a3c`), the newest upstream binary tried on this machine.
Qwen3.6-35B-A3B-GSQ-hybrid is 11.4 GiB, so it does not fit the card; stock crashes or crawls here, the fork picks its own placement and micro-batch.

| model, prompt | stock prompt / gen | fork prompt / gen | prompt | gen |
|---|---|---|---|---|
| Qwen3.6-35B-A3B 11.4 GiB, 17 tokens | 20.2 / 15.6 | 98.0 / 56.5 | **4.9x** | **3.6x** |
| Qwen3.6-35B-A3B, 12k tokens | 687 / 13.6 | 918 / 45.6 | 1.34x | **3.4x** |
| Qwen3.6-35B-A3B, 40k tokens | 584 / 11.7 | 726 / 35.9 | 1.24x | **3.1x** |
| Qwen3.6-35B-A3B, 125k tokens | 448 / 9.2 | 557 / 25.2 | 1.24x | **2.7x** |
| Qwen3.8-27B IQ3_S 12.1 GB (dense), 10 tokens | 19.0 / 3.0 | 17.4 / 3.1 | 0.92x ‡ | 1.03x |
| Qwen3.8-27B IQ3_S (dense), 12k tokens | 270 / 2.2 | 258 / 2.2 | 0.96x ‡ | 1.00x |

‡ Dense models get no gain from the fork on a small card (no experts to cache; the layers that do not fit go through the CPU as in stock).
The 4-8% are inside this laptop's run-to-run noise (stock itself measured 270, 312, 313 and 337 on the 12k cell).

**A 16 GB card** (RTX 3090 limited to 16 GB with a memory holder, `-dev CUDA1`, x16 link) and **two 16 GB cards** (x16 + x4), Ryzen 7 3700X, 125 GB RAM. Stock = upstream b11574.

| model (size) | cell | cards | stock gen | fork gen | gen | stock prompt | fork prompt | prompt |
|---|---|---|---|---|---|---|---|---|
| GLM-5.3-Flash 3.0-bit (106 GB) | game: 600 tokens | 1 x 16 GB | 1.7 | 11.2 | **6.5x** | 1.2 | 13.8 | **11x** |
| Qwen3.8-Flash-Next | 4k prompt | 1 x 16 GB | 24.8 | 33.5 | 1.35x | 159 | 1214 | **7.6x** |
| Qwen3.8-Flash-Next | game | 2 x 16 GB | 15.0 | 51.1 | **3.4x** | 8.4 | 78.6 | **9.4x** |
| Qwen3.8-Flash-Next | 4k prompt | 2 x 16 GB | 16.5 | 29.1 | 1.76x | 72 | 1067 | **15x** |
| Qwen3.6-35B-A3B hybrid (fits) | game | 1 x 16 GB | 150.0 | 144.1 | 0.96x ¶ | 121 | 161 | 1.33x |
| Qwen3.6-35B-A3B hybrid (fits) | 4k prompt | 1 x 16 GB | 141.1 | 135.3 | 0.96x ¶ | 3009 | 2622 | 0.87x ¶ |
| Qwen3.6-35B-A3B hybrid (fits) | 4k prompt | 2 x 16 GB | 142.3 | 142.2 | 1.00x | 3370 | 3137 | 0.93x ¶ |
| OLMoE-1B-7B Q4_K_M (fits) | game | 1 x 16 GB | 460.9 | 454.1 | 0.99x | 213 | 322 | 1.5x |

¶ **In this release** a model that fits entirely in VRAM runs 0-4% slower on decode and 7-13% slower on prompt than stock (fork overhead on a path that has nothing to cache or to split).

**CPU only** (Ryzen, 12 cores, 60 GB RAM, clang, no GPU, `-dev none`, 3 runs each, each build on its defaults). Stock = upstream master 37d6d653e (b11631).
There is nothing to cache or to split without a GPU. What the CPU-only build adds is the kernels: **a 2-bit Q2_0 model runs 1.8x faster on decode and 3.7x faster on prompt than upstream (top table), because upstream has only a scalar dot product for that type on x86**; for the other quantizations the gain is the thread and batch tuning (+13 to +18% prompt, +5% decode on the 35B hybrid below). the CPU archives of the release are the same binaries without the CUDA backend.

| model, cell | builds stock fork | pp: stock / **fork** | t/s: stock / **fork** |
|---|---|---|---|
| Qwen3.6-35B-A3B hybrid (12 GB), short prompt | <sub>b11631 b12844</sub> | 32.1<br>**36.2**&nbsp;<sub>(1.13x)</sub> | 10.7<br>**11.3**&nbsp;<sub>(1.06x)</sub> |
| Qwen3.6-35B-A3B hybrid (12 GB), 1k edit | <sub>b11631 b12844</sub> | 41.9<br>**49.3**&nbsp;<sub>(1.18x)</sub> | 10.4<br>**10.9**&nbsp;<sub>(1.05x)</sub> |
| Qwen3.6-35B-A3B hybrid, short prompt, merged tree | <sub>b11631 b13086</sub> | 32.1<br>31.6&nbsp;<sub>(0.98x)</sub> | 10.7<br>**11.1**&nbsp;<sub>(1.04x)</sub> |
| Qwen3.6-35B-A3B hybrid, 1k edit, merged tree | <sub>b11631 b13086</sub> | 41.9<br>**46.0**&nbsp;<sub>(1.10x)</sub> | 10.4<br>**10.8**&nbsp;<sub>(1.04x)</sub> |
| OLMoE Q4_K_M, short prompt | <sub>b11631 b13086 (merged tree)</sub> | 144<br>**145** | 47.6<br>**48.0** |
| OLMoE Q4_K_M, 1k edit | <sub>b11631 b12844 (release)</sub> | 198<br>**184**&nbsp;<sub>(0.93x)</sub> | 36.7<br>**36.1**&nbsp;<sub>(0.98x)</sub> |
| OLMoE Q4_K_M, 1k edit | <sub>b11631 b13086 (merged tree)</sub> | 198<br>**196** | 36.7<br>**33.5**&nbsp;<sub>(0.91x)</sub> |
| Qwen3.8-27B IQ3_S, short prompt | <sub>b11631 b13086 (merged tree)</sub> | 5.8<br>**6.0** | 1.7<br>**1.8** |
| Qwen3.8-27B IQ3_S, 1k edit | <sub>b11631 b13086 (merged tree)</sub> | 10.2<br>**10.3** | 1.7<br>**1.8** |

In this table the release is 7% slower on prompt on CPU, and the merged tree is 9% slower on decode after a 1k prompt (neither `autotune=0` nor `--fork off` changes it).

**Stock llama.cpp vs this fork**, tokens/s, model already in RAM (*). "mmap": weights
memory-mapped (models bigger than RAM, `llama-cli`); "pinned": weights in pinned RAM, what
`llama-server` does by itself when the model fits in RAM; "+ MTP": plus the model's MTP draft head
(`-md`, automatic draft depth). Multipliers vs stock; best number per row in bold.

| model | test | stock (b11041) | fork, mmap (b11327-b11367) | fork, mmap + MTP (b11367) | fork, pinned (b11341) | fork, pinned + MTP (b11367) |
|---|---|---|---|---|---|---|
| GLM-5.3-Flash 3.0-bit [Q4_K attn](https://huggingface.co/neuralll/GLM-5.3-Flash-GSQ-RCO-3.0bit-Q4Kattn-GGUF), 106 GB; `llama-server` default: pinned | short: decode | 13.8 | 20.4 (1.48x) | 18.2 (1.32x) ‡ | **21.1 (1.53x)** | 18.2 (1.32x) ‡ |
| | long: prompt processing † | 217 | 180 (0.83x) | | **262 (1.21x)** ||
| | long: decode | 12.3 | 15.6 (1.27x) | | **16.3 (1.33x)** ||
| MiMo-V2.6-Flash-RL IQ3_XXS, 132 GB; `llama-server` default: mmap (bigger than RAM) | short: decode | 4.0 | **10.1 (2.54x)** | no gain ¶ | - (bigger than RAM) | - |
| | long: prompt processing † | **136** | 133 (0.98x) | | - | - |
| | long: decode | 4.2 | **8.3 (1.98x)** | | - | - |
| Qwen3.8-Flash-Next UD-IQ4_XS, 88 GB; `llama-server` default: pinned | short: decode | 27.7 | 47.1 (1.70x) | 58.3 (2.11x) | 46.5 (1.68x) | **60.4 (2.18x)** |
| | long: prompt processing † | 500 | 372 (0.74x) | 353 (0.71x) | **538 (1.08x)** | 500 (1.00x) |
| | long: decode | 25.3 | 38.4 (1.52x) | 40.1 (1.59x) § | **42.3 (1.67x)** | 28.0 (1.11x) § |
| Qwen3.8-27B IQ4_NL (dense, fits VRAM), 16 GB | short / long prompt | 44.7 / 1726 | 44.8 / 1811 (no cache needed) | | ||
| OLMoE-1B-7B Q4_K_M (fits VRAM), 4 GB | short: decode | 504 | 504 (no cache needed) | | ||

¶ MiMo's built-in MTP (3 dense layers, no experts): the depth tuner keeps depth 0 (drafting was
not 5% faster in its probes), so no measurable gain; MiMo's numbers vary between sessions (8.9-10.1)
because the model is bigger than RAM.
§ The 12k test generates only 32 tokens: too few for the MTP depth tuner to finish a comparison,
so these decode numbers are mostly probing overhead and vary a lot (28-40 t/s); MTP pays off on
longer replies (short-prompt row).
\* Model already in RAM (OS page cache), as on a server after its first request. The
first run after switching to another large model is slower, once, while the file is
read from disk. MiMo (132 GB) can't fully stay in 125 GB RAM, so it always reads part of
the model from disk. Multipliers are vs stock.
† Prompt processing streams the experts over PCIe to one GPU, so the slot limits it (here a
PCIe 4.0 x16 CPU slot; the second card sits in an X570 chipset x4 slot). A board with more
x16 slots, or another GPU, should raise it.
‡ MTP on GLM-5.3-Flash is slower on this box (pinned: 18.2 vs 21.1 t/s without; mmap: 18.2 vs 20.4; tuner picks depth 1; the model is 2.3x
the VRAM, so verifying drafts adds CPU work and the draft takes cache VRAM). The fork
doesn't load the draft here by default. Another GPU (more VRAM) should make it pay off,
as it does for Qwen (1.9x VRAM).

stock llama.cpp -> this fork. The fork numbers match a plain `llama-server -m model` within ~4%
(automatic settings). Stock can't load GLM-5.3-Flash, so its stock column is
this fork without the cache. Models that fit in VRAM don't use the cache and run the
same (identical output). With the default `schedutil`/`powersave` governor, decode can
be lower, mostly where the CPU computes missed experts. Prompt processing: stock keeps whole layers in VRAM and
never uploads them, this fork uploads experts, so it depends on upload speed. With pinned
weights (the server default when the model fits in RAM) GLM-5.3-Flash is 1.21x stock, Qwen
1.08x; with mmap both are 17-26% below stock.
Decode speed depends on how often generated tokens reuse cached experts: ~75% of
experts are hits on GLM chat, ~95% on Qwen.
