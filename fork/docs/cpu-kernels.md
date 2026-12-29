# CPU kernels

An expert that is not on a card is computed by the CPU. Most of that time goes into one operation: the dot product of a packed row of weights with a row of the input. This page says
which kernels exist and how one is picked.

## Which kernels there are

| kernel | for | where |
|---|---|---|
| the ones of llama.cpp | every type | `ggml/src/ggml-cpu/arch/x86/quants.c` |
| the same source compiled for AVX2, AVX-512, VNNI and VBMI | every type | `quants-*-form.c` beside it |
| AVX2 dot products with fewer instructions | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, Q2_0, Q2_K, Q3_K, Q4_K, Q8_0 | `src/llama-*-avx2-fork.h` |
| AVX-512 dot product | IQ4_XS | `src/llama-iq4-avx512-fork.h` |
| lookup tables, AVX2: many rows at once for one token | IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS | `ggml/src/ggml-cpu/lut-matvec-fork.h` |
| lookup tables, AVX-512 | IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S | `ggml/src/ggml-cpu/lut-matvec512-fork.h` |
| packing the input to 8 bits, AVX2 | all K and IQ types | `ggml/src/ggml-cpu/arch/x86/q8k-avx2-fork.h` |

**Same result.** The kernels in use give bit for bit the same number as the one of llama.cpp that they replace: the same sums of integers and the same order of the float additions. The tests compare them. (The lookup-table file also has rounded forms, which are not exact; only the tests use them.)

**Lookup tables.** The input of one token is the same for all rows of a matrix. So the sums that rows need are computed once per token and put into tables, and a row only looks its values up. The weights are kept in a second,
rearranged copy for that, which takes RAM.

**A pool of its own.** While the card computes the experts that it holds, a small group of CPU threads computes the missing ones of the same layer (`src/llama-bellpool-fork.h`). The threads
stay awake during a token, because waking them would take longer than the work.

## How one is picked

No kernel is the fastest on every processor. At the start the program times the candidates on real rows, for each type of weights in the model, and keeps the fastest. Lookup tables must also show during the first
answers that a whole token is faster with them. The log names the choice.

## What limits the speed

Zen 2 (Ryzen 5 3600, DDR4-3200 in two channels) and Zen 4 (Ryzen 9 8945HS), one thread, kernels of llama.cpp, nanoseconds per 256 weights. *In cache* measures the kernel, *from RAM* the memory:

| type | Zen 2, in cache | Zen 2, from RAM | Zen 4, in cache |
|---|---|---|---|
| Q2_K | 6.4 | 7.7 | 4.5 |
| Q4_K | 7.7 | 10.7 | 9.3 |
| Q6_K | 7.8 | 14.4 | 5.3 |
| Q3_K | 9.0 | 10.6 | 6.8 |
| Q5_K | 9.7 | 13.2 | 6.7 |
| Q8_0 | 8.4 | 17.7 | 5.7 |
| IQ4_XS | 10.1 | 12.3 | 6.9 |
| MXFP4 | 10.4 | 12.5 | 12.3 |
| IQ4_NL | 10.5 | 13.0 | 8.4 |
| Q4_0 | 11.0 | 13.8 | 7.4 |
| IQ2_S | 17.5 | 18.7 | 13.5 |
| IQ2_XXS | 19.1 | 19.6 | 17.6 |
| IQ2_XS | 23.6 | 24.0 | 18.5 |
| IQ3_XXS | 25.6 | 26.6 | 16.7 |
| IQ3_S | 29.2 | 30.3 | 21 |

* With 4 to 6 threads the common types reach the limit of this memory, about 40 GB/s. Then only faster RAM helps. With more memory channels the kernel is the limit.
* The IQ2 and IQ3 types are limited by table reads: in IQ3_XXS 46% of the time goes into reading the grid and 28% into the signs. Lookup tables avoid both.
* Several tokens at once use the same weights while they are in the cache, so prompts depend on the kernel more than answers do.

## How they are tested

`test-iq1-avx2-fork`, `test-iq2s-avx2-fork`, `test-iq2x-avx2-fork`, `test-iq3-avx2-fork`, `test-iq4-avx2-fork`, `test-iq4-avx512-fork`, `test-kq-avx2-fork`, `test-lut-matvec-fork` and `test-q8k-avx2-fork`
compare each kernel with the one of llama.cpp on random and extreme rows. They need no model.
