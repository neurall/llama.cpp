# Open bugs

What is known to be wrong and not fixed yet. A fixed bug leaves this list with the commit that fixes it.

## Crashes

- A text encoder (Gemma 3 12B for LTX 2.3) ended with an illegal memory access when the GPU had under 700 MiB left for it.

## Wrong or changing results

- Qwen3.6 35B on an 8 GB laptop GPU leaves out 3 to 5 of 60 records of a 12k prompt. On 24 GB all 60 are right.
- MAGI 2: the same seed gives another clip when the layers are sent or shared in another way. The clips look right; the cause is not known.
- LTX 2.3 with sound: one and two GPUs give different clips for the same seed.
- Dense chat models with whole layers on two GPUs: the same prompt can give another text in the next run.

## Not supported yet

- Stable Diffusion XL and 2.1 from `.safetensors` are refused.
- Ling 3.2 does not share its layers between two GPUs.

## Slow

- MAGI 2 with each layer split over two GPUs: the GPUs wait for each other. A step takes 25.0 s, one GPU alone needs 29.2 s. A fix is in test.
- Picture and clip commands need 6 to 31 s before their first step.
- Speech is slower than llama.cpp: Qwen3-TTS, Chatterbox and Kokoro.
