<p align="center"><img src="fork/docs/img/sparky.png" alt="Sparky: a dog with a paintbrush in its mouth" width="420"></p>

<p align="center"><img src="fork/docs/img/sparky-key-features.svg" alt="Sparky scales dense and MoE models with your GPUs, from 2 GB of VRAM: Wan 2.2 14B clips on cards of 24 GB down to 2 GB, automatic context, paged KV cache, prompt caching, one memory pool" width="100%"></p>

# Sparky

**Run large AI models on the hardware you already have.** Sparky keeps the busy parts of a model on your graphics cards, computes the rest on the processor at the same time, and decides by itself what goes where. Text, pictures, video clips, speech and 3D objects, in one program.

[Download](https://github.com/neurall/Sparky/releases/latest) · [Start](#start) · [One chat, every kind of model](#one-chat-every-kind-of-model) · [Features](fork/docs/features.md) · [Options](fork/docs/fork-knobs.md) · [All measurements](fork/docs/perf-history.md)

![How many times faster Sparky is than llama.cpp and stable-diffusion.cpp, and how long text, pictures, video, music, speech, 3D objects, upscaling, background removal and skeletons take](fork/docs/img/sparky-times-faster-input-output.svg)

## Text models against stock llama.cpp

Same machine for both, stock with its default settings. Speeds in tokens per second, stock → Sparky.

| model | hardware | reading the prompt | answering | perplexity (ppl), stock / Sparky | Sparky build | stock build | answers |
|---|---|---|---|---|---|---|---|
| Kimi K3.1 Pro IQ1_S †‡ | 2x RTX 3090 | 1.49 → 77.2 (**52x**) | 0.31 → 3.03 (**9.8x**) | – / 1.380 | b19985, b19989 | b12426 | [ours](fork/outputs/57223.txt), [ours](fork/outputs/57227.txt), [stock](fork/outputs/29437s.txt) |
| DeepSeek 4.1 Flash IQ2_XXS | 2x RTX 3090, Ryzen 7 | not measured | 1.47 → 32.95 (**22.4x**) | 1.5665 / 1.5662 | b14939 | b11887 | [ours](fork/outputs/24094.txt), [stock](fork/outputs/19818s.txt) |
| MiMo 2.6 Flash 3-bit ‡ | 2x RTX 3090 | 115.6 → 2562.8 (**22.2x**) | 30.01 → 47.90 (1.6x) | 1.8758 / 1.8758 | b20462, b17365 | b12317 | [ours](fork/outputs/59294.txt), [ours 2](fork/outputs/38640.txt), [stock](fork/outputs/26475s.txt) |
| Ling 3.2 Flash 189G | 2x RTX 3090 | 36.6 → 781.9 (**21.4x**) | 5.51 → 19.17 (3.5x) | – / 1.432 | b18571 | b13146 | [ours](fork/outputs/45432.txt), [stock](fork/outputs/45118s.txt), [stock 2](fork/outputs/45125s.txt) |
| GLM 5.4 IQ2_XXS † | 2x RTX 3090 | 24.3 → 515.4 (**21.2x**) | 6.69 → 13.65 (**2.0x**) | – | b20483 | b13729 | [ours](fork/outputs/59487.txt), [stock](fork/outputs/59199s.txt) |
| GLM 5.3 Flash 3.5-bit | 2x RTX 3090, Ryzen 7 | 34.3 → 614.9 (**17.9x**) | 10.72 → 15.18 (1.4x) | 1.6326 / 1.6265 | b14954 | b11829 | [ours](fork/outputs/24296.txt), [stock](fork/outputs/18275s.txt) |
| Ergo IQ2_XXS (265 GiB) | 2x RTX 3090 | 25.5 → 377.7 (**14.8x**) | 0.84 → 10.54 (12.5x) | – / 1.335 | b18088 | b13086 | [ours](fork/outputs/44325.txt), [stock](fork/outputs/44313s.txt) |
| ERNIE 5.5 Flash IQ3_XXS/IQ4_XS ‡ § | 2x RTX 3090 | 116.3 → 1549.4 (**13.3x**) | 18.05 → 32.22 (1.8x) | – / 1.216 | b20462, b17365 | open PR | [ours](fork/outputs/59297.txt), [ours 2](fork/outputs/37969.txt), [stock](fork/outputs/36687s.txt) |
| Qwen3.8 Flash Next IQ4_XS | 2x RTX 3090, Ryzen 7 | 176.8 → 1934.1 (**10.9x**) | 29.14 → 52.31 (1.8x) | 1.4101 / 1.4101 | b13845, b14705 | b12131 | [ours](fork/outputs/23477.txt), [ours 2](fork/outputs/23510.txt), [stock](fork/outputs/23452s.txt) |
| NemoChonk Flash 422B IQ1_S † | 2x RTX 3090 | 145.9 → 1204.0 (8.3x) | 3.43 → 36.39 (**10.6x**) | – | b19618 | b13515 | [ours](fork/outputs/54775.txt), [stock](fork/outputs/53669s.txt) |
| Inkling 2 Mini IQ4_XS | RTX 4060 laptop, 8 GB | 196.7 → 556.2 (2.8x) | 3.78 → 36.59 (**9.7x**) | 1.5851 / 1.5863 | b18096, b18077 | b12833 | [ours](fork/outputs/44066.txt), [ours 2](fork/outputs/43879.txt), [stock](fork/outputs/37377s.txt) |
| Qwen3-Next 80B IQ4_XS | one RTX 3090 | 617.3 → 5207.9 (**8.4x**) | 83.58 → 146.69 (1.8x) | – / 1.709 | b19611 | b13515 | [ours](fork/outputs/54683.txt), [stock](fork/outputs/54679s.txt) |
| Hy 4.1 Flash Q3_K_M | 2x RTX 3090 | 251.7 → 1727.5 (**6.9x**) | 30.90 → 51.27 (1.7x) | – | b20462 | b13729 | [ours](fork/outputs/59256.txt), [stock](fork/outputs/59167s.txt) |
| Agnes 3.1 Flash Q4_K_M, each with its own draft | one RTX 3090 | 719.8 → 3550.6 (**4.9x**) | 104.10 → 138.31 (1.3x) | – | b20876 | b13729 | [ours](fork/outputs/60221.txt), [stock](fork/outputs/60195s.txt) |
| NemoChonk Nano 95B IQ2_M | RTX 4060 laptop, 8 GB | 122.2 → 534.8 (**4.4x**) | 17.63 → 25.00 (1.4x) | – / 1.677 | b20397 | b13515 | [ours](fork/outputs/58902.txt), [stock](fork/outputs/54750s.txt) |
| Qwen3.6 35B-A3B 2-bit | RTX 4060 laptop, 8 GB | 874.6 → 2336.2 (**2.7x**) | 42.84 → 62.26 (1.5x) | 1.7843 / 1.7843 | b17210 | b12833 | [ours](fork/outputs/37331.txt), [stock](fork/outputs/37351s.txt) |

<sub>† stock read a shorter or longer prompt: 1,200 tokens (Kimi), 8,192 (GLM 5.4, ours 11,461), 16,000 (NemoChonk Flash). ‡ the two speeds come from two runs. § stock with an open pull request, because it cannot load ERNIE yet. In the newest rows Sparky ran without drafts and copying. Perplexity: lower is better, equal means equal quality; – is not measured, and some values come from [other builds than the speeds](fork/docs/perplexity.md#values-in-the-readme). Every machine, test and build: [full tables](fork/docs/perf-history.md#full-tables).</sub>

## Start

```sh
sparky                                                                             # server with all your models and a chat page
sparky -m model.gguf                                                               # chat in the terminal, with a file as in llama.cpp
sparky -m model.gguf -p "write a story"                                            # one answer
sparky -m model.gguf --port 8080                                                   # server for one model
sparky -m q4 -p "write a story"                                                    # the same with a short name instead of files
sparky -m img -p "a red fox sitting in the snow" -o fox                            # picture, by the model behind img in models.ini
sparky -m fl2 -p "a red fox sitting in the snow" -o fox                             # the same by a model that you name
sparky -m "img(fl2, w=512, h=512)" -p "a red fox sitting in the snow" -o fox        # the same with a size, or "fl2(w=512, h=512)"
sparky -m fl2 -img fox -p "make the fox white" -o white                             # edit a picture
sparky -m fl2 -img fox,robot -p "both sit side by side on a green sofa" -o both     # several pictures in one
sparky -m upscale -img fox -o big                                                   # make a picture 2 times larger
sparky -m removebg -img fox -o cut                                                  # remove the background
sparky -m t3d -img fox -o fox                                                       # 3D object from a picture
sparky -m vid -p "a red fox runs through deep snow" -o run                          # clip from text
sparky -m w22t -img fox -p "the fox stands up and walks away" -o walk               # clip from a picture
sparky -m ltx25 -img snow,summer -p "the snow melts into a summer meadow" -o melt   # clip from one picture to another
sparky -m mus -p "calm piano with soft rain" -o rain                                # music
sparky -m fx -p "a door creaks open, then footsteps" -o door                        # sounds
sparky -m tts -p "The red fox sits in the snow." -o fox                             # speech
sparky -m fl2 -p "cat" -p "dog" -ref cat,dog -p "the cat chases the dog"            # several commands in one line, each can use what the ones before it made
sparky -m "fl2 upscale removebg t3d rig" -p "red toy robot"                         # one after the other: picture, larger, background off, 3D object, bones
sparky -m "fl2 upscale removebg t3d rig vid(a man does a kung fu kick, full body) ani" -p "red toy robot"  # a clip of a man, and the robot does the same
```

`-m` takes files, as it always did in llama.cpp, or a short name. A file comes first. When there is no file of that name, Sparky looks the name up in `models.ini` and finds its files in your models folder. What is missing is downloaded when its licence allows that. `sparky -p mls` lists the names.

Short names are made for people with many models in many folders: nobody has to remember paths or which files belong together. A model that lies somewhere else gets its folders in `config.ini` beside the program:

```ini
models-dir = /models

[fl2]
path = /disk2/flux, /disk3/text-encoders
```

`img`, `vid`, `mus`, `fx`, `tts`, `upscale`, `removebg`, `t3d`, `rig` and `ani` are tasks. Which model does each of them stands under `[alias]` in `models.ini`, and you can change it there.

Brackets give a step another model, its switches and a text of its own: `img(fl2, w=512, h=512)`, `fl2(seed=3, a red fox)`, `vid(a cat jumps, seconds=3)`. In a terminal the whole of it stands in quotes.

Several names work one after the other, each on what the one before it made, in the chat too: `fl2 upscale removebg t3d rig. red toy robot`. Every step stays as a file of its own in the folder you are in, named by what was done:

```
picture-red-toy-robot-1024x1024-20270102-001500-0a1b2c3d_fl2.png
picture-red-toy-robot-1024x1024-20270102-001500-0a1b2c3d_fl2_x2_up2.png
picture-red-toy-robot-1024x1024-20270102-001500-0a1b2c3d_fl2_x2_up2_nobg.png
picture-red-toy-robot-1024x1024-20270102-001500-0a1b2c3d_fl2_x2_up2_nobg_t3d.glb
picture-red-toy-robot-1024x1024-20270102-001500-0a1b2c3d_fl2_x2_up2_nobg_t3d_rig.glb
clip-man-does-kung-fu-kick-full-body-768x512-20270102-001700-1b2c3d4e_ltx25.mp4
picture-red-toy-robot-1024x1024-20270102-001500-0a1b2c3d_fl2_x2_up2_nobg_t3d_rig_ani.glb
```

`ani` takes a figure with bones and a clip of a person, and the figure does what the person does (NVIDIA GEM-X). The clip comes from `vid`, or it is one of your own.

The switches are the same as in `llama-cli` and `llama-server`, just in one program: with `--port` or without any switch it is the server.

1. Download `sparky-b….zip` from the [latest release](https://github.com/neurall/Sparky/releases/latest) and unpack it. The same zip serves Linux and Windows. NVIDIA cards need only their driver, the CUDA files are inside.
2. Run `sparky` (`sparky.exe` on Windows). **No switches needed, everything is set automatically.**
3. **Ctrl+click the link** it prints: `Chat page: http://localhost:9931/`. The chat page opens in your browser. The log is hidden, `-lv 3` shows it. Pick a model beside Enter and write; the page remembers your pick.
4. Or name the model in the message. This works in every OpenAI-compatible chat program too. Sparky finds models in the folder it was started from, loads a file you name, or downloads one:

```text
mls                                                  what is here
sd.fox                                               a model by its short name, a dot, then what you want
cat                                                  the next message goes to the same model
g4. Hello                                            another model
-m /models/model.gguf. Hello                         a model by its file
https://huggingface.co/….gguf. Hello                 downloads it, then answers
```

<!-- chat -->
## One chat, every kind of model

Draw, describe, erase, replace, make a clip and search it, in one conversation. Every model gets what the others made.

| you | Sparky |
|---|---|
| `sdxl --seed 7. a red fox sitting in the snow, a big blue ball beside it on the left, forest behind` | <img src="fork/docs/img/chat-1.jpg" width="240"> |
| `g4. Describe the picture in one sentence.` | A red fox sits in a snowy forest with a large blue ball beside it on the right. |
| Where is the ball? Answer with one box only: left%,top%,right%,bottom% of the picture. | [602, 625, 902, 854] |
| `sdxl --mask 58%,58%,94%,90%. smooth snow, forest behind` | <img src="fork/docs/img/chat-2.jpg" width="240"> |
| `g4. Is there still a ball in the picture? Yes or no.` | No |
| `sdxl --mask 58%,58%,94%,90%. an old wooden barrel standing in the snow` | <img src="fork/docs/img/chat-3.jpg" width="240"> |
| `g4. Describe the picture in one sentence.` | A red fox stands in a snowy forest next to an old wooden barrel. |
| `ltx23 --video-frames 97. A red fox sits in the snow. Then it jumps up and runs out of the picture to the right.` | <img src="fork/docs/img/chat-4.webp" width="240"> |
| `g4. What happens in the clip? One sentence.` | A red fox sits in a snowy forest before jumping up and running out of the frame to the right. |
| In which frame does the fox start to run? | The fox starts to run in frame 77. |

More that works in a chat ([all commands](fork/docs/features.md#commands-in-a-chat)):

| message | what happens |
|---|---|
| `rls q4. make a picture book of three pages` | a text model learns which models are here and directs them: it draws, looks and describes, step by step |
| `sau` | puts the last sound of the chat on its last clip; `aau` mixes it in |
| `xtr 3. What changed?` | shows a model the first, middle and last frame of the clip |
| `ask @olmo how much is 1+1` | one model asks another and answers with the result |
| `rma https://api.example.com/v1 TOKEN gpt` | adds a model of another server, then `@gpt …` talks to it |

<!-- /chat -->
<details>
<summary><b>From the command line and from programs</b></summary>

Pictures, clips and speech: `-m` takes all files of the model, in any order.

```sh
# picture from text
sparky -m flux-2-klein-4b-Q8_0.gguf,Qwen3-4B-Q8_0.gguf,flux2-vae.safetensors -p "a red fox sitting in the snow" -o fox.png

# picture from a picture; --strength says how much may change
sparky -m stable-diffusion-xl-base-1.0-Q8_0.gguf -img fox.png --strength 0.6 -p "a red fox in a summer meadow" -o summer.png

# only a part of it: left, top, right, bottom
sparky -m stable-diffusion-xl-base-1.0-Q8_0.gguf -img fox.png --mask "0%,50%,35%,100%" -p "an old wooden barrel in the snow" -o barrel.png

# picture with a list of LoRAs and their strengths
sparky -m stable-diffusion-xl-base-1.0-Q8_0.gguf --lora-scaled pixel-art-xl.safetensors:1,balloon-xl.safetensors:0.8 -p "a red fox" -o pixel-fox.png

# clip from text
sparky -m ltx-2.3-22b-distilled-1.1-UD-Q4_K_M.gguf,gemma-3-12b-it-Q4_K_M.gguf,ltx-2.3-22b-distilled_embeddings_connectors.safetensors,ltx-2.3-22b-distilled_video_vae.safetensors -W 768 -H 512 -f 97 -p "a red fox runs through deep snow" -o run.mp4

# clip from a picture (Wan 2.2, 4 steps; the low noise file lies beside the high noise one)
sparky -m wan2.2_i2v_A14b_high_noise_lightx2v_4step_720p_260412-Q6_K.gguf,umt5-xxl-encoder-Q8_0.gguf,Wan2.1_VAE.safetensors -img fox.png --steps 4 --cfg-scale 1 -W 832 -H 480 -f 33 --fps 16 -p "the fox stands up and walks away" -o walk.mp4

# clip with a list of LoRAs
sparky -m Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf,umt5-xxl-encoder-Q8_0.gguf,Wan2.1_VAE.safetensors --lora yarnwoven-wan2.2-14b_high_noise.safetensors,fisheye-wan2.2-14b_high_noise.safetensors -W 640 -H 368 -f 17 --fps 16 -p "a red fox made of yarn walks through the snow, fisheye view" -o yarn.mp4

# speech from text
sparky -m Kokoro-82M-F32.gguf,mmproj-Kokoro-82M-F16.gguf -p "The red fox sits in the snow." -o fox.wav
```

Clips need ffmpeg.

The server speaks the OpenAI API:

```sh
curl http://127.0.0.1:9931/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

</details>

## Requirements

| | |
|---|---|
| System | Linux or Windows, x64 |
| Graphics | NVIDIA (CUDA, driver 580 or newer), AMD (HIP or Vulkan), others through Vulkan, or none |
| Memory | graphics memory plus RAM should hold the model; larger expert models run partly from the SSD |

## Features

- **Models larger than the graphics memory.** A 580 GB model answers on a machine with 256 GB of RAM.
- **No tuning.** The context grows with the chat, and its memory returns to the model after each request.
- **Several graphics cards** share a prompt, an answer, a picture or a clip.
- **Shared text is read once.** A system prompt, tool list or document that comes again is not computed again. An earlier chat with Qwen3.8 27B continues after 0.4 s instead of 8.4 s.
- **Several users at once** share the memory, each with the model's full context length as long as it fits (`-np N`).
- **Draft models** beside the model are found, measured, and unloaded when they do not pay.

## Dense models

Muse Glimmer 30B on an RTX 4060 laptop with 8 GB reads a prompt of about 13,000 tokens at **447 tokens/s**, stock at 269 (**1.65x**).

## Pictures and clips against stable-diffusion.cpp

Server against server, the model loaded in both before the first request: seconds from sending the request to the finished picture or clip, the third request of three with different prompts. Same model files, size, steps and seed, on RTX 3090 cards. Each two-GPU gain compares with stable-diffusion.cpp on one GPU. Rows of b20544 were measured with development builds of it.

| model | size, steps | stable-diffusion.cpp server, one GPU | Sparky server, one GPU | Sparky server, two GPUs | Sparky build | stable-diffusion.cpp build |
|---|---|---|---|---|---|---|
| Wan 2.2 14B, text to clip | 832x480, 33 frames, 4 with guidance | 72.8 s | **59.8 s** (**1.2x**) | **30.4 s** (**2.4x**) | b20544 | 1352 |
| Krea 2 Turbo | 1024x1024, 8 | 12.6 s | **11.9 s** (**1.1x**) | **6.27 s** (**2.0x**) | b20502 | 1352 |
| Stable Diffusion XL | 1024x1024, 20 | 8.80 s | **7.38 s** (**1.2x**) | **4.42 s** (**2.0x**) | b20502 | 1352 |
| Stable Diffusion 2.1 | 768x768, 20 | 3.82 s | **3.08 s** (**1.2x**) | **1.93 s** (**2.0x**) | b20502 | 1352 |
| Stable Diffusion 1.5 | 512x512, 20 | 2.00 s | **1.74 s** (**1.1x**) | **1.03 s** (**1.9x**) | b20502 | 1352 |
| FLUX.3 klein | 1024x1024, 16 | 10.4 s | **8.43 s** (**1.2x**) | **5.63 s** (**1.9x**) | b20502 | 1352 |
| FLUX.2 klein 4B | 1024x1024, 4 | 2.84 s | **2.45 s** (**1.2x**) | **1.70 s** (**1.7x**) | b20502 | 1352 |
| LTX 2.5, with sound | 768x512, 33 frames, 8 | 13.5 s | **10.8 s** (**1.3x**) | **8.22 s** (**1.6x**) | b20544 | 1352 |
| MiniMax H3, with sound | 864x480, 56 frames, 6 | 29.9 s | **27.9 s** (**1.1x**) | **19.2 s** (**1.6x**) | b20544 | 1352 |
| LTX 2.3, with sound | 768x512, 33 frames, 8 | 12.6 s | **11.0 s** (**1.1x**) | **8.64 s** (**1.5x**) | b20544 | 1352 |
| Wan 2.2 14B, picture to clip | 832x480, 33 frames, 4 | measuring again | measuring again | measuring again | | |

Wan 2.2 14B also runs with [2 GB of graphics memory](fork/docs/perf-history.md#wan-22-14b-on-small-cards). [All picture, clip and speech models we tested](fork/docs/perf-history.md#every-picture-clip-and-speech-model-we-tested).

## Options

None are needed. Some that are useful to know:

| option | effect |
|---|---|
| `--fork off` | behaves like stock llama.cpp |
| `--host 0.0.0.0 --api-key SECRET` | other computers can reach the server, with this key |
| `--host 0.0.0.0` | the same with the hardware address of the network card as the key; the console shows the links |
| `--host 0.0.0.0 -noapikey` | the same without a key |
| `http://ADDRESS:9931/?apikey=SECRET` | the chat page with the key in the link |
| `-mh FILE -ml FILE`, `-lorah FILE:0.8 -loral FILE:0.8` | the networks of Wan 2.2 14B for high and low noise, and a LoRA for one of them, whatever their names say |
| `-md DRAFT.gguf` | uses this draft model |

[Every option and its default](fork/docs/fork-knobs.md).

## Good to know

- **Tested on** one and two RTX 3090, an RTX 5090, an RTX 4060 laptop with 8 GB and a Radeon 780M. Three or more cards, and cards of different makers together, are untested.
- **It learns.** Sparky remembers which parts of a model are busy, so the first runs of a model are slower than later ones.
- **Answers can differ slightly between runs,** also at temperature 0, because cards and processor round differently. The quality [matches stock](fork/docs/perplexity.md).

## Documentation

| page | content |
|---|---|
| [Features](fork/docs/features.md) | what Sparky can do, with examples and known limits |
| [Options](fork/docs/fork-knobs.md) | every flag, setting and default |
| [Measurements](fork/docs/perf-history.md) | every published table, with builds and answers |
| [Build from source](docs/build.md) | Linux, Windows and macOS, as in llama.cpp |

## Credits

Sparky stands on the shoulders of two giants: [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors, and [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) by leejet and contributors. Without them it would not exist.

- [@csantiago78](https://github.com/csantiago78): the first expert cache ([#27861](https://github.com/ggml-org/llama.cpp/pull/27861)), the starting point of ours. [Features](fork/docs/features.md).
- [@homeofe](https://github.com/homeofe): measurements on small cards.
- [@MichaelDietzel](https://github.com/MichaelDietzel), [@Volunteer-1](https://github.com/Volunteer-1) and [@yuffx](https://github.com/yuffx): tests, build reports and explanations.
- [Strata](https://github.com/Niko1221/Strata) by [@Niko1221](https://github.com/Niko1221) and contributors: thanks for sharing ideas.

## Support this work

I build Sparky alone, on my own hardware. Donations pay for test hardware, electricity and rent: [paypal.me/neuralll](https://paypal.me/neuralll). I am looking for work in LLM inference, CUDA and C++: **Ladislav Nevery**, [LinkedIn](https://www.linkedin.com/in/neuralll/).

[MIT license](LICENSE), as llama.cpp.
