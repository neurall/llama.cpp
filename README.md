<p align="center"><img src="fork/docs/img/sparky.png" alt="Sparky: a dog with a paintbrush in its mouth" width="260"></p>

# Sparky

**Run large AI models on the hardware you already have.** Sparky began with one goal: squeeze every bit of performance out of the old hardware we have lying around. No complicated switches, everything automatic, and graphics cards of different makers scaling together as the target.

The first milestones: Kimi K3.1 Pro reads its prompt **52 times faster** than in llama.cpp on two RTX 3090, and Wan 2.2 14B makes clips on an RTX 3090 limited to **2 GB**. Text, pictures, video clips, music, speech and 3D objects, in one program.

[Download](https://github.com/neurall/Sparky/releases/latest) · [Start](#start) · [One chat, every kind of model](#one-chat-every-kind-of-model) · [Command line examples](#command-line-examples) · [Chat examples](#chat-examples) · [How fast it is](#how-fast-it-is) · [Features](fork/docs/features.md) · [Options](fork/docs/fork-knobs.md) · [All measurements](fork/docs/perf-history.md)

<p align="center"><img src="fork/docs/img/sparky-key-features.svg" alt="Sparky scales dense and MoE models with your GPUs, from 2 GB of VRAM: Wan 2.2 14B clips on cards of 24 GB down to 2 GB, automatic context, paged KV cache, prompt caching, one memory pool" width="70%"></p>

## Start

1. Download `sparky-b….zip` from the [latest release](https://github.com/neurall/Sparky/releases/latest) and unpack it. The same zip serves Linux and Windows. NVIDIA cards need only their driver, the CUDA files are inside.
2. Run `sp`. **No switches needed, everything is set automatically.**
3. **Ctrl+click the link** it prints: `Chat page: http://localhost:9931/`. The chat page opens in your browser. The log is hidden, `-lv 3` shows it. Pick a model beside Enter and write; the page remembers your pick.

## Short names stand for models

`img` is a task, and a line in `models.ini` beside the program says which model does it:

```ini
[alias]
llm=q36g2; img=fl2; ed=fl2; vid=ltx25; mus=as15; fx=sa3; tts=kkr; upscale=up2; removebg=brn2; t3d=trl2; gs=mnd; rig=bone; ani=gem
```

Change the line to let another model do the task. The examples here have `img=fl2`; the list comes with `img=kr2`, a model whose licence does not allow an automatic download. One exact model works everywhere too: `fl2. red toy robot`.

<!-- chat -->
## One chat, every kind of model

The figures, moves and the place for a robot fighting game, from nothing but sentences. Every model gets what the others made.

| you | Sparky |
|---|---|
| `img. red toy robot` | <img src="fork/docs/img/game-robot.jpg" width="130"> |
| `ltx25 --seconds 3. the toy robot walks forward on the spot, step by step, full body, feet visible, the camera stands still` | <img src="fork/docs/img/game-robot-walk.webp" width="130"> |
| `removebg` | <img src="fork/docs/img/game-robot-cut.png" width="130"> |
| `t3d` | <img src="fork/docs/img/game-robot-3d-preview.webp" width="130"> <img src="fork/docs/img/game-robot-mesh.jpg" width="130"><br>the picture becomes a 3D mesh: first the live preview, then the result |
| `rig` | <img src="fork/docs/img/game-robot-bones.jpg" width="130"><br>the mesh gets bones |
| `img -wh 640x640. man in grey tracksuit and white shoes stands upright, arms at his sides, full body, front view, empty grey studio` | <img src="fork/docs/img/game-man.jpg" width="130"> |
| `ltx25 --seconds 3. the man does a high kung fu kick with his right leg, full body in view, fixed camera` | <img src="fork/docs/img/game-man-kick.webp" width="130"> |
| `ani(kick)` | <img src="fork/docs/img/game-robot-kick.webp" width="130"><br>the robot does what the man did |
| `ltx25 --seconds 3. the man punches forward with his right fist, then his left fist, kung fu, full body in view, fixed camera` | <img src="fork/docs/img/game-man-punch.webp" width="130"> |
| `ani(punch)` | <img src="fork/docs/img/game-robot-punch.webp" width="130"><br>one more motion in the same object |
| `img -wh 2048x1024. 360 degree equirectangular panorama of an asian restaurant interior, red lanterns, wooden tables along the walls, free wooden floor in the middle` | <img src="fork/docs/img/game-restaurant.jpg" width="265"> |
| `gs` | <img src="fork/docs/img/game-restaurant-3d.jpg" width="265"><br>the place as a 3D scene of 2 million points to walk around in |

Every step shows itself while it is made. Here the robot takes shape in 3D; turn it with the mouse, take it as it is with "Good enough", or ask for another take:

<p align="center"><img src="fork/docs/img/chat-3d-preview.jpg" alt="The chat page while the 3D robot is made: step 7 of 12, with the buttons Good enough and Other take" width="520"></p>

**No words needed:** pick a 3D model beside Enter, drag a picture onto the page and press Enter with the input empty. The picture becomes a 3D object. Text files, pictures, clips and sounds can all be dragged onto the page.

### Change a picture, search a clip

Draw, describe, erase, replace, make a clip and find a moment in it, in one conversation:

| you | Sparky |
|---|---|
| `sdxl --seed 7. a red fox sitting in the snow, a big blue ball beside it on the left, forest behind` | <img src="fork/docs/img/chat-1.jpg" width="200"> |
| `g4. Describe the picture in one sentence.` | A red fox sits in a snowy forest with a large blue ball beside it on the right. |
| Where is the ball? Answer with one box only: left%,top%,right%,bottom% of the picture. | [602, 625, 902, 854] |
| `sdxl --mask 58%,58%,94%,90%. smooth snow, forest behind` | <img src="fork/docs/img/chat-2.jpg" width="200"> |
| `g4. Is there still a ball in the picture? Yes or no.` | No |
| `sdxl --mask 58%,58%,94%,90%. an old wooden barrel standing in the snow` | <img src="fork/docs/img/chat-3.jpg" width="200"> |
| `g4. Describe the picture in one sentence.` | A red fox stands in a snowy forest next to an old wooden barrel. |
| `ltx23 --video-frames 97. A red fox sits in the snow. Then it jumps up and runs out of the picture to the right.` | <img src="fork/docs/img/chat-4.webp" width="200"> |
| `g4. What happens in the clip? One sentence.` | A red fox sits in a snowy forest before jumping up and running out of the frame to the right. |
| In which frame does the fox start to run? | The fox starts to run in frame 77. |

[All commands of a chat](fork/docs/features.md#commands-in-a-chat)

<!-- /chat -->

## Command line examples

```sh
sp -m "img upscale removebg t3d rig" -p "red toy robot"        # picture, larger, no background, 3D, bones
# the same, then a clip of a man, and the robot does what he does:
sp -m "img upscale removebg t3d rig vid(a man does a kung fu kick, full body) ani" -p "red toy robot"
sp                                                             # server with a chat page
sp -m model.gguf                                               # chat in the terminal, as in llama.cpp
sp -m model.gguf -p "write a story"                            # one answer
sp -m model.gguf --port 8080                                   # server for one model
sp -m q4 -p "write a story"                                    # a short name instead of files
sp -m img -p "a red fox sitting in the snow" -o fox            # picture, by the model set for img
sp -m fl2 -p "a red fox sitting in the snow" -o fox            # the same by a model that you name
# the same with a size:
sp -m img -wh 512x512 -p "a red fox sitting in the snow" -o fox
sp -m ed -img fox -p "make the fox white" -o white             # edit a picture
# several pictures in one:
sp -m ed -img family,man -p "add the man in the red jacket to the family, five people" -o all
sp -m upscale -img fox -o big                                  # make a picture 2 times larger
sp -m removebg -img fox -o cut                                 # remove the background
sp -m t3d -img fox -o fox                                      # 3D object from a picture
sp -m vid -p "a red fox runs through deep snow" -o run         # clip from text
# clip from a picture:
sp -m w22t -img fox -p "the fox stands up and walks away" -o walk
# clip from one picture to another:
sp -m ltx25 -fromto fox,summer -p "the fox stands up and walks, the snow melts"
sp -m mus -p "calm piano with soft rain" -o rain               # music
sp -m fx -p "a door creaks open, then footsteps" -o door       # sounds
sp -m tts -p "The red fox sits in the snow." -o fox            # speech
sp -m img -p "a red fox sitting in the snow" -opn              # opens what it made, -opn1 only the last
sp -m img -p cat,dog -img cat,dog -p "the cat chases the dog"  # each uses what came before
```

## Chat examples

Name the model in the message, or pick it beside Enter. This works in every OpenAI-compatible chat program too. Sparky finds models in the folder it was started from, loads a file you name, or downloads one.

```text
mls                                                   what is here
q4. write a story                                     a model by its short name, a dot, then what you want
and now a shorter one                                 the next message goes to the same model
img. a red fox sitting in the snow                    picture
img -wh 512x512. a red fox sitting in the snow        the same with a size
ed. make the fox white                                changes the last picture, or one that you drop on the page
ed. add the man in the red jacket to the family, five people  puts several pictures together: drop them on the page
fl3 -edit "make the fox white"                        the same by a model that you name
upscale                                               makes the last picture 2 times larger
removebg                                              takes its background off
t3d                                                   3D object from it
rig                                                   bones for the object
vid. the fox stands up and walks away                 clip from the last picture
ani                                                   the object does what the person in the clip does
mus. calm piano with soft rain                        music
fx. a door creaks open, then footsteps                sounds
tts. The red fox sits in the snow.                    speech
img upscale removebg t3d rig. red toy robot           one after the other, each on what the one before it made
-m /models/model.gguf. Hello                          a model by its file
https://huggingface.co/….gguf. Hello                  downloads it, then answers
```

A line of the command line examples with short names can be pasted here as it is. Each of its commands becomes a cell that waits with a circle. They run from the top, and × takes one out:

```text
sp -m img -p cat,dog -img cat,dog -p "the cat chases the dog"
```

## Short names, steps and files

`-m` takes files, as it always did in llama.cpp, or a short name. A file comes first. When there is no file of that name, Sparky looks the name up in `models.ini` and finds its files in your models folder. What is missing is downloaded when its licence allows that. `sp -p mls` lists the names.

Short names are made for people with many models in many folders: nobody has to remember paths or which files belong together. A model that lies somewhere else gets its folder in `config.ini` beside the program, and so does a model that others need: `models.ini` says `needs = qw34` for `fl2`, its text encoder.

```ini
models-dir = /models
dl = curl -fsSL
dlv = curl -fsSL

[fl2]
path = /disk2/flux

[qw34]
path = /disk3/text-encoders
```

`img`, `vid`, `mus`, `fx`, `tts`, `upscale`, `removebg`, `t3d`, `gs`, `rig` and `ani` are tasks. Which model does each of them stands under `[alias]` in `models.ini`, and you can change it there.

Switches go to the model in front of them: `-wh 512x768` or `-w 512 -h 768`, `-steps 8`, `-seed 3`, `-seconds 5`, `-scale 4`, `-cfg 3.5`. `-up 2x` makes the result larger, and may name the model for it: `-up up2,4x`. With a g they go to every model of the line: `-gwh 512x768`, `-gseed 3`, `-gup 2x`. `-dl https://site/dance.mp4 dance` fetches a file first, and the line uses it by its name; `-dlv` does it for clips. Both start the program that `config.ini` names, as `PROGRAM ADDRESS -o FILE`. Without one they take `curl` or `wget`, and where neither is installed Sparky fetches the file itself. When something is written wrong, the line says what and where, and nothing runs.

Brackets give a step another model, its switches and a text of its own: `img(fl2, w=512, h=512)`, `img(seed=3, a red fox)`, `vid(a cat jumps, seconds=3)`. In a terminal the whole of it stands in quotes.

Several names work one after the other, each on what the one before it made, in the chat too: `img upscale removebg t3d rig. red toy robot`. Every step stays as a file of its own in the folder you are in, with a short name:

```text
img1_dog.png
```

`ani` takes a figure with bones and a clip of a person, and the figure does what the person does (NVIDIA GEM-X). The clip comes from `vid`, or it is one of your own.

The switches are the same as in `llama-cli` and `llama-server`, just in one program: with `--port` or without any switch it is the server.

Clips need ffmpeg.

The server speaks the OpenAI API:

```sh
curl http://127.0.0.1:9931/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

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

[The options and their defaults](fork/docs/fork-knobs.md).

## Good to know

- **Tested on** one and two RTX 3090, an RTX 5090, an RTX 4060 laptop with 8 GB and a Radeon 780M. Three or more cards, and cards of different makers together, are untested.
- **It learns.** Sparky remembers which parts of a model are busy, so the first runs of a model are slower than later ones.
- **Answers can differ slightly between runs,** also at temperature 0, because cards and processor round differently. The quality [matches stock](fork/docs/perplexity.md).

## Documentation

| page | content |
|---|---|
| [Features](fork/docs/features.md) | what Sparky can do, with examples and known limits |
| [Options](fork/docs/fork-knobs.md) | flags, settings and their defaults |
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

## How fast it is

![How many times faster Sparky is than llama.cpp and stable-diffusion.cpp, and how long text, pictures, video, music, speech, 3D objects, upscaling, background removal and skeletons take](fork/docs/img/sparky-times-faster-input-output.svg)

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

Wan 2.2 14B also runs with [2 GB of graphics memory](fork/docs/perf-history.md#wan-22-14b-on-small-cards). [All picture, clip and speech models we tested](fork/docs/perf-history.md#every-picture-clip-and-speech-model-we-tested).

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

[MIT license](LICENSE), as llama.cpp.
