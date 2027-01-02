# Features and known limits

What `sp` can do and how to use it. The switches with their defaults are in [fork-knobs.md](fork-knobs.md). Measurements are in
[perf-history.md](perf-history.md).

- [One program](#one-program)
- [Commands in a chat](#commands-in-a-chat)
- [Pictures and clips](#pictures-and-clips)
- [Speech, music and sounds](#speech-music-and-sounds)
- [A context that sizes itself](#a-context-that-sizes-itself)
- [Several users at once](#several-users-at-once)
- [Stored prompts](#stored-prompts)
- [Draft models and copying](#draft-models-and-copying)
- [Expert models larger than the card](#expert-models-larger-than-the-card)
- [Dense models](#dense-models)
- [Kernel files](#kernel-files)
- [Turning things off](#turning-things-off)
- [How the parts work](#how-the-parts-work)
- [Known limits](#known-limits)

## One program

`sp` is the server and the command line in one file.

```sh
sp                                      # a server without a model: it prints its address, models are loaded from the chat
sp -m model.gguf --port 9931            # a server with this model, OpenAI-compatible, with a chat page
sp -m model.gguf                        # a chat in the terminal
sp -m model.gguf -p "hello"             # an answer in the terminal
sp -sint --models-dir /models --port 9931   # a server for a folder of models, with chat commands
```

- **`--port`, `--host`, `--models-dir`, `--models-preset` or `-sint` makes it a server.** Without one of them, and without the word `serve`, options start the command line. With no
  options at all it is a server.
- The default address is `127.0.0.1`, port 9931. Only your own computer reaches it. `--host 0.0.0.0` opens it to others.
- **`-m` takes several files** with commas between them: a text model and the file that lets it see or hear, or all files of a picture
  model. The order does not matter.
- `sp help` lists the other commands (`serve`, `cli`, `download`, `version`, ...), `sp help all` also the tools (`bench`,
  `quantize`, `perplexity`, ...).
- **Old names still work.** A link called `llama-server`, `llama-cli`, `llama-bench`, `llama-completion`, `llama-perplexity` or
  `llama-quantize` behaves like that program: `ln -s sp llama-server`.

## Commands in a chat

A server started with `-sint` carries out commands that stand at the start of a chat message. It is off by default, and on when `sp` is
started without options. The commands work from the built-in page and from every program that can chat.

**A line that begins with a short name is a command, up to its first single dot. The rest is the prompt:** `sd.fox`. Spaces around the dot do not matter, and a
command alone on its line needs no dot. The next messages go to the same model, so after `sd.fox` just `cat` draws a cat. A dot inside a number, a file name, an address or quotes does not end the command. A dot in front always means a command, so `.models` lists the models where `models` alone would be drawn, and `.sd a fox` needs no second dot. The chat page lists the commands and models that fit while you type and shows in half strength what you mostly put behind them: Tab takes it, the arrows choose, Esc closes the list.
Another line that begins with a short name is another command. The model never sees the commands. A setting holds for the rest of that chat.

Short names are no words of any language, so no sentence begins with one. `mls` lists them. A file without a name in `models.ini` gets one of 5 characters at most: letter, generation, quantization (Qwen3.8 in Q4: `q38q4`). The form of before, `.. sd .. a fox`, still works; `-ssep "::"` changes its separator.

| message | what happens |
|---|---|
| `.models`, `.loras` (`mls`, `lrs`) | lists the models or LoRAs with their short names: text, pictures, clips, sound, 3D, the best known first. `.models N:\m` looks in that folder |
| `g4. Hello` | loads the model with this short name. It gets the whole chat so far |
| `-m /models/a.gguf. Hello` | the same with a file name |
| `sdxl px bl. a fox` | a model and two LoRAs by their short names |
| `--lora px`, `rld` | adds a LoRA; loads the model again without LoRAs |
| `https://huggingface.co/….gguf. Hello` | downloads a model or a LoRA and gives it a short name. The chat page shows a bar, the speed and the time left; × stops it, and the next try goes on from there |
| `sts` | free RAM and VRAM, and which models are loaded |
| `unl g4` | takes a model out of memory. A name is needed |
| `--temp 0.2 -n 500` | settings of this chat: `--temp`, `--top-p`, `--top-k`, `--min-p`, `--repeat-penalty`, `--seed`, `-n`; for pictures `-W`, `-H`, `--steps`, `--cfg-scale`, `--flow-shift`, `--sampling-method`, `--scheduler`, `--negative-prompt`, `--video-frames`, `--fps` |
| `-img /pictures/a.png. What is this?` | gives a file to a model that reads it, several with commas between them; also `--audio` and `--video` |
| `ltx25 -fromto a.png,b.png. the snow melts` | a clip that goes from the first picture to the second |
| `--mask FILE. a red hat` | changes only a part of the picture. White in the mask is drawn again. Instead of a file: a box `left,top,right,bottom` in pixels or percent, or `auto` with an editing model |
| `xtr 3. What changed?` | the first, middle and last frame of the last clip. `25%` is every fourth frame, `100%` all |
| `paint` or `paint. Build this page` | in the chat page: a sheet for boxes, texts and free lines, with finger, pen or mouse. The next message takes the drawing along as a picture, and `paint` opens it again |
| `.read PATH` | text files for a text model: `.read /books/*.txt. Who is Victor?`, or without a question, then the next messages ask about them. `-r` looks in the folders below too, more patterns may stand behind the folder: `.read -r n:\books *victor*.txt\|lst`. The files are read again for each message |
| files and links by drag and drop | a picture, clip, sound, text file or link that is dropped on the chat becomes the input of the next message and is shown above it. Dropped on what is there already, or on the last result, it comes beside it, and several are shown as a grid in their order. A page with a clip comes as the clip when `dlv = PROGRAM` in `config.ini` names a program that fetches it. A model that edits takes all pictures, Wan 2.2 image-to-video makes the clip between the first and the last one, every other picture model takes the last one. A speaking model copies the voice of a sound. At most 100 MB for each file |
| speed beside the name | the list of models shows how fast each was the last time on this computer: seconds for one picture, clip, sound or object, `i/s` and `o/s` for a text model. It stands in the `models.ini` in the folder of the models in a section for this hardware, `[speed 2x RTX 3090 24 GB 4x16, Ryzen Threadripper PRO 3975WX 4 CCD, 256 GB 8ch DDR4 3200, Linux]`, with the measured rates of the drive, the RAM and each PCIe link: a shared file shows only the numbers of hardware like yours |
| change a picture by its words | the words stay in the input when a picture or a clip is done. Change them and it is made again in the same place, with the same seed, without Enter. Enter keeps it, a new command at the start is a new message. A text model begins again in the same way while it answers |
| history | a click in the input, or the up arrow in an empty one, shows what was written before. A command that is typed offers its earlier variants too: arrows choose, Tab takes |
| global, profiles | the settings line holds profiles (exact, code, prose, what the publisher recommends, your own). With "global" on all models of a kind share one set. Kept in `settings.ini` beside the program |
| microphone | in the chat page, behind Enter: what you say is written into the message. "Sparky, stable diffusion" loads that model and says when it is ready, "go" sends. A voice (Kokoro 82M, 0.3 GB, `tts` under `[alias]`) confirms each command and says when it is done. The model that listens (Cohere Transcribe 2.0, 2.3 GB, 14 languages, it finds the language itself) is downloaded when it is not here. `asr = q3asr` under `[alias]` in your own models.ini takes the smaller Qwen3-ASR 0.6B (1 GB). Browsers allow a microphone only at `https://` or `localhost` |
| `sd` alone, then `a red fox` | the chat stays with this model until the next command |
| `frm 45`, `frm` | shows one frame (the first is 1), or the frame that the last answer named |
| `rmb`, `rmb. the red fox` | removes the background of the last picture (with BiRefNet-V2, 0.6 GB). It finds the main thing by itself; with words that thing stays, and a model that sees pictures finds it |
| `img(fl2, w=512, h=512)`, `fl2(seed=3, a red fox)` | brackets give a step another model, its switches and a text of its own, parted by commas. In a terminal the whole of it stands in quotes |
| `ani` | takes two things, the last 3D object that has bones and the last clip, and gives the object the motion of the person in the clip (GEM-X): `rig vid(a man does a kung fu kick, full body) ani`. The clip can be your own. The object needs to stand on two legs. With `ani(hym, 1walk 3stop 2sit)` a sentence moves it and no clip is needed, a number of seconds before each part |
| `[alias]` in `models.ini` | which model stands behind a task: `img=kr2; vid=ltx25; mus=as15; fx=sa3; rmb=brn2; t3d=trl2; rig=bone; ani=gem; llm=q36g2`. Your own `[alias]` in the `models.ini` of your model folder wins and stays when the program is updated |
| `getmask red fox`, `setmask red fox` | makes a mask of what is named in the last picture, and cuts it out: the rest gets transparent. A model that sees finds it; a box instead of a name (`getmask 10%,20%,60%,90%`) needs none. The cutting runs on the CPU in seconds; its model (0.4 GB) is loaded once |
| `sau`, `aau` | puts the last sound of the chat on its last clip, or mixes it in. Makes a new clip; needs ffmpeg |
| `@olmo how much is 1+1` | this message goes to another model |
| `ask @olmo how much is 1+1` | the model of the chat gets olmo's answer and replies |
| `rls q4. make a picture book` | tells a text model which models are here. The commands it writes in its answer then run, in their order |
| `rma https://api.example.com/v1 TOKEN gpt` | adds a model of another server with an OpenAI-compatible interface; `none` for no token. Then `@gpt ...` talks to it. `rmd gpt` takes it out |

- **What one model made reaches the next one.** Let one model draw and another describe the picture.
- **Several models stay loaded** when they fit in the free memory. When a new one does not fit, the one used longest ago goes first.
- **Remote models.** The token is stored as plain text in `models.ini` in the models folder. On Linux and macOS the file is set so that only you
  can read it. The remote server gets the messages meant for it.
- **Safety.** Commands are taken from the server's own page and from programs, not from other web sites. When other computers can reach the server,
  a chat can use only files of `--models-dir` and `--media-path`; downloads and adding remote models are refused. A model that was taught the
  commands may name models and settings only: no files, no addresses.

## Pictures and clips

```sh
sp -m network.gguf,text-encoder.gguf,vae.safetensors -W 1024 -H 1024 -p "a red fox in the snow" -o fox.png
sp -m network,text-encoder,vae --port 9931 --media-path /pictures
```

| model | makes |
|---|---|
| FLUX.2 klein, FLUX.3 klein, Krea 2 | pictures |
| Stable Diffusion 1.5, 2.1, XL | pictures |
| Z-Image Turbo, MOSS-Image SFT, Ideogram 4.6 | pictures |
| Ming-Image 0.2 Design | pictures, also with a transparent background |
| RelayVSR | pictures and clips 2 or 4 times larger |
| Kandinsky ImageSR 2.0 | pictures 2 or 4 times larger, with `--scale 2` or `--scale 4` |
| SeedVR2 3B | pictures and clips 2 or 4 times larger, with `--scale 2` or `--scale 4`; draws what is missing |
| SUPIR on Stable Diffusion XL | pictures 2 or 4 times larger, with `--scale 2` or `--scale 4`; draws much anew, 50 steps. SUPIR's own licence: not for commercial use |
| HAT | pictures and clips 4 times larger, without inventing what is not there |
| TRELLIS.2 4B | a 3D object (`.glb`) from a picture of one thing; BiRefNet (MIT) removes the background |
| Wan 2.2 14B | clips from text or from a picture |
| LTX 2.3, LTX 2.5 | clips with sound, when the sound decoder is among the files |
| MAGI 2 | clips with sound; needs 256 GB of RAM and is slow |

The licences are the models' own. Read them before commercial use. A chat downloads only files under MIT, Apache 2.0, BSD, ISC, Unlicense, CC0 or CC BY 4.0. For all others it
shows the licence and a link to each file. Files saved under these names in the `models` folder are used the next time.

- **Files:** give every file of the model in `-m`. Of the two Wan networks (high and low noise) one name is enough when the other file lies beside it.
- **Output:** `-o FILE`; without it the file is named after the date. Clips need ffmpeg to become `.mp4`; without it the command line
  keeps the single frames.
- **Server:** a chat message is answered with the picture or with a link to the clip. The files stay in `--media-path DIR`, else in the
  working folder. Size, steps and the other picture options at the start of the server are the defaults of its requests. Requests run one after another.
- **From a picture:** `-i FILE` starts from a picture (`--strength`, default 0.75) and is the first frame of a Wan clip.
- **Changing a picture:** `ed. make the fox white` changes the last picture of the chat or the one that you drop on the page. `-edit "WORDS"` does it with
  another picture model. FLUX.2, FLUX.3 and Ideogram also take several pictures: say who or what comes from which one, and how many stand there at the end.
- **Several models on the same cards:** a picture, clip or 3D model that waits gives its card memory to the one that works. Its weights stay in RAM and come back at its next
  request. When the memory is short all the same, the model used least is unloaded and the request is made again. Text models are unloaded, they do not wait this way yet.
- **Where the memory goes:** the upper left corner of the chat page shows the load of the processor and the cards, used memory (blue), the part of it that holds weights (green)
  and the layers of each model per place. The layers are calculated from the bytes there. `GET /moe/load` gives the same numbers. Narrow windows show less, phones nothing.
- **3D objects:** `sp -m FILES -i PICTURE -o OBJECT.glb`, in the chat `t3d.` after a picture. BiRefNet removes the background;
  `-o CUT.png` writes only the picture without it. A picture with transparent parts is taken as it is. Without the BiRefNet file the background is cut off by its colour:
  take a strong one that the thing does not have, blue or green. The first use of `t3d` names the files to load, 14.3 GB. Its picture encoder DINOv3
  needs its licence accepted on huggingface.co.
- **Seen while it is made:** the chat page shows a picture, clip or 3D object at every step. Your words stay in the input: change them and a new take starts with the
  same seed, so only what you changed looks different. "Other take" keeps the words and changes the seed, "Good enough" finishes at the current step.
  For a page of your own: `"live": true` beside `"stream": true` puts `live` into the events (step, steps, width, height and the pixels as base64), and
  `POST /moe/enough` with the `id` of the request finishes it early.
- **Settings:** beside the model's name in the chat page stand size, ratio, steps, guidance, denoiser, seed, length and an upscaler for the result, each at the model's own value
  until you change it. For text models: length, temperature, top p, top k and anti-loop. `GET /moe/defaults?name=sd` gives the values.
- **Masks:** `--mask FILE` draws only the white part again; everything outside stays as it was.
- **LoRAs:** `--lora A,B` mixes one or more LoRAs into the weights while they load. `--lora-scaled A:0.8,B:1` sets their strength.
  LoHa, LoKr and DoRA files are refused with a message.
- **Step reuse:** from 10 steps on, a step that would change little is taken from the step before. `--moe stepreuse=0` turns it off; the number is the allowed
  difference in percent (default 10).
- **Several cards** share a step when that is faster. **Small cards:** weights that do not fit wait in RAM and are sent when their turn comes.

All options of the command line: `sp -m FILES --help`, and [fork-knobs.md](fork-knobs.md#pictures-clips-and-speech).

## Speech, music and sounds

```sh
sp -m Kokoro-82M-F32.gguf,mmproj-Kokoro-82M-F16.gguf -p "Hello" -o hello.wav
```

On the server: `/v1/audio/speech` makes speech from text, `/v1/audio/transcriptions` makes text from speech, with a model that can do it.

| model | short name | makes |
|---|---|---|
| Qwen3-TTS 1.7B | `q3tts` | speech in ten languages |
| Chatterbox | `cbx` | speech in 23 languages |
| ACE-Step 1.5 | `as15` | music and songs from a description and words, up to 10 minutes |
| YuE 2 | `yu2` | songs with words |
| Stable Audio 3 | `sa3` | music and sounds, up to 384 s |

In a chat:

```
q3tts. Good morning, the train leaves at nine.
sa3 --seconds 20. rain on a tin roof, distant thunder
```

- **A voice to copy:** `--audio FILE` gives it to Qwen3-TTS or Chatterbox. It stays for the next messages.
- **Length:** `--seconds N` for ACE-Step, YuE 2 and Stable Audio 3. YuE 2 does not plan for it: the song is cut there.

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

## How the parts work

What each part gained when it was new is in [perf-history.md](perf-history.md#what-each-feature-contributes).

- **One pool of video memory per card.** The graph that runs, the KV cache and the experts share one buffer. Each takes from the others what it needs and gives it
  back. [The expert pool](pool-v2.md), [the growing KV cache](kv-grow.md).
- **Experts by heat.** The experts used most are on the cards, wherever their layer is. An expert that is missing is computed by the CPU, or it is uploaded when it will be used often enough to pay
  for the way. How often each expert was used is kept in the [state file](fork-knobs.md#the-state-file), so the next start is warm. A model file can carry these counts itself
  (`moe_cache.expert_usage`).
- **Large prompt passes.** A long prompt is read in passes of up to 16 thousand tokens. The missing experts stream to the card while it computes, so one upload serves many
  tokens. After the prompt the hottest experts take their places again.
- **Pinned weights.** When a part of the model stays in RAM, that part is pinned: the cards copy from it directly at full speed. The start takes longer and the RAM is not free for other programs while the
  server runs. `--load-mode mmap` starts faster and reads prompts slower.
- **A RAM pool for models larger than RAM.** The experts used most stay in RAM, the others are read from the drive past the file cache. [The RAM pool](rampool.md). A long prompt
  then runs [layer by layer](layer-major-prompt.md), so each expert is read once.
- **A planner decides.** It chooses the cards, the passes and the place where experts are computed, from speeds that it measures on your computer. [The planner](planner-rules.md).
- **Draft heads (MTP).** Every proposed token must be checked, and each one picks its own experts. On a model much larger than the video memory that costs more than it brings, so the program measures and
  unloads a draft that does not pay. Heads exist for [Qwen3.8-Flash-Next](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (folder `MTP/`) and
  [GLM-5.3-Flash](https://huggingface.co/neuralll/GLM-5.3-Flash-MTP-GGUF).

Work of others that this builds on: the first expert cache of [@csantiago78](https://github.com/csantiago78) ([#27861](https://github.com/ggml-org/llama.cpp/pull/27861)).

Model support that was merged here from pull requests of llama.cpp:

| pull request | model |
|---|---|
| [#27773](https://github.com/ggml-org/llama.cpp/pull/27773) | GLM-5.3-Flash |
| [#27917](https://github.com/ggml-org/llama.cpp/pull/27917) | GLM-5.3-Flash: its draft head (MTP) |
| [#28243](https://github.com/ggml-org/llama.cpp/pull/28243) | Qwen3.8-Flash-Next: its draft head (MTP) |
| [#32517](https://github.com/ggml-org/llama.cpp/pull/32517) | Hy 4 Flash |
| [#35929](https://github.com/ggml-org/llama.cpp/pull/35929) | Hy 4 Flash and Hy 4.1 Flash: their DFly2 draft |
| [#31925](https://github.com/ggml-org/llama.cpp/pull/31925) | ERNIE 5.5 |
| [#33875](https://github.com/ggml-org/llama.cpp/pull/33875) | ERNIE 5.5: its DSpark draft |
| [#32218](https://github.com/ggml-org/llama.cpp/pull/32218) | Inkling 2: its DSpark draft |
| [#29672](https://github.com/ggml-org/llama.cpp/pull/29672) | Ternary-Bonsai 2.5 27B: its weight type PTQ1_0 |
| [#29676](https://github.com/ggml-org/llama.cpp/pull/29676) | Ternary-Bonsai 2.5 27B on NVIDIA cards |

## Known limits

- **Speech and pictures:** Clips on the server need ffmpeg.
- **Hardware:** machines with three or more cards, or with cards of different makers, are untested.
- **Output can differ between runs** even at temperature 0: a cached expert runs on the GPU, a missed one on the CPU, and
  they round differently. `--moe fixed=1,upload-now=0` makes runs repeat.
- **Drafts** do not pay on models much larger than the video memory.
