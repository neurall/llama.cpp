# fork/

Everything of this fork that is not engine code lives here, so the engine diff against upstream stays small and a PR can be cut without it.
Engine code stays where the build needs it: `src/llama-moecache-fork.*`, `src/llama-moestate-fork.*` and our edits to upstream files.

| path | contents |
|---|---|
| `run.py` | benchmarks, builds and checks. `python3 fork/run.py --help` lists the commands, each has its own `--help`. Paths of your computer: copy `local.toml.example` |
| `resident_pin.sh` | one-time setup of the 1 GiB huge-page pool for fast pinned loads (users) |
| `moe-state.ini` | seed state file (hot experts per model): copy to `~/.cache/llama.cpp/moe-state.ini` if you have none |
| `vnni-check.cpp` | CPU feature check |
| `bench/` | [how to measure](bench/README.md), small measuring programs |
| `outputs/`, `runs/`, `prompts/` | the answers behind the README numbers, the test lists and prompts that made them |
| `cloud/`, `iobench/` | [test on a rented computer](cloud/README.md), speed tests of drives |
| `docs/` | see below |
| [`PATCHES.md`](PATCHES.md) | what differs from llama.cpp, and errors found in it |

## Documentation

| page | for |
|---|---|
| [features.md](docs/features.md) | what the program can do and how to use it |
| [fork-knobs.md](docs/fork-knobs.md) | all options and settings |
| [perf-history.md](docs/perf-history.md), [perplexity.md](docs/perplexity.md) | older measurements of speed, and of quality against llama.cpp |
| [pool-v2.md](docs/pool-v2.md), [kv-grow.md](docs/kv-grow.md), [rampool.md](docs/rampool.md) | how memory is used: experts, KV cache, RAM and drive |
| [planner-rules.md](docs/planner-rules.md), [layer-major-prompt.md](docs/layer-major-prompt.md) | how the way to compute a prompt is chosen |
| [cpu-kernels.md](docs/cpu-kernels.md), [race-hunting.md](docs/race-hunting.md) | CPU kernels; how to find races in the memory pool |

## Releases

Each release is a tag `release-b<build>-<hash>-<name>`. The fork takes in changes of upstream llama.cpp regularly.

## License

Apache-2.0, see `LICENSE` in this directory:
- everything in this `fork/` directory;
- the next-layer router predictor, `src/llama-nextlayer-pred-fork.h` and `src/llama-nextlayer-pred-fork.cpp` (each carries an `SPDX-License-Identifier: Apache-2.0` header).

Everything else in the repository is upstream llama.cpp with the fork's patches and stays MIT, see the repository root `LICENSE`.
