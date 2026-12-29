# fork/

Everything of this fork that is not engine code lives here, so the engine diff against upstream stays small and a PR can be cut without it.
Engine code stays where the build needs it: `src/llama-moecache-fork.*`, `src/llama-moestate-fork.*` and our edits to upstream files.

| path | contents |
|---|---|
| `run.py` | the single Python file of the fork: every benchmark run, build, regression check and the huge-page pool (`run.py bench`, `build`, `quick`, `regress`, `hugepool`, `exp`), the run log (`runlog`, `runq`, `runlog-all`, `merge-runs`), power-limit and regression tools (`plcal`, `baseline`, `reg-tests`, `bisect`, `pick-features`), `series` and `selftest`; `run.py --help` lists them, each has its own `--help`. Machine paths come from its config section (`~/.config/llama-fork/config.toml`) |
| `resident_pin.sh` | one-time setup of the 1 GiB huge-page pool for fast pinned loads (users); `run.py hugepool` does the same for our runs |
| `moe-state.ini` | seed state file (hot experts per model): copy to `~/.cache/llama.cpp/moe-state.ini` if you have none |
| `vnni-check.cpp` | CPU feature check |
| `bench/` | micro-benchmarks and the table of gains |
| `outputs/`, `runs/`, `prompts/` | the answers behind the README numbers, the test lists and prompts that made them |
| `cloud/`, `iobench/` | rented-box helpers, disk I/O micro-benchmarks |
| `docs/` | fork documentation: [`features.md`](docs/features.md) (what the program can do and how to use it), [`fork-knobs.md`](docs/fork-knobs.md) (flags, `--moe` settings and environment variables) and design notes |

Run everything through `python3 fork/run.py ...` from the repository root.

## Branches

| branch | role |
|---|---|
| `master` | exact mirror of upstream `ggml-org/llama.cpp` master, fast-forward only |
| `main` | upstream plus the fork's patches: the product; releases are tags `release-b<build>-<hash>` on it |

Older experiment branches are kept as `archive/<name>` tags only.

## License

Apache-2.0, see `LICENSE` in this directory:
- everything in this `fork/` directory;
- the next-layer router predictor, `src/llama-nextlayer-pred-fork.h` and `src/llama-nextlayer-pred-fork.cpp` (each carries an `SPDX-License-Identifier: Apache-2.0` header).

Everything else in the repository is upstream llama.cpp with the fork's patches and stays MIT, see the repository root `LICENSE`.
