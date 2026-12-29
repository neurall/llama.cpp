# Benchmarks

`fork/run.py` runs the benchmarks: it starts the server, sends the request, stops the server and stores the result with the full answer. `python3 fork/run.py --help` lists the commands, and each command has
its own `--help`.

This folder holds small measuring programs and tables. The prompts are in [fork/prompts](../prompts/README.md), the answers behind the published numbers in [fork/outputs](../outputs).

## Compare this program with llama.cpp on your computer

```sh
python3 fork/run.py quick --model model.gguf --fork DIR --stock DIR
```

`--fork` and `--stock` are folders with the two programs. It asks both for short answers and for a long prompt of 12 thousand tokens, and prints one table.

## Measure a server that runs already

```sh
sparky -m model.gguf --port 9931
python3 fork/run.py prompt short --url http://127.0.0.1:9931    # a chat answer of 1500 tokens
python3 fork/run.py prompt 12k   --url http://127.0.0.1:9931    # a prompt of 12 thousand tokens
```

Other prompts: `128k`, `chatv` (a different chat question each time), `code`. Run each twice and keep the second result: the first request after a start also reads the model from the drive.

## Compare builds or settings

```sh
python3 fork/run.py bench --models a.gguf,b.gguf --builds mybuild,stock-b12345 -t fix12k -n 3 \
    --variants default,atoff --variant nocopy='--moe spec-copy=0'
```

* Each build is a folder of its own; `PERF_BUILDS` names the folder that holds them.
* A *variant* is a set of options. `default` has none, `cache0` turns the expert cache off, `atoff` the self-tuning. Builds named `stock*` run without options only.
* `-t` picks the test. `fix` (short prompt) and `fix12k` (long prompt) produce a fixed number of tokens with a fixed seed, so all builds do the same work.
* The runs alternate (A B B A), so a slow drift of the computer does not favour one side.
* `python3 fork/run.py report --campaign NAME` prints the table again.

## What makes a comparison fair

* Same computer, same day, same request, same number of tokens.
* llama.cpp runs with its own settings, as its users start it. Where a placement by hand is better (`--n-cpu-moe`), compare with that too: `--stock-variant tuned='--n-cpu-moe 30'`.
* Look at the answers before the speeds. A broken answer can be very fast.
* Runs differ by a few percent. Do not read more out of one pair of runs.

## Files

| file | what |
|---|---|
| `ddrbw.cu`, `membw.cpp`, `memlat.c`, `l3pref.cpp`, `sync_lat.cu`, `uva_read.cu` | small programs that measure memory speed, delays and waits |
| `gains.csv` | measured gains |
| `research/` | [logs for research on experts](research/README.md) |
