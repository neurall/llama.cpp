#!/usr/bin/env python3
"""w10cell.py: the Windows half of `run.py remote ID test` (what the bash run.sh does on Linux), runs ON the Windows machine (stdlib only).
    python w10cell.py RUN N PATH ENGINE MODEL [server args...]
RUN = directory (holds req.json), N = requests, PATH = /v1/chat/completions, ENGINE = a llama-server.exe, or `strata` (Strata's terminal, N:\\Strata, its own defaults, one request at a time,
32k context, like fork/strata/llama-server; the server arg `--plain` = no drafting, f16 KV). Writes server.log, run.log ("start T", "server ready T", "request R done T: <timings>",
"script done"), resp-R.json, and a file `done`. The server of the cell is stopped at the end; no other llama-server (a judge) is touched."""
import json, os, random, re, subprocess, sys, threading, time, urllib.request


def token_budget(body, tokenize, n_ctx=None):
    """a request that must not be cut by its own budget carries "_tokens_for": [[text, times], ...] (run.py canary_budget): the budget is the sum of times x
    the tokens of each text, counted by this server's tokenizer, never past the slot's room (n_ctx from /props less the prompt's tokens). bug-log 39 class 2:
    Inkling 2 restates every record in its thinking even at effort 0, numbered and quoted, after restating the instruction: 1024 tokens reached 32 of 60
    records, a count without the numbering and the instruction 59 of 60. max_tokens / n_predict become at least that. The key leaves the body either way.
    tokenize(text) -> ids, or None (no tokenizer: the budget stays as sent). Returns the budget (None: no key or no tokenizer)"""
    spec = body.pop("_tokens_for", None)
    if not spec or tokenize is None: return None
    need = sum(int(w) * len(tokenize(t)) for t, w in spec)
    if n_ctx:   # never past the slot's room (the fork's slots grow their KV per call: n_ctx can be 1M, so the room is a bound, never the budget itself)
        msgs = body.get("messages") or []
        txt = "".join(m.get("content") if isinstance(m.get("content"), str) else "".join(c.get("text", "") for c in (m.get("content") or [])) for m in msgs) or body.get("prompt") or ""
        if isinstance(txt, str): need = min(need, int(n_ctx) - len(tokenize(txt)))
    if need <= 0: return None
    for k in ("max_tokens", "n_predict"):
        if k in body: body[k] = max(int(body[k]), need)
    return need


def slot_ctx(props):
    """the slot's context from a llama-server /props answer (None when it has none)"""
    g = (props or {}).get("default_generation_settings") or {}
    return g.get("n_ctx") or (props or {}).get("n_ctx")


def _busy():   # the judge (judge_w10.py) keeps its server off the card while this flag is fresh or a cell runs
    try: open(r"N:\dev\fork\tmp\w10busy", "w").close()
    except OSError: pass
_busy()

def stale_servers(procs, root):
    """The pids of OUR llama-servers a stopped or killed cell left running (a stopped W10 list left one with 16.3 GB, so the next cells ran short of commit: 2026-11-26).
    procs: [{pid, ppid, name, exe, cmd}] of every process. Ours: llama-server.exe under ROOT, started by this script (`--port P`, P in 20000-39999, no --host: the judge's
    servers listen on 8190/8191 with --host). Stale: its parent is gone or is not a w10cell.py, so no cell owns it. Never by image name: the judge and other servers stay."""
    import re
    by = {p["pid"]: p for p in procs}
    rt = root.rstrip("\\").lower() + "\\"
    out = []
    for p in procs:
        exe, cmd = (p.get("exe") or "").lower(), p.get("cmd") or ""
        mp = re.search(r"--port\s+(\d+)", cmd)
        if (p.get("name") or "").lower() != "llama-server.exe" or not exe.startswith(rt) or not mp or not 20000 <= int(mp.group(1)) < 40000 or "--host" in cmd: continue
        par, seen = by.get(p.get("ppid")), set()   # up the ancestors: a server the engine restarted (out of memory at start) is the child of the first server, not of w10cell.py
        while par is not None and "w10cell.py" not in (par.get("cmd") or "") and par["pid"] not in seen:
            seen.add(par["pid"]); par = by.get(par.get("ppid"))
        if par is None or "w10cell.py" not in (par.get("cmd") or ""): out.append(p["pid"])
    return out

def stale_watchers(procs):
    """The pids of stats.log watchers whose cell is over: run.py follows a cell's stats.log over ssh, and ending that ssh never ended the remote side
    (322 PowerShell `Get-Content -Wait` watchers since 2026-11-25 held 24 GB of commit, every cell then failed with "bad allocation", 2026-11-30).
    A watcher: a command line naming RUN\\stats.log (the old PowerShell loop) or `w10cell.py --tail RUN`. Over: no w10cell.py cell of that RUN is alive."""
    import re
    out = []
    for p in procs:
        cmd = p.get("cmd") or ""
        m = re.search(r"Test-Path '([^']+)\\stats\.log'", cmd) or re.search(r'w10cell\.py"?\s+--tail\s+"?([^"\s]+)', cmd)
        if not m: continue
        run = m.group(1).lower()
        if not any(q is not p and "w10cell.py" in (q.get("cmd") or "") and "--tail" not in (q.get("cmd") or "") and run in (q.get("cmd") or "").lower() for q in procs):
            out.append(p["pid"])
    return out

def procs_now():
    """every process (pid, ppid, name, exe, cmd), from CIM"""
    r = subprocess.run(["powershell", "-NoProfile", "-c", "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,ExecutablePath,CommandLine | ConvertTo-Json -Compress"],
                       capture_output=True, text=True, timeout=120)
    try: js = json.loads(r.stdout or "[]")
    except ValueError: return []
    return [{"pid": j.get("ProcessId"), "ppid": j.get("ParentProcessId"), "name": j.get("Name"), "exe": j.get("ExecutablePath"), "cmd": j.get("CommandLine")} for j in (js if isinstance(js, list) else [js])]

def tasklist_procs(text, skip=()):
    """`tasklist /fo csv /nh` text: [(name, rss bytes, None)] (no CPU share: that needs a slower query), pids in skip left out"""
    import csv, io
    out = []
    for r in csv.reader(io.StringIO(text)):
        if len(r) < 5 or not r[1].isdigit() or int(r[1]) in skip: continue
        kb = "".join(c for c in r[4] if c.isdigit())
        if kb: out.append((r[0], int(kb) * 1024, None))
    return out

def start_state():
    """the machine now, before the server starts: {ram: available MiB, cpu: busy % of all cores over 0.5 s, nvsmi: nvidia-smi csv text, procs: the 3 biggest others}.
    run.py turns it into the row's START_COLS (start_cols_json). Any failure leaves that part empty, it never stops the cell."""
    import ctypes
    st = {}
    try:
        class MS(ctypes.Structure): _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tot", "avail", "ptot", "pavail", "vtot", "vavail", "xavail")]
        ms = MS(); ms.len = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)): st["ram"] = ms.avail // 2**20
    except Exception: pass
    def times():
        i, k, u = (ctypes.c_ulonglong() for _ in range(3))
        return (i.value, k.value + u.value) if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u)) else None   # kernel time includes idle
    try: c0 = times()
    except Exception: c0 = None
    t0 = time.time()
    try: st["nvsmi"] = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except Exception: pass
    try: st["procs"] = sorted(tasklist_procs(subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, timeout=10).stdout, (os.getpid(), os.getppid())), key=lambda p: -p[1])[:3]
    except Exception: pass
    time.sleep(max(0.0, 0.5 - (time.time() - t0)))
    try:
        c1 = times()
        if c0 and c1 and c1[1] > c0[1]: st["cpu"] = round(100 * (1 - (c1[0] - c0[0]) / (c1[1] - c0[1])), 1)
    except Exception: pass
    return st

def save_start_state(run):
    try: json.dump(start_state(), open(os.path.join(run, "start.json"), "w"))
    except Exception: pass

if sys.argv[1:2] == ["--tail"]:   # run.py's progress feed: stats.log lines as they come, until the cell is over (its `done` file, or no cell of RUN alive)
    run = sys.argv[2]; sl = os.path.join(run, "stats.log"); pos = None; t_chk = 0.0
    while True:
        if os.path.exists(sl):
            with open(sl, "rb") as f:
                if pos is None: f.seek(0, 2); pos = f.tell()   # like -Tail 0: only lines written from now on
                f.seek(pos); data = f.read(); pos += len(data)
            if data: sys.stdout.write(data.decode("utf-8", "replace")); sys.stdout.flush()
        if os.path.exists(os.path.join(run, "done")): break
        if time.time() - t_chk > 30:
            t_chk = time.time()
            if not any("w10cell.py" in (q.get("cmd") or "") and "--tail" not in (q.get("cmd") or "") and run.lower() in (q.get("cmd") or "").lower() for q in procs_now()): break
        time.sleep(1)
    sys.exit(0)
if sys.argv[1:2] == ["--orphans"]:   # run.py stop -hw w10: the watchers of cells that are over, ended with their process trees, each named
    for pid in stale_watchers(procs_now()):
        r = subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, text=True)
        print(f"watcher {pid}: {(r.stdout or r.stderr).strip()[:120]}")
    sys.exit(0)
if sys.argv[1:2] == ["--start-state"]:   # run.py's CLI path asks for the machine's state before a llama-cli run
    print(json.dumps(start_state())); sys.exit(0)

run, n, path, engine, model, *sargs = sys.argv[1:]
n = int(n)
STRATA = r"N:\Strata\control\bin\strata.cmd"
log = lambda s: open(os.path.join(run, "run.log"), "a").write(s + "\n")
def alive(p): return p.poll() is None
def cause():   # the server log's last error lines: why it died, shown at once in the PC1 list (run.log is printed there)
    try: ls_ = open(os.path.join(run, "server.log"), errors="replace").read().splitlines()
    except OSError: return
    for l_ in [l_ for l_ in ls_ if " E " in l_ or "error" in l_.lower() or "failed" in l_.lower() or "assert" in l_.lower()][-4:]: log("cause: " + l_.strip()[:220])
def get(u, t=5):
    try: return urllib.request.urlopen(u, timeout=t).status == 200
    except Exception: return False

JOBS = []
def no_pagefile_job(proc):
    """--env W10_NO_PAGEFILE=1: the server gets the commit it would have on this machine without a page file, as a job's process memory limit: RAM total less
    what everything else has committed now. The machine's page file setting is not touched (user 2026-12-06: no page file must not cost speed; the engine reads
    the limit as Windows' commit left, llama-hostroom-fork.h). VRAM counts against it as against the system's commit (private bytes hold it)."""
    import ctypes, ctypes.wintypes as w
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", w.DWORD), ("dwMemoryLoad", w.DWORD)] + [(n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD), ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]
    class EXT(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", ctypes.c_ulonglong * 6), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = w.HANDLE; k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k32.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    ms = MS(); ms.dwLength = ctypes.sizeof(ms); k32.GlobalMemoryStatusEx(ctypes.byref(ms))
    others = ms.ullTotalPageFile - ms.ullAvailPageFile   # committed now by everything else (this server has committed next to nothing yet)
    lim = ms.ullTotalPhys - min(others, ms.ullTotalPhys)
    e = EXT(); e.Basic.LimitFlags = 0x100; e.ProcessMemoryLimit = lim   # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    j = k32.CreateJobObjectW(None, None)
    ok = bool(j) and k32.SetInformationJobObject(j, 9, ctypes.byref(e), ctypes.sizeof(e)) and k32.AssignProcessToJobObject(j, int(proc._handle))
    JOBS.append(j)
    log(f"no-page-file limit: {'set' if ok else 'FAILED (error %d)' % ctypes.get_last_error()}: the server may commit {lim / 2**30:.1f} GiB = RAM {ms.ullTotalPhys / 2**30:.1f} - committed by others {others / 2**30:.1f} GiB "
        f"(the system's limit now {ms.ullTotalPageFile / 2**30:.1f} GiB)")

port = random.randrange(20000, 40000)
while get(f"http://127.0.0.1:{port}/health", 1): port = random.randrange(20000, 40000)
log(f"start {time.time():.2f}")
sl = open(os.path.join(run, "server.log"), "w")
# --env W10_NSYS=DELAY:SECONDS: the server runs under Nsight Systems (`nsys launch`, CUDA calls and kernels traced) and a window of SECONDS is collected from DELAY s after
# request 1's first answer token into the run's nsys.nsys-rep (decode only: a traced 14k prompt is a huge report). Such a row's speeds are not comparable: each traced call costs time
nsys_w = [float(x) for x in (os.environ.get("W10_NSYS") or "").split(":") if x]
nsys_exe = (sorted(__import__("glob").glob(r"C:\Program Files\NVIDIA Corporation\Nsight Systems*\target-windows-x64\nsys.exe")) or [None])[-1] if len(nsys_w) == 2 else None
nsys_pre = [nsys_exe, "launch", "--trace=cuda", "--session-new=w10cell"] if nsys_exe else []
if nsys_w: log(f"nsys {nsys_exe} window {nsys_w}")
if engine == "strata":
    plain = "--plain" in sargs
    sargs = [a for a in sargs if a != "--plain"]
    # Strata 0.2.28 takes a model path of a family it knows only with the family and the size named ("this is not a model size Strata knows", 12-06 Qwen4)
    fam = next((f for pre, f in (("Qwen4-35B-A3B", "qwen4-35b-a3b"),) if os.path.basename(model).startswith(pre)), None)
    size = re.search(r"-((?:UD-)?I?Q\d\w*?)(?:-\d{5}-of-\d{5})?\.gguf$", os.path.basename(model))
    if fam and size: sargs = ["--family", fam, "--model", size.group(1)] + sargs
    cmd = [STRATA, "launch", "--yes", "--no-tui", "--model-path", model, "--gpu", "0", "--context", "32k", "--parallel", "1", "--vision", "off", "--tune", "skip", "--access", "local",
           "--port", str(port), "--no-api-key", "--data-dir", r"N:\strata-models"] + (["--kv", "fp16", "--drafting", "off", "--mtp", "off"] if plain else []) + sargs
    subprocess.run([STRATA, "launch", "--stop"], capture_output=True)   # a server a killed run left behind
    save_start_state(run)
    srv = subprocess.Popen(nsys_pre + cmd, stdout=sl, stderr=subprocess.STDOUT)   # `launch` starts the engine and returns once it serves
    stop = lambda: subprocess.run([STRATA, "launch", "--stop"], capture_output=True)
else:
    root = os.path.dirname(os.path.dirname(engine))   # N:\\dev\\fork\\build: the builds' directory, every cell's server runs from a build under it
    for pid in stale_servers(procs_now(), root):   # a server a stopped cell left: it holds pinned and committed memory the new one needs
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True); log(f"stale server {pid} of an earlier cell stopped")
    save_start_state(run)   # after the stale servers are gone: what this cell's server finds
    srv = subprocess.Popen(nsys_pre + [engine, "-m", model, "--port", str(port)] + sargs, stdout=sl, stderr=subprocess.STDOUT, cwd=os.path.dirname(engine))
    if os.environ.get("W10_NO_PAGEFILE") == "1": no_pagefile_job(srv)
    open(os.path.join(run, "pid"), "w").write(f"{srv.pid} {port}\n")   # run.py stops this server by its pid when the cell is stopped (cmd_remote)
    stop = lambda: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output=True)
try:
    ok = False
    for _ in range(3600):
        if get(f"http://127.0.0.1:{port}/health"): ok = True; break
        if not alive(srv) and (engine != "strata" or srv.returncode): break   # strata's `launch` returns 0 once the server is up; a failure is a code
        time.sleep(1)
    if not ok:
        log("SERVER_DIED"); cause()
    else:
        log(f"server ready {time.time():.2f}")
        DEC_T = {}   # DEC_T[r]: this clock when request r's first decoded token showed in the poll below (any engine; the nsys window starts from it)
        REQ_POS = [0]; FIRST_TOK = {}; REQ_R = [0]   # FIRST_TOK[r]: this clock when request r's first answer token showed (Strata --plain misreports its timings)
        def poll():   # the server's /slots progress, one line a second into stats.log (as run.sh on Linux): run.py on PC1 tails it for the `now:` line
            import re, threading
            with open(os.path.join(run, "stats.log"), "a") as f:
                while alive(srv) or engine == "strata":
                    try: b_ = urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=4).read().decode(errors="replace")
                    except Exception: b_ = ""
                    # a prompt call of several passes updates /slots only at its end: the server log's "N of M done" line (this request's part) is the live count
                    try: lg = open(os.path.join(run, "server.log"), "rb"); lg.seek(max(REQ_POS[0], os.path.getsize(lg.name) - 65536)); dn = re.findall(rb"(\d+) of \d+ done", lg.read()); lg.close()
                    except OSError: dn = []
                    ks = [x.replace(" ", "") for x in re.findall(r'"n_prompt_tokens[a-z_]*": ?\d+|"n_decoded": ?\d+', b_)]   # Strata writes "key": N
                    if engine == "strata":   # Strata's /status: phase, prompt_tokens, generated (its /slots has only the prompt size)
                        try: st_ = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=4).read())
                        except Exception: st_ = {}
                        if st_.get("busy") and st_.get("generated", 0) > 0: FIRST_TOK.setdefault(REQ_R[0], time.time())
                        if st_.get("busy"):
                            ks = [f'"n_prompt_tokens":{st_.get("prompt_tokens", 0)}', f'"n_decoded":{st_.get("generated", 0)}'] + ([f'"n_prompt_tokens_done":{st_.get("prompt_tokens", 0)}'] if st_.get("phase") == "answering" else [])
                    if any(k.startswith('"n_decoded":') and int(k.split(":")[1]) > 0 for k in ks): DEC_T.setdefault(REQ_R[0], time.time())
                    f.write(f"{time.time():.3f} " + " ".join(ks) + (f' "n_prompt_tokens_done":{int(dn[-1])}' if dn and engine != "strata" else "") + "\n"); f.flush()
                    time.sleep(1)
        import threading; threading.Thread(target=poll, daemon=True).start()
        def nsys_window():   # W10_NSYS: one window of request 1's decode
            while 1 not in DEC_T: time.sleep(0.2)
            time.sleep(nsys_w[0])
            r0_ = subprocess.run([nsys_exe, "start", "--session=w10cell", "-o", os.path.join(run, "nsys"), "--force-overwrite=true"], capture_output=True, text=True)
            time.sleep(nsys_w[1])
            r1_ = subprocess.run([nsys_exe, "stop", "--session=w10cell"], capture_output=True, text=True)
            log(f"nsys start {r0_.returncode} {(r0_.stdout + r0_.stderr).strip()[-300:]!r} stop {r1_.returncode} {(r1_.stdout + r1_.stderr).strip()[-300:]!r}")
        if nsys_exe: threading.Thread(target=nsys_window, daemon=True).start()
        for r in range(1, n + 1):
            REQ_POS[0] = os.path.getsize(os.path.join(run, "server.log")); REQ_R[0] = r
            body_ = open(os.path.join(run, "req.json"), "rb").read()
            if b'"_tokens_for"' in body_:   # the answer's budget from this model's tokenizer (Strata has no /tokenize: the budget stays as sent)
                j_ = json.loads(body_)
                tk_ = None if engine == "strata" else (lambda t_: json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/tokenize",
                        data=json.dumps({"content": t_}).encode(), headers={"Content-Type": "application/json"}), timeout=60).read())["tokens"])
                try:
                    nc_ = slot_ctx(json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=30).read())) if tk_ else None
                    nb_ = token_budget(j_, tk_, nc_)
                except Exception as e_: j_.pop("_tokens_for", None); nb_ = None; log(f"answer budget: no tokenizer ({e_}): max_tokens stays {j_.get('max_tokens')}")
                if nb_: log(f"answer budget: {nb_} tokens from the model's tokenizer (max_tokens {j_.get('max_tokens')})")
                body_ = json.dumps(j_).encode()
            if engine == "strata" and r > 1:   # Strata keeps its prefix cache even with cache_prompt false (run 2 computed 5 of 13786 tokens): a run tag at the START makes it compute the whole prompt, as our run 2 does
                j_ = json.loads(body_); m_ = (j_.get("messages") or [{}])[0]
                if isinstance(m_.get("content"), str): m_["content"] = f"(run {r})\n" + m_["content"]
                elif isinstance(m_.get("content"), list) and m_["content"] and "text" in m_["content"][0]: m_["content"][0]["text"] = f"(run {r})\n" + m_["content"][0]["text"]
                body_ = json.dumps(j_).encode()
            if r == 1 and os.environ.get("PERF_GROW") and engine != "strata":   # run.py --grow --grow-rep K: the prompt in doubling turns (32, 64 ... tokens, ~4 characters each, cached
                # prefix) before run 1, each size K times; repeats differ only at the new chunk's start (run.py's bench --grow, chat content or prompt text)
                K_ = max(1, int(os.environ["PERF_GROW"])); g_ = json.loads(body_); g_["n_predict"] = 1; g_["max_tokens"] = 1; g_["cache_prompt"] = True
                m_ = (g_.get("messages") or [None])[-1]
                chat_ = bool(m_ and isinstance(m_.get("content"), str))
                src_ = m_["content"] if chat_ else g_.get("prompt") if isinstance(g_.get("prompt"), str) else None
                steps_, sz_, prev_ = [], 32, 0
                while src_ and sz_ * 4 < len(src_):
                    for j_ in range(K_):
                        t_ = src_[: sz_ * 4] if j_ == K_ - 1 else src_[:prev_] + f"/* {j_} */" + src_[prev_ + 7: sz_ * 4]
                        if chat_: m_["content"] = t_
                        else: g_["prompt"] = t_
                        try: tm_ = json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(g_).encode(), headers={"Content-Type": "application/json"}), timeout=7200).read()).get("timings") or {}
                        except Exception as e_: log(f"grow: turn failed ({e_})"); src_ = None; break
                        steps_.append((tm_.get("prompt_n"), round(tm_.get("prompt_ms") or 0.0, 1)))
                    prev_, sz_ = sz_ * 4, sz_ * 2
                log(f"grow: {len(steps_)} turns (new tokens, ms): {steps_}")
                REQ_POS[0] = os.path.getsize(os.path.join(run, "server.log"))
            cut_end_ = False
            cut_s = float(os.environ.get("PERF_CUT") or 0) if engine != "strata" else 0.0   # run.py --cut-max/--cut-at (user 2026-12-05: "cut runs on w10 too"): as run.py cut_request
            if cut_s:
                j_ = json.loads(body_); j_["n_predict"] = 1; j_["max_tokens"] = 1; j_["cache_prompt"] = False; body_ = json.dumps(j_).encode()
                tw_ = time.time()   # the call the last cut left still runs on the server: wait for an idle slot first
                while time.time() - tw_ < 600:
                    try:
                        if not any(y.get("is_processing") for y in json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=10).read())): break
                    except Exception: break
                    time.sleep(1)
                REQ_POS[0] = os.path.getsize(os.path.join(run, "server.log"))
            rq = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body_, headers={"Content-Type": "application/json"})
            res_ = {}
            def _req():
                try: res_["b"] = urllib.request.urlopen(rq, timeout=7200).read()
                except Exception as e: res_["b"] = json.dumps({"error": {"message": str(e)}}).encode()
            t0_ = time.time(); th_ = threading.Thread(target=_req, daemon=True); th_.start()
            if cut_s:   # the decision line and the engine's latest token time from the server log; disconnect (leave the thread) at the cap
                pat_ = os.environ.get("PERF_CUT_AT") or "DECISION layer_major:|layer-major decision:"; cmax_ = max(cut_s, float(os.environ.get("PERF_CUT_MAX") or 900))
                seen_ = False; t_dec_ = None; ms_ = None; cut_end_ = False
                while th_.is_alive() and alive(srv) and (time.time() - t0_ < cut_s or (time.time() - t0_ < cmax_ and not (seen_ and ms_))):
                    th_.join(0.5)
                    try:
                        with open(os.path.join(run, "server.log"), errors="replace") as f_: f_.seek(REQ_POS[0]); tx_ = f_.read()
                    except OSError: continue
                    if not seen_ and re.search(pat_, tx_): seen_ = True; t_dec_ = time.time() - t0_
                    for m_ in re.finditer(r"layer-major layer \d+/\d+ after [\d.]+ s: ([\d.]+) ms a token|prompt pass \d+/\d+: (\d+) tokens in ([\d.]+) s", tx_):
                        ms_ = float(m_.group(1)) if m_.group(1) else float(m_.group(3)) * 1000 / max(1, int(m_.group(2)))
                    mc_ = re.search(r"llama_cut_fork: prompt cut at ([\d.]+) s .*?, ([\d.]+) ms a token", tx_)
                    if mc_: ms_ = float(mc_.group(2)); t_dec_ = t_dec_ or float(mc_.group(1)); seen_ = True; cut_end_ = True; break   # the server cut itself and ends (--moe cut)
                    if seen_ and os.environ.get("PERF_CUT_AT"): break
                if (th_.is_alive() and alive(srv)) or cut_end_:   # cut: no answer, the prompt rate is the engine's last token time
                    rate_ = 1000.0 / ms_ if ms_ else 0.0
                    res_["b"] = json.dumps({"timings": {"prompt_n": 0, "prompt_per_second": rate_, "prompt_ms": 0.0, "predicted_n": 0, "predicted_per_second": 0.0, "predicted_ms": 0.0},
                                            "content": "", "choices": [{"message": {"content": ""}, "finish_reason": "box"}],
                                            "cut": f"decided at {t_dec_:.1f} s" if seen_ else f"pattern not seen in {time.time() - t0_:.0f} s", "cut_ms_token": ms_}).encode()
                    log(f"request {r} cut after {time.time() - t0_:.1f} s: decision {'seen' if seen_ else 'not seen'}, token time {ms_}")
            while th_.is_alive() and "b" not in res_:   # a server that dies mid-request is seen within a second, not at the 7200 s timeout
                th_.join(1)
                if th_.is_alive() and engine != "strata" and not alive(srv): res_["b"] = json.dumps({"error": {"message": f"server died during request {r}"}}).encode(); break
            body = res_["b"]
            if b'"error"' in body[:200]:
                log(f"request {r} failed: {body[:200].decode(errors='replace')}"); cause()
                if engine != "strata" and not alive(srv): log("SERVER_DIED"); break   # no more requests to a dead server
            t = (json.loads(body).get("timings") or {}) if body[:1] == b"{" else {}
            if t.get("predicted_n") and not t.get("predicted_ms"):   # Strata --plain (Inkling, 0.2.21): no decode time, and run 2's prompt time 0.94 s for 18648 tokens in a 160 s request. Both from this clock: start, first answer token (/status), end; marked
                j_ = json.loads(body); t1_ = time.time(); ft_ = FIRST_TOK.get(r)
                if ft_ and t0_ < ft_ < t1_:
                    t["engine_prompt_ms"] = t.get("prompt_ms"); t["prompt_ms"] = (ft_ - t0_) * 1000; t["prompt_per_second"] = round((t.get("prompt_n") or 0) / t["prompt_ms"] * 1000, 1)
                t["predicted_ms"] = max(1.0, (t1_ - t0_) * 1000 - (t.get("prompt_ms") or 0)); t["predicted_per_second"] = round(t["predicted_n"] / t["predicted_ms"] * 1000, 2)
                t["timed_by_client"] = 1; j_["timings"] = t; body = json.dumps(j_).encode()
            open(os.path.join(run, f"resp-{r}.json"), "wb").write(body)
            log(f"request {r} done {time.time():.2f}: \"prompt_per_second\":{t.get('prompt_per_second')} \"predicted_per_second\":{t.get('predicted_per_second')} \"cache_n\":{t.get('cache_n') or 0} \"prompt_n\":{t.get('prompt_n') or 0}")   # cache_n: Strata reuses its prefix even with cache_prompt false, run 2 then computes 5 tokens
            if cut_s and cut_end_: log("cut: the server ended itself, no further requests"); break
finally:
    stop()
    time.sleep(2)
    _busy()
    log("script done")
    open(os.path.join(run, "done"), "w").close()
