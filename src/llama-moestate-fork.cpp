#include "llama-liveopt-fork.h"
#include "llama-moestate-fork.h"
#include "llama-fork.h"   // fork API
#include "llama-moestate-route-fork.h"
#include "llama-estimate-fork.h"
#include "llama-tokdbg-fork.h"   // the token debugger's rules (pure)
#include "llama-passplan-fork.h" // ppx_phase: the attention type of a position
#include "llama-planmod-fork.h"  // the planner module's interface
#include "llama-var-fork.h"      // every variable by its name

#include "llama-impl.h"
#include "llama-model.h"
#include "../include/llama.h"

#include <algorithm>
#include <atomic>
#include <string>
#include <thread>
#include <vector>
#include <cctype>
#include <cerrno>
#include <chrono>
#ifdef __linux__
#include <dlfcn.h>
#include <sys/prctl.h>
#endif
#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <cmath>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <set>
#include <mutex>
#include <condition_variable>
#include <iomanip>

// the user's cache directory of the fork's files (created): <XDG_CACHE_HOME or ~/.cache>/llama.cpp, %LOCALAPPDATA%\llama.cpp on Windows; "" when there is none
std::string moe_user_dir() {
#ifdef _WIN32
    const char * base = getenv("LOCALAPPDATA");
    const std::string dir = base ? std::string(base) + "\\llama.cpp" : "";
#else
    const char * xdg  = getenv("XDG_CACHE_HOME");
    const char * home = getenv("HOME");
    const std::string dir = xdg ? std::string(xdg) + "/llama.cpp" : home ? std::string(home) + "/.cache/llama.cpp" : "";
#endif
    if (dir.empty()) {
        return "";
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir;
}

namespace {

using section_t = std::map<std::string, std::string>;
using file_t    = std::map<std::string, section_t>;

std::mutex g_mtx;
bool g_suppress = false; // the state of this run is marked for deletion: no writes until the process ends
std::string g_model_section;
std::string g_geom;          // arch.experts.experts_used of the loaded model: what its hot map is comparable on
std::string g_geom_section;  // the section this run writes the geom tag into

std::string state_path() {
    const char * e = moe_opt("state");
    if (!e) { e = getenv("LLAMA_MOE_STATE"); }   // the documented environment form (llama.h, fork/run.py's clean-state runs); --moe state= wins
    if (e) {
        return strcmp(e, "0") == 0 ? "" : e;
    }
    const std::string dir = moe_user_dir();
    return dir.empty() ? "" : dir + "/moe-state.ini";
}

// the heat file (--moe heat=FILE, LLAMA_MOE_HEAT): the hot.<layer> keys of every model, shared by machines; unset = the state file holds them as before, "0" = no heat
std::string heat_path() {
    const char * e = moe_opt("heat");
    if (!e) { e = getenv("LLAMA_MOE_HEAT"); }
    if (!e || !*e) { return state_path(); }
    return strcmp(e, "0") == 0 ? "" : e;
}

std::string trim(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char) s[a])) { a++; }
    while (b > a && isspace((unsigned char) s[b - 1])) { b--; }
    return s.substr(a, b - a);
}

file_t load(const std::string & path) {
    file_t f;
    std::ifstream in(path);
    std::string line, cur;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#' || line[0] == ';') {
            continue;
        }
        if (line[0] == '[' && line.back() == ']') {
            cur = line.substr(1, line.size() - 2);
            f[cur];
            continue;
        }
        const size_t eq = line.find('=');
        if (eq != std::string::npos && !cur.empty()) {
            f[cur][trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
        }
    }
    return f;
}

bool save(const std::string & path, const file_t & f) {
    const std::string tmp = path + ".tmp." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());   // per writer: two processes share the default file
    bool good = false;
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) {
            return false;
        }
        out << "# llama.cpp MoE state: what the engine learned per model (hot experts, tuner decisions, placement). Safe to delete.\n";
        for (const auto & s : f) {
            if (s.second.empty()) {
                continue;
            }
            out << "\n[" << s.first << "]\n";
            for (const auto & kv : s.second) {
                out << kv.first << " = " << kv.second << "\n";
            }
        }
        out.flush();
        good = out.good();   // a short write (full disk) must not replace the whole file
    }
    std::error_code ec;
    if (good) { std::filesystem::rename(tmp, path, ec); }
    if (!good || ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

// Held across load -> change -> save, which two processes sharing the default file otherwise interleave: the rename keeps the file whole, but one writer's new values vanish (measured again
// at its next start, so a lock that cannot be taken, a read-only or odd file system, just goes on without). The kernel drops it when a process dies; a <state file>.lock stays next to the file.
struct state_file_lock {
#ifdef _WIN32
    HANDLE h;
    explicit state_file_lock(const std::string & path) : h(CreateFileW(std::filesystem::u8path(path + ".lock").c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_ALWAYS, 0, nullptr)) {
        if (h != INVALID_HANDLE_VALUE) { OVERLAPPED ov; memset(&ov, 0, sizeof ov); LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov); }
    }
    ~state_file_lock() { if (h != INVALID_HANDLE_VALUE) { CloseHandle(h); } }
#else
    int fd;
    explicit state_file_lock(const std::string & path) : fd(open((path + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644)) {
        if (fd >= 0) { while (flock(fd, LOCK_EX) != 0 && errno == EINTR) {} }
    }
    ~state_file_lock() { if (fd >= 0) { close(fd); } }
#endif
    state_file_lock(const state_file_lock &) = delete;
    state_file_lock & operator=(const state_file_lock &) = delete;
};

} // namespace

// the kernel-memory probe processes (started at placement = cache, below): 0 never started, 1 running, 2 done. They load every kernel on each card, and
// the fat all-arch library kept CUDA0 at 99% for seconds, so a compute probe timed beside them read CUDA0 at 0.91 of 8.4 TFLOP/s and the dense split
// turned off (12k prompt 170 vs 226 t/s GLM 3.5, 248 vs 330 MiMo, 2026-12-19): the GPU compute probe waits for them (llama_moe_kernel_probe_wait_fork)
static std::atomic<int> g_kprobe_fork{0};
void llama_moe_kernel_probe_wait_fork() {
    while (g_kprobe_fork.load() == 1) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
}


static std::string g_place_prefix;

void moe_state_set_place(const std::string & prefix) {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_place_prefix = prefix;
    // --moe simlink=16,4 (GGML_CUDA_SIMLINK): a simulated link is another machine, what it learns stays under its own keys (2026-11-13: the x4 rows' stored VRAM need
    // gave the equal-link rows after them a 618 MiB margin against 484, their pools shrank and the mix ran 128-token passes)
    if (const char * sl = getenv("GGML_CUDA_SIMLINK"); sl && *sl) {
        std::string s = sl;
        for (char & c : s) { if (c == ',') { c = '-'; } }
        g_place_prefix += (g_place_prefix.empty() ? "sl" : ".sl") + s;
    }
}

const std::string & moe_state_place() {
    return g_place_prefix;
}

void moe_state_set_model(const std::string & section) {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_model_section = section;
}

std::string moe_state_section(const llama_model & model) {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_geom = std::string(llm_arch_name(model.arch)) + "." + std::to_string(model.hparams.n_expert) + "." + std::to_string(model.hparams.n_expert_used());
    if (!g_model_section.empty()) {
        return g_geom_section = g_model_section;
    }
    std::string name = model.name;
    for (char & c : name) {
        if (c == '[' || c == ']' || c == '\n' || c == '\r') { c = '_'; }
    }
    return g_geom_section = name + " " + std::to_string(model.size());
}

std::string moe_state_file() {
    return state_path();
}

bool moe_state_enabled() {
    std::lock_guard<std::mutex> lk(g_mtx);
    return !state_path().empty();
}

// the speeds this process measured and stored (section, key); under g_mtx
static std::set<std::pair<std::string, std::string>> g_speeds_here;
// a stored speed of an earlier start is not read (moe_state_is_speed_key). --moe state-speeds=1: it is, as before
static bool stored_speed_off(const std::string & section, const std::string & key) {
    static const bool old = [] { const char * e = llama_moe_get_opt("state-speeds"); return e && atoi(e) != 0; }();
    return !old && moe_state_is_speed_key(key) && !g_speeds_here.count({ section, key });
}

bool moe_state_get(const std::string & section, const std::string & key, std::string & value) {
    std::lock_guard<std::mutex> lk(g_mtx);
    if (stored_speed_off(section, key)) { return false; }
    const std::string path = moe_state_is_heat_key(key) ? heat_path() : state_path();
    if (path.empty() || section.empty()) {
        return false;
    }
    const file_t f = load(path);
    const auto s = f.find(section);
    if (s == f.end()) {
        return false;
    }
    const auto k = s->second.find(key);
    if (k == s->second.end()) {
        return false;
    }
    value = k->second;
    return true;
}

static bool section_kv_at(const std::string & path, const std::string & section, std::vector<std::pair<std::string, std::string>> & kv, bool any_size) {
    kv.clear();
    if (path.empty() || section.empty()) {
        return false;
    }
    const file_t f = load(path);
    auto s = f.find(section);
    if (s == f.end() && any_size) {   // same file name (any case), other byte size (re-upload, other build of the file): the section with the most keys
        auto lower_name = [](std::string n) {
            n.resize(std::min(n.size(), n.find_last_of(' ')));
            for (char & c : n) { c = (char) tolower((unsigned char) c); }
            return n;
        };
        const std::string name = lower_name(section);
        for (auto it = f.begin(); it != f.end(); ++it) {
            if (lower_name(it->first) == name && (s == f.end() || it->second.size() > s->second.size())) { s = it; }
        }
    }
    if (s == f.end() && any_size && !g_geom.empty()) {   // same family and shape (hot maps of other quants and builds are alike): the section with the most keys
        for (auto it = f.begin(); it != f.end(); ++it) {
            const auto g = it->second.find("geom");
            if (g != it->second.end() && g->second == g_geom && (s == f.end() || it->second.size() > s->second.size())) { s = it; }
        }
    }
    if (s == f.end()) {
        return false;
    }
    kv.assign(s->second.begin(), s->second.end());
    return true;
}


bool moe_state_section_kv(const std::string & section, std::vector<std::pair<std::string, std::string>> & kv, bool any_size) {
    std::lock_guard<std::mutex> lk(g_mtx);
    const std::string sp = state_path();
    const std::string hp = heat_path();
    bool ok = section_kv_at(sp, section, kv, any_size);
    if (!hp.empty() && hp != sp) {   // the heat lives in a file of its own: its hot.* keys replace those of the hardware file
        moe_state_kv h;
        if (section_kv_at(hp, section, h, any_size)) {
            kv = moe_state_merge(ok ? kv : moe_state_kv(), h);
            ok = true;
        }
    }
    kv.erase(std::remove_if(kv.begin(), kv.end(), [&](const std::pair<std::string, std::string> & p) { return stored_speed_off(section, p.first); }), kv.end());
    return ok;
}

static bool set_at(const std::string & path, const std::string & section, const std::vector<std::pair<std::string, std::string>> & kv) {
    const state_file_lock file_lock(path);
    file_t f = load(path);
    for (const auto & p : kv) {
        f[section][p.first] = p.second;
    }
    if (section == g_geom_section && !g_geom.empty()) { f[section]["geom"] = g_geom; }
    return save(path, f);
}

bool moe_state_set(const std::string & section, const std::vector<std::pair<std::string, std::string>> & kv) {
    std::lock_guard<std::mutex> lk(g_mtx);
    const std::string sp = state_path();
    const std::string hp = heat_path();
    if (sp.empty() || section.empty() || g_suppress) {
        return false;
    }
    for (const auto & p : kv) { if (moe_state_is_speed_key(p.first)) { g_speeds_here.insert({ section, p.first }); } }
    if (hp.empty() || hp == sp) {
        return set_at(sp, section, kv);
    }
    moe_state_kv heat, rest;
    moe_state_split(kv, heat, rest);
    const bool a = set_at(sp, section, rest);
    return (heat.empty() || set_at(hp, section, heat)) && a;
}

bool moe_state_erase(const std::string & section, const std::string & prefix) {
    std::lock_guard<std::mutex> lk(g_mtx);
    const std::string path = moe_state_is_heat_key(prefix) ? heat_path() : state_path();
    if (path.empty() || section.empty()) {
        return false;
    }
    const state_file_lock file_lock(path);
    file_t f = load(path);
    auto s = f.find(section);
    if (s == f.end()) {
        return true;
    }
    for (auto it = s->second.begin(); it != s->second.end();) {
        it = it->first.compare(0, prefix.size(), prefix) == 0 ? s->second.erase(it) : std::next(it);
    }
    return save(path, f);
}

// C API for the tools (common): the same store
extern "C" {
bool llama_state_get(const char * section, const char * key, char * value, size_t n) {
    std::string v;
    if (!moe_state_get(section, key, v) || v.size() + 1 > n) {
        return false;
    }
    memcpy(value, v.c_str(), v.size() + 1);
    return true;
}
bool llama_state_set(const char * section, const char * key, const char * value) {
    return moe_state_set(section, { { key, value } });
}
void llama_state_set_place(const char * prefix) {
    moe_state_set_place(prefix ? prefix : "");
}

bool llama_state_erase(const char * section, const char * key_prefix) {
    return moe_state_erase(section, key_prefix);
}
void llama_state_suppress_writes(bool suppress) {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_suppress = suppress;
}
void llama_state_set_model(const char * section) {
    moe_state_set_model(section ? section : "");
}
}

// research: embedding-keyed hot expert snapshots (see llama-moestate-fork.h)
static std::string g_embsnap_hex;

bool moe_log_has(const char * letters) {   // --moe log=LETTERS (LLAMA_MOE_LOG)
    const char * e = moe_opt("log");
    return e && strpbrk(e, letters);
}

static bool log_has(const char * letters) { return moe_log_has(letters) && moe_state_enabled(); }

bool moe_embsnap_enabled() {
    return log_has("e");
}

void moe_embsnap_set(const float * emb, int n) {
    // the whole embedding, 1 byte per float (absmax scaled, 2 hex characters each)
    if (n <= 0) { return; }
    float mx = 1e-20f;
    for (int i = 0; i < n; ++i) { mx = std::max(mx, std::fabs(emb[i])); }
    std::string hex;
    hex.reserve((size_t) n*2);
    char t[4];
    for (int i = 0; i < n; ++i) {
        snprintf(t, sizeof t, "%02x", (unsigned) (uint8_t) (int8_t) std::lround(emb[i]/mx*127.0f));
        hex += t;
    }
    std::lock_guard<std::mutex> lk(g_mtx);
    g_embsnap_hex = hex;
}

void moe_embsnap_write(const std::vector<std::pair<std::string, std::string>> & hot) {
    std::string hex, model;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        hex = g_embsnap_hex;
        model = g_geom_section;
    }
    if (hex.empty() || hot.empty()) { return; }
    const std::filesystem::path file = moe_log_file("embhot.csv");
    std::error_code ec;
    const bool fresh = !std::filesystem::exists(file, ec) || std::filesystem::file_size(file, ec) == 0;
    // one line per run, built whole and appended with one write: model,embhex,hots. hots = layer:count count ...;layer:... (no commas in any field)
    std::string line = fresh ? "model,embhex,hots\n" : "";
    std::string hots;
    for (const auto & p : hot) {
        hots += (hots.empty() ? "" : ";") + p.first.substr(p.first.find('.') + 1) + ":" + p.second;
    }
    for (char & c : model) { if (c == ',' || c == '\n') { c = '_'; } }
    line += model + "," + hex + "," + hots + "\n";
    std::ofstream f(file, std::ios::app | std::ios::binary);
    f.write(line.data(), (std::streamsize) line.size());
}

// research: state snapshot of one model (see llama-moestate-fork.h)
bool moe_snap_enabled() {
    return log_has("si");
}

void moe_snap_save(const std::string & section) {
    std::vector<std::pair<std::string, std::string>> kv;
    if (!moe_snap_enabled() || !moe_state_section_kv(section, kv) || kv.empty()) { return; }
    const std::filesystem::path dir = moe_log_file("state-snapshots");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    char ts[32];
    const time_t now = time(nullptr);
    strftime(ts, sizeof ts, "%Y-%m-%d_%H%M%S", localtime(&now));
    std::string name = section.substr(0, section.find_last_of(' '));
    for (char & c : name) { if (!isalnum((unsigned char) c) && c != '.' && c != '-' && c != '_') { c = '_'; } }
    std::ofstream f(dir / (std::string(ts) + "-" + name + ".ini"));
    f << "[" << section << "]\n";
    for (const auto & p : kv) { f << p.first << " = " << p.second << "\n"; }
}

int moe_log_num(char letter, int dflt) {
    const char * e = moe_opt("log");
    const char * p = e ? strchr(e, letter) : nullptr;
    return p && isdigit((unsigned char) p[1]) ? atoi(p + 1) : dflt;
}

#ifdef _WIN32
#define setenv(n, v, o) _putenv_s((n), (v))   // MSVC has no setenv
#endif

// --moe settings
static std::map<std::string, std::string> g_moe_opts;   // node based: the returned pointers stay valid
static std::mutex g_opt_mtx;                             // its own lock: the state file code reads options while it holds g_mtx
// the token debugger (below): while it is on every option read is counted by name, so a stop can say whether the code looked at an option since it was
// changed (0 reads: its value was taken once at start, a change while the server runs cannot have had an effect)
static std::atomic<bool> g_tdb_on{false};
static std::map<std::string, uint64_t> g_opt_reads;   // under g_opt_mtx

void llama_moe_set_opt(const char * key, const char * value) {
    std::lock_guard<std::mutex> lk(g_opt_mtx);
    g_moe_opts[key] = value ? value : "";
    // pp-only=1 (measurements): nothing of the generation part happens, so a run times the prompt pass alone. The refill of the blocks a prompt borrowed
    // (reheat) is background upload that would run into the next request's pass, and the dynhot store reads the answer; both are switched off unless set by hand.
    // A request still samples its first token from the prompt pass; ask for n_predict 1 and read timings.prompt_ms.
    if (value && strcmp(key, "pp-only") == 0 && atoi(value) != 0) {
        if (!g_moe_opts.count("reheat")) { g_moe_opts["reheat"] = "0"; }
        if (!g_moe_opts.count("dynhot")) { g_moe_opts["dynhot"] = "off"; }
    }
    // sim-moe-repeat=N / sim-dense-repeat=N: run prompt-sized expert / dense matmuls (and attention) N times in the CUDA backend, to give a small model the compute-to-upload
    // ratio of a big one in scheduler tests (OLMoE standing in for GLM). The backend reads GGML_CUDA_MMID_REPEAT / GGML_CUDA_DENSE_REPEAT at its first prompt graph.
    // merge-graph=0: the halved matrices' merges between the two cards run as calls of their own, not inside the recorded token (ggml-cuda.cu ggml_backend_cuda_comm_graphs_fork)
    if (value && strcmp(key, "merge-graph") == 0)      { setenv("GGML_CUDA_MERGE_GRAPH", value, 1); }
    // matvec-groups=0: Q, K, V and gate of a layer run in a launch each; 1: all in one (upstream #34307); 2: Q, K, V in one, the gate in its own beside them (ggml-cuda fusion.cu)
    if (value && strcmp(key, "matvec-groups") == 0)    { setenv("GGML_CUDA_MMVQ_GROUPS", value, 1); }
    // conv-tiles: a recurrent layer's short convolution in a prompt pass. 0: join, convolution, SiLU and state store in a launch each; 1: in one where one card runs the pass (upstream
    // #34386); 2: also where the pass is cut over several cards, and the next card takes its window from this card's projection, not from the join (llama_ds_conv_tail_fork)
    if (value && strcmp(key, "conv-tiles") == 0)       { setenv("GGML_CUDA_CONV_TILES", value, 1); }
    // matvec-rows=2: one-token matrices of 4 bits and more also take four rows a block, 1: only those under 4 bits, 0: none (ggml-cuda mmvq-impl-fork.cuh)
    if (value && strcmp(key, "matvec-rows") == 0)      { setenv("GGML_CUDA_MMVQ_AMPERE", value, 1); }
    // glu-inplace: memory of a feed-forward block's gate, up and GLU. 0: three tensors (experts: one); 1: the GLU writes over its gate (upstream #34944); 2: one, where the fused kernel runs
    if (value && strcmp(key, "glu-inplace") == 0)      { setenv("GGML_GLU_INPLACE", value, 1); }
    // mix-passes=0: Inkling 2's depth mix runs in our two kernels in the answer only, a prompt pass keeps the copies and batched matmuls (ggml-cuda mix-fork.cu)
    if (value && strcmp(key, "mix-passes") == 0)       { setenv("GGML_CUDA_MIX_PASSES", value, 1); }
    if (value && strcmp(key, "sim-moe-repeat") == 0)   { setenv("GGML_CUDA_MMID_REPEAT", value, 1); }
    if (value && strcmp(key, "sim-dense-repeat") == 0) { setenv("GGML_CUDA_DENSE_REPEAT", value, 1); }
    // pass-stats=1 (off by default; debugging and measurement runs): every split pass's time per card by cause and its link bytes, measured with extra stream
    // stamps and counters in the scheduler (GGML_SCHED_PASS_STATS, read at the first prompt graph); run.py turns it on unless -ns
    // predicted staging of prompt passes: q1 = a token's picks, q2 = up to pp-k x those picks as far as the link allows; pp-depth: layers ahead (1 = the next layer)
    if (value && strcmp(key, "pp-k") == 0 && strcmp(value, "0") != 0) { setenv("GGML_PRED_K", "1", 1); setenv("GGML_PRED_KM", "1", 1); setenv("GGML_PRED_KM2", strcmp(value, "auto") == 0 ? "4096" : value, 1); }   // auto: every rank, the time left decides how far q2 goes, per layer and per pass
    if (value && strcmp(key, "pp-depth") == 0)         { setenv("GGML_PRED_DEPTH", value, 1); }
    if (value && strcmp(key, "pass-stats") == 0)       { setenv("GGML_SCHED_PASS_STATS", value, 1); }
    // pass-trace=N (debugging, with pass-stats=1): the split-by-split timeline of the first N big passes (GGML_SCHED_PASS_TRACE): are the cards side by side or in turn
    if (value && strcmp(key, "pass-trace") == 0)       { setenv("GGML_SCHED_PASS_TRACE", value, 1); }
    if (value && strcmp(key, "xsplit-dense") == 0)     { setenv("GGML_SCHED_XSPLIT_DENSE", value, 1); }   // research: a node reading another card's result starts a new split in dense splits too
    if (value && strcmp(key, "pass-trace-ops") == 0)   { setenv("GGML_SCHED_PASS_TRACE_OPS", value, 1); }   // with pass-trace: every split's ops under its line
}

// the planner module (llama-planmod-fork.h; the code is further down, llama_planmod_step_fork): the option values it set in its last step. Under g_opt_mtx
static std::map<std::string, double> g_mod_vars;         // what the engine watches (llama_planmod_var_fork)
static std::string g_mod_phase = "unknown";              // the attention type at the last call's position
static std::map<std::string, const char *> g_mod_now;    // option -> the module's value
static std::set<std::string> g_mod_strs;                 // every value the module ever gave, never freed: a reader may keep the pointer
static std::atomic<bool> g_mod_any{false};
static std::atomic<int64_t> g_mod_look_us{0};            // when the module's file was last looked at (0: look now)

const char * llama_moe_get_opt(const char * key) {
    std::lock_guard<std::mutex> lk(g_opt_mtx);
    if (g_tdb_on.load(std::memory_order_relaxed)) { g_opt_reads[key]++; }
    const auto it = g_moe_opts.find(key);
    if (it != g_moe_opts.end()) { return it->second.c_str(); }
    if (g_mod_any.load(std::memory_order_relaxed)) {   // nobody set it: the planner module's value, if it gave one in its last step
        const auto r = g_mod_now.find(key);
        if (r != g_mod_now.end()) { return r->second; }
    }
    return nullptr;
}
// the option as if nobody had set it: the planner module's value or the code's default returns (the token debugger's "key=" with no value)
static void moe_unset_opt(const char * key) {
    std::lock_guard<std::mutex> lk(g_opt_mtx);
    g_moe_opts.erase(key);
}

// ---- live parameters ---------------------------------------------------------------------------------------------------------------------------
// Values the user may change while the server runs (POST /moe/params), read at every use. Each has a default, a range and a one-line help.
namespace {
struct live_param {
    const char * name; double def, lo, hi; const char * help; std::atomic<double> v;
    live_param(const char * n, double d, double l, double h, const char * hp) : name(n), def(d), lo(l), hi(h), help(hp), v(d) {}
};
live_param g_live[] = {
    { "min_in_len",     16,   1,    4096,  "tokens of the shortest real prompt: the chat template's own tokens plus one (the server sets it at load from the model's template; \"2+2=\" through the template is 13-16)" },
    { "def_out_len",    256,  1,    65536, "tokens a request is expected to generate when it sets no limit: the room kept for the answer when an over-long prompt is cut" },
    { "prompt_overflow",1,    0,    1,     "1: a prompt longer than the context is cut (start and end kept) and run; 0: refused with an error" },
    { "cut_head_frac",  0.5,  0.05, 0.95,  "share of the kept prompt that is its start when the middle is cut (the rest is the end)" },
    { "split_min_win",  0.03, 0.0,  0.5,   "the split's last word: two cards must be predicted this much faster than one card, else one card (the second card serves another model or saves power; user 2026-12-21)" },
    { "split_min_gain", 0.08, 0.0,  0.5,   "the dense split needs to be predicted this much faster than one card (fraction of the one-card time) to be used" },
    { "refill_weight",  1.0,  0.0,  10.0,  "scale of the planner's charge for refilling the cache blocks a split pass lends (0 = not charged)" },
    { "feature_noise",  0.03, 0.0,  0.5,   "the spread between repeats of one request, as a fraction of its time: a feature's bid has to stand out of it to be switched on (the planner's feature bids; 3% is the floor the same-build pairs of the run database gave)" },
};
}
double llama_moe_live_get(const char * name) {
    for (auto & p : g_live) { if (strcmp(p.name, name) == 0) { return p.v.load(std::memory_order_relaxed); } }
    return std::nan("");
}
bool llama_moe_live_set(const char * name, double value) {
    for (auto & p : g_live) {
        if (strcmp(p.name, name) == 0) { p.v.store(std::min(p.hi, std::max(p.lo, value)), std::memory_order_relaxed); return true; }
    }
    return false;
}
// ---- every variable by its name (llama-var-fork.h) ------------------------------------------------------------------------------------------------
namespace {
struct var_t { std::function<std::string()> get; std::function<bool(const std::string &)> set; };
std::map<std::string, var_t> & var_table() { static std::map<std::string, var_t> t; return t; }   // filled while the library loads, read-only after
}
bool llama_var_add_fork(const char * name, std::function<std::string()> get, std::function<bool(const std::string &)> set) { var_table()[name] = { get, set }; return true; }
static bool var_is_env(const char * name) { return *name && std::all_of(name, name + strlen(name), [](unsigned char c) { return c == '_' || isdigit(c) || isupper(c); }); }
// the value as text, NULL when nothing has that name or it is not set: an engine variable (LLAMA_VAR), a live parameter (/moe/params), a value the planner module
// watches, a --moe option, an environment variable. The text stays valid until the calling thread's next call. "*": every name that has a value but the environment's
extern "C" LLAMA_API const char * llama_var_get(const char * name) {
    static thread_local std::string out;
    if (strcmp(name, "*") == 0) {
        out.clear();
        for (const auto & v : var_table()) { out += v.first + "=" + v.second.get() + "\n"; }
        for (const auto & p : g_live) { out += std::string(p.name) + "=" + llama_var_text(p.v.load()) + "\n"; }
        std::lock_guard<std::mutex> lk(g_opt_mtx);
        out += "phase=" + g_mod_phase + "\n";
        for (const auto & v : g_mod_vars) { out += v.first + "=" + llama_var_text(v.second) + "\n"; }
        for (const auto & v : g_moe_opts) { out += v.first + "=" + v.second + "\n"; }
        return out.c_str();
    }
    if (const auto it = var_table().find(name); it != var_table().end()) { out = it->second.get(); return out.c_str(); }
    if (const double v = llama_moe_live_get(name); !std::isnan(v)) { out = llama_var_text(v); return out.c_str(); }
    if (var_is_env(name)) { return getenv(name); }
    std::lock_guard<std::mutex> lk(g_opt_mtx);
    if (strcmp(name, "phase") == 0) { out = g_mod_phase; return out.c_str(); }
    if (const auto it = g_mod_vars.find(name); it != g_mod_vars.end()) { out = llama_var_text(it->second); return out.c_str(); }
    if (const auto it = g_moe_opts.find(name); it != g_moe_opts.end()) { out = it->second; return out.c_str(); }   // not llama_moe_get_opt: this is no read by the engine
    if (const auto it = g_mod_now.find(name); it != g_mod_now.end()) { out = it->second; return out.c_str(); }
    return nullptr;
}
// 1: set; 0: refused, the value is no number the variable can hold, or the name is one that is only watched. A name nothing else has is a --moe option; an option
// with an empty value is as if nobody had set it
std::atomic<uint32_t> g_llama_opt_changes { 0 };   // llama-liveopt-fork.h
extern "C" LLAMA_API int llama_var_set(const char * name, const char * value) {
    if (const auto it = var_table().find(name); it != var_table().end()) { return it->second.set(value) ? 1 : 0; }
    double v;
    if (!std::isnan(llama_moe_live_get(name))) { return llama_var_number(value, v) && llama_moe_live_set(name, v) ? 1 : 0; }
    if (var_is_env(name)) { return setenv(name, value, 1) == 0 ? 1 : 0; }
    {
        std::lock_guard<std::mutex> lk(g_opt_mtx);
        if (strcmp(name, "phase") == 0 || g_mod_vars.count(name)) { return 0; }
    }
    if (*value) { llama_moe_set_opt(name, value); } else { moe_unset_opt(name); }
    g_llama_opt_changes++;
    return 1;
}

int llama_moe_live_json(char * buf, int cap) {
    std::string o = "{";
    for (size_t i = 0; i < sizeof(g_live) / sizeof(g_live[0]); ++i) {
        const live_param & p = g_live[i];
        char b[640];
        snprintf(b, sizeof b, "%s\"%s\":{\"value\":%g,\"default\":%g,\"min\":%g,\"max\":%g,\"help\":\"%s\"}", i ? "," : "", p.name, p.v.load(), p.def, p.lo, p.hi, p.help);
        o += b;
    }
    o += "}";
    if (cap <= 0) { return (int) o.size(); }
    const int n = std::min<int>((int) o.size(), cap - 1);
    memcpy(buf, o.data(), n); buf[n] = 0;
    return n;
}

// ---- token debugger ----------------------------------------------------------------------------------------------------------------------------
// ---- the planner module (llama-planmod-fork.h) -------------------------------------------------------------------------------------------------------
// --moe planner-module=FILE (0: none; the token debugger may set it while the server runs). llama_planmod_step_fork runs at the start of every outermost decode
// call of the main context: it loads the file again when it changed (it looks 4 times a second at most, and at once when the token debugger goes on), hands the
// module what the engine watches and takes the option values it sets. llama_moe_get_opt then gives such a value for an option nobody set on the command line or
// through the debugger. A change of an option's value is one log line, so a run's log says what the module decided from which position on.
// What the engine watches (GET /moe/debug shows the values under "vars"):
//   phase      full | window | sparse | recurrent: the attention type at this position (ppx_phase over the model's layer kinds)
//   cells      the cells in the context before the call         tokens     the tokens of the call (1: an answer's token)
//   vram_hit   0..1, the experts found on the cards lately       ram_hit    0..1, the RAM pool's share of found elements lately
//   link_util  0..1, the busiest link against its measured rate  link_gbs   GB/s over all links
//   ssd_gbs    GB/s the process read from its drives             ram_gbs    GB/s the RAM gave (uploads and CPU experts)
// (the last six: llama_moe_cache_planmod_vars_fork, src/llama-moecache-fork.cpp; a model without a cache has none of them)
// shortcut: Linux only. A fresh copy of the file is loaded each time and the old code stays mapped (dlclose does not unload a C++ object with unique
// symbols, the same path would give the old code again): some hundred KB a swap, a debugging session's worth. Windows: add LoadLibrary when a session there needs it.
static std::vector<ppx_att_kind> g_mod_att;   // the model's attention kinds, us_cell = their layers (llama_planmod_att_fork); under g_opt_mtx
static bool g_mod_att_known = false;
void llama_moe_cache_planmod_vars_fork();     // src/llama-moecache-fork.cpp
static std::mutex g_mod_mtx;                  // the module's load and call: a second context must not swap it under the first
static std::string g_mod_path;                // under g_mod_mtx, like the three below
static int64_t g_mod_mtime = -1;
static int g_mod_loads = 0;
static void (*g_mod_step)(const planner_io *) = nullptr;

void llama_planmod_att_fork(const ppx_att_kind * a, int n) {
    std::lock_guard<std::mutex> lk(g_opt_mtx);
    g_mod_att.assign(a, a + std::max(0, n));
    g_mod_att_known = true;
}
void llama_planmod_var_fork(const char * name, double v) {
    std::lock_guard<std::mutex> lk(g_opt_mtx);
    g_mod_vars[name] = v;
}
struct planmod_out { std::map<std::string, std::string> set; std::vector<std::string> * say; };
static void planmod_set(void * ud, const char * option, const char * value) { if (option && *option && value) { ((planmod_out *) ud)->set[option] = value; } }
static void planmod_log(void * ud, const char * text) { if (text) { ((planmod_out *) ud)->say->push_back(std::string("PLANMOD says: ") + text); } }
void llama_planmod_step_fork(int64_t cells, int64_t tokens) {
    std::string path, phase;
    std::vector<std::string> names;
    std::vector<double> values;
    {
        std::lock_guard<std::mutex> lk(g_opt_mtx);
        const auto o = g_moe_opts.find("planner-module");
        path = o == g_moe_opts.end() || o->second == "0" ? "" : o->second;
        if (path.empty() && g_mod_now.empty() && !g_tdb_on.load(std::memory_order_relaxed)) { return; }   // no module, no debugger to show the values to
    }
    llama_moe_cache_planmod_vars_fork();   // the cache's own values (it calls llama_planmod_var_fork)
    {
        std::lock_guard<std::mutex> lk(g_opt_mtx);
        g_mod_phase = g_mod_att_known ? ppx_phase(g_mod_att.data(), (int) g_mod_att.size(), (double) cells) : "unknown";   // unknown: nobody named the model's layers (a context without the cache)
        g_mod_vars["cells"]  = (double) cells;
        g_mod_vars["tokens"] = (double) tokens;
        phase = g_mod_phase;
        for (const auto & kv : g_mod_vars) { names.push_back(kv.first); values.push_back(kv.second); }
    }
    std::vector<std::string> say;   // logged after the locks: the log's own code reads options
    planmod_out out;
    out.say = &say;
    {
        std::lock_guard<std::mutex> ml(g_mod_mtx);
        const int64_t now = ggml_time_us(), looked = g_mod_look_us.load();
        if (path != g_mod_path || looked == 0 || now - looked >= 250000) {
            g_mod_look_us.store(now);
            std::error_code ec;
            const auto t = path.empty() ? std::filesystem::file_time_type() : std::filesystem::last_write_time(path, ec);
            const int64_t mt = path.empty() || ec ? 0 : (int64_t) t.time_since_epoch().count();   // 0: no file
            if (path != g_mod_path || mt != g_mod_mtime) {
                const bool had = g_mod_step != nullptr;
                g_mod_path = path; g_mod_mtime = mt; g_mod_step = nullptr;
                if (mt == 0) {
                    if (!path.empty()) { say.push_back("PLANMOD no file " + path + ": the engine's own planner runs"); } else if (had) { say.push_back("PLANMOD off: the engine's own planner runs"); }
                } else {
#ifdef __linux__
                    const std::string copy = path + ".loaded." + std::to_string(++g_mod_loads);
                    std::filesystem::copy_file(path, copy, std::filesystem::copy_options::overwrite_existing, ec);
                    void * h = ec ? nullptr : dlopen(copy.c_str(), RTLD_NOW | RTLD_LOCAL);
                    const std::string err = ec ? ec.message() : h ? "" : dlerror();
                    std::error_code ec2;
                    std::filesystem::remove(copy, ec2);
                    if (h) { g_mod_step = (void (*)(const planner_io *)) dlsym(h, "planner_step"); }
                    say.push_back(g_mod_step ? "PLANMOD loaded " + path + " (load " + std::to_string(g_mod_loads) + ")"
                                             : "PLANMOD cannot use " + path + ": " + (h ? "it has no planner_step" : err) + ": the engine's own planner runs");
#else
                    say.push_back("PLANMOD " + path + ": no module loader on this system yet: the engine's own planner runs");
#endif
                }
            }
        }
        if (g_mod_step) {
            std::vector<const char *> np;
            for (const auto & n : names) { np.push_back(n.c_str()); }
            planner_io io = {};
            io.version = 1; io.phase = phase.c_str(); io.n_vars = (int) np.size(); io.names = np.data(); io.values = values.data();
            io.ud = &out; io.set = planmod_set; io.log = planmod_log;
            g_mod_step(&io);
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_opt_mtx);
        if (!out.set.empty() || !g_mod_now.empty()) {
            std::map<std::string, const char *> nw;
            for (const auto & kv : out.set) { nw[kv.first] = g_mod_strs.insert(kv.second).first->c_str(); }
            const std::string at = " (" + phase + " attention, " + std::to_string(cells) + " cells, a call of " + std::to_string(tokens) + " tokens)";
            for (const auto & kv : nw) {
                const auto it = g_mod_now.find(kv.first);
                if (it == g_mod_now.end() || it->second != kv.second) {   // equal texts are one pointer (g_mod_strs)
                    say.push_back("PLANMOD " + kv.first + "=" + kv.second + at + (g_moe_opts.count(kv.first) ? ": set by hand, the module's value waits" : ""));
                }
            }
            for (const auto & kv : g_mod_now) { if (!nw.count(kv.first)) { say.push_back("PLANMOD " + kv.first + ": no value any more, the default returns" + at); } }
            g_mod_now.swap(nw);
            if (!say.empty()) { g_llama_opt_changes++; }   // switches read once are read again
            g_mod_any.store(!g_mod_now.empty());
        }
    }
    for (const auto & l : say) { LLAMA_LOG_WARN("%s\n", l.c_str()); }
}
// the watched values and the module's option values as JSON members (GET /moe/debug)
static std::string planmod_state_json() {
    std::string path;
    { std::lock_guard<std::mutex> ml(g_mod_mtx); path = g_mod_path; }
    std::lock_guard<std::mutex> lk(g_opt_mtx);
    std::ostringstream o;
    o << "\"module\":\"";
    for (char c : path) { if (c == '"' || c == '\\') { o << '\\'; } o << c; }
    o << "\",\"vars\":{\"phase\":\"" << g_mod_phase << "\"";
    for (const auto & kv : g_mod_vars) { o << ",\"" << kv.first << "\":" << kv.second; }
    o << "},\"module_sets\":{";
    bool first = true;
    for (const auto & kv : g_mod_now) { o << (first ? "" : ",") << "\"" << kv.first << "\":\"" << kv.second << "\""; first = false; }
    o << "}";
    return o.str();
}

// --moe token-debug=N (a test server; user 2026-12-26: "set breakpoint at token pos 10, server waits for instructions, you change params, call continue and
// set the next breakpoint, server runs and reports"): the server waits before it puts together the call that starts at or after position N.
// GET /moe/debug shows where it stands and what the calls since the last stop took; POST /moe/debug sets options, the next breakpoint
// and lets it go on. One load then answers many questions: change a switch at a place of the prompt or the answer, run 100 tokens, read the token time,
// change it back. N = -1: on, no first breakpoint. The rules are in llama-tokdbg-fork.h (tests/test-tokdbg-fork.cpp).
// While a call waits the log gets a line every 5 s: run.py takes a silent log with idle cards for a dead server (its post()).
namespace {
struct tokdbg_t {
    std::mutex mtx; std::condition_variable cv;
    int64_t at = -1;                 // the breakpoint (-1: none)
    int64_t at_request = -1;         // the breakpoint the next request starts with (the start option, POST "break_request"), -1: none. Set when the server begins
                                     // a request's prompt, not before: the calls until then (the warm-up, the request before it) run on
    bool    seen_request = false;
    int64_t rewind = -1;             // POST "rewind": the position the prompt goes back to when the waiting call goes on (the server takes the cells from there
                                     // out of the KV and fills its calls again from it), -1: none. The same tokens run again, with other options: a sweep at one position
    bool    paused = false;
    int64_t pos = -1;                // where the waiting call stands, else the end of the last call
    // POST "tokenpass" (llama_tokdbg_tokenpass_fork): the tokens and runs asked for (0: none), then what the waiting thread measured
    int32_t tp_tokens = 0, tp_repeat = 0;
    bool    tp_running = false;      // its decode calls are no part of a segment
    int64_t tp_seq = 0, tp_pos = -1; // finished token passes (the POST waits for its own); where the last one ran
    int32_t tp_n = 0, tp_asked = 0;  // the tokens a run had (a prompt may have fewer left, an answer has one), the tokens asked for
    int64_t left = 0;                // the waiting call's prompt tokens still to run, 0: it is an answer's token
    std::vector<int64_t> tp_t0;      // each run's start (ggml_time_us: the event log's clock) and time
    std::vector<double>  tp_ms;
    std::string tp_err;
    std::map<std::string, uint64_t> tp_reads;   // how often each option set through the debugger was read during it
    int64_t stops = 0, wait_s = 1800;   // 30 minutes without a go-on: the call goes on by itself (a harness that died must not hold the cards for ever)
    std::vector<tdb_call> calls;     // since the last stop
    tdb_seg seg;                     // what the last stop closed
    std::vector<tdb_call> seg_calls;
    std::map<std::string, std::string> set;               // the options set through the debugger, with their values
    std::map<std::string, uint64_t> reads0, seg_reads;    // their read counts when the running segment started; their reads in the closed segment
    std::map<std::string, uint64_t> all0, seg_live;       // every option's read count at that time; the options the closed segment read at all, with the count:
                                                          // those can be switched while the server runs, the others are read once at start
};
tokdbg_t g_tdb;
bool tokdbg_on() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char * e = llama_moe_get_opt("token-debug");
        if (!e || !*e || strcmp(e, "off") == 0) { return; }
        g_tdb.at_request = atoll(e);
        g_tdb_on.store(true);
#ifdef __linux__
        prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY);   // gdb of the same user may attach to this process (kernel.yama.ptrace_scope=1 allows a parent only)
#endif
        LLAMA_LOG_WARN("token debugger on (--moe token-debug=%s): %s. GET /moe/debug shows the state; POST /moe/debug {\"set\":\"key=value,..\", \"break_at\":N or \"break_in\":N, \"continue\":true}\n",
                       e, g_tdb.at_request >= 0 ? "the first request's call at or after that position waits" : "no breakpoint yet");
    });
    return g_tdb_on.load(std::memory_order_relaxed);
}
std::map<std::string, uint64_t> tokdbg_all_reads() {
    std::lock_guard<std::mutex> lk(g_opt_mtx);
    return g_opt_reads;
}
uint64_t tokdbg_reads(const std::string & key) {
    std::lock_guard<std::mutex> lk(g_opt_mtx);
    const auto it = g_opt_reads.find(key);
    return it == g_opt_reads.end() ? 0 : it->second;
}
std::string tokdbg_quote(const std::string & v) {
    std::string o = "\"";
    for (char c : v) { if (c == '"' || c == '\\') { o += '\\'; } if ((unsigned char) c >= 32) { o += c; } }
    return o + "\"";
}
}

// the server's prompt loop, after llama_tokdbg_stop_fork: the most tokens of the call that starts at pos, so that a call starts on the breakpoint (0: no limit)
LLAMA_API int64_t llama_tokdbg_cap_fork(int64_t pos) {
    if (!tokdbg_on()) { return 0; }
    const char *  c    = llama_moe_get_opt("token-debug-call");   // every prompt call at most this many tokens (set through the debugger: a sweep of call lengths)
    const int64_t call = c ? std::max<int64_t>(0, atoll(c)) : 0;
    std::lock_guard<std::mutex> lk(g_tdb.mtx);
    const int64_t cap = tdb_cap(g_tdb.at, pos);
    return call > 0 && (cap == 0 || call < cap) ? call : cap;
}

// The server begins a request's prompt: the breakpoint asked for the next request is set now (the start option's, POST "break_request"). Not before: the server's
// warm-up calls and the start's timing passes run before the server answers any request (/moe/debug gives 503 "Loading model" until then), so a call stopped among
// them could not be let go on; and a breakpoint for the second request must not stop the first one's answer.
LLAMA_API void llama_tokdbg_request_fork(void) {
    if (!tokdbg_on()) { return; }
    std::lock_guard<std::mutex> lk(g_tdb.mtx);
    if (!g_tdb.seen_request) { g_tdb.seen_request = true; g_tdb.calls.clear(); g_tdb.all0 = tokdbg_all_reads(); }   // the calls before the first request are no segment
    if (g_tdb.at_request >= 0) { g_tdb.at = g_tdb.at_request; g_tdb.at_request = -1; }
}
// POST "break_request": N: the next request stops at its first call at or after position N (0: before its prompt); below 0: none
LLAMA_API void llama_tokdbg_break_request_fork(int64_t at) {
    if (!tokdbg_on()) { return; }
    std::lock_guard<std::mutex> lk(g_tdb.mtx);
    g_tdb.at_request = at < 0 ? -1 : at;
}

// The server calls this before it puts together the call that starts at pos (a prompt's next call, an answer's next token): it waits here on a breakpoint.
// Before the call is put together, because a prompt call is cut at the NEXT breakpoint (llama_tokdbg_cap_fork), which is set during this wait.
// Returns -1, or the position the server must take the prompt back to before it goes on (POST "rewind"; only a prompt can go back: the caller of an answer's
// stop ignores it).
// tokenpass: the server's function that runs the next `tokens` tokens through all layers `repeat` times at the place the slot stands and takes them out of the
// context after each run (the same input for every run: only the options changed between two token passes differ). It fills each run's start and time, sets
// `tokens` to what a run had and returns the runs done; err: why it ran fewer, or what the context lost. The waiting thread calls it itself: it owns the context.
// left: the prompt tokens still to run from pos, 0 for an answer's token (GET /moe/debug "left": a client walks a prompt to its end with it).
LLAMA_API int64_t llama_tokdbg_stop_fork(int64_t pos, int64_t left, int (*tokenpass)(void * ud, int32_t * tokens, int32_t repeat, int64_t * t0_us, double * ms, char * err, size_t err_n), void * ud) {
    if (!tokdbg_on()) { return -1; }
    std::unique_lock<std::mutex> lk(g_tdb.mtx);
    if (!tdb_stops(g_tdb.at, pos)) { return -1; }
    const int64_t now = ggml_time_us();
    g_tdb.seg = tdb_figures(g_tdb.calls, now, pos);
    g_tdb.seg_calls.swap(g_tdb.calls);
    g_tdb.calls.clear();
    g_tdb.seg_reads.clear();
    for (const auto & kv : g_tdb.set) { g_tdb.seg_reads[kv.first] = tokdbg_reads(kv.first) - g_tdb.reads0[kv.first]; }
    g_tdb.seg_live.clear();
    for (const auto & kv : tokdbg_all_reads()) {
        const auto it = g_tdb.all0.find(kv.first);
        if (const uint64_t d = kv.second - (it == g_tdb.all0.end() ? 0 : it->second)) { g_tdb.seg_live[kv.first] = d; }
    }
    g_tdb.at = -1; g_tdb.paused = true; g_tdb.pos = pos; g_tdb.left = left; g_tdb.stops++;
    const tdb_seg & s = g_tdb.seg;
    LLAMA_LOG_WARN("TOKDBG stop %lld at position %lld: since the last stop positions %lld..%lld, %lld tokens in %lld calls, %.3f ms a token (median call %.3f ms; %.3f ms until the result, %.3f ms on the host)\n",
                   (long long) g_tdb.stops, (long long) pos, (long long) s.pos0, (long long) s.pos1, (long long) s.tokens, (long long) s.calls, s.ms_tok, s.med_ms_call, s.in_ms_tok, s.host_ms_tok);
    while (g_tdb.paused) {
        if (g_tdb.tp_tokens > 0) {
            const int32_t asked = g_tdb.tp_tokens, r = std::min<int32_t>(std::max<int32_t>(1, g_tdb.tp_repeat), 1024);
            int32_t n = asked;
            g_tdb.tp_tokens = 0;
            g_tdb.tp_running = true;
            std::map<std::string, uint64_t> r0;
            for (const auto & kv : g_tdb.set) { r0[kv.first] = tokdbg_reads(kv.first); }
            std::vector<int64_t> t0((size_t) r, 0);
            std::vector<double>  ms((size_t) r, 0.0);
            char err[256] = "";
            lk.unlock();
            int done = 0;
            if (tokenpass) { done = tokenpass(ud, &n, r, t0.data(), ms.data(), err, sizeof(err)); } else { snprintf(err, sizeof(err), "no token pass at this stop"); }
            lk.lock();
            done = std::max(0, std::min(done, r));
            t0.resize((size_t) done); ms.resize((size_t) done);
            g_tdb.tp_reads.clear();
            for (const auto & kv : g_tdb.set) { g_tdb.tp_reads[kv.first] = tokdbg_reads(kv.first) - r0[kv.first]; }
            g_tdb.tp_running = false; g_tdb.tp_pos = pos; g_tdb.tp_n = n; g_tdb.tp_asked = asked; g_tdb.tp_t0 = t0; g_tdb.tp_ms = ms; g_tdb.tp_err = err; g_tdb.tp_seq++;
            std::string l;
            for (double v : ms) { char b[32]; snprintf(b, sizeof(b), " %.2f", v); l += b; }
            LLAMA_LOG_WARN("TOKDBG tokenpass %lld at position %lld: %d tokens, %d runs, ms:%s%s%s\n", (long long) g_tdb.tp_seq, (long long) pos, n, done, l.c_str(), *err ? "; " : "", err);
            g_tdb.cv.notify_all();
            continue;
        }
        if (g_tdb.cv.wait_for(lk, std::chrono::seconds(5), [] { return !g_tdb.paused || g_tdb.tp_tokens > 0; })) { continue; }
        const int64_t waited = (ggml_time_us() - now) / 1000000;
        if (waited >= g_tdb.wait_s) {
            LLAMA_LOG_WARN("TOKDBG no go-on in %lld s: the call goes on, no breakpoint is set\n", (long long) waited);
            g_tdb.paused = false;
            break;
        }
        LLAMA_LOG_WARN("TOKDBG waiting at position %lld for POST /moe/debug (%lld s)\n", (long long) pos, (long long) waited);
    }
    for (const auto & kv : g_tdb.set) { g_tdb.reads0[kv.first] = tokdbg_reads(kv.first); }   // the new segment's reads count from here
    g_tdb.all0 = tokdbg_all_reads();
    const int64_t rw = g_tdb.rewind;
    g_tdb.rewind = -1;
    if (rw < 0) { return -1; }
    if (rw > pos) { LLAMA_LOG_WARN("TOKDBG no rewind: position %lld lies behind the stop at %lld\n", (long long) rw, (long long) pos); return -1; }
    g_tdb.pos = rw;
    return rw;
}
// whether the call at pos will wait at a stop: the server keeps the state of a model that cannot take tokens back before it does
LLAMA_API bool llama_tokdbg_stops_fork(int64_t pos) {
    if (!tokdbg_on()) { return false; }
    std::lock_guard<std::mutex> lk(g_tdb.mtx);
    return tdb_stops(g_tdb.at, pos);
}
// POST "tokenpass": {"tokens": N, "repeat": R}: while the server waits at a stop, its waiting thread runs the next N tokens through all layers R times where
// it stands (a prompt: its next N tokens; an answer: its next token) and puts the context back after each run (user 2026-12-26: "repeat manual token run thru
// all layers ... changing params and measure"; the name says token pass, not a prompt pass of the planner). Waits until it ran, at most wait_s seconds.
// False: the server does not wait at a stop, or it did not finish in that time. GET /moe/debug has the runs' times under "tokenpass".
// set: the request's options ("key=value,.."), in force before the token pass. Until 2026-12-26 they were set behind it: a sweep with one request a value measured each value one late.
LLAMA_API bool llama_tokdbg_ctl_fork(const char * set, int64_t at, int64_t in, bool go, int64_t wait_s);
LLAMA_API bool llama_tokdbg_tokenpass_fork(const char * set, int32_t tokens, int32_t repeat, int64_t wait_s) {
    if (!llama_tokdbg_ctl_fork(set, INT64_MIN, 0, false, 0)) { return false; }
    std::unique_lock<std::mutex> lk(g_tdb.mtx);
    if (!g_tdb.paused || tokens <= 0 || g_tdb.tp_tokens > 0 || g_tdb.tp_running) { return false; }
    const int64_t seq = g_tdb.tp_seq;
    g_tdb.tp_tokens = tokens; g_tdb.tp_repeat = repeat;
    g_tdb.cv.notify_all();
    return g_tdb.cv.wait_for(lk, std::chrono::seconds(wait_s > 0 ? wait_s : 600), [&] { return g_tdb.tp_seq != seq; });
}
// POST "rewind": N (with "continue": true): the waiting prompt goes back to position N and runs from there again
LLAMA_API void llama_tokdbg_rewind_fork(int64_t pos) {
    if (!tokdbg_on()) { return; }
    std::lock_guard<std::mutex> lk(g_tdb.mtx);
    g_tdb.rewind = pos < 0 ? -1 : pos;
}

// the entry of the main context's outermost decode call: its position, tokens and time, for the segment's figures (the wait before it is no part of them)
void llama_tokdbg_call_fork(int64_t pos, int32_t n_tokens) {
    if (!tokdbg_on()) { return; }
    std::lock_guard<std::mutex> lk(g_tdb.mtx);
    if (g_tdb.tp_running) { return; }   // a token pass's calls are no part of a segment
    if (g_tdb.calls.size() >= (1u << 17)) { g_tdb.calls.erase(g_tdb.calls.begin(), g_tdb.calls.begin() + (1u << 16)); }   // a run without stops keeps its newest calls only
    g_tdb.calls.push_back({ pos, n_tokens, ggml_time_us(), 0 });
    g_tdb.pos = pos + n_tokens;
}

// the first wait for the running call's result is over (llama_context::synchronize): its time until the result was on the host
void llama_tokdbg_done_fork(void) {
    if (!g_tdb_on.load(std::memory_order_relaxed)) { return; }
    std::lock_guard<std::mutex> lk(g_tdb.mtx);
    if (!g_tdb.tp_running && !g_tdb.calls.empty() && g_tdb.calls.back().in_us == 0) { g_tdb.calls.back().in_us = std::max<int64_t>(1, ggml_time_us() - g_tdb.calls.back().t0_us); }
}

// POST /moe/debug. In this order: the options ("key=value,key=value"; a name in capitals, digits and underscores is an environment variable, the rule
// common_features_pick uses), the breakpoint (at >= 0: that position; at < 0 but not INT64_MIN: none; in > 0: that many positions after the place it
// stands), the go-on. False when the debugger is off.
LLAMA_API bool llama_tokdbg_ctl_fork(const char * set, int64_t at, int64_t in, bool go, int64_t wait_s) {
    if (!tokdbg_on()) { return false; }
    std::vector<std::pair<std::string, std::string>> kvs;
    const std::string all = set ? set : "";
    for (size_t i = 0; i < all.size(); ) {
        const size_t j = std::min(all.find(',', i), all.size());
        const std::string kv = all.substr(i, j - i);
        const size_t eq = kv.find('=');
        if (eq != std::string::npos && eq > 0) { kvs.push_back({ kv.substr(0, eq), kv.substr(eq + 1) }); }
        i = j + 1;
    }
    for (const auto & kv : kvs) {
        const bool ok = llama_var_set(kv.first.c_str(), kv.second.c_str()) != 0;
        const char * now = llama_var_get(kv.first.c_str());
        LLAMA_LOG_WARN("TOKDBG set %s=%s%s, its value now: %s\n", kv.first.c_str(), kv.second.c_str(), ok ? "" : " REFUSED", now ? now : "(not set: the code's default)");
    }
    if (go) { g_mod_look_us.store(0); }   // a planner module built during the stop is loaded before the next call
    std::lock_guard<std::mutex> lk(g_tdb.mtx);
    for (const auto & kv : kvs) {
        g_tdb.set[kv.first] = kv.second;
        if (!g_tdb.reads0.count(kv.first)) { g_tdb.reads0[kv.first] = tokdbg_reads(kv.first); }
    }
    if (wait_s > 0) { g_tdb.wait_s = wait_s; }
    if (at != INT64_MIN) { g_tdb.at = at < 0 ? -1 : at; } else if (in > 0) { g_tdb.at = std::max<int64_t>(0, g_tdb.pos) + in; }
    if (go && g_tdb.paused) {
        LLAMA_LOG_WARN("TOKDBG go on from position %lld, next breakpoint %lld\n", (long long) g_tdb.pos, (long long) g_tdb.at);
        g_tdb.paused = false;
        g_tdb.cv.notify_all();
    }
    return true;
}

// GET /moe/debug: the state as JSON text (malloc'd: free it), NULL when the debugger is off. "seg" is what the last stop closed, "calls" its last n_calls
// calls as [position, tokens, ms to the next call's entry, ms until the result], "reads" how often each option set through the debugger was read in it
// (0: the code never looked, the value cannot have had an effect). Times are ggml_time_us (the event log's clock in microseconds).
LLAMA_API char * llama_tokdbg_state_fork(int n_calls) {
    if (!tokdbg_on()) { return nullptr; }
    std::ostringstream o;
    o << std::fixed << std::setprecision(3);
    {
        std::lock_guard<std::mutex> lk(g_tdb.mtx);
        const tdb_seg & s = g_tdb.seg;
        o << "{\"on\":true,\"paused\":" << (g_tdb.paused ? "true" : "false") << ",\"pos\":" << g_tdb.pos << ",\"left\":" << (g_tdb.paused ? g_tdb.left : 0) << ",\"break_at\":" << g_tdb.at << ",\"break_request\":" << g_tdb.at_request << ",\"stops\":" << g_tdb.stops
          << ",\"calls_running\":" << g_tdb.calls.size() << ",\"now_us\":" << ggml_time_us()
          << ",\"seg\":{\"pos0\":" << s.pos0 << ",\"pos1\":" << s.pos1 << ",\"tokens\":" << s.tokens << ",\"calls\":" << s.calls << ",\"t0_us\":" << s.t0_us << ",\"t1_us\":" << s.t1_us
          << ",\"ms\":" << s.ms << ",\"ms_tok\":" << s.ms_tok << ",\"med_ms_call\":" << s.med_ms_call << ",\"in_ms_tok\":" << s.in_ms_tok << ",\"host_ms_tok\":" << s.host_ms_tok << "},\"calls\":[";
        const size_t n = g_tdb.seg_calls.size(), from = n_calls >= 0 && n > (size_t) n_calls ? n - (size_t) n_calls : 0;
        for (size_t i = from; i < n; ++i) {
            const tdb_call & c = g_tdb.seg_calls[i];
            o << (i > from ? "," : "") << "[" << c.pos << "," << c.n << "," << (double) ((i + 1 < n ? g_tdb.seg_calls[i + 1].t0_us : s.t1_us) - c.t0_us) / 1e3 << "," << (double) c.in_us / 1e3 << "]";
        }
        o << "],\"set\":{";
        bool first = true;
        for (const auto & kv : g_tdb.set) { o << (first ? "" : ",") << tokdbg_quote(kv.first) << ":" << tokdbg_quote(kv.second); first = false; }
        o << "},\"reads\":{";
        first = true;
        for (const auto & kv : g_tdb.seg_reads) { o << (first ? "" : ",") << tokdbg_quote(kv.first) << ":" << kv.second; first = false; }
        o << "},\"live\":{";
        first = true;
        for (const auto & kv : g_tdb.seg_live) { o << (first ? "" : ",") << tokdbg_quote(kv.first) << ":" << kv.second; first = false; }
        o << "},\"tokenpass\":{\"seq\":" << g_tdb.tp_seq << ",\"pos\":" << g_tdb.tp_pos << ",\"tokens\":" << g_tdb.tp_n << ",\"asked\":" << g_tdb.tp_asked << ",\"ms\":[";
        for (size_t i = 0; i < g_tdb.tp_ms.size(); ++i) { o << (i ? "," : "") << g_tdb.tp_ms[i]; }
        o << "],\"t0_us\":[";
        for (size_t i = 0; i < g_tdb.tp_t0.size(); ++i) { o << (i ? "," : "") << g_tdb.tp_t0[i]; }
        o << "],\"error\":" << tokdbg_quote(g_tdb.tp_err) << ",\"reads\":{";
        first = true;
        for (const auto & kv : g_tdb.tp_reads) { o << (first ? "" : ",") << tokdbg_quote(kv.first) << ":" << kv.second; first = false; }
        o << "}}," << planmod_state_json() << "}";
    }
    return strdup(o.str().c_str());
}

std::string llama_moe_bw_json_fork();   // src/llama-moecache-fork.cpp
std::string llama_dsplit_state_json_fork();   // src/llama-dsplit-fork.cpp

// ---- engine state for GET /moe/stats: time per token, prompt passes, auto decisions, adaptive pass size ----
static std::mutex g_tok_mu;
static double g_tok_ring[64];
static unsigned long long g_tok_n = 0;
static double g_tok_sum_ms = 0.0;
struct decision_t { std::string name, value, why; int64_t t; };
static std::vector<decision_t> g_decisions;
// prompt calls: last call, and the adaptive pass size controller (tokens/s per tried size)
static unsigned long long g_pp_calls = 0;
static uint32_t g_pp_tokens = 0, g_pp_ub = 0, g_ub_ceil = 0;
static double g_pp_ms = 0;
static std::map<uint32_t, double> g_ub_tps;   // EMA of prompt tokens/s per pass size
static uint32_t g_ub_cur = 0, g_ub_calls_since = 0, g_ub_base = 0;   // g_ub_base: the size the hill-climb stands on (ub_climb_step)

static void tok_window_note(double ms);
std::string llama_moe_cache_map_fork();   // src/llama-moecache-fork.cpp: the pools' live map (MAP records: every prompt pass, every 10 decoded tokens)
std::string llama_moe_cache_map_json_fork();   // src/llama-moecache-fork.cpp: the same pools cell by cell in address order, for GET /moe/stats ("map")
void llama_moe_token_time_fork(double ms) {
    tok_window_note(ms);
    std::lock_guard<std::mutex> lk(g_tok_mu);
    g_tok_ring[g_tok_n % 64] = ms;
    g_tok_n++;
    g_tok_sum_ms += ms;
}
// the latest value and reason of each automatic decision; a repeat of the same value only refreshes the time
// --moe stats=PATH: the planner's picks and what they measured afterwards, one line each, with the wall clock and the seconds since the start (close to the server log's clock), apart from
// the server log: a speed drop reads against this file (user 2026-11-02: "log key planner decisions to separate stats.log with timestamps so we can monitor runs and correlate perf drops more simply").
// One event or one status report per line, with a type acronym (user 2026-11-02: "one line per event with timestamp and evt type acronim seems simpler than wastefull csv"; tail -f it to watch a change live, run.py stats does).
// The first line of the file names the types. STA comes once a second from stats_status_run, GPU once a second from run.py (nvidia-smi dmon).
static const auto g_stats_t0 = std::chrono::steady_clock::now();
static const auto g_stats_wall0 = std::chrono::system_clock::now();   // the wall clock of the same instant: a line may carry an earlier time than the moment it is written
// --moe log-profile=NAME[+NAME]: what the engine logs on top of its own server log (user 2026-11-02: "make all the heavy binary logging optional on demand, logging profiles"; "just planner and make stats included
// every profile"). Every profile writes the status lines of stats.log. stats: only those. planner: its event lines too. activations: the per-prompt hot maps too (--moe dynhot=store, until now on by default: it
// records them and nothing reads them back in that mode). all: every one of these. off: nothing. Without the key: planner when --moe stats=PATH is given, else nothing. A key of its own (--moe dynhot=full, ledger=1,
// tokdump=PATH) needs no profile.
bool llama_moe_log_profile_fork(const char * name) {
    const char * o = llama_moe_get_opt("log-profile");
    const std::string v = o ? o : llama_moe_get_opt("stats") ? "planner" : "";
    if (v.empty() || v == "off") { return false; }
    if (strcmp(name, "stats") == 0) { return true; }
    std::istringstream is(v);
    std::string w;
    while (std::getline(is, w, '+')) {
        if (w == name || w == "all") { return true; }
    }
    return false;
}

// stats.log lines (user 2026-11-06: "shouldnt stats be colected by nonblocking low impact thread anyway?"): a thread with a line only queues it in memory; the flusher thread (stats_flusher,
// below) writes the queue and the spans every 100 ms and at exit, in time order, one fflush per batch. So a decode or prompt thread never waits for the file, a write syscall or the sampler's
// burst of SMP lines every 10 s. shortcut: a crash loses the lines of its last 100 ms at most; flush from the crash handler if those turn out to matter.
struct stats_line_rec { double rel; char kind[8]; std::string text; };
static std::mutex g_line_mu;
static std::vector<stats_line_rec> g_line_buf;
static FILE * g_stats_f = nullptr;              // written by the flusher thread only (by the exit path once that thread is gone)
static bool g_stats_opened = false;
static std::atomic<bool> g_flusher_gone{false};  // at exit, after the flusher thread ended: lines are written at once
static void stats_flusher_start();

static void stats_write(const stats_line_rec & r) {
    if (!g_stats_opened) {
        g_stats_opened = true;
        const char * p = llama_moe_get_opt("stats");   // a profile without a path: stats.log in the log directory
        const std::string path = p && *p ? p : moe_log_file("stats.log");
        if (!path.empty()) {
            p = path.c_str();
            FILE * f = fopen(p, "a");
            g_stats_f = f;
            if (!f) { LLAMA_LOG_WARN("%s: cannot open %s\n", __func__, p); }
            else if (ftell(f) == 0 && fseek(f, 0, SEEK_END) == 0 && ftell(f) == 0) {
                fprintf(f, "# wall clock, seconds since start, type, text. PHA phase change with what the phase gave, SPN one big operation with its start, stop, bytes and rate (start-up stages, prompt calls, fills), DEC decision, REQ request, CAL prompt call and its path, DON what the call took, PAS prompt pass, SPL split plan, PRE prefill result, CHN chain refused, SWT misses switch between CPU and uploads, KVZ KV zone, DEW decode window, STA engine status, GPU cards (once a 10 s, run.py), SMP fast GPU samples every 100 ms from NVML (load, PCIe rx and tx, power, clock, free VRAM; flushed every 10 s), HST host\n");
            }
        }
    }
    if (!g_stats_f) { return; }
    const auto now = g_stats_wall0 + std::chrono::duration_cast<std::chrono::system_clock::duration>(std::chrono::duration<double>(r.rel));
    const time_t t = std::chrono::system_clock::to_time_t(now);
    char ts[32];
    strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", std::localtime(&t));
    const int ms = (int) (std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000);
    fprintf(g_stats_f, "%s.%03d %9.3f %-3s %s\n", ts, ms, r.rel, r.kind, r.text.c_str());
}

static void stats_emit(const char * kind, const char * text, double at) {   // at: seconds since the start of the process this line is for, or negative for now
    static const bool planner = llama_moe_log_profile_fork("planner");
    if (!planner && strcmp(kind, "STA") != 0) { return; }
    stats_line_rec r;
    r.rel = at >= 0.0 ? at : std::chrono::duration<double>(std::chrono::steady_clock::now() - g_stats_t0).count();
    snprintf(r.kind, sizeof r.kind, "%s", kind);
    r.text = text;
    if (g_flusher_gone.load()) {   // at exit: no thread left to write it
        std::lock_guard<std::mutex> lk(g_line_mu);
        stats_write(r);
        if (g_stats_f) { fflush(g_stats_f); }
        return;
    }
    stats_flusher_start();
    std::lock_guard<std::mutex> lk(g_line_mu);
    g_line_buf.push_back(std::move(r));
}

void llama_moe_stats_log_fork(const char * kind, const char * text) { stats_emit(kind, text, -1.0); }
void llama_moe_stats_emit_at_fork(const char * kind, const char * text, double at) { stats_emit(kind, text, at); }

// Spans (user 2026-11-05: "every big load logged in mem and flushed in stats.log, one timestamp start stop events per line ... more info in the debug trace phase, we waste less on nsys,
// we spot deviations on any run, not just on demand rare nsys"): one line per big operation with its start, its stop, its bytes and the rate. The hot path only appends a record
// to memory; the flusher thread writes the records out with the queued lines, sorted by start. Records exist only with the planner log profile on, as every other line of stats.log.
struct moe_span_rec { double t0, t1; uint64_t bytes; char what[72]; char where[16]; unsigned tid; };
static std::mutex g_span_mu;
static std::vector<moe_span_rec> g_span_buf;

double llama_moe_span_now_fork() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_stats_t0).count(); }

// The drive's measured maximum (the read probe, GB/s): a span whose `where` is "SSD..." or "O_DIRECT..." also logs its rate as a share of it, so an inefficient big read stands out.
static std::atomic<double> g_ssd_max_gbs{0.0};
void llama_moe_ssd_max_fork(double gbs) { g_ssd_max_gbs.store(gbs); }
double llama_moe_ssd_max_get_fork() { return g_ssd_max_gbs.load(); }

static void stats_flush() {   // the queued lines and the spans since the last flush, in time order: the flusher thread only
    std::vector<moe_span_rec> v;
    std::vector<stats_line_rec> lines;
    { std::lock_guard<std::mutex> lk(g_span_mu); v.swap(g_span_buf); }
    { std::lock_guard<std::mutex> lk(g_line_mu); lines.swap(g_line_buf); }
    for (const auto & r : v) {
        const double dur = r.t1 - r.t0;
        std::string line = format("%s: start %.3f stop %.3f dur %.1f ms", r.what, r.t0, r.t1, dur * 1e3);
        if (r.bytes) { line += format(", %.1f MiB at %.2f GB/s", (double) r.bytes / 1048576.0, dur > 0.0 ? (double) r.bytes / dur / 1e9 : 0.0); }
        if (r.where[0]) { line += format(", %s", r.where); }
        const double mx = g_ssd_max_gbs.load();
        if (r.bytes && dur > 0.0 && mx > 0.0 && (!strncmp(r.where, "SSD", 3) || !strncmp(r.where, "O_DIRECT", 8))) {
            line += format(", %.0f%% of the measured SSD maximum %.2f GB/s", 100.0 * (double) r.bytes / dur / 1e9 / mx, mx);
        }
        line += format(", thread %u", r.tid);
        stats_line_rec l;
        l.rel = r.t0;
        snprintf(l.kind, sizeof l.kind, "SPN");
        l.text = std::move(line);
        lines.push_back(std::move(l));
    }
    if (lines.empty()) { return; }
    std::stable_sort(lines.begin(), lines.end(), [](const stats_line_rec & a, const stats_line_rec & b) { return a.rel < b.rel; });
    for (const auto & l : lines) { stats_write(l); }
    if (g_stats_f) { fflush(g_stats_f); }
}

namespace {
static std::atomic<bool> g_sampler_stop{false};   // the NVML fast sampler (fast_gpu_sampler_start) ends with the flusher, before the statics it writes are destroyed
static std::thread       g_sampler_thr;
struct stats_flusher {   // a function-local static, so it ends before the buffers above it: at exit it writes what is left, then lines go to the file at once
    std::thread th;
    std::atomic<bool> stop { false };
    stats_flusher() { th = std::thread([this] { while (!stop.load()) { for (int i = 0; i < 5 && !stop.load(); ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); } stats_flush(); } stats_flush(); }); }
    ~stats_flusher() { stop = true; g_sampler_stop = true; if (g_sampler_thr.joinable()) { g_sampler_thr.join(); } if (th.joinable()) { th.join(); } g_flusher_gone.store(true); stats_flush(); }   // the last flush takes what came after the thread's own last one
};
}
static void stats_flusher_start() { static stats_flusher fl; (void) fl; }   // the thread starts with the first line or span

void llama_moe_span_fork(const char * what, double t0, double t1, uint64_t bytes, const char * where) {
    static const bool on = llama_moe_log_profile_fork("planner");
    if (!on) { return; }
    stats_flusher_start();
    moe_span_rec r = { t0, t1, bytes, {}, {}, (unsigned) (std::hash<std::thread::id>()(std::this_thread::get_id()) % 100000) };
    snprintf(r.what, sizeof r.what, "%s", what);
    snprintf(r.where, sizeof r.where, "%s", where ? where : "");
    std::lock_guard<std::mutex> lk(g_span_mu);
    g_span_buf.push_back(r);
}

// For stats.log: what the disk, the memory and the CPU did since this caller's last call (who: 0 prompt calls, 1 status lines, 2 decode windows). This process's reads from storage and its page faults; the
// kernel's reclaim scans and swapping; page cache, free RAM, swap; CPU load and temperature (user 2026-11-02: "add monitoring and logging of our read speed", "log swapping", "cpu temp util", "add page faults":
// DeepSeek's second request read at 335 MB/s on a drive that does 5.8 GB/s, and nothing said so). Empty without --moe stats, and on a caller's first call.
std::string llama_moe_stats_io_fork(int who) {
#ifdef __linux__
    static const bool on = llama_moe_log_profile_fork("stats") || llama_moe_log_profile_fork("planner");
    if (!on) { return ""; }
    struct sample { int64_t t = 0; unsigned long long rb = 0, mj = 0, mn = 0, sc = 0, si = 0, so = 0, all = 0, idle = 0, iow = 0; };
    static sample last[3];
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    sample c;
    unsigned long long v = 0, cached = 0, free_kb = 0, avail = 0, swap_total = 0, swap_free = 0;
    std::string k, line;
    { std::ifstream f("/proc/self/io"); while (f >> k >> v) { if (k == "read_bytes:") { c.rb = v; } } }
    {   // minflt and majflt: the 8th and 10th fields behind the process name
        std::ifstream f("/proc/self/stat");
        std::getline(f, line);
        const size_t p = line.rfind(')');
        if (p != std::string::npos) {
            std::istringstream is(line.substr(p + 1));
            for (int i = 0; i < 10 && is >> k; ++i) {
                if (i == 7) { c.mn = strtoull(k.c_str(), nullptr, 10); } else if (i == 9) { c.mj = strtoull(k.c_str(), nullptr, 10); }
            }
        }
    }
    {
        std::ifstream f("/proc/vmstat");
        while (f >> k >> v) {
            if (k == "pgscan_kswapd" || k == "pgscan_direct") { c.sc += v; } else if (k == "pswpin") { c.si = v; } else if (k == "pswpout") { c.so = v; }
        }
    }
    {
        std::ifstream f("/proc/meminfo");
        while (std::getline(f, line)) {
            std::istringstream is(line);
            if (is >> k >> v) {
                if (k == "Cached:") { cached = v; } else if (k == "MemFree:") { free_kb = v; } else if (k == "MemAvailable:") { avail = v; }
                else if (k == "SwapTotal:") { swap_total = v; } else if (k == "SwapFree:") { swap_free = v; }
            }
        }
    }
    {   // cpu  user nice system idle iowait irq softirq steal
        std::ifstream f("/proc/stat");
        f >> k;
        for (int i = 0; i < 8 && f >> v; ++i) {
            c.all += v;
            if (i == 3) { c.idle = v; } else if (i == 4) { c.iow = v; }
        }
    }
    static const std::string temp_path = [] {   // the CPU's sensor: k10temp on AMD, coretemp on Intel
        std::error_code ec;
        for (const auto & e : std::filesystem::directory_iterator("/sys/class/hwmon", ec)) {
            std::ifstream f(e.path() / "name");
            std::string n;
            if (f >> n && (n == "k10temp" || n == "coretemp" || n == "zenpower")) { return (e.path() / "temp1_input").string(); }
        }
        return std::string();
    }();
    double temp_c = 0.0;
    if (!temp_path.empty()) { std::ifstream f(temp_path); if (f >> v) { temp_c = (double) v / 1e3; } }
    c.t = ggml_time_us();
    sample & l = last[who >= 0 && who < 3 ? who : 0];
    std::string out;
    if (l.t > 0 && c.t > l.t) {
        const double dt = (double) (c.t - l.t) / 1e6, bytes = (double) (c.rb - l.rb), mj = (double) (c.mj - l.mj), all = std::max(1.0, (double) (c.all - l.all));
        out = format("ssd %.0f MB/s (%.1f GB), faults major %.0f/s minor %.0f/s, %.0f KiB per major, scan %.1f M pages/s, swap in %.0f out %.0f pages/s used %.1f GiB, cache %.1f GiB, ram free %.1f avail %.1f GiB, cpu %.0f%% iowait %.0f%% %.0f C",
                bytes / dt / 1e6, bytes / 1e9, mj / dt, (double) (c.mn - l.mn) / dt, mj > 0.0 ? bytes / 1024.0 / mj : 0.0, (double) (c.sc - l.sc) / dt / 1e6, (double) (c.si - l.si) / dt, (double) (c.so - l.so) / dt,
                (double) (swap_total - swap_free) / 1048576.0, (double) cached / 1048576.0, (double) free_kb / 1048576.0, (double) avail / 1048576.0,
                100.0 * (all - (double) (c.idle - l.idle) - (double) (c.iow - l.iow)) / all, 100.0 * (double) (c.iow - l.iow) / all, temp_c);
    }
    l = c;
    return out;
#else
    GGML_UNUSED(who);
    return "";
#endif
}

// Per-token engine counters (user 2026-11-05: "for gpu you cant sample every 10 tokens but you can do prior and after the kernel run and divide by token count"): before and after a run of decode
// calls (10 tokens) or a prompt pass the engine's byte counters (llama_moe_cache_counters_fork: CPU compute, uploads, prompt streaming, every link) and every card's NVML energy counter are read, and the
// difference is divided by the tokens: bytes per token per link, joules and watts per card. TOK lines come every 10 decode tokens, the same numbers close each PAS line.
// Every card's NVML energy counter (mJ) is read by the fast GPU sampler's own thread (below) and only loaded here: one NVML call takes about 4 ms per card on PC1, and called on the
// decode thread for every token it cost Qwen3.6-35B a third of its decode (b14715 99.7 against 150 t/s for b14244, 2026-11-06).
// The sampler publishes every card's counter with its time and power; a reader extends the counter to now at that power (mW x s = mJ), so a 10-token window (67 ms on the
// 35B) shorter than the sampler's period (--moe stats-fast-ms, 100 ms) gets its share instead of 0 or a whole period's step (485 W on a 220 W card without it).
struct gpu_energy_pub { double t = 0.0; unsigned long long e_mj = 0; unsigned mw = 0; };
static std::mutex g_energy_mu;
static std::vector<gpu_energy_pub> g_energy;   // per card; empty while the sampler is off or NVML has no energy counter
static std::vector<unsigned long long> nvml_energy_mj_all() {
    const double now = llama_moe_span_now_fork();
    std::lock_guard<std::mutex> lk(g_energy_mu);
    std::vector<unsigned long long> out;
    for (const gpu_energy_pub & p : g_energy) { out.push_back(p.e_mj + (unsigned long long) ((double) p.mw * std::max(0.0, now - p.t))); }
    return out;
}
void llama_moe_cache_pp_pass_learn_fork(uint32_t n_tokens, double us);   // llama-moecache-fork.cpp: a prompt pass teaches its path
int llama_moe_cache_counters_fork(int64_t * v, int cap);   // src/llama-moecache-fork.cpp: cpu, upload, stream bytes, then every link's bytes
struct tok_snap { int64_t c[8] = {}; int n = 0; std::vector<unsigned long long> e; double t = 0.0; };
static tok_snap tok_snap_now() { tok_snap s; s.n = llama_moe_cache_counters_fork(s.c, 8); s.e = nvml_energy_mj_all(); s.t = llama_moe_span_now_fork(); return s; }
static std::string tok_per_token(const tok_snap & a, const tok_snap & b, double tokens) {
    const double wall = b.t - a.t;
    if (b.n != a.n || tokens <= 0 || wall <= 0) { return ""; }
    auto mib = [&](int i) { return (double) (b.c[i] - a.c[i]) / 1048576.0 / tokens; };
    std::string s = a.n >= 3 ? format("per token: cpu %.2f MiB, upload %.2f MiB, stream %.2f MiB", mib(0), mib(1), mib(2)) : std::string("per token: no expert cache");
    for (int k = 3; k < a.n; ++k) { s += format(", link%d %.2f MiB (%.2f GB/s)", k - 3, mib(k), (double) (b.c[k] - a.c[k]) / wall / 1e9); }
    for (size_t g = 0; g < a.e.size() && g < b.e.size(); ++g) {
        const double mj = b.e[g] > a.e[g] ? (double) (b.e[g] - a.e[g]) : 0.0;   // an extended reading can pass the next real one when the power drops: no wrap of the unsigned difference
        s += format(", g%zu %.2f J (%.0f W)", g, mj / 1e3 / tokens, mj / 1e3 / wall);
    }
    return s;
}
static void tok_window_note(double ms) {   // one decode call of one token took ms
    static std::mutex mu;
    static tok_snap base;
    static int cnt = 0;
    static double sum_ms = 0.0, last_end = 0.0;
    std::lock_guard<std::mutex> lk(mu);
    const double now = llama_moe_span_now_fork();
    // a new run of tokens starts counting after its first one. Started = base.t set: base.n stays 0 without an expert cache, and testing it reset the window on every token
    if (now - last_end > 0.5 || base.t == 0.0) { base = tok_snap_now(); cnt = 0; sum_ms = 0.0; last_end = now; return; }
    last_end = now; ++cnt; sum_ms += ms;
    if (cnt >= 10) {
        const tok_snap e = tok_snap_now();
        llama_moe_stats_emit_at_fork("TOK", format("10 tokens: %.2f ms per token (engine), %.2f ms per token (wall); %s", sum_ms / cnt, (e.t - base.t) * 1e3 / cnt, tok_per_token(base, e, cnt).c_str()).c_str(), e.t);
        if (const std::string mp = llama_moe_cache_map_fork(); !mp.empty()) { llama_moe_stats_log_fork("MAP", mp.c_str()); }
        base = e; cnt = 0; sum_ms = 0.0;
    }
}

// Fast GPU samples (user 2026-11-05: "the 13k call is too short for the samples, collect stats every 10 tokens but flush to file every 10 s"): every card's load, PCIe traffic both ways, power, clock and
// free VRAM from NVML (loaded at run time, nothing links to it) every --moe stats-fast-ms (default 100 ms, 0 = off), kept in memory and written as SMP lines of stats.log every 10 s with the time of
// each sample. A 3 s prompt call so shows its own link traffic; the once-a-10-s GPU lines of run.py (nvidia-smi) stay as the overview. Cards are numbered as nvidia-smi does (g0, g1).
#ifdef __linux__
static void fast_gpu_sampler_start() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (!llama_moe_log_profile_fork("planner")) { return; }
        const char * o = llama_moe_get_opt("stats-fast-ms");
        const int period_ms = o ? atoi(o) : 100;
        if (period_ms <= 0) { return; }
        g_sampler_thr = std::thread([period_ms] {
            void * h = dlopen("libnvidia-ml.so.1", RTLD_NOW);
            if (!h) { return; }
            typedef int (*init_t)(); typedef int (*count_t)(unsigned *); typedef int (*handle_t)(unsigned, void **);
            typedef struct { unsigned gpu, mem; } util_t; typedef struct { unsigned long long total, free, used; } meminfo_t;
            typedef int (*util_f)(void *, util_t *); typedef int (*pcie_f)(void *, int, unsigned *); typedef int (*power_f)(void *, unsigned *);
            typedef int (*clock_f)(void *, int, unsigned *); typedef int (*mem_f)(void *, meminfo_t *); typedef int (*en_f)(void *, unsigned long long *);
            auto init = (init_t) dlsym(h, "nvmlInit_v2"); auto cnt = (count_t) dlsym(h, "nvmlDeviceGetCount_v2"); auto hnd = (handle_t) dlsym(h, "nvmlDeviceGetHandleByIndex_v2");
            auto fu = (util_f) dlsym(h, "nvmlDeviceGetUtilizationRates"); auto fp = (pcie_f) dlsym(h, "nvmlDeviceGetPcieThroughput"); auto fw = (power_f) dlsym(h, "nvmlDeviceGetPowerUsage");
            auto fc = (clock_f) dlsym(h, "nvmlDeviceGetClockInfo"); auto fm = (mem_f) dlsym(h, "nvmlDeviceGetMemoryInfo");
            auto fe = (en_f) dlsym(h, "nvmlDeviceGetTotalEnergyConsumption");   // optional: the energy counters for TOK and PAS lines (nvml_energy_mj_all)
            if (!init || !cnt || !hnd || !fu || !fp || !fw || !fc || !fm || init() != 0) { return; }
            unsigned n = 0; if (cnt(&n) != 0 || n == 0) { return; }
            std::vector<void *> dev(n, nullptr);
            for (unsigned i = 0; i < n; ++i) { if (hnd(i, &dev[i]) != 0) { dev[i] = nullptr; } }
            struct samp { double t; unsigned util, mem, rx, tx, mw, mhz; unsigned long long freeb; };
            std::vector<std::vector<samp>> buf(n);
            double last_flush = llama_moe_span_now_fork();
            std::vector<gpu_energy_pub> en(n);
            while (!g_sampler_stop.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(period_ms));
                const double t = llama_moe_span_now_fork();
                for (unsigned i = 0; i < n; ++i) {
                    if (!dev[i]) { continue; }
                    util_t u = {}; unsigned rx = 0, tx = 0, mw = 0, mhz = 0; meminfo_t m = {};
                    fu(dev[i], &u); fp(dev[i], 1, &rx); fp(dev[i], 0, &tx); fw(dev[i], &mw); fc(dev[i], 1, &mhz); fm(dev[i], &m);
                    buf[i].push_back({ t, u.gpu, u.mem, rx, tx, mw, mhz, m.free });
                    unsigned long long e = 0;
                    if (fe && fe(dev[i], &e) == 0) { en[i] = { llama_moe_span_now_fork(), e, mw }; }   // the counter's own time: the calls before it take milliseconds
                }
                if (fe) { std::lock_guard<std::mutex> lk(g_energy_mu); g_energy = en; }
                if (t - last_flush >= 10.0) {
                    last_flush = t;
                    for (unsigned i = 0; i < n; ++i) {
                        for (const auto & s : buf[i]) {
                            llama_moe_stats_emit_at_fork("SMP", format("g%u util %u%% mem %u%% rx %.2f tx %.2f GB/s %u W %u MHz vram free %.1f GiB", i, s.util, s.mem, s.rx / 1e6, s.tx / 1e6, s.mw / 1000, s.mhz, (double) s.freeb / 1073741824.0).c_str(), s.t);
                        }
                        buf[i].clear();
                    }
                }
            }
        });
    });
}
#else
static void fast_gpu_sampler_start() {}
#endif

void llama_moe_decision_fork(const char * name, const char * value, const char * why) {
    // the server's phase changes (load, idle, prefill, decode) are events of stats.log, not decisions; through here because llama.h stays as it is
    if (strcmp(name, "phase") == 0) { llama_moe_stats_log_fork("PHA", value); return; }
    if (strcmp(name, "request") == 0) { void llama_xo_flush_fork(); llama_xo_flush_fork(); }   // the request's crossover records (llama-dsplit-fork.cpp), written only now
    // start-up stages (user 2026-11-05: "measure and log all stages and delta times to stats.log as they are happening"): a span from the end of the previous stage to this one
    if (strcmp(name, "stage") == 0) {
        static std::mutex mu;
        static double last = 0.0;   // the first stage counts from the start of the process
        const double now = llama_moe_span_now_fork();
        double t0;
        { std::lock_guard<std::mutex> lk(mu); t0 = last; last = now; }
        fast_gpu_sampler_start();
        llama_moe_span_fork((std::string("start-up: ") + value).c_str(), t0, now, 0, "");
        return;
    }
    if (strcmp(name, "placement") == 0 && strcmp(value, "cache") == 0) {
        // the probe that sizes CUDA's tail area of the expert pool (ggml_backend_cuda_kernels_bytes_fork) starts now, seconds before the pool is sized and
        // before the loader pins (under the pins it took 12.7 s at the sizing, 1.8 s alone); the sizing waits for it only if it is not done
        static std::once_flag once;
        std::call_once(once, [] {
            typedef size_t (*kbytes_t)(int);
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
                if (auto kb = reg ? (kbytes_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_kernels_bytes_fork") : nullptr) {
                    g_kprobe_fork = 1;
                    std::thread([kb] { (void) kb(0); g_kprobe_fork = 2; }).detach();
                    return;
                }
            }
        });
    }
    const std::string line = std::string(name) + " = " + value + " (" + why + ")";
    std::lock_guard<std::mutex> lk(g_tok_mu);
    const int64_t t = (int64_t) time(nullptr);
    // the decision goes to the log when it changes (run.py calib reads the engine's pass ceiling from "this call fits the ceiling N" there; the live endpoint shows it only while the server runs)
    for (auto & d : g_decisions) {
        if (d.name == name) {
            // a changed value, or a new reason of the pass size (once per prompt call); not every reason update: some tuners rewrite theirs with live numbers each step
            if (d.value != value || (d.why != why && strcmp(name, "ubatch") == 0)) { { std::string k(name); for (char & ch : k) { if (ch == ' ') { ch = '_'; } } LLAMA_LOG_WARN("DECISION %s: %s (%s)\n", k.c_str(), value, why); } llama_moe_stats_log_fork("DEC", line.c_str()); }
            d.value = value; d.why = why; d.t = t; return;   // the reason follows the live numbers too (a tuner updates it as it measures)
        }
    }
    { std::string k(name); for (char & ch : k) { if (ch == ' ') { ch = '_'; } } LLAMA_LOG_WARN("DECISION %s: %s (%s)\n", k.c_str(), value, why); }
    llama_moe_stats_log_fork("DEC", line.c_str());
    g_decisions.push_back({ name, value, why, t });
}
// Adaptive prompt pass size, one trial per decode call (the passes of a call are split up front, so a call is the finest measurable step).
// Start at min(2048, ceiling) (the ceiling is the pass size the compute buffer was reserved for); every call's tokens/s is kept per size;
// the next call tries the untried neighbour (double first, then half, never below 512); a size is left for a neighbour only when that is
// > 5% faster, so noise does not move it. Every 16 calls the neighbours are forgotten and tried again (the prompt mix may have changed).
// The half (more passes) only with --moe ubadapt-more=1 (user rule 2026-10-22: no call runs more passes than fit; see the cache path below).
uint32_t llama_moe_ubadapt_next_fork(uint32_t n_tokens, uint32_t ceil, int stages) {   // stages: the cards the micro-batch pipeline spans (1: none)
    const bool on = llama_live_opt([]() -> bool { const char * e = moe_opt("ubadapt"); return !e || atoi(e) != 0; });
    const bool more = llama_live_opt([]() -> bool { const char * e = moe_opt("ubadapt-more"); return e && atoi(e) != 0; });
    std::lock_guard<std::mutex> lk(g_tok_mu);
    g_ub_ceil = ceil;
    if (!on || ceil <= 512 || n_tokens < 1024) { g_ub_cur = 0; return ceil; }   // a short prompt is one pass anyway; fewer than 2 passes of the start size measure nothing
    // --moe ub-climb-start=N: the climb's first pass size forced for a sweep (the default stays 2048 until the pass advisor calculates it)
    const uint32_t start = llama_live_opt([]() -> uint32_t { const char * e = moe_opt("ub-climb-start"); const int v = e ? atoi(e) : 0; return v >= 512 ? (uint32_t) v : 2048u; });
    if (g_ub_base == 0 || g_ub_base > ceil) { g_ub_base = std::min<uint32_t>(start, ceil); }
    if (g_ub_cur == 0 || g_ub_cur > ceil) { g_ub_cur = g_ub_base; }
    if (++g_ub_calls_since >= 16) { g_ub_calls_since = 0; const double keep = g_ub_tps.count(g_ub_base) ? g_ub_tps[g_ub_base] : 0; g_ub_tps.clear(); if (keep > 0) { g_ub_tps[g_ub_base] = keep; } }
    uint32_t skip_ub = 0; double skip_tps = 0.0;
    const uint32_t next = ub_climb_step(g_ub_tps, g_ub_base, n_tokens, ceil, more, stages, &skip_ub, &skip_tps);
    if (skip_ub && next == g_ub_cur) {   // the estimate's skip has its own line (logged once while its reason stays)
        char v[16], w[200];
        const uint32_t pb = (n_tokens + next - 1) / next, pn = (n_tokens + skip_ub - 1) / skip_ub;
        snprintf(v, sizeof v, "%u", next);
        snprintf(w, sizeof w, "%u not tried: estimate %.0f t/s against %u's %.0f t/s, %u passes over %d cards fill %.3f against %u passes %.3f", skip_ub, skip_tps, next,
                 g_ub_tps.count(next) ? g_ub_tps[next] : 0.0, pn, stages, pipe_fill(pn, stages), pb, pipe_fill(pb, stages));
        g_tok_mu.unlock();
        llama_moe_decision_fork("ubatch", v, w);
        g_tok_mu.lock();
    }
    if (next != g_ub_cur) {
        char v[16], w[160];
        snprintf(v, sizeof v, "%u", next);
        snprintf(w, sizeof w, "hill-climb from %u (%.0f t/s) after %llu prompt calls, ceiling %u", g_ub_cur, g_ub_tps.count(g_ub_cur) ? g_ub_tps[g_ub_cur] : 0.0, g_pp_calls, ceil);
        g_ub_cur = next;
        g_tok_mu.unlock();
        llama_moe_decision_fork("ubatch", v, w);
        g_tok_mu.lock();
    }
    return g_ub_cur;
}
// Same idea on the expert-cache path, where the pass planner (llama_moe_cache_prefill_ubatch_fork) already picked a size from its compute/upload model.
// The model is not checked against a measurement, and the biggest pass is not always the fastest (a big pass holds cache VRAM and uploads more at once),
// so prompts of a similar size (same power of two) are one experiment: the planned pass count p0 first, then p0+1, p0+2 ... (smaller passes, never bigger
// than the planner allowed: it knows the memory limits). Each call's tokens/s is kept per pass count; a count is left for the next one only when that is
// > 5% faster. Every 16 calls of a bucket the neighbours are forgotten and tried again.
// The trial of more passes runs only with --moe ubadapt-more=1; by default a call runs the planner's pass count. The trial ran the second call of a 12k
// prompt (6080 tokens, the same power of two as the 7660-token first call) as 3 x 2048 instead of the planner's 2 x 3040: 3550 against 3990 prompt t/s
// on that call (Qwen3.6-35B, 3 GiB free per card, warm start, 2026-10-22; b13600 had no trial). Every pass streams the experts again (user rule: no call
// runs more passes than fit).
struct ubc_t { std::map<uint32_t, double> tps; uint32_t p0 = 0, calls = 0; };
static std::map<int, ubc_t> g_ubc;
static std::string g_one_why;   // the reason of the one-pass rule; the finished call appends its speed to it
static int g_ubc_bucket = -1; static uint32_t g_ubc_p = 0, g_ubc_size = 0;
uint32_t llama_moe_ubadapt_cache_fork(uint32_t n_tokens, uint32_t planned, uint32_t ceil) {
    const bool on = llama_live_opt([]() -> bool { const char * e = moe_opt("ubadapt"); return !e || atoi(e) != 0; });
    const bool more = llama_live_opt([]() -> bool { const char * e = moe_opt("ubadapt-more"); return e && atoi(e) != 0; });
    std::lock_guard<std::mutex> lk(g_tok_mu);
    g_ubc_bucket = -1; g_ub_ceil = ceil;
    if (!on || planned < 512 || n_tokens < 1024) { return planned; }
    // ... unless the pass planner capped the call below its length: the pool cannot hold that one pass beside the KV (a 6080-token call run as one pass
    // anyway did not fit on a 3 GiB card and the server retried it with halved batches 20 times, 2445 prompt t/s against 3950, 2026-10-22)
    if (n_tokens <= ceil && planned + 31 >= n_tokens) {   // always ONE pass when the whole prompt fits under the ceiling: every expert uploads once (user rule; MiMo 12k prompt, one pass of 16384 = 3016 prompt t/s)
        const uint32_t one = std::min<uint32_t>(ceil, (n_tokens + 31) / 32 * 32);
        char v[16], w[120]; snprintf(v, sizeof v, "%u", one);
        snprintf(w, sizeof w, "1 pass for %u tokens (this call fits the ceiling %u; planner: %u)", n_tokens, ceil, (n_tokens + planned - 1) / planned);
        g_tok_mu.unlock(); llama_moe_decision_fork("ubatch", v, w); g_tok_mu.lock();
        g_one_why = w;
        g_ub_cur = one;   // what the finished call reports as its pass size
        return one;
    }
    // the fewest passes the ceiling allows (user 2026-12-05: "less passes always": every pass streams the experts again). The pass planner's size model chose
    // more (Qwen4 128k: 4 passes of 11456 under a ceiling of 16384, 3 fit: DECISION pass_count WASTE); the ceiling carries the memory limits, so the pass is
    // the call split evenly into ceil(n / ceil) passes. --moe ubadapt-fewest=0: the planner's size as before
    const bool fewest = llama_live_opt([]() -> bool { const char * e = moe_opt("ubadapt-fewest"); return !e || atoi(e) != 0; });
    if (fewest && ceil >= 512) {
        const uint32_t pmin = (n_tokens + ceil - 1) / ceil;
        const uint32_t size_min = std::min<uint32_t>(ceil, ((n_tokens + pmin - 1) / pmin + 31) / 32 * 32);
        if (size_min > planned) {
            char v[16], w[160]; snprintf(v, sizeof v, "%u", size_min);
            snprintf(w, sizeof w, "%u passes for %u tokens, the fewest under the ceiling %u (the planner's size %u gave %u)", pmin, n_tokens, ceil, planned,
                     (n_tokens + planned - 1) / planned);
            g_tok_mu.unlock(); llama_moe_decision_fork("ubatch", v, w); g_tok_mu.lock();
            planned = size_min;
        }
    }
    int bk = 0; while (n_tokens >> (bk + 1)) { bk++; }   // floor(log2), portable to MSVC
    ubc_t & b = g_ubc[bk];
    const uint32_t p0 = (n_tokens + planned - 1) / planned;
    if (b.p0 != p0 || ++b.calls >= 16) {   // the planner's answer moved (cache state, memory) or time to look again: start over, keep the best
        double keep = 0; uint32_t kp = 0;
        for (auto & kv : b.tps) { if (kv.second > keep) { keep = kv.second; kp = kv.first; } }
        b.tps.clear(); if (b.p0 == p0 && kp) { b.tps[kp] = keep; }
        b.p0 = p0; b.calls = 0;
    }
    uint32_t best = p0; double bt = b.tps.count(p0) ? b.tps[p0] : 0;
    for (auto & kv : b.tps) { if (kv.second > bt * 1.05) { best = kv.first; bt = kv.second; } }
    uint32_t p = best;
    if (more && b.tps.count(best)) {   // the best is measured: the next pass count up, if its passes are not below 512
        const uint32_t q = best + 1;
        if (!b.tps.count(q) && (n_tokens + q - 1) / q >= 512) { p = q; }
    }
    const uint32_t size = p == p0 ? planned : std::min<uint32_t>(ceil, ((n_tokens + p - 1) / p + 31) / 32 * 32);
    g_ubc_bucket = bk; g_ubc_p = p; g_ubc_size = size;
    {   // said on every call, with the numbers behind it: what was measured per pass count and whether this call is a trial
        char v[16], w[220]; snprintf(v, sizeof v, "%u", size);
        std::string meas;
        for (auto & kv : b.tps) { char t[40]; snprintf(t, sizeof t, "%s%up %.0f t/s", meas.empty() ? "" : ", ", kv.first, kv.second); meas += t; }
        snprintf(w, sizeof w, "%u passes for %u tokens (planner: %u)%s%s", p, n_tokens, p0, p != best || !b.tps.count(p) ? ", trying" : ", best", meas.empty() ? "" : (" | " + meas).c_str());
        g_tok_mu.unlock(); llama_moe_decision_fork("ubatch", v, w); g_tok_mu.lock();
    }
    return size;
}
// a prompt call (more than one token) starts: tokens and the pass size it runs with, so GET /moe/stats shows the running call, not the finished one before it
static uint32_t g_live_tokens = 0, g_live_ub = 0, g_live_done = 0, g_live_pass = 0, g_live_passes = 0;   // pass = passes finished so far, passes = how many the call needs at its pass size (run.py shows "pass 2/3")
static int64_t  g_live_t0 = 0, g_live_tp = 0;
static int64_t g_live_a0 = 0, g_live_f0 = 0, g_live_w0 = 0;
static int64_t g_live_c0[4][3] = {};   // per card (link): asked / found / wrong at the end of the previous pass   // the cache's prompt hit counters at the end of the previous pass: a pass's hit rate is the difference
void llama_moe_cache_fill_fork(uint64_t * filled, uint64_t * total);   // src/llama-moecache-fork.cpp
bool llama_moe_cache_staging_counts_fork(int64_t * asked, int64_t * found, int64_t * wrong);
bool llama_moe_cache_staging_card_fork(int k, const char ** name, int64_t * asked, int64_t * found, int64_t * wrong);   // src/llama-moecache-fork.cpp   // src/llama-moecache-fork.cpp
static tok_snap g_pass_snap;   // the counters at the end of the previous pass of the running prompt call (or at its start)
void llama_moe_cache_pass_uploads_fork(int * layers, int * n_layers, double * in_ms, double * beside_ms, double * wait_ms);   // src/llama-moecache-fork.cpp
void llama_moe_prompt_begin_fork(uint32_t n_tokens, uint32_t ubatch) {
    g_pass_snap = tok_snap_now();
    { int a, b; double c, d, e; llama_moe_cache_pass_uploads_fork(&a, &b, &c, &d, &e); }   // the pass counters start with this call
    if (n_tokens > 1) {   // (before g_tok_mu: the cache lock is taken inside, the other code takes it first)
        uint64_t filled, total;
        llama_moe_cache_fill_fork(&filled, &total);
        if (total) { LLAMA_LOG_WARN("%s: prompt call of %u tokens starts with %llu of %llu cache blocks holding an expert (%.0f%%)\n", __func__, n_tokens, (unsigned long long) filled, (unsigned long long) total, 100.0 * filled / total); }
    }
    std::lock_guard<std::mutex> lk(g_tok_mu);
    g_live_tokens = n_tokens; g_live_ub = ubatch; g_live_done = 0; g_live_t0 = g_live_tp = ggml_time_us();
    g_live_pass = 0; g_live_passes = ubatch > 0 ? (n_tokens + ubatch - 1) / ubatch : 1;
    if (!llama_moe_cache_staging_counts_fork(&g_live_a0, &g_live_f0, &g_live_w0)) { g_live_a0 = g_live_f0 = g_live_w0 = 0; }
    for (int k = 0; k < 4; ++k) {
        const char * nm; int64_t ca, cf, cw;
        if (!llama_moe_cache_staging_card_fork(k, &nm, &ca, &cf, &cw)) { break; }
        g_live_c0[k][0] = ca; g_live_c0[k][1] = cf; g_live_c0[k][2] = cw;
    }
}
// what the caller knows of the pass that just ran (its attention kinds, each card's times): the end of that pass's line, once
static std::string g_pass_note;   // under g_tok_mu
void llama_moe_prompt_pass_note_fork(const char * note) { std::lock_guard<std::mutex> lk(g_tok_mu); g_pass_note = note ? note : ""; }
// one pass of the running prompt call finished: tokens done so far
// (one log line per pass, so a run is followed pass by pass and the time of every pass is in the server log)
void llama_moe_prompt_progress_fork(uint32_t done) {
    uint32_t pass, passes, prev, tokens;
    double s_all, s_pass;
    int64_t d_asked = 0, d_found = 0, d_wrong = 0;
    std::string pass_note;
    std::string per_card;   // " | CUDA1: 12% of 90000 found, 3% other card; CUDA0: ..." the pass's lookups card by card
    {
        std::lock_guard<std::mutex> lk(g_tok_mu);
        const int64_t now = ggml_time_us();
        prev = g_live_done; tokens = g_live_tokens;
        g_live_done = done; ++g_live_pass;
        pass = g_live_pass; passes = std::max(g_live_passes, g_live_pass);
        s_all = (now - g_live_t0) / 1e6; s_pass = (now - g_live_tp) / 1e6; g_live_tp = now;
        pass_note.swap(g_pass_note);
        int64_t a, f, w;
        if (llama_moe_cache_staging_counts_fork(&a, &f, &w)) {
            d_asked = a - g_live_a0; d_found = f - g_live_f0; d_wrong = w - g_live_w0;
            g_live_a0 = a; g_live_f0 = f; g_live_w0 = w;
        }
        for (int k = 0; k < 4; ++k) {
            const char * nm; int64_t ca, cf, cw;
            if (!llama_moe_cache_staging_card_fork(k, &nm, &ca, &cf, &cw)) { break; }
            const int64_t da = ca - g_live_c0[k][0], df = cf - g_live_c0[k][1], dw = cw - g_live_c0[k][2];
            g_live_c0[k][0] = ca; g_live_c0[k][1] = cf; g_live_c0[k][2] = cw;
            if (da > 0) { char b[120]; snprintf(b, sizeof b, "%s %s: %.0f%% of %lld found, %.0f%% other card", per_card.empty() ? "" : ";", nm, 100.0 * df / da, (long long) da, 100.0 * dw / da); per_card += b; }
        }
    }
    if (tokens) {
        char hs2[400] = "";   // of the experts this pass asked for: found on the card it needs them on (copied there, upload skipped) / asked of the other card (its layer's cache is there) / the rest comes from RAM
        if (d_asked > 0) { snprintf(hs2, sizeof hs2, ", experts from cache %.0f%% (%lld of %lld asked; %.0f%% belong to the other card's cache, the rest uploaded)", 100.0 * d_found / d_asked, (long long) d_found, (long long) d_asked, 100.0 * d_wrong / d_asked); }
        if (!per_card.empty()) { snprintf(hs2 + strlen(hs2), sizeof hs2 - strlen(hs2), " [%s]", per_card.c_str()); }
        const std::string pass_line = format("prompt pass %u/%u: %u tokens in %.1f s (%.0f t/s)%s, %u of %u done after %.1f s%s%s", pass, passes,
                done - prev, s_pass, s_pass > 0 ? (done - prev) / s_pass : 0.0, hs2, done, tokens, s_all, pass_note.empty() ? "" : "; ", pass_note.c_str());
        LLAMA_LOG_WARN("%s: %s\n", __func__, pass_line.c_str());
        llama_moe_cache_pp_pass_learn_fork(done - prev, s_pass * 1e6);   // the pass teaches its prompt path now, not at the call's end
        void llama_moe_cache_prompt_run_fork(uint32_t cells_left, uint32_t n, double us, uint32_t call_passes);   // llama-moecache-fork.cpp (no header edit)
        llama_moe_cache_prompt_run_fork(tokens - std::min(tokens, prev), done - prev, s_pass * 1e6, done >= tokens ? pass : 0);   // and the pass planner what it cost
        const tok_snap pass_end = tok_snap_now();
        int ul = 0, nl = 0; double in_ms = 0, bs_ms = 0, w_ms = 0;
        llama_moe_cache_pass_uploads_fork(&ul, &nl, &in_ms, &bs_ms, &w_ms);
        // the share of the pass's upload time that ran while the GPU computed: uploads beside the graph less what the host waited for them, over all upload time
        const double up_all = in_ms + bs_ms;
        const std::string ups = nl > 0 ? format(", uploads in %d of %d layers, %.0f%% beside compute (in the graph %.0f ms, beside %.0f ms, waited %.0f ms)", ul, nl,
                up_all > 0 ? 100.0 * std::max(0.0, bs_ms - w_ms) / up_all : 0.0, in_ms, bs_ms, w_ms) : std::string();
        {   // the pass's measured parts beside its PPTRACE line (the planner's estimators are checked part by part: tests/test-estimate-replay-fork.cpp)
            std::string llama_dsplit_card_parts_fork();   // llama-dsplit-fork.cpp (no header edit)
            bool llama_moe_cache_pp_trace_on_fork();
            if (llama_moe_cache_pp_trace_on_fork()) {
                int llama_dsplit_cur_fork(); int llama_lm_phase_fork();   // the dense split this pass ran (1) and the layer-major phase (0 off): the other decisions by call size
                LLAMA_LOG_WARN("moe-cache: PPPARTS pass %u tokens, %.0f us, split %d, layer-major %d; uploads in graph %.2f beside %.2f waited %.2f ms in %d of %d layers; %s; cards%s\n", done - prev, s_pass * 1e6, llama_dsplit_cur_fork(), llama_lm_phase_fork(),
                        in_ms, bs_ms, w_ms, ul, nl, tok_per_token(g_pass_snap, pass_end, done - prev).c_str(), llama_dsplit_card_parts_fork().c_str());
            }
        }
        if (const std::string mp = llama_moe_cache_map_fork(); !mp.empty()) { llama_moe_stats_log_fork("MAP", mp.c_str()); }
        llama_moe_stats_log_fork("PAS", (pass_line + ups + format(", %.2f ms per token; ", done > prev ? s_pass * 1e3 / (done - prev) : 0.0) + tok_per_token(g_pass_snap, pass_end, done - prev)).c_str());
        g_pass_snap = pass_end;
    }
}
// a prompt call (more than one token) finished: tokens, milliseconds
void llama_moe_prompt_done_fork(uint32_t n_tokens, double ms) {
    std::lock_guard<std::mutex> lk(g_tok_mu);
    g_live_tokens = 0;
    if (g_ubc_bucket < 0 && !g_one_why.empty() && ms > 0) {   // the one-pass decision shows what its last call did, so the line moves with every prompt
        char t[96]; snprintf(t, sizeof t, " | last call %u tokens at %.0f t/s", n_tokens, n_tokens / (ms / 1e3));
        for (auto & d : g_decisions) { if (d.name == "ubatch") { d.why = g_one_why + t; d.t = (int64_t) time(nullptr); } }
    }
    ++g_pp_calls; g_pp_tokens = n_tokens; g_pp_ms = ms; g_pp_ub = g_ubc_bucket >= 0 ? g_ubc_size : g_ub_cur;
    if (g_ubc_bucket >= 0 && ms > 0) {   // cache path: tokens/s of this call for the pass count tried
        const double tps = n_tokens / (ms / 1e3);
        double & e = g_ubc[g_ubc_bucket].tps[g_ubc_p];
        e = e > 0 ? 0.5 * e + 0.5 * tps : tps;
        g_ub_tps[g_ubc_size] = e;
        g_ubc_bucket = -1;
    }
    if (g_ub_cur && ms > 0 && n_tokens >= 2 * g_ub_cur) {   // at least 2 passes of the size: a call with a partial tail is not comparable
        const double tps = n_tokens / (ms / 1e3);
        double & e = g_ub_tps[g_ub_cur];
        e = e > 0 ? 0.5 * e + 0.5 * tps : tps;
    }
}
std::string llama_xo_json_fork();   // llama-dsplit-fork.cpp
int llama_moe_stats_json_fork(char * buf, int cap) {
    char b[512];
    std::string o;
    {
        std::lock_guard<std::mutex> lk(g_tok_mu);
        const unsigned long long n = g_tok_n, k = std::min<unsigned long long>(n, 64);
        double w = 0, last = 0;
        for (unsigned long long i = 0; i < k; ++i) { w += g_tok_ring[i]; }
        if (k) { w /= k; last = g_tok_ring[(n - 1) % 64]; }
        snprintf(b, sizeof b, "{\"token_ms\":{\"tokens\":%llu,\"last\":%.3f,\"last64\":%.3f,\"all\":%.3f},", n, last, w, n ? g_tok_sum_ms / n : 0.0);
        o = b;
        if (g_live_tokens) { snprintf(b, sizeof b, "\"live\":{\"tokens\":%u,\"ubatch\":%u,\"done\":%u,\"pass\":%u,\"passes\":%u,\"s\":%.1f},", g_live_tokens, g_live_ub, g_live_done, g_live_pass, g_live_passes, (ggml_time_us() - g_live_t0) / 1e6); o += b; }
        snprintf(b, sizeof b, "\"prompt\":{\"calls\":%llu,\"last_tokens\":%u,\"last_ms\":%.1f,\"last_tps\":%.1f,\"ubatch\":%u,\"ceiling\":%u,\"tps_by_ubatch\":{",
                 g_pp_calls, g_pp_tokens, g_pp_ms, g_pp_ms > 0 ? g_pp_tokens / (g_pp_ms / 1e3) : 0.0, g_pp_ub, g_ub_ceil);
        o += b;
        bool first = true;
        for (auto & kv : g_ub_tps) { snprintf(b, sizeof b, "%s\"%u\":%.1f", first ? "" : ",", kv.first, kv.second); o += b; first = false; }
        o += "}},\"decisions\":[";
        for (size_t i = 0; i < g_decisions.size(); ++i) {
            std::string v = g_decisions[i].value, y = g_decisions[i].why;
            for (char & c : v) { if (c == '"' || c == '\\' || c < ' ') { c = ' '; } }
            for (char & c : y) { if (c == '"' || c == '\\' || c < ' ') { c = ' '; } }
            o += (i ? ",{\"name\":\"" : "{\"name\":\"") + g_decisions[i].name + "\",\"value\":\"" + v + "\",\"why\":\"" + y + "\",\"t\":" + std::to_string(g_decisions[i].t) + "}";
        }
        o += "],";
    }
    o += llama_moe_bw_json_fork() + "," + llama_dsplit_state_json_fork() + "," + llama_moe_cache_map_json_fork() + "," + llama_xo_json_fork() + "}";
    const int len = (int) o.size();
    if (cap <= 0) { return len; }
    const int m = std::min(len, cap - 1);
    memcpy(buf, o.data(), m); buf[m] = 0;
    return m;
}

const char * moe_opt(const char * key) {
    return llama_moe_get_opt(key);
}

// One reader, with the default in it. The graph builder, the cache and the dense split each froze their own copy at their first read, and the graph builder's
// was taken before common.cpp wrote the default into the options: it built the staged dense split while the cache streamed (2026-11-14, GLM two-card, own state:
// every expert layer's card chain sat in the graph unread, a 58 GiB probe for a 7-8 GiB graph, prompt passes capped at 3776 tokens). With the default here, the
// moment of the first read cannot change the answer; an explicit --moe staging=N is in the options from the argument parse on.
bool moe_no_staging() {
    const bool v = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("staging"); return !e || atoi(e) == 0; });
    return v;
}

// the stem of the research files of one run: model file name without .gguf and split suffix, --moe tag=NAME, start time; the same for every log of the process
std::string moe_run_stem(const std::string & section) {
    static std::string stem;
    if (!stem.empty()) {
        return stem;
    }
    std::string f = section.substr(0, section.find(' '));   // the section is "<file name> <size>"
    for (char & c : f) { if (c == ',' || c == '\n') { c = '_'; } }
    if (f.size() > 5 && f.compare(f.size() - 5, 5, ".gguf") == 0) { f.resize(f.size() - 5); }
    if (const size_t sp = f.find("-0000"); sp != std::string::npos && f.find("-of-", sp) != std::string::npos) { f.resize(sp); }
    for (char & c : f) { if (!isalnum((unsigned char) c) && c != '.' && c != '-' && c != '_') { c = '_'; } }
    char ts[32];
    const time_t now = time(nullptr);
    struct tm tmv;
#ifdef _WIN32
    localtime_s(&tmv, &now);
#else
    localtime_r(&now, &tmv);
#endif
    strftime(ts, sizeof ts, "%Y%m%d-%H%M%S", &tmv);
    std::string tag = moe_opt("tag") ? moe_opt("tag") : "";
    for (char & c : tag) { if (!isalnum((unsigned char) c) && c != '-' && c != '_') { c = '_'; } }
    stem = f + (tag.empty() ? std::string() : "." + tag) + "." + ts;
    return stem;
}

// where a research log goes: the --moe logdir=DIR directory, else the working directory
std::string moe_log_file(const char * name) {
    const char * d = moe_opt("logdir");
    return d && d[0] ? std::string(d) + "/" + name : std::string(name);
}
