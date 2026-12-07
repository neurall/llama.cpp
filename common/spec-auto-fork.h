#pragma once
// fork: the draft a start uses, picked by measurement (user 2026-12-07: "make draft use an automatic measured planner decision if compatible draft files
// are found in the same dir on start"). Pure rules, no file or GPU access: tests/test-spec-auto-fork.cpp.
//
// Candidates: every GGUF beside the target that is a draft for it (spec_auto_compatible), the target's own MTP layers ("mtp"), and no draft ("none").
// Each start runs one candidate and records its decode time per token at the end of each request (the state file, one key per target, GPU set and
// candidate). The pick: a candidate never measured first (in the order given: drafts before "none", so a new draft file gets its run), then the one with
// the lowest recorded time per token. A draft that does not pay loses to "none" by its own numbers, not by a size guess.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct spec_auto_meta {
    std::string arch;          // general.architecture
    int64_t     n_embd   = 0;  // <arch>.embedding_length (0: unknown)
    int64_t     n_vocab  = 0;  // tokenizer.ggml.tokens entries (0: unknown)
    uint64_t    bytes    = 0;  // file size (all shards)
    bool        mtp      = false;   // holds nextn layers (an MTP head, or a model with built-in MTP)
    bool        dflash   = false;   // a DFlash family draft (DSpark, DFlash)
};

// a draft for this target: the same vocabulary, small next to the target (a head or a small model, not another full model in the same directory),
// and of a kind the engine drafts with. An MTP head also needs the target's width (its input is the target's hidden state)
static inline bool spec_auto_compatible(const spec_auto_meta & tgt, const spec_auto_meta & d) {
    if (!(d.mtp || d.dflash)) { return false; }
    if (tgt.n_vocab <= 0 || d.n_vocab != tgt.n_vocab) { return false; }
    if (tgt.bytes == 0 || d.bytes * 4 > tgt.bytes) { return false; }   // over a quarter of the target: another model, not its draft
    if (d.mtp && !d.dflash && tgt.n_embd > 0 && d.n_embd > 0 && d.n_embd != tgt.n_embd) { return false; }
    return true;
}

struct spec_auto_rec { double ms_tok = 0; int n = 0; };   // decode ms per generated token over n recorded requests
static inline spec_auto_rec spec_auto_rec_parse(const char * s) {
    spec_auto_rec r;
    if (s && *s) { char * e = nullptr; r.ms_tok = strtod(s, &e); if (e && *e) { r.n = atoi(e); } }
    return r;
}
static inline std::string spec_auto_rec_str(const spec_auto_rec & r) {
    char b[64]; snprintf(b, sizeof b, "%.4f %d", r.ms_tok, r.n); return b;
}
// a request's time per token into the record: the mean over the requests recorded (requests with few tokens say little: the caller skips them)
static inline spec_auto_rec spec_auto_rec_add(spec_auto_rec r, double ms_tok) {
    if (!(ms_tok > 0)) { return r; }
    r.ms_tok = (r.ms_tok * r.n + ms_tok) / (r.n + 1);
    r.n++;
    return r;
}

// the pick: index into names. recs[i]: the record of names[i] (n == 0: never measured)
static inline size_t spec_auto_pick(const std::vector<std::string> & names, const std::vector<spec_auto_rec> & recs) {
    for (size_t i = 0; i < names.size() && i < recs.size(); ++i) { if (recs[i].n == 0) { return i; } }
    size_t best = 0;
    for (size_t i = 1; i < names.size() && i < recs.size(); ++i) { if (recs[i].ms_tok < recs[best].ms_tok) { best = i; } }
    return best;
}
