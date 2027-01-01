#pragma once

// Fork: dense split of a prompt pass over several GPUs (see llama-dsplit-fork.cpp for the reasoning).

#include "ggml.h"
#include "ggml-backend.h"

#include <string>
#include <utility>
#include <vector>

struct llama_model;

// --moe dense-split=1: copies the dense (non-expert) weights of every trunk layer once to every other GPU, at load. Nothing when the option is off or
// fewer than two GPUs hold layers.
void llama_dsplit_mirror_build_fork(llama_model & model);   // also gives every copy the precision rule of its original (model.prec_policy)
void llama_dsplit_mirror_free_fork(const llama_model & model);

// true when the copies exist and have memory (the graph builder may cut a prompt pass into token ranges)
bool llama_dsplit_ready_fork(const llama_model & model);

// --moe mirror-pool (default with the compute alias): the copies live at the start of each card's expert pool buffer, in the blocks a prompt pass that
// splits borrows; decode never reads them, so there those blocks hold experts. place: once, at the first decode, with the pool buffers of the cards
// (llama_moe_cache_alias_buffers_fork); a card without a pool, or whose copies would take more than half of it, gets a buffer of its own.
struct llama_moe_alias_buf_fork;
void   llama_dsplit_mirror_place_fork(const llama_model & model, const std::vector<llama_moe_alias_buf_fork> & pools);
// bytes at the start of dev's pool the graph being built keeps for the copies (0: it does not split, or the copies are not in the pool): its tensors go behind.
// reserve: the worst case of a new scheduler (a pass that splits), whatever the graph being built is
size_t llama_dsplit_mirror_offset_fork(const llama_model & model, ggml_backend_dev_t dev, bool reserve);
// the copies of dev that must be filled before the graph being built runs (original, copy); they count as filled from now on. Empty: nothing to do.
std::vector<std::pair<ggml_tensor *, ggml_tensor *>> llama_dsplit_mirror_take_upload_fork(const llama_model & model, ggml_backend_dev_t dev);
// a graph that does not split is placed over dev's copies: they have to be filled again before the next split
void   llama_dsplit_mirror_invalidate_fork(const llama_model & model, ggml_backend_dev_t dev);
// the speculative draft's compute area took the first `front` bytes of dev's pool: dev's copies move behind it (filled again before the next split)
void   llama_dsplit_mirror_shift_fork(ggml_backend_dev_t dev, size_t front);

// llama-arch.cpp: its token ranges run in the replay layout of a rollback for a draft
bool llm_arch_ranges_replay_fork(llm_arch arch);

// the copy of weight t on device dev; t itself when t lives on dev or has no copy (routed experts, tensors in host memory)
ggml_tensor * llama_dsplit_mirror_fork(const llama_model & model, ggml_tensor * t, ggml_backend_dev_t dev);

// a layer as seen from card dev: every dense weight replaced by its copy there (llama_layer holds tensor pointers only)
struct llama_layer;
llama_layer llama_dsplit_layer_fork(const llama_model & model, const llama_layer & l, ggml_backend_dev_t dev);

// the split planner (see llama-dsplit-fork.cpp): for prompt passes of n_tokens, does the second card pay, and with which start shares. valid = it could be
// computed (a measured compute per token exists, two GPUs).
struct llama_dsplit_plan_fork {
    bool   valid      = false;
    bool   split      = false;   // the split beats one card by more than 5%
    double share      = 0.55;    // tokens of the first range (the card with the slower link)
    double t_one_ms   = 0.0;
    double t_split_ms = 0.0;
    double t_raw_ms   = 0.0;   // the split's modelled time before the learned factor and before the one-off copy and refill terms
    double t_add_ms   = 0.0;   // those one-off terms (not scaled by the factor, and not part of what the factor is learned from)
    double t_rawx_ms  = 0.0;   // the same pass as "dense split + experts": the experts at fx over the cards (dsxn_split_x_us), 0 = not modelled
    std::vector<double> fx;    // that mode's expert share per card, in range order (the expert card last)
    bool   home       = false;   // the dense split alone: each layer's experts on the card that holds them (dsxn_split_home), else all on the expert card
    double t_rawl_ms  = 0.0;   // "dense split + experts by whole layers" at its best K (dsxn_split_layers_us), 0 = not modelled
    int    xl_K       = 0;     // that K: the helper takes every expert of the K MoE layers it holds most of
};
llama_dsplit_plan_fork llama_dsplit_plan_get_fork(const llama_model & model, int64_t n_tokens);
// --moe split-experts: -1 auto (planner + tuner), 0 dense split only (helpers hold no experts), 1 dense split plus experts (link-ratio start + controller)
int llama_dsplit_experts_mode_fork();
int llama_dsplit_experts_mode_set_fork();   // the switch as given, the force window not applied
// --moe force-from=Y,force-len=N (tokens of the prompt call; 0 = no bound): a forced option (pp-path, dense-split=1, split-experts=1, layer-major) holds only for
// calls of Y..Y+N tokens, the planner decides the others. Many options gain only past some call size and lose again past a larger one.
static inline bool force_window_in(double from, double to, double n) { return (from <= 0.0 || n >= from) && (to <= 0.0 || n <= to); }
// Crossover records (in memory, written to stats.log only at the request's end, -dbg runs only): one per prompt call and decision kind, its
// pick and time; tools/crossover_db.py reads the XOC lines (and the server log where there are none).
void llama_xo_rec_fork(const char * kind, int64_t tokens, const std::string & pick, bool forced, double us);   // a decision of a call (us 0: added by its passes)
void llama_xo_add_us_fork(const char * kind, double us);   // a pass of the last call of that kind
void llama_xo_flush_fork();                                 // the request ended: one XOC line per call to stats.log
std::string llama_xo_json_fork();                           // /moe/stats: "calls" and "crossovers"
void llama_force_window_call_fork(int64_t n_tokens);   // the call being decided (llama_context::decode)
bool llama_force_window_now_fork();                     // the call is inside the window (always, without force-from / force-len)
// --moe split-f16: how the hidden states and the experts' sums cross between the cards. 0: f32 both ways; 1: f16 both ways; 2 (split-f16=in): f16 to the
// card that computes the experts, f32 back (see llama-dsplit-fork.cpp)
int llama_dsplit_hop_mode_fork();
// the helper's share of the tokens from the plan of that pass size (-1: no plan)
double llama_dsplit_plan_share_fork(int64_t n_tokens);
// the helper's share of layer il's experts from the plan of that pass size (-1: no plan)
double llama_dsplit_plan_helper_f_fork(int il, int64_t n_tokens);

// --moe dense-split=auto: which configuration a prompt pass of n_tokens runs in, chosen from measured pass times (see llama-dsplit-fork.cpp).
// Called before the graph of a pass is built; returns true when the choice differs from the one the last graph was built with (the graph must be rebuilt).
bool llama_dsplit_decide_fork(const llama_model & model, int64_t n_tokens);
// --moe ds-check=2: the choice every pass of the current prompt call takes (-1: the planner's), set per call by the context
void llama_dsplit_rot_set_fork(int choice);
// the choice for the graph being built: -1 not managed (option off, no copies, a pass under 64 tokens), 0 one card, 1 split over the cards (dense and experts)
int  llama_dsplit_cur_fork();
// the graphs reserved at context creation are sized for the split (the larger graph) whenever the split may be used
void llama_dsplit_reserve_fork(const llama_model & model);
// wall time of the prompt tokens evaluated since the last report (llama_context::synchronize)
void llama_dsplit_report_fork(int64_t n_tokens, int64_t us);

// The last cols tokens of a range's projection x [channels, tokens, seqs], time first [cols, channels, seqs]: the next range's conv window, or what the memory keeps of the pass. Taken
// from x, not from joined (the window in front of x): the next card does not wait for this card's join, and join, convolution and SiLU, read by nobody else, run in one launch
// (ggml-cuda fusion.cu, ggml_cuda_try_fuse_ssm_conv_range_fork). --moe conv-tiles=0|1: from the join, as before (llama_ds_conv_apart_fork false)
bool          llama_ds_conv_apart_fork();
ggml_tensor * llama_ds_conv_tail_fork(ggml_context * ctx, ggml_tensor * x, ggml_tensor * joined, int64_t cols);
