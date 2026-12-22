#pragma once

// fork: the op_params slots the fork gives a meaning of its own, one constant per slot, and the only setters and readers of them.
//
// Upstream gave slots the fork used a meaning of its own three times: MUL_MAT slot 1 (the Hadamard hint, which a MUL_MAT slice of our
// MUL_MAT_ID inherits: segfault, 2026-11-24), MUL_MAT_ID slot 3 (the src1 precision, where our expert range was) and FLASH_ATTN_EXT slot 5
// (the indexed bias flag, where our sparse gate was: no CUDA kernel, abort at load, 2026-11-26). So:
// - fork/op-slot-check (run it against the upstream commit before merging it) fails when upstream code reads or writes a slot listed here for
//   the same op, or when fork code writes a slot of an op that is not listed here;
// - tests/test-op-slots-fork.cpp sets every slot listed here through the setter below and checks that upstream's accessors of the op still
//   read their defaults and that the fork's reader gets the value back.
// - the fork's slots of upstream's ops count down from the top (15, the last of GGML_MAX_OP_PARAMS / 4): upstream fills an op's slots from 0
//   (its one top slot so far: ROPE's offset, 15), and the fork folds what it can into one slot (MUL_MAT_ID: the zero-first flag and the range).
// A MUL_MAT_ID's op_params reach the MUL_MAT slices a backend cuts from it (ggml_cuda_mul_mat_id copies the tensor): ggml_fork_mm_slice_params clears
// the fork's slots there. A new fork slot: a constant, an entry in ggml_fork_op_slots, a setter and a reader here, a case in the test.

#include "ggml.h"
#include "ggml-fork.h"   // fork API

#define GGML_FORK_SLOT_FA_SPARSE_MIN     15 // FLASH_ATTN_EXT: the K/V length from which a sparse attention gathers (0: the backend's own rule)
#define GGML_FORK_SLOT_MMID_FLAGS        15 // MUL_MAT_ID: bits 0-14 and 15-29 the card's expert range [lo, hi) of the multi-GPU prompt split (hi <= lo: all),
                                            // bit 30: ids may be -1 (an expert this card does not compute), the output is zeroed first
#define GGML_FORK_SLOT_MMID_CACHE_ABSENT 14 // MUL_MAT_ID with a host table (GGML_FORK_MMID_SRC_TABLE): the table's value of an expert not on the card (any
                                            // int32: INT32_MIN or the cache's slot count)
#define GGML_FORK_SLOT_MASK_N_KV         15 // the KQ mask input (GGML_OP_NONE): the cells its graph's K/V views cover (can_reuse_kq_mask); not 0, which
                                            // upstream's own NONE nodes use (hexagon fences)
#define GGML_FORK_SLOT_KV_ROT           14 // a KV cache layer tensor (GGML_OP_NONE, or GGML_OP_VIEW of a kv-tail record): K 1 plain, 2 rotated (Hadamard); V 3 plain, 4 rotated; 0 not a cache;
                                            // set by every read and write of the layer, checked by the scheduler's rotation trace (pairs)
#if GGML_MAX_OP_PARAMS / 4 != 16
#error "the fork's op_params slots count down from 15: GGML_MAX_OP_PARAMS changed, move them to its top"
#endif
#define GGML_FORK_SLOT_BELL_PTR          0  // MOE_BELL, MOE_ROWS (fork ops): the struct ggml_bell pointer, two slots
#define GGML_FORK_SLOT_BELL_COUNT_ONLY   2  // MOE_BELL: count only (every expert of the layer in its slots): slots and picks, no sequence

// fork: the src slots the expert cache gives a MUL_MAT_ID, counted down from the top: upstream fills srcs from the bottom (its MUL_MAT_ID takes src[3] and
// src[4] for the quant scales since a38695013, ggml_mul_mat_id_ext / ggml_get_src_scale, where the fork's table and predictor were). fork/op-slot-check fails
// when upstream code reads or writes one of these slots of a MUL_MAT_ID.
#define GGML_FORK_MMID_SRC_TABLE (GGML_MAX_SRC - 1)  // the host chain's skip table (expert -> card block, or the absent value); a cache chain's picks by expert (sel)
#define GGML_FORK_MMID_SRC_AUX   (GGML_MAX_SRC - 2)  // a cache chain's table expert -> block (dev_table); the host chain's predictor hand-off
#define GGML_FORK_MMID_SRC_PICKS (GGML_MAX_SRC - 3)  // every pick of the layer (ids_all), for the observer
#define GGML_FORK_MMID_SRC_PROBS (GGML_MAX_SRC - 4)  // the router's probabilities (policy r)
#if GGML_MAX_SRC - 4 <= 4
#error "the fork's MUL_MAT_ID src slots meet upstream's (src[0..4]: as, b, ids, scale_as, scale_b)"
#endif
// The only setter of these slots: a product with upstream's in-op scale (src[3], src[4]: ggml_mul_mat_id_ext) cannot take them, its scale pass gathers the
// scale by src[2], which holds card blocks on the cache's products (the fork scales them after the product: moe_mul_mat_id_fork, moe_expert_scale_fork)
static inline void ggml_fork_mmid_set_src(struct ggml_tensor * t, int slot, struct ggml_tensor * v) {
    GGML_ASSERT(t->op == GGML_OP_MUL_MAT_ID && t->src[3] == NULL && t->src[4] == NULL);
    t->src[slot] = v;
}

// Reviewed overlaps, printed by fork/op-slot-check instead of failed (fork op, slot, upstream op whose accesses are reviewed, why), one line each:
// "op-slot-reviewed: OP SLOT UPSTREAM_OP why". None since the slots moved to the top (MUL_MAT_ID 1, MUL_MAT's hint: gone with the zero-first flag).

struct ggml_fork_op_slot {
    enum ggml_op op;
    int          slot;
    int          width; // slots taken
    const char * name;
};

// every slot above, for fork/op-slot-check and the test (a function, not a table in the header: no unused-variable warnings)
static inline const struct ggml_fork_op_slot * ggml_fork_op_slots(int * n) {
    static const struct ggml_fork_op_slot slots[] = {
        { GGML_OP_FLASH_ATTN_EXT, GGML_FORK_SLOT_FA_SPARSE_MIN,     1, "fa_sparse_min"     },
        { GGML_OP_MUL_MAT_ID,     GGML_FORK_SLOT_MMID_FLAGS,        1, "mmid_flags"        },
        { GGML_OP_MUL_MAT_ID,     GGML_FORK_SLOT_MMID_CACHE_ABSENT, 1, "mmid_cache_absent" },
        { GGML_OP_NONE,           GGML_FORK_SLOT_MASK_N_KV,         1, "mask_n_kv"         },
        { GGML_OP_NONE,           GGML_FORK_SLOT_KV_ROT,            1, "kv_rot"            },
        { GGML_OP_VIEW,           GGML_FORK_SLOT_KV_ROT,            1, "kv_rot"            },
        { GGML_OP_MOE_BELL,       GGML_FORK_SLOT_BELL_PTR,          2, "bell_ptr"          },
        { GGML_OP_MOE_BELL,       GGML_FORK_SLOT_BELL_COUNT_ONLY,   1, "bell_count_only"   },
        { GGML_OP_MOE_ROWS,       GGML_FORK_SLOT_BELL_PTR,          2, "bell_ptr"          },
    };
    *n = (int) (sizeof(slots)/sizeof(slots[0]));
    return slots;
}

// FLASH_ATTN_EXT (the setter is ggml_flash_attn_ext_set_sparse_min)
static inline int32_t ggml_fork_fa_sparse_min(const struct ggml_tensor * t) { return t->op_params[GGML_FORK_SLOT_FA_SPARSE_MIN]; }

// MUL_MAT_ID (the flags slot: range in bits 0-29, 15 bits an end, the zero-first flag in bit 30; 0 = all experts, no -1 ids)
#define GGML_FORK_MMID_RANGE_MAX 0x7fff   // the largest expert index a range end holds
#define GGML_FORK_MMID_NEG_BIT   (1 << 30)
static inline void    ggml_fork_mmid_set_neg_ids(struct ggml_tensor * t)       { t->op_params[GGML_FORK_SLOT_MMID_FLAGS] |= GGML_FORK_MMID_NEG_BIT; }
static inline int32_t ggml_fork_mmid_neg_ids(const struct ggml_tensor * t)     { return (t->op_params[GGML_FORK_SLOT_MMID_FLAGS] & GGML_FORK_MMID_NEG_BIT) != 0; }
static inline void    ggml_fork_mmid_set_range(struct ggml_tensor * t, int32_t lo, int32_t hi) {
    GGML_ASSERT(lo >= 0 && hi >= 0 && lo <= GGML_FORK_MMID_RANGE_MAX && hi <= GGML_FORK_MMID_RANGE_MAX);
    t->op_params[GGML_FORK_SLOT_MMID_FLAGS] = (t->op_params[GGML_FORK_SLOT_MMID_FLAGS] & GGML_FORK_MMID_NEG_BIT) | lo | (hi << 15);
}
static inline int32_t ggml_fork_mmid_range_lo(const struct ggml_tensor * t)    { return t->op_params[GGML_FORK_SLOT_MMID_FLAGS] & GGML_FORK_MMID_RANGE_MAX; }
static inline int32_t ggml_fork_mmid_range_hi(const struct ggml_tensor * t)    { return (t->op_params[GGML_FORK_SLOT_MMID_FLAGS] >> 15) & GGML_FORK_MMID_RANGE_MAX; }
static inline void    ggml_fork_mmid_set_cache_absent(struct ggml_tensor * t, int32_t v) { t->op_params[GGML_FORK_SLOT_MMID_CACHE_ABSENT] = v; }
static inline int32_t ggml_fork_mmid_cache_absent(const struct ggml_tensor * t) { return t->op_params[GGML_FORK_SLOT_MMID_CACHE_ABSENT]; }

// a MUL_MAT slice of a MUL_MAT_ID (its op_params copied, op set to MUL_MAT): the fork's MUL_MAT_ID slots mean nothing on a MUL_MAT, a slot upstream gives
// a MUL_MAT must not read them (when the zero-first flag sat in slot 1, a MUL_MAT read it as GGML_HINT_SRC0_IS_HADAMARD: the FWHT with no src[0], 2026-11-24)
static inline void ggml_fork_mm_slice_params(struct ggml_tensor * slice) {
    slice->op_params[GGML_FORK_SLOT_MMID_FLAGS]        = 0; // op-slot: MUL_MAT_ID (the slice still carries them)
    slice->op_params[GGML_FORK_SLOT_MMID_CACHE_ABSENT] = 0; // op-slot: MUL_MAT_ID
}

// the KQ mask input
static inline void    ggml_fork_mask_set_n_kv(struct ggml_tensor * t, int32_t n_kv) { t->op_params[GGML_FORK_SLOT_MASK_N_KV] = n_kv; } // op-slot: NONE
static inline int32_t ggml_fork_mask_n_kv(const struct ggml_tensor * t)              { return t->op_params[GGML_FORK_SLOT_MASK_N_KV]; } // op-slot: NONE
