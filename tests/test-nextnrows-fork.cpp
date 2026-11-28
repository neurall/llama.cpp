// fork: h_nextn tail rows (src/llama-nextnrows-fork.h): writer and reader agree, every kept row in range
#include "../src/llama-nextnrows-fork.h"
#include <cstdio>
#include <vector>
static int n_failed = 0;
static void report(const char * what, bool ok) { printf("  %-62s %s\n", what, ok ? "OK" : "FAILED"); n_failed += !ok; }
int main() {
    // Qwen3.8 12k (2026-11-28): calls of 9216 (2 passes of 4608), 4566 and 13786 tokens; the draft keeps R = 512 rows (its catch-up pass)
    const int64_t R = 512, n_seq = 1, n_batch = 32768;
    const int64_t rows = h_nextn_tail_rows(n_batch, R, n_seq);
    report("buffer of R + spare + seq rows", rows == R + 1 + n_seq);
    for (int64_t n_call : { 9216, 4566, 13786, 3, 1 }) {
        bool in_range = true, last_ok = true;
        std::vector<int> hits(rows, 0);
        for (int64_t i = 0; i < n_call; ++i) {
            const int64_t r = h_nextn_tail_row(i, n_call, R);
            in_range = in_range && r >= 0 && r < rows;
            if (r < R) { hits[r]++; }
        }
        // the reader's last rows: token k of the call at row k - base
        const int64_t base = n_call > R ? n_call - R : 0;
        for (int64_t k = std::max<int64_t>(0, n_call - R); k < n_call; ++k) { last_ok = last_ok && h_nextn_tail_row(k, n_call, R) == k - base; }
        bool once = true; for (int64_t r = 0; r < std::min(R, n_call); ++r) { once = once && hits[r] == 1; }
        char w[96]; snprintf(w, sizeof w, "call of %lld: every row in range, last %lld rows once each", (long long) n_call, (long long) std::min(R, n_call));
        report(w, in_range && last_ok && once);
    }
    report("R 0 keeps the batch index", h_nextn_tail_row(9000, 13786, 0) == 9000 && h_nextn_tail_base(n_batch, 0) == n_batch);
    report("caller's rows start behind the spare row", h_nextn_tail_base(n_batch, R) == R + 1);
    // the old rule (batch index into a buffer of R rows) writes out of range
    bool old_ok = true; for (int64_t i = 0; i < 13786; ++i) { old_ok = old_ok && i < rows; }
    printf("  old rule (batch index) into %lld rows: %s\n", (long long) rows, old_ok ? "in range" : "OUT OF RANGE (the reason for the 32769-row buffer)");
    if (n_failed) { printf("%d tests failed\n", n_failed); return 1; }
    printf("All tests passed\n"); return 0;
}
