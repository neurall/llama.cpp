// Wrong guesses must leave no trace: a text fed token by token, and the same text with wrong drafts verified and taken back in between, give the same
// probabilities. Needs a real model with recurrent layers (-m), so it is run by hand: UNDO_TEXT=FILE ... -m MODEL --spec-type ngram-mod
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "llama-cpp.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

struct tok_res { double nll = 0.0; int top = 0; };

static tok_res read_row(llama_context * ctx, int row, int n_vocab, llama_token next) {
    const float * l = llama_get_logits_ith(ctx, row);
    tok_res r;
    float mx = l[0];
    for (int i = 1; i < n_vocab; ++i) { if (l[i] > mx) { mx = l[i]; r.top = i; } }
    double s = 0.0;
    for (int i = 0; i < n_vocab; ++i) { s += std::exp((double) l[i] - mx); }
    r.nll = std::log(s) - ((double) l[next] - mx);
    return r;
}

enum feed_t { SINGLE, WRONG, RIGHT };

// the text from position n0 on; every third step carries 1, 2, 4 or 8 drafts: wrong ones are taken back, right ones are kept
static bool run(llama_context * ctx, const std::vector<llama_token> & t, int n0, feed_t mode, std::vector<tok_res> & out) {
    const int n = (int) t.size(), n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    {
        common_batch b(ctx);
        for (int i = 0; i < n0; ++i) { b.add(t[i], i, 0, i + 1 == n0); }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { return false; }
    }
    out.assign(n, {});
    static const int SZ[4] = { 1, 2, 4, 8 };
    for (int i = n0, step = 0; i + 1 < n; ++step) {
        int d = mode != SINGLE && step % 3 == 2 ? SZ[(step / 3) % 4] : 0;
        if (i + d + 1 >= n) { d = 0; }
        common_batch b(ctx);
        b.add(t[i], i, 0, true);
        for (int k = 1; k <= d; ++k) { b.add(mode == RIGHT ? t[i + k] : t[(i * 7 + k * 13) % n], i + k, 0, true); }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { return false; }
        const int kept = mode == RIGHT ? d : 0;
        for (int k = 0; k <= kept; ++k) { out[i + k] = read_row(ctx, k, n_vocab, t[i + k + 1]); }
        i += kept + 1;
        if (d > kept && !llama_memory_seq_rm(mem, 0, i, -1)) { fprintf(stderr, "seq_rm failed at %d\n", i); return false; }
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) { return 1; }
    params.sampling.backend_sampling = false;   // else llama_get_logits_ith gives the card's sorted candidates, not one value per token
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) { return 1; }
    const char * path = std::getenv("UNDO_TEXT");
    std::ifstream f(path ? path : "");
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const auto toks = common_tokenize(ctx, text, true);
    const int n0 = 32, n = (int) toks.size();
    printf("undo rows %u, %d tokens\n", llama_n_rs_seq(ctx), n);
    if (llama_n_rs_seq(ctx) < 8 || n < 200) { printf("SKIP: needs 8 undo rows and 200 tokens\n"); return 0; }
    struct arm { const char * name; feed_t mode; };
    const arm arms[] = { { "single tokens", SINGLE }, { "single tokens again", SINGLE }, { "right drafts kept", RIGHT }, { "wrong drafts taken back", WRONG }, { "wrong drafts again", WRONG } };
    std::vector<tok_res> ref, cur;
    double ppl_one = 0.0, off_right = 0.0, off_wrong = 0.0;   // perplexity decides
    for (const arm & a : arms) {
        if (!run(ctx, toks, n0, a.mode, cur)) { printf("%s: FAILED to decode\n", a.name); return 1; }
        if (ref.empty()) { ref = cur; }
        double nll = 0.0, third[3] = {};
        int flips = 0, cnt[3] = {};
        for (int i = n0; i + 1 < n; ++i) {
            const int b = std::min(2, (i - n0) * 3 / (n - n0));
            nll += cur[i].nll; third[b] += std::fabs(cur[i].nll - ref[i].nll); cnt[b]++;
            flips += cur[i].top != ref[i].top;
        }
        const double d = (third[0] + third[1] + third[2]) / (n - n0 - 1);
        const double ppl = std::exp(nll / (n - n0 - 1));
        if (!std::isfinite(ppl)) {
            printf("%s: a token without a finite probability\n", a.name);
            return 1;
        }
        printf("%-24s perplexity %.4f  mean |difference| %.6f (thirds %.6f %.6f %.6f)  other first choice %d of %d\n", a.name, ppl, d,
               third[0] / cnt[0], third[1] / cnt[1], third[2] / cnt[2], flips, n - n0 - 1);
        fflush(stdout);
        if (ppl_one == 0.0) { ppl_one = ppl; }
        if (a.mode == RIGHT) { off_right = std::fabs(ppl / ppl_one - 1.0); }
        if (a.mode == WRONG) { off_wrong = std::max(off_wrong, std::fabs(ppl / ppl_one - 1.0)); }
    }
    // right drafts change only the rounding (wider batches): wrong ones may not change more than about that
    const bool ok = off_wrong <= std::max(3.0 * off_right, 1e-3);   // two builds of equal code differ by up to 0.03 %
    printf("%s: perplexity moved by %.3f%% with wrong drafts, %.3f%% with right drafts\n", ok ? "OK" : "FAIL", 100.0 * off_wrong, 100.0 * off_right);
    return ok ? 0 : 1;
}
