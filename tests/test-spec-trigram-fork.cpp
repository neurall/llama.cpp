// the lookup draft's on/off rule (common/spec-trigram-fork.h): on only when the lookup would have guessed enough generated tokens to pay the spec path's
// cost with a margin; off on text that does not repeat, off on text that repeats trigrams with other continuations, again off when the copying stops
#include "../common/spec-trigram-fork.h"
#include <cassert>
#include <cstdio>
#include <random>
static int unbuf = (setvbuf(stdout, nullptr, _IONBF, 0), 0);

static const double COST = 0.17;   // Inkling: 12.3 vs 10.5 ms a 1-row round

int main() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> vocab(0, 150000);

    // 1. fresh text (no copy of anything): never on, over 2000 tokens
    {
        spec_trigram_fork m(COST);
        for (int i = 0; i < 500; ++i) { m.history(vocab(rng)); }
        int ons = 0;
        for (int i = 0; i < 2000; ++i) { m.gen(vocab(rng)); ons += m.on(); }
        printf("fresh text: rate %.2f, on in %d of 2000 steps\n", m.rate(), ons);
        assert(ons == 0);
    }

    // 2. prose-like text from a small vocabulary (2000 words, so a trigram repeats by chance now and then): stays off
    {
        spec_trigram_fork m(COST);
        std::uniform_int_distribution<int32_t> words(0, 1999);
        for (int i = 0; i < 500; ++i) { m.history(words(rng)); }
        int ons = 0;
        for (int i = 0; i < 2000; ++i) { m.gen(words(rng)); ons += m.on(); }
        printf("small-vocabulary prose: rate %.2f, on in %d of 2000 steps\n", m.rate(), ons);
        assert(ons == 0);
    }

    // 2b. repeated trigrams with other continuations: "7 8 9 10 x" with a fresh x each time. 2 of 5 tokens end a trigram seen before (0.40, over
    //     2 x 0.17: a bare-repeat rule would switch on), but only 1 of 5 is guessed (10 after "7 8 9"): stays off
    {
        spec_trigram_fork m(COST);
        int ons = 0;
        for (int i = 0; i < 2000; ++i) { m.gen(i % 5 == 4 ? vocab(rng) : 7 + i % 5); ons += m.on(); }
        printf("repeated trigrams, other continuations: rate %.2f, on in %d of 2000 steps\n", m.rate(), ons);
        assert(ons == 0);
    }

    // 3. not before a full window: a reply that copies the prompt from its first token is still off for its first 99 tokens
    std::vector<int32_t> src(800);
    for (auto & t : src) { t = vocab(rng); }
    {
        spec_trigram_fork m(COST);
        for (int32_t t : src) { m.history(t); }
        for (int i = 0; i < 99; ++i) { m.gen(src[i]); assert(!m.on()); }
        m.gen(src[99]);
        printf("copy of the prompt: after 100 tokens rate %.2f, on %d\n", m.rate(), (int) m.on());
        assert(m.on());
    }

    // 4. an edit reply: copies the prompt's code, then writes new text, then copies again; on while copying, off once 100 new tokens had no repeat,
    //    on again with the second copy
    {
        spec_trigram_fork m(COST);
        for (int32_t t : src) { m.history(t); }
        for (int i = 0; i < 300; ++i) { m.gen(src[i]); }
        assert(m.on());
        int k = 0;
        for (; k < 300 && m.on(); ++k) { m.gen(vocab(rng)); }
        printf("edit reply: off after %d new tokens (rate %.2f)\n", k, m.rate());
        assert(!m.on() && k <= 100);
        // with the cost at 0.17, the rule turns off before the window is free of repeats (rate under 0.17), never later than 100 tokens
        for (int i = 300; i < 600 && !m.on(); ++i) { m.gen(src[i]); }
        printf("edit reply: on again with the second copy (rate %.2f)\n", m.rate());
        assert(m.on());
    }

    // 5. with no cost at all, "nothing repeats in 100 tokens" alone turns it off: rate 0 is under any positive cost
    {
        spec_trigram_fork m(0.001);
        for (int32_t t : src) { m.history(t); }
        for (int i = 0; i < 200; ++i) { m.gen(src[i]); }
        assert(m.on());
        int k = 0;
        for (; k < 300 && m.on(); ++k) { m.gen(vocab(rng)); }
        printf("near-free spec path: off after %d tokens without a repeat\n", k);
        assert(!m.on() && k == 100);
    }

    printf("ok\n");
    return 0;
}
