// the lookup draft's on/off rule (common/spec-trigram-fork.h): on only when the lookup would have guessed enough generated tokens to pay the spec path's
// cost with a margin; off on text that does not repeat, off on text that repeats trigrams with other continuations, again off when the copying stops
#undef NDEBUG   // a release build keeps the asserts
#include "../common/spec-trigram-fork.h"
#include <cassert>
#include <cstdio>
#include <random>
static int unbuf = (setvbuf(stdout, nullptr, _IONBF, 0), 0);

static const double COST = 0.17;   // Inkling: 12.3 vs 10.5 ms a 1-row round

int main() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> vocab(0, 150000);

    // 0. a model draft's length from repeated triplets: none on fresh text, one more with each repeat up to the maximum, back to none when repeats stop,
    //    none for a repeat older than the window
    {
        spec_repeat_fork r(64, 0.5, 4, 1.0);
        for (int i = 0; i < 20; ++i) { r.push(1000 + i); assert(r.depth() == 0); }
        r.push(1000); r.push(1001); assert(r.depth() == 0);
        for (int i = 2; i < 10; ++i) { r.push(1000 + i); assert(r.depth() == std::min(4, i - 1)); }
        r.push(1); assert(r.depth() == 2);
        r.push(2); assert(r.depth() == 1);
        r.push(3); assert(r.depth() == 0);
        for (int i = 0; i < 70; ++i) { r.push(5000 + i); }
        for (int i = 0; i < 10; ++i) { r.push(1000 + i); assert(r.depth() == 0); }
        spec_repeat_fork q(64, 0.5, 4, 3.0, 1);   // three repeats a draft, never under one
        for (int i = 0; i < 10; ++i) { q.push(1000 + i); assert(q.depth() == 1); }
        q.push(1000); q.push(1001);
        for (int i = 2; i < 10; ++i) { q.push(1000 + i); assert(q.depth() == 1 + (i - 1) / 3); }
        // the defaults: none in 1000 fresh tokens, the maximum within a run of 60 repeats, none again within 100 fresh tokens
        spec_repeat_fork d;
        for (int i = 0; i < 1000; ++i) { d.push(100000 + i); assert(d.depth() == 0); }
        int top = 0;
        for (int i = 0; i < 62; ++i) { d.push(100000 + i); top = std::max(top, d.depth()); }
        assert(top == 5 && d.depth() >= 4);   // a repeat lost to a table collision costs one draft for about two tokens
        for (int i = 0; i < 100; ++i) { d.push(200000 + i); }
        assert(d.depth() == 0);
        printf("draft length from repeated triplets: ok\n");
    }

    // 0b. a model draft's length from its own hit rate: longer while drafts hold, none when they stop, back again through the triplet's guesses
    {
        const double ms[6] = { 15.0, 18.2, 20.7, 24.0, 27.5, 31.0 };   // NemoChonk Nano, two RTX 3090, 2026-12-22
        spec_hitrate_fork h(0.95, 0.2, 5);
        for (int i = 0; i < 100; ++i) { h.round(5, 5); }
        assert(h.depth(ms) == 5);
        for (int i = 0; i < 100; ++i) { h.round(2, 0); }
        assert(h.depth(ms) == 0);
        for (int i = 0; i < 100; ++i) { h.guess(true); }
        assert(h.depth(ms) == 5);
        spec_hitrate_fork m(0.95, 0.2, 5, 1);
        for (int i = 0; i < 100; ++i) { m.round(1, 0); }
        assert(m.depth(ms) == 1);
        printf("draft length from the hit rate: ok\n");
    }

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

    // 6. copying rests: awake at first, off after 100 tokens without a right guess, two right guesses in a row wake it for at least 100 tokens more
    {
        spec_copy_rest_fork r;
        int k = 0;
        for (; k < 300 && !r.resting; ++k) { r.token(false, k + 1 < 100 ? -1.0 : 0.0); }
        assert(k == 100);
        r.token(true, 0.01); assert(r.resting);      // one right guess is chance
        r.token(false, 0.01); r.token(true, 0.02); assert(r.resting);
        r.token(true, 0.03); assert(!r.resting);
        for (k = 0; k < 300 && !r.resting; ++k) { r.token(false, 0.02); }
        assert(k == 100);
        spec_copy_rest_fork e;                       // a text that repeats (an edit: 26 of 100) never rests
        for (int i = 0; i < 1000; ++i) { e.token(i % 4 == 0, i < 99 ? -1.0 : 0.25); }
        assert(!e.resting && e.rested == 0);
        spec_copy_rest_fork w(true);                 // an answer that starts at rest: chance hits do not wake it, two in a row do
        for (int i = 0; i < 50; ++i) { w.token(i % 5 == 0, -1.0); assert(w.resting); }
        w.token(true, -1.0); assert(w.resting); w.token(true, -1.0); assert(!w.resting && w.rested == 52);
        for (int i = 0; i < 99; ++i) { w.token(false, 0.02); assert(!w.resting); }   // then it stays awake for a full window
        w.token(false, 0.02); assert(w.resting);
        // the copies themselves count: DeepSeek V4.1 wrote 60 records out of its prompt (2026-12-29). The free guess was right for 4 of 100 tokens, a real copy held
        // every time, and copying went to rest at token 100: 18.6 tokens/s against 45.5
        spec_copy_rest_fork h;
        for (int i = 0; i < 480; ++i) { if (i % 5 == 0) { h.held(4); } h.token(i % 25 == 0, i < 99 ? -1.0 : 0.04); assert(!h.resting); }
        for (k = 0; k < 300 && !h.resting; ++k) { h.held(k % 7 == 0); h.token(false, 0.02); }   // one token held is chance
        assert(k > 0 && k <= 100);
        spec_trigram_fork m(COST);                   // the free guess says for each token whether it held
        for (int i = 0; i < 7; ++i) { m.gen(i % 3); }
        assert(m.last_hit()); m.gen(7); assert(!m.last_hit());
    }

    printf("ok\n");
    return 0;
}
