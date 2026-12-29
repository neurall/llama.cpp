// several users and a model draft: weighed by whole rounds (common/spec-joint-fork.h), a simulated answer with the round times measured on two RTX 3090
#include "../common/spec-joint-fork.h"
#include <cstdio>

static int fails = 0;
static void ok(bool c, const char * what) { if (!c) { printf("FAIL: %s\n", what); fails++; } }

struct times { double plain_ms, draft_ms, draft_tok, short_ms = 0.0, short_tok = 0.0; };   // short: with the shorter drafts of users that count the others as waiting   // a round without the draft; one with it, and the tokens all users get in it

struct result { double tok_s; int rounds, drafted; };
// every user writes n tokens. build_ms: extra time of each of the first `builds` draft rounds (plans of new sizes)
static result answer(spec_joint_fork & j, int users, int n, times m, double build_ms = 0.0, int builds = 0) {
    double t = 0.0, got = 0.0; result r = { 0.0, 0, 0 };
    while (got < (double) users * n) {
        const bool   on = j.on(users);
        const bool   s  = on && j.waits(users) > 0.0 && m.short_ms > 0.0;
        const double b  = on && r.drafted < builds ? build_ms : 0.0, ms = (s ? m.short_ms : on ? m.draft_ms : m.plain_ms) + b, k = s ? m.short_tok : on ? m.draft_tok : users;
        t += ms; got += k; r.rounds++; r.drafted += on;
        j.round(users, ms * 1e3, k, false, b * 1e3);
    }
    r.tok_s = got / t * 1e3;
    return r;
}
int main() {
    const times qwen = { 8.2, 33.0, 6.0 }, gemma = { 25.6, 47.0, 5.4 };   // rows 58961, 58963: 242 and 173 o/s; rows 58964, 58966: 78 and 115 o/s
    {
        spec_joint_fork j;
        const result r = answer(j, 2, 1024, qwen);
        ok(r.drafted < 80, "Qwen3.6: a draft that loses is left after its two trials, long and short");
        ok(r.tok_s > 0.93 * 2 / 8.2e-3, "Qwen3.6: the first answer of a server pays for the two trials, no more");
        ok(answer(j, 2, 8192, qwen).tok_s > 0.98 * 2 / 8.2e-3, "Qwen3.6: later answers try it seldom");
    }
    {
        spec_joint_fork j;
        ok(answer(j, 2, 1024, gemma).tok_s > 0.97 * 5.4 / 47e-3 && j.on(2), "Gemma 4 31B: a draft that wins stays");
        ok(answer(j, 2, 8192, gemma).tok_s > 0.99 * 5.4 / 47e-3 && j.on(2), "Gemma 4 31B: and is not tried again and again");
    }
    {   // rows 58966 and 59008: long drafts 115 o/s, short ones 82, none 78; Qwen3.6 (row 59005): long 173, short 260, none 215
        spec_joint_fork j, k;
        const times g = { 24.7, 58.0, 6.9, 35.6, 2.96 }, q = { 9.3, 33.0, 6.0, 12.3, 3.22 };
        ok(answer(j, 2, 1024, g).tok_s > 0.96 * 6.9 / 58e-3 && j.on(2) && j.waits(2) == 0.0, "Gemma 4 31B: long drafts stay");
        ok(answer(k, 2, 2048, q).tok_s > 0.93 * 3.22 / 12.3e-3 && k.on(2) && k.waits(2) > 0.0, "Qwen3.6: long drafts lose, short ones stay");
    }
    {   // the same draft with rounds of equal length: 14 ms for 6 tokens
        spec_joint_fork j; const times cheap = { 8.2, 14.0, 6.0 }, misses = { 8.2, 14.0, 2.5 };
        (void) answer(j, 2, 1024, cheap);  ok(j.on(2), "Qwen3.6 with cheaper rounds: the draft stays");
        (void) answer(j, 2, 1024, misses); ok(!j.on(2), "and goes when its guesses stop holding");
        (void) answer(j, 2, 4096, cheap);  ok(j.on(2), "and comes back when they hold again");
    }
    {   // plans of new sizes: 65 ms each in the first 30 draft rounds
        spec_joint_fork j; const times cheap = { 8.2, 14.0, 6.0 };
        ok(answer(j, 2, 1024, cheap, 65.0, spec_joint_fork::TRIAL).drafted > 300 && j.on(2), "plans built once are not held against the draft");
        (void) answer(j, 2, 4096, cheap, 65.0, 1 << 30); ok(!j.on(2) || j.by[2].n < spec_joint_fork::TRIAL, "plans built every round are");
    }
    {   // the users copy: 17 tokens a round each. Such rounds are no measure; the plain ones beside them are
        spec_joint_fork j;
        for (int i = 0; i < 400; ++i) { if (i % 3) { j.round(2, 12e3, 34, true); } else { const bool on = j.on(2); j.round(2, on ? 47e3 : 25.6e3, on ? 5.4 : 2, false); } }
        ok(j.on(2) && j.by[2].won, "copies beside it do not make a draft that wins rest");
    }
    {
        spec_joint_fork j;
        ok(j.on(1) && j.on(0), "one user: not asked here");
        ok(!j.on(2) && j.tokens_each(2) == 1.0, "two users: plain rounds are timed first");
        for (int i = 0; i < 500; ++i) { j.round(2, 8200, 2, true); }
        ok(!j.on(2), "rounds with a prompt in them are no measure");
        (void) answer(j, 2, 1024, qwen);
        ok(!j.on(3) && j.by[3].plain.w == 0.0, "three users are weighed for themselves");
    }
    printf("%s\n", fails ? "FAILED" : "joint draft: all passed");
    return fails != 0;
}
