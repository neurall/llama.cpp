#pragma once
// fork: does the model draft pay while several users answer (user 2026-12-29: "calculating that threshold ... pays when it pays")? Users share every round, so the whole round is
// weighed: the tokens all of them got, by its time, against rounds in which the model draft rests, timed with the same number of users. Per user the check saw a plain round of
// 19.1 ms where it takes 8.2 (the other user's drafts were in it) and kept a draft that cost 29 % (Qwen3.6 35B, two users). Copies are not asked: their guesses cost nothing to
// make, and a round with one of them says nothing about the draft.
// How long the drafts are: every user as long as pays when the others draft as long (wide), or counting the others as waiting for it. Gemma 4 31B with two users makes 6.9 tokens
// in 58 ms the first way and 3.0 in 35.6 the second, no more than without a draft; Qwen3.6 35B loses the first way and wins the second. So both are tried, wide first; when both lose, the next
// trials are of the better one alone.
// Plain rounds first (a few), then the draft on trial. It stays while it wins; when it loses it rests, each time twice as long, and is tried again: the text may have changed.
// shortcut: plain rounds are timed again only at a rest and every AGAIN rounds of a win under CLOSE; by context length once a long answer shows the difference
#include <algorithm>
#include <cstdio>
#include <map>

struct spec_joint_fork {
    static constexpr int    SKIP = 2, PLAIN = 6;        // rounds after a change that carry it (plans); plain rounds timed
    static constexpr int    TRIAL = 48, WARM = 12;      // draft rounds before a verdict; the first of them measure the window sizes
    static constexpr int    REST = 512, REST_MAX = 4096, AGAIN = 1024;
    static constexpr double CLOSE = 1.15, DECAY = 0.985;
    struct sum {
        double us = 0.0, tok = 0.0, w = 0.0;            // aged time, tokens and number of rounds
        void add(double t, double k) { us = us * DECAY + t; tok = tok * DECAY + k; w = w * DECAY + 1.0; }
        double rate() const { return us > 0.0 ? tok / us : 0.0; }
    };
    struct side {
        bool draft = false, won = false, wide = true;
        double lost_wide = 0.0;                         // what long drafts made of the plain speed when they lost, 0: not tried since a draft won
        int  n = 0;                                     // rounds since the last change
        int  rest = 0, next = REST;                     // rounds the draft still rests; the next rest
        sum  plain, with;
    };
    std::map<int, side> by;                             // [users]
    char why[220] = "";

    // may the model draft run in the round that starts now, with this many users answering?
    bool on(int users) { return users < 2 || by[users].draft; }

    // tokens one user gets a round (1: not known): what a longer window of another user makes them wait for
    double tokens_each(int users) const {
        const auto it = by.find(users);
        if (it == by.end()) { return 1.0; }
        const sum & s = it->second.draft ? it->second.with : it->second.plain;
        return s.w > 0.0 ? std::max(1.0, s.tok / s.w / users) : 1.0;
    }

    // tokens the others get in a user's round, for the length of its draft: 0 when all draft alike, for then every user's gain is the same share of the round
    double waits(int users) { return by[users].wide ? 0.0 : (users - 1) * tokens_each(users); }

    // a round of all these users has ended: its time and the tokens all of them got. odd: a prompt, a copy or a user who came or went was in it, it is no measure.
    // built_us: its time for plans of a size not seen before. Paid once a size, so a trial is not charged for it; a draft in use that keeps building is
    void round(int users, double us, double tokens, bool odd, double built_us = 0.0) {
        if (users < 2) { return; }
        side & s = by[users];
        if (odd || us <= 0.0 || tokens <= 0.0) { return; }
        s.n++;
        if (!s.draft) {
            if (s.rest > 0) { s.rest--; }
            us = std::max(0.1 * us, us - built_us);
            if (s.n > SKIP && !(s.plain.w >= 4.0 && us > 5.0 * s.plain.us / s.plain.w)) { s.plain.add(us, tokens); }
            if (s.rest == 0 && s.n >= SKIP + PLAIN) { turn(s, true); }
            return;
        }
        if (s.n <= WARM) { return; }
        s.with.add(s.won ? us : std::max(0.1 * us, us - built_us), tokens);
        const double plain = s.plain.rate(), with = s.with.rate();
        if (s.n < (with < 0.8 * plain ? WARM + 12 : TRIAL)) { return; }   // far behind: no need to try on
        const bool lost = with <= plain;
        if (lost || !s.won) {
            char what[40];
            snprintf(what, sizeof(what), !lost ? "stays" : s.wide && s.lost_wide == 0.0 ? "gets shorter" : "rests for %d rounds", s.next);
            snprintf(why, sizeof(why), "the draft %s: %d users get %.1f tokens/s with it, %.1f without (%.2f tokens a round of %.1f ms, without it %.2f of %.1f ms)", what,
                     users, with * 1e6, plain * 1e6, s.with.tok / s.with.w, s.with.us / s.with.w / 1e3, s.plain.tok / s.plain.w, s.plain.us / s.plain.w / 1e3);
        }
        if (lost && s.wide && s.lost_wide == 0.0) {
            s.lost_wide = with / plain;
            s.wide = s.won = false;
            turn(s, true);
        } else if (lost) {
            s.wide = s.wide || s.lost_wide >= with / plain;
            s.rest = s.next; s.next = std::min(2 * s.next, REST_MAX); s.won = false;
            turn(s, false);
        } else if (!s.won) {
            s.won = true; s.next = REST; s.lost_wide = 0.0;
        } else if (s.n > AGAIN && with < CLOSE * plain) {
            turn(s, false);                             // plain rounds timed again: the context has grown
        }
    }
private:
    static void turn(side & s, bool draft) {
        s.draft = draft; s.n = 0;
        (draft ? s.with : s.plain) = {};
    }
};
