#include "../src/llama-drafthealth-fork.h"

#undef NDEBUG
#include <cassert>
#include <cmath>

int main() {
    draft_health_fork h;
    assert(h.text() == "no word drafted" && h.share() == 0.0 && h.share_at(0) == 0.0);
    h.round(0, 0);                       // a round without a draft is none
    assert(h.rounds == 0);
    h.round(3, 3); h.round(3, 1); h.round(1, 0); h.round(2, 1);
    assert(h.rounds == 4 && h.drafted == 9 && h.held == 5);
    assert(h.asked_at[0] == 4 && h.held_at[0] == 3 && h.asked_at[1] == 3 && h.held_at[1] == 1 && h.asked_at[2] == 2 && h.held_at[2] == 1);
    assert(std::fabs(h.share_at(1) - 1.0 / 3) < 1e-9);
    assert(h.text() == "5 of 9 words kept (56%), by place 75%, 33%, 50%");
    h.round(40, 40);                     // longer than the table: the sums count it all
    assert(h.drafted == 49 && h.held == 45 && h.asked_at[15] == 1);
    draft_health_fork sum; sum.add(h); sum.add(h);
    assert(sum.drafted == 98 && sum.held_at[0] == 8);

    draft_att_max_fork a;
    assert(!a.overflow());
    a.k = 37; a.q_row = 29; a.k_row = 37; assert(!a.overflow());
    a.q_row = 2000; assert(a.overflow());        // the score
    a.q_row = 29; a.k = 70000; assert(a.overflow());
    a.k = 37; a.bad = 1; assert(a.overflow());
}
