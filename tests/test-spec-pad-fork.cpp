// joint draft rounds: a shorter draft is filled up where that is cheaper than a pass of its own (common/spec-pad-fork.h)
#include "../common/spec-pad-fork.h"
#include <cstdio>

static int fails = 0;
static void is(const char * what, const std::vector<int> & got, const std::vector<int> & want) {
    if (got == want) { return; }
    printf("FAIL %s: got", what); for (int v : got) { printf(" %d", v); } printf(", want"); for (int v : want) { printf(" %d", v); } printf("\n");
    fails++;
}
int main() {
    const std::vector<int> any2 = { 17, 17 };
    is("5 beside 3 rows, a pass 4.2 ms, a row 0.9", spec_pad_fork({ 5, 3 }, any2, 4200, 900), { 5, 5 });
    is("the shorter one first",                     spec_pad_fork({ 3, 5 }, any2, 4200, 900), { 5, 5 });
    is("a copy of 16 beside no draft: two passes",  spec_pad_fork({ 17, 1 }, any2, 4200, 900), { 17, 1 });
    is("the same with a slow pass (experts in RAM)", spec_pad_fork({ 17, 1 }, any2, 90000, 900), { 17, 17 });
    is("equal lengths stay",                        spec_pad_fork({ 4, 4 }, any2, 4200, 900), { 4, 4 });
    is("one user",                                  spec_pad_fork({ 6 }, { 17 }, 4200, 900), { 6 });
    is("no user",                                   spec_pad_fork({}, {}, 4200, 900), {});
    is("one token left to answer: not filled",      spec_pad_fork({ 5, 1 }, { 17, 1 }, 4200, 900), { 5, 1 });
    is("the rows end below the longer one",         spec_pad_fork({ 9, 3 }, { 17, 6 }, 90000, 900), { 9, 3 });
    is("four users, two groups",                    spec_pad_fork({ 3, 2, 17, 16 }, { 17, 17, 17, 17 }, 4200, 900), { 3, 3, 17, 17 });
    is("the pass is free: nothing is filled",       spec_pad_fork({ 5, 3 }, any2, 0, 900), { 5, 3 });
    printf("%s\n", fails ? "FAILED" : "joint draft rounds: all passed");
    return fails != 0;
}
