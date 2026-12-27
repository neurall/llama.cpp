// the token position at the end of the planner's log lines (common/log.cpp common_log_decision_pos): run.py's table of active features reads it
#include "log.h"   // common/log.cpp: this test links the library

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

void common_log_decision_pos(std::vector<char> & msg, int64_t pos);

static int bad = 0;
static void check(const char * text, size_t room, int64_t pos, const char * want) {
    std::vector<char> m(std::max(room, strlen(text) + 1), 'x');
    memcpy(m.data(), text, strlen(text) + 1);
    common_log_decision_pos(m, pos);
    if (strcmp(m.data(), want) != 0) { bad++; printf("FAILED '%s' at %lld: '%s', want '%s'\n", text, (long long) pos, m.data(), want); }
}

int main() {
    check("DECISION cards: one card (x)\n", 256, -1, "DECISION cards: one card (x) [start]\n");
    check("DECISION cards: one card (x)\n", 0, 12711, "DECISION cards: one card (x) [token 12711]\n");   // no room behind the text: it grows
    check("srv  load: DECISION draft_unload: x", 64, 0, "srv  load: DECISION draft_unload: x [token 0]");
    check("a line without a decision\n", 64, 5, "a line without a decision\n");
    check("", 1, 5, "");
    printf("test-decision-pos-fork: %d failed\n", bad);
    return bad != 0;
}
