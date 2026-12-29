// the stored prompt's parts (tools/server/server-parts-fork.h)
#include "../tools/server/server-parts-fork.h"

#include <cstdio>
#include <string>

typedef std::string D;
typedef server_parts_fork<D> parts;

static int n_fail = 0;
#define CHECK(x) do { if (!(x)) { printf("FAIL line %d: %s\n", __LINE__, #x); n_fail++; } } while (0)

static void add(parts & p, int32_t n0, int32_t n1, int64_t t) {
    for (const auto & c : server_parts_cut_fork(n0, n1, 256)) {
        auto x = std::make_shared<server_part_fork<D>>();
        x->n0 = c.first; x->n1 = c.second; x->t_used = t; x->main = D((size_t) (c.second - c.first), 'k');
        p.push_back(x);
    }
}

// the rule of server_prompt_cache::drop_coldest
static int coldest(const std::vector<parts *> & v) {
    int b = -1;
    for (int i = 0; i < (int) v.size(); ++i) {
        if (v[i]->empty()) { continue; }
        if (b < 0 || server_part_colder_fork(v[i]->back()->t_used, v[i]->back()->n1, v[b]->back()->t_used, v[b]->back()->n1)) { b = i; }
    }
    return b;
}

int main() {
    // cut: no gap, no overlap, limits kept
    for (int32_t n0 : { 0, 700 }) {
        for (int32_t n1 : { 701, 956, 957, 5000, 262144 }) {
            const auto c = server_parts_cut_fork(n0, n1, 256);
            CHECK(!c.empty() && c.size() <= 40 && c.front().first == n0 && c.back().second == n1);
            for (size_t i = 0; i < c.size(); ++i) {
                CHECK(c[i].first < c[i].second);
                if (i) { CHECK(c[i].first == c[i - 1].second); }
                if (i + 1 < c.size()) { CHECK(c[i].second - c[i].first >= 256); }
                CHECK(c[i].second - c[i].first <= std::max(256, c[i].first / 4));   // a common start that ends in this piece loses at most a fifth
            }
        }
    }
    CHECK(server_parts_cut_fork(5, 5, 256).empty());

    // A: a system prompt of 1,000 tokens and its own 3,000. B shares the first 1,000
    parts a, b;
    add(a, 0, 4000, 10);
    b = server_parts_shared_fork(a, 1000);
    CHECK(!b.empty() && b.back()->n1 <= 1000 && b.back()->n1 > 1000 - 256);
    CHECK(b[0] == a[0] && a[0].use_count() == 2);   // one copy
    const int32_t sys = b.back()->n1;
    add(b, sys, 2000, 20);
    server_parts_touch_fork(b, 2000, 20);
    CHECK(a[0]->t_used == 20 && a.back()->t_used == 10);
    CHECK(server_parts_shared_fork(a, 0).empty());

    // eviction: A's own end goes first, then the later position of what is equally old; the shared start is what is left
    std::vector<parts *> all = { &a, &b };
    int n_own_a = 0;
    while (coldest(all) == 0 && a.back()->t_used == 10) { a.pop_back(); n_own_a++; }
    CHECK(n_own_a > 0 && a.back()->n1 == sys && b.back()->n1 == 2000);   // B is whole
    while (b.back()->n1 > sys) { CHECK(coldest(all) == 1); b.pop_back(); }
    CHECK(a.size() == b.size() && a[0]->n0 == 0);   // the system prompt survives longest, from its first token on
    for (size_t i = 1; i < a.size(); ++i) { CHECK(a[i]->n0 == a[i - 1]->n1); }

    printf(n_fail ? "%d FAILED\n" : "all ok\n", n_fail);
    return n_fail != 0;
}
