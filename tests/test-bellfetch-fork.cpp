// fork: bell_fetch_copies (src/llama-bellfetch-fork.h): a layer's fetch makes copies only when a slice of a miss is not read in place
#undef NDEBUG   // a release build keeps the asserts
#include "../src/llama-bellfetch-fork.h"

#include <cassert>
#include <cstdio>

int main() {
    int asked = 0;
    // every slice in place: no copies (no cap to read, no thread to start), and every slice was asked
    assert(!bell_fetch_copies(3, [&](int, int) { ++asked; return true; }));
    assert(asked == 9);
    // one slice of one miss out of the pool: copies
    assert(bell_fetch_copies(3, [](int k, int sl) { return !(k == 2 && sl == 1); }));
    // no miss: nothing to copy
    assert(!bell_fetch_copies(0, [](int, int) { return false; }));
    printf("test-bellfetch-fork: ok\n");
    return 0;
}
