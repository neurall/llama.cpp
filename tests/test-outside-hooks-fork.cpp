// The hooks of ggml-malloc-track-fork.cpp feeding the ledger of memory outside the RAM pool (bug-log 30), in a real process: anonymous mappings and their
// partial unmaps, a tmpfs (memfd) mapping, mremap, the GPU driver's pinned pages as ggml-cuda tells them, and the asked-first switch. The pure ledger has
// its own test (test-outside-fork); this one checks that the interposed mmap / munmap / mremap of libggml-base really see the process's calls.
#include <cstdio>
#include <cstddef>
#include <cstring>
#if defined(__linux__) && defined(__GLIBC__)
#include <sys/mman.h>
#include <unistd.h>
#include <string>
#include <vector>

extern "C" {
void ggml_pheap_outside_on_fork(size_t min_bytes);
void ggml_pheap_lent_fork(bool on);
void ggml_pheap_outside_note_fork(void * p, size_t bytes);
void ggml_pheap_outside_fork(size_t * live_b, size_t * live_n, size_t * req_peak_b, size_t * min_b);
void ggml_pheap_outside_report_fork(void (*out)(const char * line), bool new_request);
bool ggml_pheap_on_fork(void);
}

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
static std::vector<std::string> g_lines;
static void line(const char * l) { g_lines.push_back(l); }
static size_t live() { size_t b, n, pk, mn; ggml_pheap_outside_fork(&b, &n, &pk, &mn); return b; }

int main() {
    if (!ggml_pheap_on_fork()) { printf("test-outside-hooks-fork: the pool heap is off (LLAMA_PHEAP=0): nothing to check\n"); return 0; }
    const size_t MiB = (size_t) 1 << 20;
    ggml_pheap_outside_on_fork(MiB);   // as after a pool fill whose smallest block is 1 MiB
    const size_t base = live();
    // an anonymous mapping, trimmed at its head, then unmapped
    char * a = (char *) mmap(nullptr, 8 * MiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(a != MAP_FAILED);
    CHECK(live() == base + 8 * MiB);
    CHECK(munmap(a, 2 * MiB) == 0);
    CHECK(live() == base + 6 * MiB);
    CHECK(munmap(a + 2 * MiB, 6 * MiB) == 0);
    CHECK(live() == base);
    // under the size kept: not kept
    char * s = (char *) mmap(nullptr, MiB / 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(live() == base);
    munmap(s, MiB / 2);
    // a reservation holds nothing
    char * r = (char *) mmap(nullptr, 64 * MiB, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(live() == base);
    munmap(r, 64 * MiB);
    // mremap: a kept mapping grows and moves
    char * g = (char *) mmap(nullptr, 2 * MiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char * g2 = (char *) mremap(g, 2 * MiB, 6 * MiB, MREMAP_MAYMOVE);
    CHECK(g2 != MAP_FAILED);
    CHECK(live() == base + 6 * MiB);
    munmap(g2, 6 * MiB);
    CHECK(live() == base);
    // a tmpfs file (memfd) mapped shared: RAM
    const int fd = memfd_create("outside-test", 0);
    CHECK(fd >= 0 && ftruncate(fd, (off_t) (4 * MiB)) == 0);
    char * m = (char *) mmap(nullptr, 4 * MiB, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(m != MAP_FAILED);
    CHECK(live() == base + 4 * MiB);
    munmap(m, 4 * MiB);
    close(fd);
    CHECK(live() == base);
    // the driver's pinned pages, told by ggml-cuda
    static char drv[1];
    ggml_pheap_outside_note_fork(drv, 3 * MiB);
    CHECK(live() == base + 3 * MiB);
    ggml_pheap_outside_note_fork(drv, 0);
    CHECK(live() == base);
    // asked of the pool first: kept apart, not outside the account
    ggml_pheap_lent_fork(true);
    char * l = (char *) mmap(nullptr, 5 * MiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ggml_pheap_lent_fork(false);
    CHECK(live() == base);
    // the report names what is live, with its caller
    char * k = (char *) mmap(nullptr, 7 * MiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ggml_pheap_outside_report_fork(line, true);
    bool total = false, caller = false;
    for (const auto & x : g_lines) {
        if (x.find("outside the RAM pool's account") != std::string::npos) { total = true; }
        if (x.find("caller: ") != std::string::npos && x.find("main") != std::string::npos) { caller = true; }
    }
    CHECK(total && caller);
    for (const auto & x : g_lines) { printf("  %s\n", x.c_str()); }
    munmap(k, 7 * MiB);
    munmap(l, 5 * MiB);
    CHECK(live() == base);
    ggml_pheap_outside_on_fork(0);
    if (g_fail) { fprintf(stderr, "%d failures\n", g_fail); return 1; }
    printf("test-outside-hooks-fork: all passed\n");
    return 0;
}
#else
int main() { printf("test-outside-hooks-fork: Linux and glibc only\n"); return 0; }
#endif
