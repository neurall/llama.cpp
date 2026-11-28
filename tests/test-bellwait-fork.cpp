// Unit test of the host's wait for a decode bell (src/llama-bellwait-fork.h). No GPU, no model.
// -DBELLWAIT_TEST_OLD runs the checks on the wait before (no way out but the timeout): the cancelled case then takes the whole timeout and fails.
// build: cmake --build <dir> --target test-bellwait-fork;  run: ctest -R test-bellwait-fork
#include "../src/llama-bellwait-fork.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static int64_t now_us() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::atomic<int> g_cancel{0};
static long             g_polls = 0;

static int wait(const volatile uint32_t * seq, uint32_t seen, int64_t timeout_us) {
#ifdef BELLWAIT_TEST_OLD
    return bell_wait_fork(seq, seen, timeout_us, [] { g_polls++; }, now_us, [] { return false; }, [] { std::this_thread::yield(); });
#else
    return bell_wait_fork(seq, seen, timeout_us, [] { g_polls++; }, now_us, [] { return g_cancel.load() != 0; }, [] { std::this_thread::yield(); });
#endif
}

int main() {
    {   // the bell rang before the wait: at once, no poll
        volatile uint32_t seq = 8;
        g_polls = 0;
        CHECK(wait(&seq, 7, 2000000) == 1);
        CHECK(g_polls == 0);
    }
    {   // the card rings a little later
        volatile uint32_t seq = 7;
        std::thread card([&] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); seq = 8; });
        const int64_t t0 = now_us();
        CHECK(wait(&seq, 7, 2000000) == 1);
        CHECK(now_us() - t0 < 1000000);
        CHECK(g_polls > 0);   // the prediction bells are read while it waits
        card.join();
    }
    {   // the launch failed before this layer: the scheduler says so, the wait ends well before its timeout
        volatile uint32_t seq = 7;
        g_cancel = 0;
        std::thread sched([&] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); g_cancel = 1; });
        const int64_t t0 = now_us();
        const int r = wait(&seq, 7, 2000000);
        CHECK(r == -1);
        CHECK(now_us() - t0 < 1000000);
        sched.join();
        g_cancel = 0;
    }
    {   // the launch was given up after this layer's bell kernel ran: the bell counts, its rows are waited for on the card
        volatile uint32_t seq = 7;
        g_cancel = 1;
        std::thread card([&] { std::this_thread::sleep_for(std::chrono::milliseconds(5)); seq = 8; });
        card.join();
        CHECK(wait(&seq, 7, 2000000) == 1);
        g_cancel = 0;
    }
    {   // nothing happens: the timeout
        volatile uint32_t seq = 7;
        const int64_t t0 = now_us();
        CHECK(wait(&seq, 7, 200000) == 0);
        CHECK(now_us() - t0 >= 200000);
    }
    if (g_fail) { fprintf(stderr, "test-bellwait-fork: %d failed\n", g_fail); return 1; }
    printf("test-bellwait-fork: ok\n");
    return 0;
}
