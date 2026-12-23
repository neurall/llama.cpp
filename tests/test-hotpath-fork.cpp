// fork: src/llama-hotpath-fork.h, slow OS calls counted inside a decode layer's host work
#undef NDEBUG   // a release build keeps the asserts
#include "../src/llama-hotpath-fork.h"

#include <cassert>
#include <cstring>
#include <thread>

int main() {
    assert(!hot_slow("outside") && g_hot_slow_fork.load() == 0 && g_hot_exempt_fork.load() == 0);   // no scope: not counted
    {
        hot_scope s;
        {   // a call that belongs there (a miss read from the drive): counted apart
            hot_exempt e;
            assert(!hot_slow("exempt") && g_hot_slow_fork.load() == 0 && g_hot_exempt_fork.load() == 1);
        }
        bool other = true;   // another thread is not inside this thread's layer (an upload worker's rp_alloc)
        std::thread([&] { other = hot_slow("other thread"); }).join();
        assert(!other && g_hot_slow_fork.load() == 0);
        assert(hot_slow("host_room_fork") && g_hot_slow_fork.load() == 1);   // the 2026-12-06 case: counted, with its name
        assert(strcmp(g_hot_first_fork.load(), "host_room_fork") == 0);
        {
            hot_scope nested;
            assert(hot_slow("second") && g_hot_slow_fork.load() == 2);
        }
        assert(hot_slow("third") && strcmp(g_hot_first_fork.load(), "host_room_fork") == 0);   // the first name stays
    }
    assert(!hot_slow("after") && g_hot_slow_fork.load() == 3);
    printf("test-hotpath-fork: ok\n");
    return 0;
}
