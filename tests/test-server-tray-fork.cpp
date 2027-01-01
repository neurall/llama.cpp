// the text under the mouse at Sparky's icon beside the clock: Windows takes 127 characters
#include "server-tray-fork.h"
#undef NDEBUG
#include <cassert>

int main() {
    tray_memory none { {}, { 7.2 }, 20.04 };
    assert(tray_text(none) == "No model loaded\nFree VRAM 7.2 GB\nFree RAM 20.0 GB");
    tray_memory two { { { "q4i1", 6.14, 21 }, { "kok", 0.4, 0 } }, { 1.2, 14 }, 10.3 };
    assert(tray_text(two) == "q4i1 6.1 VRAM + 21.0 RAM\nkok 0.4 VRAM\nFree VRAM 1.2 + 14.0 GB\nFree RAM 10.3 GB");
    assert(tray_text({ { { "cpu", 0, 3 } }, {}, 1 }) == "cpu 3.0 RAM\nFree RAM 1.0 GB"); // no card
    // any number of models: never longer, what is free always stands whole, every model is shown or counted
    for (size_t n = 1; n < 30; n++) {
        for (size_t len : { 2, 5, 60 }) {
            tray_memory many { std::vector<tray_model>(n, { std::string(len, 'x'), 23.4, 123.4 }), { 0, 0 }, 123.4 };
            const std::string s = tray_text(many);
            assert(s.size() <= 127);
            const std::string free = "\nFree VRAM 0.0 + 0.0 GB\nFree RAM 123.4 GB";
            assert(s.size() > free.size() && s.compare(s.size() - free.size(), free.size(), free) == 0);
            size_t shown = 0, counted = 0;
            for (size_t at = 0; (at = s.find(" VRAM + ", at)) != std::string::npos; at++) { shown++; }
            if (const size_t at = s.find(" more\n"); at != std::string::npos) { counted = std::stoul(s.substr(s.rfind('+', at) + 1)); }
            assert(shown + counted == n);
        }
    }
    return 0;
}
