// the text under the mouse at Sparky's icon beside the clock: Windows takes 127 characters
#include "server-tray-fork.h"
#undef NDEBUG
#include <cassert>

int main() {
    assert(tray_text({ {}, { 7.2 }, 20.04 }) == "RAM: free 20g\nVRAM: free 7.2g");
    assert(tray_text({ { { "kkr", 1, {} }, { "wan22", 20, { 22, 0 } } }, { 2, 23.6 }, 11 }) == "RAM: wan22 20g kkr 1g free 11g\nVRAM1: wan22 22g free 2g\nVRAM2: free 24g");
    assert(tray_text({ { { "cpu", 3, {} } }, {}, 1 }) == "RAM: cpu 3g free 1g"); // no card
    assert(tray_text({ { { "tny", 0.12, { 0.2 } }, { "kkr", 0.87, { 0 } } }, { 7 }, 9 }) == "RAM: kkr 0.9g free 9g\nVRAM: free 7g"); // tiny ones are left out
    // any number of models: never longer, what is free always stands in each line, every model is shown or counted
    for (size_t n = 1; n < 30; n++) {
        for (size_t len : { 2, 5, 60 }) {
            const std::string s = tray_text({ std::vector<tray_model>(n, { std::string(len, 'x'), 123.4, { 23.4, 23.4 } }), { 0, 0 }, 123.4 }, 112);
            assert(s.size() <= 112);
            size_t lines = 0;
            for (size_t at = 0; at < s.size(); lines++) {
                const size_t end = std::min(s.find('\n', at), s.size());
                const std::string line = s.substr(at, end - at), free = lines == 0 ? " free 123g" : " free 0g";
                assert(line.size() > free.size() && line.compare(line.size() - free.size(), free.size(), free) == 0);
                size_t shown = 0, counted = 0;
                for (size_t x = 0; (x = line.find(" x", x)) != std::string::npos; x++) { shown++; }
                if (const size_t x = line.find('+'); x != std::string::npos) { counted = std::stoul(line.substr(x + 1)); }
                assert(shown + counted == n);
                at = end + 1;
            }
            assert(lines == 3);
        }
    }
    return 0;
}
