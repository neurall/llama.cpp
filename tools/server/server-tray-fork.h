#pragma once
// fork: Sparky's icon beside the clock of Windows. The mouse over it shows what each loaded model takes of the cards and the RAM and what is free, a click opens the chat page
#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

struct tray_model { std::string name; double ram = 0; std::vector<double> vram; }; // GiB, vram: one per card
struct tray_memory {
    std::vector<tray_model> models;
    std::vector<double> vram_free; // GiB, one per card
    double ram_free = 0;
};

// the text under the mouse, one line for the RAM and one for each card: "RAM: kkr 1g wan22 20g free 11g", "VRAM1: wan22 22g free 2g". Windows cuts it at 127 characters:
// what is free always stands there, of the models in a line as many as all lines find room for, the largest first, the others are counted. What takes less than 0.3 GiB is not worth a word
inline std::string tray_text(const tray_memory & now, size_t most = 127) {
    const auto gb = [](double n) { char s[32]; snprintf(s, sizeof s, n < 9.95 ? "%.1f" : "%.0f", n); std::string r = s; if (r.size() > 2 && r.compare(r.size() - 2, 2, ".0") == 0) { r.resize(r.size() - 2); } return r + "g"; };
    const auto text = [&](size_t shown) {
        std::string res;
        for (size_t place = 0; place <= now.vram_free.size(); place++) { // 0: the RAM, then the cards
            std::vector<std::pair<double, std::string>> in;
            for (const auto & m : now.models) {
                const double n = place == 0 ? m.ram : place <= m.vram.size() ? m.vram[place - 1] : 0;
                if (n >= 0.3) { in.push_back({ n, m.name.substr(0, 12) }); }
            }
            std::stable_sort(in.begin(), in.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            res += place == 0 ? "RAM:" : now.vram_free.size() == 1 ? "\nVRAM:" : "\nVRAM" + std::to_string(place) + ":";
            for (size_t i = 0; i < in.size() && i < shown; i++) { res += " " + in[i].second + " " + gb(in[i].first); }
            if (in.size() > shown) { res += " +" + std::to_string(in.size() - shown); }
            res += " free " + gb(place == 0 ? now.ram_free : now.vram_free[place - 1]);
        }
        return res;
    };
    size_t shown = now.models.size();
    while (shown > 0 && text(shown).size() > most) { shown--; }
    return text(shown).substr(0, most);
}

// shows the icon until the program ends, only on Windows. loaded: changes when a model comes or goes (cheap, asked every two seconds); memory: takes a moment, asked when
// that changed or the mouse is there; quit: ends the server
void tray_start(const std::string & url, std::function<std::string()> loaded, std::function<tray_memory()> memory, std::function<void()> quit);
void tray_stop();
