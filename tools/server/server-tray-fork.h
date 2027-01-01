#pragma once
// fork: Sparky's icon beside the clock of Windows. The mouse over it shows what each loaded model takes of the cards and the RAM and what is free, a click opens the chat page
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

struct tray_model { std::string name; double vram = 0, ram = 0; }; // GiB
struct tray_memory {
    std::vector<tray_model> models;
    std::vector<double> vram_free; // GiB, one per card
    double ram_free = 0;
};

// the text under the mouse. Windows cuts it at 127 characters: what is free always stands there, models that find no room are counted
inline std::string tray_text(const tray_memory & now, size_t most = 127) {
    const auto gb = [](double n) { char s[32]; snprintf(s, sizeof s, "%.1f", n); return std::string(s); };
    std::string cards, res;
    for (double f : now.vram_free) { cards += (cards.empty() ? "" : " + ") + gb(f); }
    const std::string free = (cards.empty() ? "" : "Free VRAM " + cards + " GB\n") + "Free RAM " + gb(now.ram_free) + " GB";
    if (now.models.empty()) { return ("No model loaded\n" + free).substr(0, most); }
    for (size_t i = 0; i < now.models.size(); i++) {
        const tray_model & m = now.models[i];
        const bool v = m.vram >= 0.05, r = m.ram >= 0.05;
        const std::string line = m.name.substr(0, 40) + (v ? " " + gb(m.vram) + " VRAM" : "") + (r ? (v ? " + " : " ") + gb(m.ram) + " RAM" : "") + "\n";
        const size_t left = now.models.size() - i - 1;
        if (res.size() + line.size() + (left ? 12 : 0) + free.size() > most) { res += "+" + std::to_string(left + 1) + " more\n"; break; }
        res += line;
    }
    return (res + free).substr(0, most);
}

// shows the icon until the program ends, only on Windows. loaded: changes when a model comes or goes (cheap, asked every two seconds); memory: takes a moment, asked when
// that changed or the mouse is there; quit: ends the server
void tray_start(const std::string & url, std::function<std::string()> loaded, std::function<tray_memory()> memory, std::function<void()> quit);
void tray_stop();
