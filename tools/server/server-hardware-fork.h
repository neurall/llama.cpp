#pragma once
// fork: what a computer is, as [speed ...] in models.ini names it: the memory sticks and the dies of the CPU, read without rights of an administrator
#include "common.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

struct memory_stick {
    double gib = 0;
    std::string type; // DDR4
    int speed = 0;    // MT/s that it runs at
    std::string place;
};

// the udev database of Linux, /run/udev/data/+dmi:id: E:MEMORY_DEVICE_0_SIZE=34359738368
inline std::vector<memory_stick> sticks_of_udev(const std::string & text) {
    static const std::regex line(R"(^E:MEMORY_DEVICE_(\d+)_(SIZE|TYPE|SPEED_MTS|CONFIGURED_SPEED_MTS|LOCATOR|BANK_LOCATOR)=(.*)$)");
    std::map<int, std::map<std::string, std::string>> all;
    std::istringstream in(text);
    std::smatch m;
    for (std::string l; std::getline(in, l);) { if (std::regex_match(l, m, line)) { all[std::stoi(m[1])][m[2]] = m[3]; } }
    std::vector<memory_stick> res;
    for (auto & [i, e] : all) {
        const double size = atof(e["SIZE"].c_str());
        const int now = atoi(e["CONFIGURED_SPEED_MTS"].c_str());
        if (size > 0) { res.push_back({ size / 1073741824.0, e["TYPE"], now > 0 ? now : atoi(e["SPEED_MTS"].c_str()), e["LOCATOR"] + " " + e["BANK_LOCATOR"] }); }
    }
    return res;
}

// the SMBIOS table, which Windows hands out: structures of type 17, each with its strings behind it
inline std::vector<memory_stick> sticks_of_smbios(const std::vector<unsigned char> & d) {
    static const std::map<int, const char *> types = { { 0x18, "DDR3" }, { 0x1a, "DDR4" }, { 0x1d, "LPDDR3" }, { 0x1e, "LPDDR4" }, { 0x22, "DDR5" }, { 0x23, "LPDDR5" } };
    std::vector<memory_stick> res;
    for (size_t at = 0; at + 4 <= d.size() && d[at + 1] >= 4 && at + d[at + 1] <= d.size();) {
        const size_t len = d[at + 1];
        const auto word = [&](size_t o) { return o + 2 <= len ? d[at + o] + 256 * d[at + o + 1] : 0; };
        std::vector<std::string> names = { "" };
        size_t end = at + len;
        while (end < d.size() && d[end] != 0) {
            std::string s;
            while (end < d.size() && d[end] != 0) { s += (char) d[end++]; }
            names.push_back(s);
            end++;
        }
        end += names.size() == 1 ? 2 : 1; // no string at all ends with two zeros too
        if (d[at] == 17 && len >= 0x15) {
            const int size = word(0x0c), now = word(0x20);
            const double mib = size == 0xffff ? 0 : size == 0x7fff ? word(0x1c) + 65536.0 * (word(0x1e) & 0x7fff) : size & 0x8000 ? (size & 0x7fff) / 1024.0 : size;
            const auto name = [&](size_t o) { return d[at + o] < names.size() ? names[d[at + o]] : std::string(); };
            const auto type = types.find(d[at + 0x12]);
            if (mib > 0) { res.push_back({ mib / 1024, type == types.end() ? "" : type->second, now > 0 ? now : word(0x15), name(0x10) + " " + name(0x11) }); }
        }
        at = end;
    }
    return res;
}

// "256 GB 8ch DDR4 3200", "" = nothing is known. Two sticks of one channel have its letter in common: DIMM_A1 and DIMM_A2, P0 CHANNEL A
inline std::string memory_line(const std::vector<memory_stick> & sticks) {
    static const std::regex letter(R"((?:CHANNEL[ _-]?|DIMM[ _-]?)([A-P])(?![A-Z]))", std::regex::icase);
    double gib = 0;
    std::set<std::string> channels;
    for (const auto & s : sticks) {
        std::smatch m;
        gib += s.gib;
        channels.insert(std::regex_search(s.place, m, letter) ? m[1].str() : "stick " + std::to_string(channels.size()));
    }
    if (sticks.empty() || gib < 1) { return ""; }
    return string_format("%.0f GB %zuch", gib, channels.size()) + (sticks[0].type.empty() ? "" : " " + sticks[0].type) + (sticks[0].speed > 0 ? " " + std::to_string(sticks[0].speed) : "");
}

// dies with cores of an AMD CPU: up to family 23 (Zen 2) each has two L3 caches, later one. 0: not told, or one piece
inline int cpu_dies(int family, int n_l3) {
    const int n = family == 23 ? (n_l3 + 1) / 2 : n_l3;
    return family >= 23 && n > 1 ? n : 0;
}

inline std::string memory_line_now() {
#ifdef _WIN32
    const DWORD n = GetSystemFirmwareTable('RSMB', 0, nullptr, 0);
    std::vector<unsigned char> raw(n);
    if (n <= 8 || GetSystemFirmwareTable('RSMB', 0, raw.data(), n) != n) { return ""; }
    return memory_line(sticks_of_smbios({ raw.begin() + 8, raw.end() }));
#else
    std::ifstream in("/run/udev/data/+dmi:id");
    std::ostringstream text;
    text << in.rdbuf();
    return memory_line(sticks_of_udev(text.str()));
#endif
}

inline int cpu_dies_now() {
    int family = 0;
    std::set<std::string> l3;
#ifdef _WIN32
    const char * id = getenv("PROCESSOR_IDENTIFIER"); // AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD
    if (!id || !strstr(id, "AuthenticAMD") || sscanf(id, "%*s Family %d", &family) != 1) { return 0; }
    DWORD n = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &n);
    std::vector<char> raw(n);
    if (!n || !GetLogicalProcessorInformationEx(RelationCache, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) raw.data(), &n)) { return 0; }
    for (DWORD at = 0; at < n;) {
        const auto * e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *) (raw.data() + at);
        if (e->Cache.Level == 3) { l3.insert(std::to_string(at)); }
        at += e->Size;
    }
#else
    std::ifstream in("/proc/cpuinfo");
    bool amd = false;
    for (std::string line; std::getline(in, line) && !line.empty();) {
        amd = amd || line.find("AuthenticAMD") != std::string::npos;
        sscanf(line.c_str(), "cpu family : %d", &family);
    }
    if (!amd) { return 0; }
    std::error_code ec;
    for (const auto & cpu : std::filesystem::directory_iterator("/sys/devices/system/cpu", ec)) {
        std::ifstream shared(cpu.path() / "cache/index3/shared_cpu_list");
        std::string list;
        if (std::getline(shared, list)) { l3.insert(list); }
    }
#endif
    return cpu_dies(family, (int) l3.size());
}
