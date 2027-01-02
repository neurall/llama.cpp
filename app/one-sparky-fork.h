#pragma once
// fork: one Sparky at a time for a user of this computer: two would plan the same VRAM and RAM for themselves. The first one holds a lock that ends with its process, however it ends; the
// processes it starts belong to it. A second one names the address of the first, opens its chat page when it was started with nothing else to do, and ends.
// SPARKY_MANY=1: no lock, for test runs that start several on purpose
#include "file-lock.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

// commands that load a model or wait for one; lists, versions, downloads and conversions may run beside
inline bool sparky_takes_turn(const std::string & command, const std::vector<std::string> & args) {
    bool loads = false;
    for (const char * c : { "serve", "serve-child", "cli", "completion", "bench", "batched-bench", "perplexity" }) { loads = loads || command == c; }
    for (const std::string & a : args) {
        for (const char * o : { "-hold", "--help", "--usage", "--version", "--list-devices", "--completion-bash" }) { loads = loads && a != o; }
    }
    return loads && (args.empty() || args.back() != "-h"); // -h 512 is a height
}

// the address the first one wrote: only one of this computer is opened, and nothing a shell could read as more than an address
inline bool sparky_page_ok(const std::string & url) {
    if (url.rfind("http://localhost:", 0) != 0 && url.rfind("https://localhost:", 0) != 0) { return false; }
    return url.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:/._-") == std::string::npos;
}

inline void sparky_open_page(const std::string & url) {
#ifdef _WIN32
    ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#elif defined(__APPLE__)
    if (std::system(("open '" + url + "'").c_str()) != 0) {}
#else
    if (std::system(("xdg-open '" + url + "' >/dev/null 2>&1").c_str()) != 0) {}
#endif
}

// where the lock and the address lie: the user's own folder, the same one in every shell
inline std::filesystem::path sparky_turn_dir() {
    std::error_code ec;
#ifdef _WIN32
    return std::filesystem::temp_directory_path(ec);
#else
    const char * home = std::getenv("HOME");
    const std::filesystem::path dir = std::filesystem::path(home && *home ? home : "/tmp") / ".cache" / "llama.cpp";
    std::filesystem::create_directories(dir, ec);
    return dir;
#endif
}

// true: this one may run. The lock stays until the process ends. open: a second one opens the page of the first
inline bool sparky_turn(bool open, const std::filesystem::path & dir = sparky_turn_dir()) {
    const char * many = std::getenv("SPARKY_MANY");
    if (std::getenv("SPARKY_RUNS") || (many && std::atoi(many) != 0)) { return true; } // started by the one that runs
    const std::string page = (dir / "sparky.page").string();
    static common_file_lock lock((dir / "sparky.lock").string());
    auto got = lock.try_lock();
    for (int i = 0; i < 30 && got == common_file_lock::status::busy; i++) { // one that was just ended gives its memory back first
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        got = lock.try_lock();
    }
    if (got != common_file_lock::status::busy) { // free, or a disk that knows no locks
        std::error_code ec2;
        std::filesystem::remove(page, ec2);
#ifdef _WIN32
        _putenv_s("SPARKY_RUNS", page.c_str());
#else
        setenv("SPARKY_RUNS", page.c_str(), 1);
#endif
        return true;
    }
    std::string url;
    std::ifstream(page) >> url;
    if (!sparky_page_ok(url)) { url.clear(); }
    fprintf(stderr, "Sparky already runs%s%s. Only one runs at a time: end that one first.\n", url.empty() ? "" : " at ", url.c_str());
    if (open && !url.empty()) { sparky_open_page(url); }
    return false;
}
