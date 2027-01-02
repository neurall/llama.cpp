#include "cli-context.h"
#include "cli-download-fork.h"
#include "server-pictures-fork.h"

#include <cstdio>
#include <fstream>

namespace fs = std::filesystem;

// "": it did not work, why says so
static std::string download(const cli_download & one, std::string & why) {
    std::string program = media_downloader(one.clip ? "dlv" : "dl"), to = cli_download_name(one.url, one.name);
    if (program.empty()) { program = "curl -fsSL"; }
    if (one.clip) { return media_download_by(program, one.url, fs::u8path(to).has_extension() ? to : to + ".mp4", nullptr, why); } // such a program may choose another ending
    std::error_code ec;
    const fs::path part = fs::u8path(to + ".part"); // a file of this name stays as it is until the new one is whole
    const bool got = !media_download_by(program, one.url, part.u8string(), nullptr, why).empty();
    std::string start(512, '\0');
    {
        std::ifstream in(part, std::ios::binary);
        in.read(start.data(), (std::streamsize) start.size());
        start.resize((size_t) in.gcount());
    }
    const bool page = start.find("<html") != std::string::npos || start.find("<!doctype html") != std::string::npos || start.find("<!DOCTYPE html") != std::string::npos;
    if (got && page && fs::u8path(to).extension().u8string().rfind(".htm", 0) != 0) { why = one.url + " is a page and not a file. -dlv fetches the clip of a page, with the program of dlv = in config.ini"; }
    if (why.empty() && !fs::u8path(to).has_extension()) { to += start.rfind("\x89PNG", 0) == 0 ? ".png" : start.rfind("\xff\xd8", 0) == 0 ? ".jpg" : start.compare(0, 4, "glTF") == 0 ? ".glb" : start.find("ftyp") == 4 ? ".mp4" : start.rfind("RIFF", 0) == 0 && start.find("WAVE") == 8 ? ".wav" : start.find("WEBP") == 8 ? ".webp" : ""; }
    if (why.empty()) { fs::rename(part, fs::u8path(to), ec); }
    if (ec) { why = "cannot write " + to; }
    if (!why.empty()) { fs::remove(part, ec); return ""; }
    return to;
}

bool cli_downloads(std::vector<std::string> & args, std::vector<std::string> & files) {
    std::string why;
    const auto all = cli_downloads_of(args, why);
    for (const auto & one : all) {
        const std::string file = download(one, why);
        if (file.empty()) { break; }
        printf("%s\n", file.c_str());
        fflush(stdout);
        if (one.file != std::string::npos) { args[one.file] = file; }
        files.push_back(file);
    }
    if (!why.empty()) { fprintf(stderr, "error: %s\nNothing was run.\n", why.c_str()); }
    return why.empty();
}
