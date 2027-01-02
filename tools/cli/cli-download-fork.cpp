#include "http.h"
#include "log.h"

#include "cli-context.h"
#include "cli-download-fork.h"
#include "server-pictures-fork.h"

#include <cstdio>
#include <fstream>

namespace fs = std::filesystem;

// "": it did not work, it was said why
static std::string from_page(const std::string & what, const std::string & name) {
    std::string why, to = name.empty() ? cli_url_file(cli_is_url(what) ? what : "x://x/" + what) : name;
    if (!fs::u8path(to).has_extension()) { to += ".mp4"; }
    const std::string file = media_download_by(what, to, nullptr, why);
    if (file.empty()) { fprintf(stderr, "error: %s\n", why.c_str()); }
    return file;
}

static std::string download(const std::string & url, const std::string & name) {
    if (!cli_is_url(url)) { return from_page(url, name); }
    std::string type, part, res;
    std::ofstream out;
    int status = 0;
    bool page = false;
    try {
        auto [client, parts] = common_http_client(url);
        client.set_read_timeout(60, 0);
        const auto got = client.Get(parts.path, { { "User-Agent", "Mozilla/5.0" } }, [&](const httplib::Response & r) {
            status = r.status;
            type = r.get_header_value("Content-Type");
            page = type.rfind("text/html", 0) == 0;
            if (status != 200 || page) { return false; }
            res = cli_download_name(url, name, type);
            part = res + ".part"; // a file of this name stays as it is until the new one is whole
            out.open(fs::u8path(part), std::ios::binary);
            return (bool) out;
        }, [&](const char * data, size_t n) { return (bool) out.write(data, n); });
        const bool written = out.is_open();
        out.close();
        if (written && got && out) {
            std::error_code ec;
            fs::rename(fs::u8path(part), fs::u8path(res), ec);
            if (!ec) { return res; }
        }
        if (written) { std::error_code ec; fs::remove(fs::u8path(part), ec); }
        // such sites refuse programs, or show a page
        if (page || (status >= 400 && cli_type_ending(type).empty() && !fs::u8path(cli_url_file(url)).has_extension())) { return from_page(url, name); }
        fprintf(stderr, "error: %s: %s\n", url.c_str(), status && status != 200 ? ("the server answers " + std::to_string(status)).c_str() :
                !part.empty() && !written ? ("cannot write " + part).c_str() : "the download broke off");
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s: %s\n", url.c_str(), e.what());
    }
    return "";
}

bool cli_downloads(std::vector<std::string> & args, std::vector<std::string> & files) {
    std::string why;
    const auto all = cli_downloads_of(args, why);
    if (!why.empty()) { fprintf(stderr, "error: %s. Nothing was run.\n", why.c_str()); return false; }
    for (const auto & one : all) {
        const std::string file = download(one.url, one.name);
        if (file.empty()) { return false; }
        printf("%s\n", file.c_str());
        fflush(stdout);
        if (one.file != std::string::npos) { args[one.file] = file; }
        files.push_back(file);
    }
    return true;
}
