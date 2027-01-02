#pragma once
// fork: -p without a model is read like a message of the chat page: sparky -p "draw a fox", sparky -p "sdxl. a red fox". The server with all its models
// runs for this one message, text goes to the terminal and what is made into the folder one stands in (another one: --media-path, a name: -o)

#include "../server/server-step-fork.h"

#include <cstring>
#include <string>
#include <vector>

constexpr const char * CLI_REF = "ref="; // in front of a file of -ref, in the list of all files

struct cli_message {
    bool        on = false; // no model is named
    std::string text, out;
    std::vector<std::string> media;  // --image, --audio, --video, as given
    std::vector<std::string> refs;   // -ref
    std::vector<std::string> server; // options for the server and its models
};

inline cli_message cli_message_of(int argc, const char * const * argv) {
    cli_message res;
    bool asks = false;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        const auto is = [&](std::initializer_list<const char *> names) { for (const char * n : names) { if (arg == n) { return true; } } return false; };
        if (is({ "-m", "--model", "-mh", "-ml", "-hf", "-hfr", "--hf-repo", "-mu", "--model-url", "-dr", "--docker-repo", "--server-base", "-h", "--help", "--usage" })) { return {}; }
        if (is({ "-st", "--single-turn" })) { continue; }
        const bool prompt = is({ "-p", "--prompt" }), out = is({ "-o", "--output", "--output-file" }), media = is({ "-img", "--image", "--audio", "--video" }), ref = is({ "-ref", "-refs", "--ref", "--refs" });
        if ((prompt || out || media || ref) && i + 1 < argc) {
            const std::string value = argv[++i];
            if (prompt) { res.text = value; asks = true; } else if (out) { res.out = value; } else if (ref) { res.refs.push_back(value); } else { res.media.push_back(value); }
            continue;
        }
        res.server.push_back(arg);
    }
    res.on = asks && !res.text.empty();
    return res;
}

// -m q4: a short name of the list instead of files, or several that work one after the other, -m "kr2 up2 rmb t3d". "": files, or nothing
inline std::string cli_model_word(const std::vector<std::string> & args, size_t & at) {
    for (at = 1; at + 1 < args.size(); at++) {
        if (args[at] == "-p" || args[at] == "--prompt") { at++; continue; }
        if (args[at] != "-m" && args[at] != "--model") { continue; }
        const std::string & word = args[at + 1];
        std::string names; // without what stands in brackets, ani("walk, then sit")
        chat_step step;
        for (size_t i = 0; i < word.size();) {
            const size_t end = word[i] == '(' ? chat_step_brackets(word, i, step) : std::string::npos;
            if (end != std::string::npos) { i = end; } else { names += word[i++]; }
        }
        return names.empty() || names[0] == '-' || names.find_first_of("./\\,:") != std::string::npos ? "" : word;
    }
    return "";
}
// with a prompt or a picture it is the message "q4. prompt", and what is missing is downloaded. Empty: it stays a model for a chat or a server
inline std::vector<std::string> cli_word_message(const std::vector<std::string> & args, size_t at) {
    std::vector<std::string> res;
    std::string text = args[at + 1];
    bool asks = text.find('(') != std::string::npos; // kr2("a fox")
    for (size_t i = 0; i < args.size(); i++) {
        if (i == at) { i++; continue; }
        if ((args[i] == "-p" || args[i] == "--prompt") && i + 1 < args.size()) { text += ". " + args[++i]; asks = true; continue; }
        const bool picture = args[i] == "-i" || args[i] == "--init-img" || args[i] == "-img" || args[i] == "--image";
        asks = asks || picture || chat_short_option(args[i]) == "--ref";
        res.push_back(picture ? "--image" : args[i]);
    }
    if (!asks) { return {}; }
    res.insert(res.end(), { "-p", text });
    return res;
}

// a streamed answer for the terminal: a link to a file that was made becomes the name of the file, the picture above it goes
struct cli_media_text {
    std::vector<std::string> files; // named so far
    std::string rest;

    std::string take(const std::string & piece, bool last = false) {
        static const std::string page = "/media?file=", own = "\xe2\x81\xa3"; // MEDIA_PAGE and CHAT_OWN of the server
        rest += piece;
        std::string res;
        while (!rest.empty()) {
            const size_t at = std::min(rest.find_first_of("![\xe2"), rest.size());
            res += rest.substr(0, at);
            rest.erase(0, at);
            if (rest.empty()) { break; }
            if (rest[0] == '\xe2') {
                if (rest.size() < own.size() && !last) { break; }
                if (rest.compare(0, own.size(), own) == 0) { rest.erase(0, own.size()); } else { res += rest[0]; rest.erase(0, 1); }
                continue;
            }
            const bool shown = rest[0] == '!';
            const size_t mid = rest.find("]("), end = mid == std::string::npos ? mid : rest.find(')', mid), line = rest.find('\n');
            const bool open = !(shown && rest.size() > 1 && rest[1] != '[') && line == std::string::npos && rest.size() < 1000 && end == std::string::npos;
            if (open && !last) { break; } // the rest of the link is on its way
            const size_t name = end == std::string::npos ? end : rest.find(page, mid);
            if ((shown && rest.compare(0, 2, "![") != 0) || end == std::string::npos || line < end || name == std::string::npos || name > end) {
                res += rest[0];
                rest.erase(0, 1);
                continue;
            }
            const std::string file = rest.substr(name + page.size(), end - name - page.size());
            if (shown) { // its name stands two lines below
                if (rest.size() < end + 3 && !last) { break; }
                rest.erase(0, end + 1);
                rest.erase(0, std::min(rest.find_first_not_of('\n'), rest.size()));
                continue;
            }
            files.push_back(file);
            res += file;
            rest.erase(0, end + 1);
        }
        return res;
    }
};

// -o fox.png: the last file of this kind that was made gets the name. "": none was
inline std::string cli_file_for(const std::vector<std::string> & files, const std::string & out) {
    const std::string kind = std::filesystem::u8path(out).extension().u8string();
    if (!files.empty() && kind.empty()) { return files.back(); } // -o fox: the last one, with its own ending
    for (size_t i = files.size(); i-- > 0 && !kind.empty();) {
        if (files[i].size() > kind.size() && files[i].compare(files[i].size() - kind.size(), kind.size(), kind) == 0) { return files[i]; }
    }
    return "";
}
