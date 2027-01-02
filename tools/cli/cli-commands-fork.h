#pragma once
// fork: -p without a model is read like a message of the chat page: sparky -p "draw a fox", sparky -p "sdxl. a red fox". The server with all its models
// runs for this one message, text goes to the terminal and what is made into the folder one stands in (another one: --media-path, a name: -o)

#include "../server/server-step-fork.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

constexpr const char * CLI_REF = "ref="; // in front of a file of -ref, in the list of all files

// -m fl2 -p cat -p dog -m kr2 -ref cat,dog -p "cat chases dog": one job after another, each is a line of its own. A job has one -m and one -p, the next of either begins another one. What is given
// between two prompts is for the second, -o is for the job before it. A prompt without a -m goes to the model before it. What is no part of a job is for all of them
inline std::vector<std::vector<std::string>> cli_jobs(const std::vector<std::string> & args) {
    struct job { std::vector<std::string> model, given; bool prompt = false; };
    std::vector<job> jobs(1);
    std::vector<std::string> all, next; // next: pictures behind a prompt, whose they are shows what comes
    const auto give = [](job & j, std::vector<std::string> & from) { j.given.insert(j.given.end(), from.begin(), from.end()); from.clear(); };
    for (size_t i = 1; i < args.size(); i++) {
        const auto is = [&](std::initializer_list<const char *> names) { for (const char * n : names) { if (args[i] == n) { return true; } } return false; };
        const bool model = is({ "-m", "--model" }), prompt = is({ "-p", "--prompt" }), out = is({ "-o", "--output", "--output-file" });
        const bool media = is({ "-img", "--image", "-i", "--init-img", "--audio", "--video" }) || chat_short_option(args[i]) == "--ref";
        if (!(model || prompt || out || media) || i + 1 >= args.size()) { all.push_back(args[i]); continue; }
        const std::vector<std::string> pair = { args[i], args[i + 1] };
        i++;
        if (media) { auto & to = jobs.back().prompt ? next : jobs.back().given; to.insert(to.end(), pair.begin(), pair.end()); continue; }
        if (model) {
            give(jobs.back(), next);
            if (!jobs.back().model.empty() || jobs.back().prompt) { jobs.emplace_back(); }
            jobs.back().model = pair;
            continue;
        }
        if (prompt && jobs.back().prompt) { const auto same = jobs.back().model; jobs.emplace_back(); jobs.back().model = same; give(jobs.back(), next); }
        jobs.back().prompt = jobs.back().prompt || prompt;
        jobs.back().given.insert(jobs.back().given.end(), pair.begin(), pair.end());
    }
    give(jobs.back(), next);
    std::vector<std::vector<std::string>> res;
    for (auto & j : jobs) {
        res.push_back({ args.empty() ? "" : args[0] });
        for (const auto * part : { &all, &j.model, &j.given }) { res.back().insert(res.back().end(), part->begin(), part->end()); }
    }
    return res;
}

struct cli_message {
    bool        goes_on = false; // no prompt and no file: it works on what the jobs before it made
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

// the jobs of a line as messages. Empty: it is one job, or a model is named by its files, why says so then
inline std::vector<cli_message> cli_messages_of(const std::vector<std::string> & args, std::string & why) {
    std::vector<cli_message> res;
    const auto jobs = cli_jobs(args);
    for (size_t k = 0; k < jobs.size() && jobs.size() > 1; k++) {
        size_t at = 0;
        std::vector<std::string> line = jobs[k];
        const bool model = std::find(line.begin(), line.end(), "-m") != line.end() || std::find(line.begin(), line.end(), "--model") != line.end();
        const std::string word = cli_model_word(line, at);
        if (model && word.empty()) { why = "several jobs in one line name their models by short names, -m fl2, and not by files"; return {}; }
        bool goes_on = false;
        if (model) {
            line = cli_word_message(jobs[k], at);
            const auto given = [&](const std::string & a) { return a == "-p" || a == "--prompt" || a == "-img" || a == "--image" || a == "-i" || a == "--init-img" || a == "--audio" || a == "--video" || chat_short_option(a) == "--ref"; };
            goes_on = std::none_of(jobs[k].begin(), jobs[k].end(), given) && (k > 0 || line.empty()); // ani(walk) too: what it moves is from before
            if (line.empty()) { line = jobs[k]; line.erase(line.begin() + at, line.begin() + at + 2); line.insert(line.end(), { "-p", word }); }
        }
        std::vector<const char *> argv;
        for (const auto & a : line) { argv.push_back(a.c_str()); }
        res.push_back(cli_message_of((int) argv.size(), argv.data()));
        res.back().goes_on = goes_on;
        if (!res.back().on || (goes_on && k == 0)) { why = "nothing to do for " + (word.empty() ? "a part of the line" : word) + ": give it a prompt (-p) or a file (-img)"; return {}; }
    }
    return res;
}

// a file as a job names it: one that a job before it made, by its name of -o or by its prompt, or one on the disk
inline std::string cli_made_of(const std::vector<std::pair<std::string, std::string>> & made, const std::string & name) {
    for (size_t i = made.size(); i-- > 0;) { if (made[i].first == name) { return made[i].second; } }
    return name;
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
