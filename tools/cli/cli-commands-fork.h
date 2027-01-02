#pragma once
// fork: -p without a model is read like a message of the chat page: sparky -p "draw a fox", sparky -p "sdxl. a red fox". The server with all its models
// runs for this one message, text goes to the terminal and what is made into the folder one stands in (another one: --media-path, a name: -o)

#include "../server/server-step-fork.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <regex>
#include <string>
#include <utility>
#include <vector>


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
// -p cat,dog or "happy cat",dog: one prompt each. A shell takes the quotes away, so a comma with a space behind it belongs to the text: "a man kicks, full body". Nothing but plain words is cut
inline std::vector<std::string> cli_prompts_of(const std::string & said) {
    std::vector<std::string> res = { "" };
    for (size_t i = 0; i < said.size(); i++) {
        const unsigned char c = said[i];
        if (!std::isalnum(c) && c < 0x80 && !std::strchr(" ,-'", c)) { return { said }; } // code, numbers with a point, a list for a program
        const bool between = i > 0 && i + 1 < said.size() && !std::strchr(" ,", said[i - 1]) && !std::strchr(" ,", said[i + 1]) && !(std::isdigit((unsigned char) said[i - 1]) && std::isdigit((unsigned char) said[i + 1]));
        if (c == ',' && between) { res.emplace_back(); } else { res.back() += said[i]; }
    }
    return res;
}

// -m fl2 cat,dog is -m fl2 -p cat,dog: a word behind a short name, a picture or another prompt is a prompt
inline std::vector<std::string> cli_bare_prompts(const std::vector<std::string> & given) {
    const std::vector<std::string> args = picture_sizes_apart(given);
    std::vector<std::string> res;
    bool word = false, behind = false;
    for (size_t i = 0; i < args.size(); i++) {
        const std::string option = i == 0 ? "" : chat_short_option(args[i]);
        const bool model = option == "-m" || option == "--model";
        if (i + 1 < args.size() && (model || option == "-p" || option == "--prompt" || option == "-o" || option == "--output" || option == "--image" || option == "--audio" || option == "--video" || option == "--seed" || picture_flag_at(args, i) || !picture_flag_of_all(args, i).empty())) {
            size_t at = 0;
            if (model) { word = !cli_model_word({ "", "-m", args[i + 1] }, at).empty(); }
            res.insert(res.end(), { args[i], args[i + 1] });
            i++;
            behind = word;
            continue;
        }
        behind = behind && !args[i].empty() && args[i][0] != '-';
        if (behind) { res.push_back("-p"); }
        res.push_back(args[i]);
    }
    return res;
}

// -m fl2 -p cat -p dog -m qi21 -img cat,dog -p "cat chases dog": one job after another, each is a line of its own. A job has one -m and one -p, the next of either begins another one. What is given
// between two prompts is for the second, -o is for the job before it. A prompt without a -m goes to the model before it. What is no part of a job is for all of them
inline std::vector<std::vector<std::string>> cli_jobs(const std::vector<std::string> & args, std::vector<int> * commands = nullptr) { // commands: which -m of the line each is of
    struct job { std::vector<std::string> model, given; bool prompt = false; int command = 0; };
    std::vector<job> jobs(1);
    std::vector<std::string> all, next; // next: pictures behind a prompt, whose they are shows what comes
    const auto give = [](job & j, std::vector<std::string> & from) { j.given.insert(j.given.end(), from.begin(), from.end()); from.clear(); };
    for (size_t i = 1; i < args.size(); i++) {
        const auto is = [&](std::initializer_list<const char *> names) { for (const char * n : names) { if (args[i] == n) { return true; } } return false; };
        const bool model = is({ "-m", "--model" }), prompt = is({ "-p", "--prompt" }), out = is({ "-o", "--output", "--output-file" });
        const bool media = is({ "-img", "--image", "-i", "--init-img", "--audio", "--video" }) || chat_short_option(args[i]) == "--image";
        const bool own = picture_flag_at(args, i) && !jobs.back().model.empty(); // a switch of the model in front of it
        if (!(model || prompt || out || media || own) || i + 1 >= args.size()) {
            all.push_back(args[i]);
            if (!picture_flag_of_all(args, i).empty()) { all.push_back(args[++i]); }
            continue;
        }
        const std::vector<std::string> pair = { args[i], args[i + 1] };
        i++;
        if (own) { for (auto & j : jobs) { if (j.command == jobs.back().command) { j.model.insert(j.model.end(), pair.begin(), pair.end()); } } continue; }
        if (media) { auto & to = jobs.back().prompt ? next : jobs.back().given; to.insert(to.end(), pair.begin(), pair.end()); continue; }
        if (model) {
            give(jobs.back(), next);
            const int command = jobs.back().command;
            if (!jobs.back().model.empty() || jobs.back().prompt) { jobs.emplace_back(); }
            jobs.back().command = command + 1;
            jobs.back().model = pair;
            continue;
        }
        if (prompt && jobs.back().prompt) { job same; same.model = jobs.back().model; same.command = jobs.back().command; jobs.push_back(same); give(jobs.back(), next); }
        size_t at = 0;
        std::vector<std::string> texts = { pair[1] };
        if (prompt && !jobs.back().model.empty() && !cli_model_word({ "", "-m", jobs.back().model[1] }, at).empty()) { texts = cli_prompts_of(pair[1]); }
        const job before = jobs.back(); // what is given to one of them is given to all
        for (size_t k = 0; k < texts.size(); k++) {
            if (k > 0) { jobs.push_back(before); }
            jobs.back().prompt = jobs.back().prompt || prompt;
            jobs.back().given.insert(jobs.back().given.end(), { pair[0], texts[k] });
        }
    }
    give(jobs.back(), next);
    std::vector<std::vector<std::string>> res;
    for (auto & j : jobs) {
        res.push_back({ args.empty() ? "" : args[0] });
        if (commands) { commands->push_back(j.command); }
        for (const auto * part : { &all, &j.model, &j.given }) { res.back().insert(res.back().end(), part->begin(), part->end()); }
    }
    return res;
}

struct cli_message {
    int         command = 0; // which -m of the line
    bool        goes_on = false; // no prompt: it works on what the jobs before it made, and on a file of its own before these
    bool        on = false; // no model is named
    std::string text, out;
    std::vector<std::string> media;  // --image, --audio, --video, as given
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
        const bool prompt = is({ "-p", "--prompt" }), out = is({ "-o", "--output", "--output-file" }), media = is({ "--audio", "--video" }) || chat_short_option(arg) == "--image";
        if ((prompt || out || media) && i + 1 < argc) {
            const std::string value = argv[++i];
            if (prompt) { res.text = value; asks = true; } else if (out) { res.out = value; } else { res.media.push_back(value); }
            continue;
        }
        res.server.push_back(arg);
    }
    res.on = asks && !res.text.empty();
    return res;
}

// -m fl2 -w 512 is fl2(width=512): what a model takes belongs to its message, in a terminal as in a chat. The switch of a chain is for its first model, -gw 512 for each of them, but for one that has its own
inline std::vector<std::string> cli_switches_in(const std::vector<std::string> & args) {
    typedef std::vector<std::pair<std::string, std::string>> list;
    size_t at = 0;
    const std::string word = cli_model_word(args, at);
    if (word.empty()) { return args; }
    list own, all;
    std::vector<std::string> res;
    const auto put = [](list & to, const std::string & option, const std::string & value) {
        std::string name = option == "-seed" ? "--seed" : chat_short_option(option);
        const auto & fields = picture_flag_fields();
        if (const auto it = fields.find(name); it != fields.end()) { for (const auto & [flag, field] : fields) { if (field == it->second && flag.rfind("--", 0) == 0) { name = flag; } } } // -W
        name.erase(0, 2);
        to.erase(std::remove_if(to.begin(), to.end(), [&](const auto & v) { return v.first == name; }), to.end()); // the last one counts
        to.push_back({ name, value });
    };
    for (size_t i = 0; i < args.size(); i++) {
        const std::string of_all = picture_flag_of_all(args, i);
        if (of_all == "-seed") { res.insert(res.end(), { "--seed", args[++i] }); continue; }
        if (!of_all.empty()) { put(all, of_all, args[i + 1]); if (all.back().first == "up") { all.back().first = "gup"; } i++; continue; }
        if (picture_flag_at(args, i)) { put(own, args[i], args[i + 1]); i++; continue; }
        const bool pair = i + 1 < args.size() && (i == at || args[i] == "-p" || args[i] == "--prompt");
        if (i == at) { at = res.size() + 1; i++; res.insert(res.end(), { args[i - 1], args[i] }); continue; }
        res.push_back(args[i]);
        if (pair) { res.push_back(args[++i]); }
    }
    if (own.empty() && all.empty()) { return res; }
    std::string made;
    for (size_t i = 0, k = 0; i < word.size(); k++) { // each model of the chain
        const size_t name = std::min(word.find_first_not_of(" \t", i), word.size()), end = std::min(word.find_first_of("( \t", name), word.size());
        made += word.substr(i, end - i);
        i = end;
        if (name == word.size()) { break; }
        chat_step step;
        std::string inside;
        if (i < word.size() && word[i] == '(') {
            const size_t closed = chat_step_brackets(word, i, step);
            if (closed == std::string::npos) { return args; } // the message says so
            inside = word.substr(i + 1, closed - i - 2);
            i = closed;
        }
        const auto has = [&](const list & in, const std::string & key) { return std::any_of(in.begin(), in.end(), [&](const auto & v) { return v.first == key; }); };
        list given = k == 0 ? own : list();
        for (const auto & v : all) { const std::string one = v.first == "gup" ? "up" : v.first; if (!has(given, one) && !has(step.values, one)) { given.push_back(v); } }
        for (const auto & [key, value] : given) { inside += (inside.empty() ? "" : ", ") + key + "=" + (value.find_first_of(" \t,()") == std::string::npos ? value : "\"" + value + "\""); }
        if (!inside.empty()) { made += "(" + inside + ")"; }
    }
    res[at] = made;
    return res;
}

// with a prompt or a picture it is the message "q4. prompt", and what is missing is downloaded. Empty: it stays a model for a chat or a server
inline std::vector<std::string> cli_word_message(const std::vector<std::string> & given, size_t at) {
    const std::vector<std::string> args = cli_switches_in(given);
    cli_model_word(args, at);
    std::vector<std::string> res;
    std::string text = args[at + 1];
    bool asks = text.find('(') != std::string::npos; // kr2("a fox")
    for (size_t i = 0; i < args.size(); i++) {
        if (i == at) { i++; continue; }
        if ((args[i] == "-p" || args[i] == "--prompt") && i + 1 < args.size()) { text += ". " + args[++i]; asks = true; continue; }
        const bool picture = args[i] == "-i" || args[i] == "--init-img" || chat_short_option(args[i]) == "--image";
        asks = asks || picture;
        res.push_back(picture ? "--image" : args[i]);
    }
    if (!asks) { return {}; }
    res.insert(res.end(), { "-p", text });
    return res;
}

// the jobs of a line as messages. Empty: it is one job, or a model is named by its files, why says so then
inline std::vector<cli_message> cli_messages_of(const std::vector<std::string> & args, std::string & why) {
    std::vector<cli_message> res;
    std::vector<int> commands;
    const auto jobs = cli_jobs(args, &commands);
    for (size_t k = 0; k < jobs.size() && jobs.size() > 1; k++) {
        size_t at = 0;
        std::vector<std::string> line = cli_switches_in(jobs[k]);
        const bool model = std::find(line.begin(), line.end(), "-m") != line.end() || std::find(line.begin(), line.end(), "--model") != line.end();
        const std::string word = cli_model_word(line, at);
        if (model && word.empty()) { why = "several jobs in one line name their models by short names, -m fl2, and not by files"; return {}; }
        bool goes_on = false;
        if (model) {
            line = cli_word_message(jobs[k], at);
            const auto given = [&](const std::string & a) { return a == "-p" || a == "--prompt" || a == "-img" || a == "--image" || a == "-i" || a == "--init-img" || a == "--audio" || a == "--video" || chat_short_option(a) == "--image"; };
            const auto says = [](const std::string & a) { return a == "-p" || a == "--prompt"; };
            goes_on = k > 0 ? std::none_of(jobs[k].begin(), jobs[k].end(), says) : line.empty() && std::none_of(jobs[k].begin(), jobs[k].end(), given); // ani(walk) too, and with an object of its own: the clip is from before
            if (line.empty()) { line = cli_switches_in(jobs[k]); line.erase(line.begin() + at, line.begin() + at + 2); line.insert(line.end(), { "-p", word }); }
        }
        std::vector<const char *> argv;
        for (const auto & a : line) { argv.push_back(a.c_str()); }
        res.push_back(cli_message_of((int) argv.size(), argv.data()));
        res.back().goes_on = goes_on;
        res.back().command = commands[k];
        if (!res.back().on || (goes_on && k == 0)) { why = "nothing to do for " + (word.empty() ? "a part of the line" : word) + ": give it a prompt (-p) or a file (-img)"; return {}; }
    }
    return res;
}

// a file as a job names it: one that a job before it made, by its name of -o, by its prompt or by its file, fl2_2, else one on the disk
inline std::string cli_made_of(const std::vector<std::pair<std::string, std::string>> & made, const std::string & name, const std::string & reads = "") {
    const auto path = [&](size_t i) { return std::filesystem::u8path(made[i].second); };
    const auto rank = [&](size_t i) { return media_kind_rank(path(i).extension().u8string(), reads); };
    for (size_t i = made.size(); i-- > 0;) { if (made[i].first == name && rank(i) >= 0) { return made[i].second; } }
    const std::string there = media_on_disk(name, reads, true);
    std::error_code ec;
    for (const int fits : { 3, 2, 1 }) {
        size_t best = made.size();
        for (size_t i = made.size(); i-- > 0;) { if (rank(i) >= 0 && media_named(path(i).stem().u8string(), name) == fits && (best == made.size() || rank(i) < rank(best))) { best = i; } }
        if (best < made.size()) { return made[best].second; }
        if (fits == 2 && std::filesystem::exists(std::filesystem::u8path(there), ec)) { return there; }
    }
    return media_on_disk(name, reads);
}

// What the server made gets a short name here: the command, which one of its files in this line it is and the words of the prompt, img2_red-fox.png, or fl2_2_red-fox.png behind a digit. What a later step makes of it only adds to that:
// fl2_2_red-fox_x2_up2.png. A file of an earlier line stays: there(name) says that one begins so, then the next one is fl2_2_red-fox_2.png
struct cli_names {
    std::map<std::string, int> counts;        // of each command
    std::map<std::string, std::string> short_of; // what stands for the long start of a name

    std::string of(const std::string & file, const std::string & command, const std::function<bool(const std::string &)> & there) {
        static const std::regex made("^([a-z]+)-(.*?)-?((?:[0-9]+x[0-9]+)-)?([0-9]{8}-[0-9]{6}-[0-9a-f]{8}(?:-[0-9]{1,4})?)((?:_[0-9a-z]{1,16})*)(\\.[a-z0-9]+)$");
        std::smatch m;
        if (!std::regex_match(file, m, made)) { return file; }
        std::string done = m[5];
        const std::string start = file.substr(0, file.size() - done.size() - m[6].length());
        auto it = short_of.find(start);
        if (it == short_of.end()) {
            const size_t end = done.find('_', 1);
            const std::string by = done.empty() ? command.empty() ? m[1].str() : command : done.substr(1, end == std::string::npos ? end : end - 1);
            const std::string name = by + (!by.empty() && std::isdigit((unsigned char) by.back()) ? "_" : "") + std::to_string(++counts[by]) + (m[2].length() ? "_" + m[2].str() : "");
            std::string free = name;
            for (int i = 2; there(free); i++) { free = name + "_" + std::to_string(i); }
            it = short_of.emplace(start, free).first;
            commands[start] = done.empty() ? "" : "_" + by;
        }
        const std::string & by = commands[start];
        if (!by.empty() && done.compare(0, by.size(), by) == 0) { done.erase(0, by.size()); }
        return it->second + done + m[6].str();
    }
private:
    std::map<std::string, std::string> commands;
};

// A line for the terminal that was put into the chat: sp -m fl2 cat,dog -m kr2 -img cat,dog -p "both on a sofa". One job for each message of it, in the order they run. Several lines are one after the other,
// a backslash at the end goes on, what follows a # is a remark. Empty: these are words for a model and no such line
inline std::vector<cli_message> cli_cells(const std::string & text, std::string & why) {
    std::vector<std::string> lines = { "" };
    char quote = 0;
    for (size_t i = 0; i < text.size(); i++) {
        const char c = text[i];
        if (quote ? c == quote : c == '"' || c == '\'') { quote = quote ? 0 : c; }
        const size_t behind = c == '\\' ? text.find_first_not_of(" \t\r", i + 1) : std::string::npos;
        if (!quote && behind != std::string::npos && text[behind] == '\n') { lines.back() += ' '; i = behind; continue; }
        if (!quote && c == '#' && (i == 0 || std::strchr(" \t\n", text[i - 1]))) { i = text.find('\n', i); if (i == std::string::npos) { break; } i--; continue; }
        if (!quote && c == '\n') { lines.emplace_back(); } else { lines.back() += c; }
    }
    static const std::regex start(R"(^\s*(?:\$\s+)?(?:(?:[^\s"]*[/\\])?(?:sp|sparky)(?:\.exe)?\s+(?=-)|(?=-m\s)))", std::regex::icase);
    std::vector<cli_message> res;
    if (quote) { return res; }
    for (const auto & line : lines) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) { continue; }
        std::smatch m;
        if (!std::regex_search(line, m, start)) { return {}; }
        std::vector<std::string> args = chat_words(m.suffix().str());
        args.insert(args.begin(), "sp");
        args.erase(std::remove_if(args.begin(), args.end(), [](const std::string & a) { return a == "-opn" || a == "-opn1"; }), args.end()); // the chat shows what is made
        const bool program = m.length() > m.position() && m.str().find_first_not_of(" \t$") != std::string::npos; // without it "-m fl2 -w 512. a fox" is a message of the chat
        for (size_t i = 1; i + 1 < args.size() && !program; i++) { if (!args[i].empty() && args[i][0] == '-' && args[i] != "-p" && args[i] != "--prompt" && !args[i + 1].empty() && args[i + 1].back() == '.') { return {}; } }
        if (program && std::any_of(args.begin(), args.end(), [](const std::string & a) { return a == "-dl" || a == "-dlv"; })) { why = "-dl and -dlv work in a terminal only. Here a file is dropped into the chat"; return {}; }
        args = cli_bare_prompts(args);
        size_t at = 0;
        std::vector<cli_message> jobs = cli_messages_of(args, why);
        if (!why.empty()) { if (!program) { why.clear(); } return {}; }
        if (jobs.empty()) { // one job
            const auto one = cli_model_word(args, at).empty() ? std::vector<std::string>() : cli_word_message(args, at);
            std::vector<const char *> argv;
            for (const auto & a : one) { argv.push_back(a.c_str()); }
            jobs.push_back(cli_message_of((int) argv.size(), argv.data()));
            if (!jobs[0].on) { why = !program ? "" : "a line in the chat names its models by short names and says what to do: sp -m fl2 -p \"a fox\""; return {}; }
        }
        const int before = res.empty() ? 0 : res.back().command;
        for (auto & job : jobs) { job.command += before + 1; res.push_back(job); }
    }
    return res;
}

// a streamed answer for the terminal: a link to a file that was made becomes the name of the file, the picture above it goes
struct cli_media_text {
    std::vector<std::string> files; // named so far
    std::function<std::string(const std::string &)> shown_as; // empty: as they are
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
            res += shown_as ? shown_as(file) : file;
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
