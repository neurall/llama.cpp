#pragma once
// fork: commands in a chat message. A line that begins with the short name of a model is one, up to its first single dot: sd.fox or sd --seed 7. a red fox
// What stands behind the dot is the prompt. The form of before, .. sd --seed 7 .. a red fox, is still read (-ssep names another separator).
// On with -sint only. A chat program sends its whole history with each request, so the commands of the earlier messages are read again:
// what a chat has set stays for that chat and nothing is kept on the server. The model never sees them. The request field "params" is read as a last command

#include "server-common.h"
#include "server-http.h"
#include "server-picture-request-fork.h"
#include "server-step-fork.h"

#include <cstring>
#include <filesystem>
#include <functional>
#include <array>
#include <map>
#include <algorithm>
#include <regex>
#include <string>
#include <utility>
#include <vector>

struct chat_state {
    std::map<std::string, std::string> model; // options the model is started with: -m, --lora ...
    json fields = json::object();             // of the request: steps, temperature ...
    json media  = json::array();              // [kind, file] of the message itself: --image, --audio, --video; ["extract", "1"]: frames of the last clip
};

struct chat_commands {
    chat_state state;
    bool any  = false; // a command stands somewhere in the chat
    bool only = false; // the last message is nothing but a command: the server answers
    long long frame = 0;              // the last message asks to see this frame of the last clip
    std::vector<std::string> sound;   // the last message puts a sound on a clip: "set" or "append", and the names behind it
    std::vector<std::string> mask;    // the last message cuts a thing out of the last picture: "getmask" or "setmask", and the name of the thing or its box
    std::vector<std::string> to;      // the last message asks for the last file in another format: the format, and the file where it is named
    std::vector<std::string> remote;  // the last message adds a model of another server or removes it: "add", address, token, name, model there; "remove", name
    std::string list;                 // "models", "loras", "stats" or "unload": what the last message asks of the server
    std::vector<std::string> folders; // that the chat named behind it, in all its messages
    std::vector<std::string> asked;   // and in the last one
};

static constexpr const char * CHAT_LORAS[] = { "--lora", "--lora-scaled", "-lorah", "-loral" };
inline bool chat_has_loras(const std::map<std::string, std::string> & model) { return std::any_of(std::begin(CHAT_LORAS), std::end(CHAT_LORAS), [&](const char * k) { return model.count(k) > 0; }); }
// ":0.8" behind the path of a LoRA, or "": C:\x has a colon too
inline std::string chat_lora_scale(const std::string & one) {
    static const std::regex form("(?:.*)(:[-+]?[0-9]*\\.?[0-9]+)");
    std::smatch m;
    return std::regex_match(one, m, form) ? m[1].str() : "";
}

// options of the model's start that a chat may give. Nothing here writes a file, opens a port or downloads
inline const char * chat_model_option(const std::string & arg) {
    static const std::map<std::string, const char *> known = {
        { "-m", "-m" }, { "--model", "-m" }, { "-mm", "--mmproj" }, { "--mmproj", "--mmproj" }, { "--lora", "--lora" }, { "--lora-scaled", "--lora-scaled" },
        { "-mh", "-mh" }, { "-ml", "-ml" }, { "-lorah", "-lorah" }, { "-loral", "-loral" }, // for the network for high or low noise of a model with two
        { "-md", "-md" }, { "--model-draft", "-md" }, { "--spec-type", "--spec-type" }, { "-c", "-c" }, { "--ctx-size", "-c" }, { "-dev", "-dev" }, { "--device", "-dev" },
    };
    const auto it = known.find(arg);
    return it == known.end() ? nullptr : it->second;
}

// files for a model that sees or hears, as llama-cli takes them, and the frames of the last clip as pictures
inline bool chat_media_option(const std::string & arg) {
    return arg == "--image" || arg == "--audio" || arg == "--video" || arg == "--mask" || arg == "--extract" || arg == "extract" || arg == "--frame" || arg == "frame";
}

inline const std::map<std::string, std::string> & chat_number_options() {
    static const std::map<std::string, std::string> res = {
        { "--temp", "temperature" }, { "--temperature", "temperature" }, { "--top-p", "top_p" }, { "--min-p", "min_p" }, { "--repeat-penalty", "repeat_penalty" },
        { "--top-k", "top_k" }, { "-s", "seed" }, { "--seed", "seed" }, { "-seed", "seed" }, { "-gseed", "seed" }, { "-n", "max_tokens" }, { "--predict", "max_tokens" }, { "--n-predict", "max_tokens" },
    };
    return res;
}

inline void chat_apply(chat_state & state, std::vector<std::string> words) {
    words.insert(words.begin(), "chat");
    std::vector<char *> argv;
    for (auto & w : words) { argv.push_back(w.data()); }
    argv.push_back(nullptr);
    int argc = (int) words.size();
    chat_state now;
    std::string files; // of -mh and -ml
    now.fields = picture_flags_of(argc, argv.data());
    picture_options_of(now.fields, {}); // throws when a value is out of range
    for (int i = 1; i < argc; i += 2) {
        const std::string arg = argv[i];
        const char * name = chat_model_option(arg);
        if (chat_media_option(arg)) {
            if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
            if (arg.find("frame") != std::string::npos) {
                if (frames_share(argv[i + 1]).second != 1) { throw std::invalid_argument("frame needs the number of a frame, the first is 1"); }
                now.media.push_back(json::array({ "extract", std::string("#") + argv[i + 1] }));
                continue;
            }
            if (arg.find("extract") != std::string::npos) {
                if (!frames_share(argv[i + 1]).second) { throw std::invalid_argument("extract needs a number of frames or a share of them, 1 or 25% or 100%"); }
                now.media.push_back(json::array({ "extract", argv[i + 1] }));
                continue;
            }
            if (arg == "--audio") { now.fields["voice_file"] = argv[i + 1]; } // a model that speaks keeps this voice for the messages that follow
            if (arg == "--mask") { now.media.push_back(json::array({ "mask", argv[i + 1] })); continue; } // a box has commas
            for (const auto & file : string_split<std::string>(argv[i + 1], ',')) { now.media.push_back(json::array({ arg.substr(2), file })); }
            continue;
        }
        if (arg == "--tts-lang" && i + 1 < argc) { now.fields["lang"] = argv[i + 1]; continue; }
        const auto number = chat_number_options().find(arg);
        if (!name && number == chat_number_options().end()) { throw std::invalid_argument(arg + " cannot be given in a chat"); }
        if (i + 1 >= argc)                                  { throw std::invalid_argument(arg + " needs a value"); }
        const std::string value = argv[i + 1];
        if (name) {
            now.model[name] = value;
            if (!strcmp(name, "-mh") || !strcmp(name, "-ml")) { files += (files.empty() ? "" : ",") + value; }
            continue;
        }
        const json v = json::parse_no_throw(value);
        const bool whole = number->second == "top_k" || number->second == "seed" || number->second == "max_tokens";
        if (!v.is_number() || (whole && !v.is_number_integer())) { throw std::invalid_argument(arg + " needs a " + (whole ? "whole number" : "number") + ", got '" + value + "'"); }
        now.fields[number->second] = v;
    }
    if (!files.empty()) { std::string & all = now.model["-m"]; all += (all.empty() ? "" : ",") + files; } // they are files of the model like the others
    for (const auto & file : now.media) { state.media.push_back(file); }
    if (now.model.count("-m")) {
        now.media = state.media;
        state = now; // another model: LoRAs and settings of the one before do not fit it
        return;
    }
    if (chat_has_loras(now.model)) { for (const char * k : CHAT_LORAS) { state.model.erase(k); } }
    for (const auto & [k, v] : now.model) { state.model[k] = v; }
    for (const auto & [k, v] : now.fields.items()) { state.fields[k] = v; }
}

inline bool chat_is_url(const std::string & word) { return word.compare(0, 8, "https://") == 0 || word.compare(0, 7, "http://") == 0; }

inline bool chat_is_rules(const std::string & word) { return word == "rules" || word == "teach"; }

// a model file by its path or address
inline bool chat_is_file(const std::string & word) {
    const auto ends = [&](const std::string & e) { return word.size() > e.size() && word.compare(word.size() - e.size(), e.size(), e) == 0; };
    return chat_is_url(word) || ((ends(".gguf") || ends(".safetensors") || ends(".pth") || ends(".ckpt") || ends(".pt") || ends(".bin")) && word.find_first_of("/\\") != std::string::npos);
}

// the server's own commands: no word of a language, so that no sentence begins with one
inline const std::map<std::string, std::string> & chat_own_commands() {
    static const std::map<std::string, std::string> res = {
        { "mls", "models" }, { "lrs", "loras" }, { "sts", "stats" }, { "unl", "unload" }, { "rld", "reload" }, { "rls", "rules" }, { "xtr", "extract" }, { "frm", "frame" },
        { "sau", "set audio" }, { "aau", "append audio" }, { "getmask", "getmask" }, { "setmask", "setmask" }, { "rma", "add oai" }, { "rmd", "remove" },
    };
    return res;
}

// "to spz", "to spz dog.ply": a sentence may begin with "to", so the format has to follow
inline bool chat_is_to(const std::vector<std::string> & words) {
    const auto same = [](std::string w, const char * as) { for (char & c : w) { c = (char) std::tolower((unsigned char) c); } return w == as; };
    return words.size() > 1 && words.size() < 4 && same(words[0], "to") && same(words[1], "spz") && (words.size() == 2 || (words[2].size() > 4 && same(words[2].substr(words[2].size() - 4), ".ply")));
}

// an option that a chat may give
inline bool chat_option_known(const std::string & word) {
    char * argv[] = { nullptr, const_cast<char *>(word.c_str()), const_cast<char *>("1"), nullptr };
    int argc = 3;
    bool picture = false;
    try { picture_flags_of(argc, argv); picture = argc == 1; } catch (const std::exception &) { picture = true; }
    return picture || word == "--tts-lang" || chat_model_option(word) || chat_media_option(word) || chat_number_options().count(word);
}

// The first line of a text as a command: "sd.fox", "sd --seed 7. a fox", or "sd" alone on its line. It ends at the first single dot; one inside a number, a file name,
// an address or quotes is none. named: asked with a dot behind the word, "sd.", it knows whole short names only.
// A dot in front, ".models", says that a command follows: then the long names count too, and ".sd a fox" needs no second dot.
// 0: no command, the text stays. 1: one, and text is what the next lines hold. 2: one, and text is its prompt
inline int chat_line_command(std::string & text, std::string & command, const std::function<int(const std::string &)> & named) {
    size_t start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) { return 0; }
    const bool asked = text[start] == '.' && start + 1 < text.size() && std::isalpha((unsigned char) text[start + 1]);
    start += asked;
    const size_t line = std::min(text.find('\n', start), text.size());
    const auto lowered = [](std::string w) { for (char & c : w) { c = (char) std::tolower((unsigned char) c); } return w; }; // a phone begins a line with a capital
    const auto exact = [&](const std::string & w) { return named && named(lowered(w) + "."); };
    size_t end = line, word = start;
    bool option = false; // the names stand in front of the options
    char quote = 0;
    for (size_t i = start; i < line; i++) {
        const char c = text[i];
        if (quote) { quote = c == quote ? 0 : quote; continue; }
        if (c == ' ' || c == '\t') { word = i + 1; continue; }
        if ((c == '"' || c == '\'') && i == word) { quote = c; continue; }
        option = option || (c == '-' && i == word);
        if (c != '.' || i == word || text[i - 1] == '.') { continue; }
        const char next = i + 1 < line ? text[i + 1] : ' ';
        if (next == '.') { continue; }
        const std::string before = text.substr(word, i - word);
        const bool number = before.find_first_not_of("0123456789.,%-") == std::string::npos;
        if (strchr(" \t\r", next) || (number && !std::isdigit((unsigned char) next)) || (!option && (exact(before) || (word == start && chat_own_commands().count(lowered(before)))))) { end = i; break; }
    }
    const bool dot = end < line;
    std::vector<std::string> words;
    std::string found = text.substr(start, end - start);
    const auto name_then_text = [&]() { // .sd a fox
        const size_t space = text.find_first_of(" \t", start), rest = text.find_first_not_of(" \t", space);
        if (!asked || space >= line || rest >= line || text.find_first_of("\"'", start) < space || !exact(text.substr(start, space - start))) { return 0; }
        command = lowered(text.substr(start, space - start));
        text = text.substr(rest);
        return 2;
    };
    try { words = chat_words(found); } catch (const std::exception &) { return name_then_text(); }
    if (words.empty() || words[0].empty()) { return 0; }
    if (!chat_is_file(words[0]) && found.compare(0, words[0].size(), words[0]) != 0) { return 0; } // a name has no quotes: "Hello" said Tom.
    std::string first = chat_is_file(words[0]) ? words[0] : lowered(words[0]);
    for (const auto & [name, full] : chat_own_commands()) {
        const std::string said = lowered(found.substr(0, full.size()));
        if (asked && said == full && (found.size() == full.size() || strchr(" \t", found[full.size()]))) { found = name + found.substr(full.size()); first = name; break; }
    }
    if (const auto own = chat_own_commands().find(first); own != chat_own_commands().end()) {
        found = (first == "frm" && words.size() == 1 ? "s" : own->second) + found.substr(first.size());
    } else if (chat_is_to(words)) {
        found = "to spz" + found.substr(6);
    } else if (words[0][0] == '-') { // nothing but options, each with its value
        for (size_t i = 0; i < words.size(); i += 2) { if (i + 1 >= words.size() || !chat_option_known(words[i])) { return 0; } }
    } else {
        for (size_t i = 0; i < words.size() && (words[i].empty() || words[i][0] != '-'); i++) {
            for (const auto & one : string_split<std::string>(words[i], ',')) {
                if (one.empty() || exact(one) || (dot && chat_is_file(one))) { continue; }
                return name_then_text();
            }
        }
        if (!chat_is_file(words[0])) { found = first + found.substr(first.size()); }
    }
    const size_t rest = text.find_first_not_of(" \t\r\n", std::min(end + 1, text.size()));
    command = found;
    text = rest == std::string::npos ? "" : text.substr(rest);
    return dot && rest != std::string::npos && rest < line ? 2 : 1;
}

// "kr2 up2 rmb t3d rig. a cyborg": several short names and nothing else in front of the dot (or alone on the line) work one after the other, each on what the one before it made.
// The first one gets the text. NAME(text) gives a text to any of them, and one alone may have it too. img(fl2, w=512, h=512, seed=3, text): the model that does it, when it is not the usual
// one, and its switches
inline std::vector<chat_step> chat_chain_of(std::string & text, const std::function<int(const std::string &)> & named) {
    const size_t start = text.find_first_not_of(" .\t\r\n");
    if (start == std::string::npos || !named) { return {}; }
    std::vector<chat_step> res;
    bool brackets = false;
    size_t i = start;
    while (i < text.size() && text[i] != '.' && text[i] != '\n') {
        if (text[i] == ' ' || text[i] == '\t' || text[i] == '\r') { i++; continue; }
        chat_step step;
        for (; i < text.size() && std::isalnum((unsigned char) text[i]); i++) { step.name += (char) std::tolower((unsigned char) text[i]); }
        if (step.name.empty() && res.size() == 1 && !brackets && text[i] == '-') { // fl2 -up 2x -w 512. a fox: two steps, so it is read as one of brackets
            std::string rest = text, command;
            if (!chat_line_command(rest, command, named)) { return {}; }
            const auto words = chat_words(command);
            const auto up = std::find_if(words.begin(), words.end(), [](const std::string & w) { return w == "--up" || w == "-gup"; });
            if (words.size() % 2 == 0 || up == words.end()) { return {}; }
            for (size_t k = 1; k < words.size(); k += 2) {
                std::string value = words[k + 1];
                if (words[k] == "--image") { std::replace(value.begin(), value.end(), ',', ';'); }
                res[0].values.push_back({ words[k] == "-gup" ? "up" : words[k].substr(words[k].find_first_not_of('-')), value });
            }
            text = rest;
            return res;
        }
        if (step.name.empty() || res.size() == 8 || named(step.name + ".") != 1) { return {}; }
        if (i < text.size() && text[i] == '(') {
            i = chat_step_brackets(text, i, step, named);
            if (i == std::string::npos) { return {}; }
            brackets = true;
        }
        if (i < text.size() && !strchr(" \t\r\n.", text[i])) { return {}; }
        res.push_back(step);
    }
    if (i + 1 < text.size() && text[i] == '.' && !std::isspace((unsigned char) text[i + 1])) { return {}; }
    if (res.size() < 2 && !brackets) { return {}; }
    text = i < text.size() ? text.substr(std::min(text.find_first_not_of(" \t\r\n", i + 1), text.size())) : "";
    if (const std::string first = std::exchange(res[0].text, ""); !first.empty()) { text = first + (text.empty() ? "" : " " + text); }
    return res;
}

// The command a text begins with, and the text without it. Between two separators, or a line of its own (chat_line_command). A table, a pipe of a shell or <|im_start|> is none
// named: a word without a switch is the short name of a model, the same as -m WORD. prompt: what is left is the prompt and holds no other command
inline bool chat_command_of(std::string & text, std::string & command, const std::string & sep, const std::function<int(const std::string &)> & named = nullptr, bool * prompt = nullptr) {
    if (prompt && *prompt) { return false; }
    if (const int kind = chat_line_command(text, command, named)) {
        if (prompt) { *prompt = kind == 2; }
        return true;
    }
    const char * space = " \t\r\n";
    const size_t start = text.find_first_not_of(space);
    if (start == std::string::npos || text.compare(start, sep.size(), sep) != 0) { return false; }
    size_t from = start + sep.size();
    from = std::min(text.find_first_not_of(space, from), text.size());
    // it ends at a separator with a space or nothing behind it: ../models/x.gguf holds none
    const auto ends = [&](size_t i) { return text.compare(i, sep.size(), sep) == 0 && (i + sep.size() == text.size() || strchr(space, text[i + sep.size()])); };
    size_t end = from;
    for (char quote = 0; end < text.size() && (quote || !ends(end)); end++) {
        const char c = text[end];
        if (quote) { quote = c == quote ? 0 : quote; } else if (c == '"' || c == '\'') { quote = c; }
    }
    if (end >= text.size() || end == from) { return false; }
    std::vector<std::string> words;
    try { words = chat_words(text.substr(from, end - from)); } catch (const std::exception &) { return false; }
    if (words.empty() || words[0].empty()) { return false; }
    const std::string & word = words[0];
    bool known = false;
    if (word[0] != '-') { // extract 25%, models, or names of models, with nothing but switches behind: no other words
        const std::string next = words.size() > 1 ? words[1] : "";
        const bool alone = next.empty() || next[0] == '-';
        if (word == "extract" || word == "frame") {
            known = frames_share(next).second != 0;
        } else if (word == "models" || word == "loras") {
            known = alone || next[0] == '/' || next.compare(std::min<size_t>(1, next.size()), 1, ":") == 0 || text.find('"', from) < end;
        } else if (word == "reload" || word == "s" || word == "stats" || word == "unload") {
            known = alone;
        } else if (word == "rules") {
            known = alone || next[0] == '@';
        } else if (word == "teach") { // the first form of it: teach rules
            known = alone || next == "rules" || next[0] == '@';
        } else if (word == "add") {
            known = next == "oai";
        } else if (word == "remove") { // nothing behind it: "remove hats" may be a wish for a picture
            known = words.size() == 2 && text.find_first_not_of(space, end + sep.size()) == std::string::npos;
        } else if ((word == "set" || word == "append") && next == "audio") {
            known = std::all_of(words.begin() + 2, words.end(), [](const std::string & w) { const size_t dot = w.rfind('.'); return dot != std::string::npos && dot + 1 < w.size(); });
        }
        const size_t first = word == "unload" && !alone ? 1 : 0;
        if (!known) {
            known = true;
            for (size_t i = first; i < words.size() && words[i][0] != '-' && known; i++) {
                for (const auto & one : string_split<std::string>(words[i], ',')) { known = known && (one.empty() || chat_is_file(one) || (one.size() > 1 && named && named(one))); }
            }
        }
    } else {
        known = chat_option_known(word);
    }
    if (!known) { return false; }
    command = text.substr(from, end - from);
    const size_t rest = text.find_first_not_of(space, end + sep.size());
    text = rest == std::string::npos ? "" : text.substr(rest);
    return true;
}

// lists: what stands behind an option that takes more than one, and names in front of all options, with commas, spaces or new lines between them. "a, b" -> "a,b"
inline std::vector<std::string> chat_lists(const std::vector<std::string> & words, const std::function<int(const std::string &)> & named) {
    std::vector<std::string> res;
    std::string models, loras;
    const auto add = [](std::string & list, const std::string & word) {
        for (const auto & one : string_split<std::string>(word, ',')) { if (!one.empty()) { list += (list.empty() ? "" : ",") + one; } }
    };
    size_t i = 0;
    for (; i < words.size() && (words[i].empty() || words[i][0] != '-'); i++) {
        for (const auto & one : string_split<std::string>(words[i], ',')) { add(named && !chat_is_file(one) && named(one) == 2 ? loras : models, one); }
    }
    if (!models.empty()) { res.insert(res.end(), { "-m", models }); }
    if (!loras.empty())  { res.insert(res.end(), { "--lora", loras }); }
    while (i < words.size()) {
        const std::string option = words[i++];
        res.push_back(option);
        const char * model = chat_model_option(option);
        const bool list = option == "--image" || option == "--audio" || option == "--video" || (model && (!strcmp(model, "-m") || !strncmp(model, "--lora", 6) || !strncmp(model, "-lora", 5)));
        std::string value;
        while (list && i < words.size() && (words[i].empty() || words[i][0] != '-')) { add(value, words[i++]); }
        if (!value.empty()) { res.push_back(value); }
    }
    return res;
}

// stands before every answer of the server itself and is not seen (U+2063): the models get neither these answers nor what was asked for them
static constexpr const char * CHAT_OWN = "\xe2\x81\xa3";
static constexpr const char * CHAT_NOT_DONE = "Not done: ";

// the frames an answer speaks of, "frame 12", "frames 1, 17 and 33", or an answer that is one number and nothing else
inline std::vector<std::string> chat_frames_named(const std::string & text) {
    static const std::regex named(R"(\bframes?[\s#*:`]{1,8}(\d{1,6}\b(?:[\s,&*`]{0,8}(?:and|or|to)?[\s#*`]{1,8}\d{1,6}\b){0,8}))", std::regex::icase), alone(R"([\s*#`]*(\d{1,6})[\s*`.]*)"), number(R"(\d+)");
    std::vector<std::string> res;
    std::smatch one;
    if (text.size() < 40 && std::regex_match(text, one, alone)) { return { one[1].str() }; }
    for (std::sregex_iterator it(text.begin(), text.end(), named), end; it != end; ++it) {
        const std::string list = (*it)[1].str();
        for (std::sregex_iterator n(list.begin(), list.end(), number); n != end; ++n) {
            if (std::find(res.begin(), res.end(), n->str()) == res.end()) { res.push_back(n->str()); }
        }
    }
    return res;
}

// A model file of the web: { where to load it from, its name }. The page of a file on Hugging Face (/blob/) means the file.
// Throws when it is no model file or its name could leave the folder
inline std::pair<std::string, std::string> chat_url_file(std::string url) {
    url = url.substr(0, url.find_first_of("?#"));
    if (const size_t at = url.find("/blob/"); at != std::string::npos && url.compare(0, 23, "https://huggingface.co/") == 0) { url.replace(at, 6, "/resolve/"); }
    const size_t end = url.rfind('/');
    const std::string name = end == std::string::npos || end < url.find("://") + 3 ? "" : url.substr(end + 1);
    const auto ends = [&](const std::string & e) { return name.size() > e.size() && name.compare(name.size() - e.size(), e.size(), e) == 0; };
    if ((!ends(".gguf") && !ends(".safetensors") && !ends(".pth") && !ends(".ckpt") && !ends(".pt") && !ends(".bin")) || name[0] == '.' || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.+") != std::string::npos) {
        throw std::invalid_argument(url + " is not the address of a .gguf, .safetensors or .pth file");
    }
    return { url, name };
}

// "███████░░░░░░░░░░░░░ 35 % of 5.1 GiB, 62 MB/s, 1:20 left". here: bytes that came in these seconds, the rest was there from a download that was stopped
inline std::string chat_download_line(size_t done, size_t total, size_t here, double seconds) {
    const double share = (double) done / std::max<size_t>(total, 1), gib = total / 1024.0 / 1024 / 1024;
    std::string res;
    for (int i = 0; i < 20; i++) { res += i < (int) (share * 20) ? "\xe2\x96\x88" : "\xe2\x96\x91"; }
    char text[80];
    snprintf(text, sizeof(text), gib < 1 ? " %d %% of %.0f MiB" : " %d %% of %.1f GiB", (int) (share * 100), gib < 1 ? gib * 1024 : gib);
    res += text;
    if (here == 0 || seconds <= 0) { return res; }
    const int left = (int) ((total - done) / (here / seconds) + 0.5);
    snprintf(text, sizeof(text), ", %.0f MB/s, %d:%02d left", here / seconds / 1e6, left / 60, left % 60);
    return res + text;
}

// The clip whose frames are asked about: made by the message right before the last one, and the last one says "frame". "" for none.
// Later questions get no picture by themselves, frm. shows it. After chat_commands_of: a command alone in between does not count
// a chat needs the eyes of its model: a message says describe, asks for a frame or brings a file. Once they were needed they stay
inline std::string chat_frames_asked(const json & body);
inline bool chat_looks(const json & body) {
    for (const auto & m : json_value(body, "messages", json::array())) {
        if (json_value(m, "role", std::string()) != "user") { continue; }
        if (!json_value(m, "media_fork", json::array()).empty()) { return true; }
        const json content = json_value(m, "content", json());
        std::string text = content.is_string() ? content.get<std::string>() : "";
        if (content.is_array()) {
            for (const auto & part : content) {
                if (json_value(part, "type", std::string()) != "text") { return true; }
                text += json_value(part, "text", std::string()) + "\n";
            }
        }
        for (char & c : text) { c = (char) std::tolower((unsigned char) c); }
        if (text.find("describe") != std::string::npos) { return true; }
    }
    return !chat_frames_asked(body).empty();
}

inline std::string chat_frames_asked(const json & body) {
    const json messages = json_value(body, "messages", json::array());
    if (messages.size() < 2 || json_value(messages[messages.size() - 2], "role", std::string()) != "assistant") { return ""; }
    std::string asks = picture_prompt_of(body);
    for (char & c : asks) { c = (char) std::tolower((unsigned char) c); }
    if (asks.find("frame") == std::string::npos || asks.find("how many") != std::string::npos) { return ""; }
    return media_last_clip({ {"messages", json::array({ messages[messages.size() - 2] })} }).first;
}

// Puts text behind a streamed answer, in front of the event that ends it. more: gets the whole answer, "" for nothing to add
struct chat_stream_more {
    std::function<std::string(const std::string & said)> more;
    std::string rest, said;
    bool done = false;
    std::string shown; // the name the answer goes under, "" as it came
    bool hold = false; // the events from the one that ends the answer on stay in held
    std::string held;

    std::string take(const std::string & piece, bool last) {
        std::copy_if(piece.begin(), piece.end(), std::back_inserter(rest), [](char c) { return c != '\r'; }); // some servers end their lines with it
        std::string out;
        for (size_t end; (end = rest.find("\n\n")) != std::string::npos;) {
            std::string event = rest.substr(0, end + 2);
            rest.erase(0, end + 2);
            json data = event.compare(0, 7, "data: {") == 0 && (!done || !shown.empty()) ? json::parse_no_throw(event.substr(6)) : json();
            if (!shown.empty() && data.is_object()) {
                data["model"] = shown;
                event = "data: " + safe_json_to_str(data) + "\n\n";
            }
            if (!done && data.is_object() && data.contains("choices") && data["choices"].is_array() && !data["choices"].empty()) {
                json & choice = data["choices"][0];
                const json delta = json_value(choice, "delta", json::object());
                said += json_value(delta, "content", std::string());
                if (choice.contains("finish_reason") && !choice["finish_reason"].is_null()) {
                    done = true;
                    if (hold && !json_value(delta, "content", std::string()).empty()) { // a picture's answer ends in the event that holds it: only the end waits
                        json first = data;
                        first["choices"][0]["finish_reason"] = nullptr;
                        first.erase("timings");
                        first.erase("usage");
                        out += "data: " + safe_json_to_str(first) + "\n\n";
                        choice["delta"] = json::object();
                        event = "data: " + safe_json_to_str(data) + "\n\n";
                    }
                    if (const std::string text = more(said); !text.empty()) {
                        choice["finish_reason"] = nullptr;
                        choice["delta"] = { {"content", text} };
                        data.erase("timings");
                        data.erase("usage");
                        out += "data: " + safe_json_to_str(data) + "\n\n";
                    }
                }
            }
            (hold && done ? held : out) += event;
        }
        if (last) { (hold && done ? held : out) += std::exchange(rest, ""); }
        return out;
    }
};

// where a thing is, as a model that sees answers it: every "[left, top, right, bottom]" of thousandths of the picture. In pixels, a box without any size is none
static constexpr const char * MASK_ASKS = "Find in this picture: %s. Answer with JSON alone, one entry for each that you find: [{\"bbox_2d\": [left, top, right, bottom]}]. The four numbers go from 0 to 1000, of the width and of the height of the picture. Nothing found: []";
inline std::vector<std::array<double, 4>> mask_boxes(const std::string & said, int w, int h) {
    static const std::regex four("\\[\\s*(-?[0-9.]+)\\s*,\\s*(-?[0-9.]+)\\s*,\\s*(-?[0-9.]+)\\s*,\\s*(-?[0-9.]+)\\s*[\\]}]"); // some close it as "630}]"
    std::vector<std::array<double, 4>> res;
    for (std::sregex_iterator it(said.begin(), said.end(), four), end; it != end; ++it) {
        std::array<double, 4> box;
        for (int i = 0; i < 4; i++) { box[i] = std::min(std::max(std::atof((*it)[i + 1].str().c_str()) / 1000, 0.0), 1.0) * (i % 2 ? h : w); }
        if (box[2] - box[0] >= 1 && box[3] - box[1] >= 1) { res.push_back(box); }
    }
    return res;
}

// What a text model writes as a command, "sd. a red fox", in the order it stands there: { the line, why it is not done or "" }.
// It is a line that begins with a short name, has its dot, and stands behind an empty line, another command or nothing: a sentence that happens to begin with such a name
// is none. In a block of code it is an example, but for a block without a language that is nothing but two or more such lines: then a dot that was left out counts as there. A model says what it read somewhere, so it gets names and settings only: no file or folder, no address, no add and no
// remove. One that repeats itself is heard once
// "sd --steps 8 a red fox" -> "sd --steps 8. a red fox"
inline std::string chat_dotted(const std::string & line) {
    size_t end = std::min(line.find(' '), line.size());
    if (line.find('.') < end) { return line; }
    while (line.compare(end, 3, " --") == 0) { // an option and its value
        const size_t value = line.find(' ', end + 1);
        if (line.find('.', end) < value || value == std::string::npos) { return line; }
        end = std::min(line.find(' ', value + 1), line.size());
        if (line[end - 1] == '.') { return line; }
    }
    return line.substr(0, end) + "." + line.substr(end);
}

inline std::vector<std::pair<std::string, std::string>> chat_commands_in(std::string said, const std::function<int(const std::string &)> & named) {
    const auto begins = [&](const std::string & line) { return !line.empty() && named && named(line.substr(0, line.find_first_of(" .")) + "."); };
    bool block = false, code = false, loose = false;
    std::string opened, whole; // the text with such blocks opened
    for (const auto & raw : string_split<std::string>(said, '\n')) {
        const std::string line = string_strip(raw);
        if (!block && !code && line == "```") { block = true; opened.clear(); continue; }
        if (block && line.compare(0, 3, "```") == 0) { // one with a language opens the next block: some models forget to close
            std::string dotted;
            bool all = true;
            int  n   = 0; // one alone is an example
            for (const auto & one : string_split<std::string>(opened, '\n')) { n += !string_strip(one).empty(); all = all && (string_strip(one).empty() || begins(string_strip(one))); dotted += chat_dotted(string_strip(one)) + "\n\n"; }
            all = all && n > 1;
            whole += all ? "\n" + dotted : "```\n" + opened + "```\n";
            loose = loose || all;
            block = false;
            if (line == "```") { continue; }
        }
        if (!block && line.compare(0, 3, "```") == 0) { code = !code; }
        (block ? opened : whole) += (loose && !block && !code && begins(line) ? chat_dotted(line) : raw) + "\n";
    }
    if (loose) { said = whole; }
    std::vector<std::pair<std::string, std::string>> res;
    bool fence = false, open = true;
    for (std::string line : string_split<std::string>(said, '\n')) {
        string_replace_all(line, "**", ""); // bold
        line = string_strip(line);
        if (line.compare(0, 3, "```") == 0) { fence = !fence; open = false; continue; }
        if (fence) { continue; }
        if (line.empty()) { open = true; continue; }
        std::string text = line, command, why;
        const int kind = open && line[0] != '-' ? chat_line_command(text, command, named) : 0;
        open = kind == 2 || (kind == 1 && line.back() == '.');
        if (!open) { continue; }
        const auto words = chat_words(command);
        for (const auto & one : words) { if (one.find_first_of("/\\") != std::string::npos) { why = "a model may not name a file or an address"; } }
        if (words[0] == "add" || words[0] == "remove" || chat_is_rules(words[0])) { why = "a model may not " + words[0] + " models"; }
        if (std::none_of(res.begin(), res.end(), [&](const auto & r) { return r.first == line; })) { res.push_back({ line, why }); }
    }
    return res;
}

// an answer without the commands in it, and without the copies of them that stand above what each gave
inline std::string chat_without_commands(const std::string & said, const std::vector<std::pair<std::string, std::string>> & commands) {
    std::string res;
    for (const auto & line : string_split<std::string>(said, '\n')) {
        std::string bare = line;
        string_replace_all(bare, "**", "");
        bare = string_strip(bare);
        const bool gone = std::any_of(commands.begin(), commands.end(), [&](const auto & c) { return bare == c.first || bare == "`" + c.first + "`" || (!bare.empty() && chat_dotted(bare) == c.first); });
        res += (gone ? "" : line) + "\n";
    }
    if (!res.empty()) { res.pop_back(); }
    return res;
}

// add oai ADDRESS [TOKEN] NAME [MODEL] -> add, ADDRESS up to /v1, TOKEN or "", NAME, MODEL or ""; remove NAME
inline std::vector<std::string> chat_remote_of(std::vector<std::string> words) {
    for (const auto & w : words) {
        if (w.empty() || std::any_of(w.begin(), w.end(), [](char c) { return (unsigned char) c < 32; })) { throw std::invalid_argument("an address, a token or a name is empty or has a line end in it"); }
    }
    if (words[0] == "add") {
        if (words.size() < 4 || words.size() > 6 || !chat_is_url(words[2])) { throw std::invalid_argument("add oai takes the address, the token and a short name for it, https://api.example.com/v1 TOKEN NAME, and behind them the model when the server has several"); }
        words.erase(words.begin() + 1);
        if (words.size() == 3) { words.insert(words.begin() + 2, ""); } // no token
        if (words.size() == 4) { words.push_back(""); }
        if (words[2] == "none") { words[2].clear(); }
        std::string & url = words[1];
        const std::string end = "/chat/completions";
        while (url.back() == '/') { url.pop_back(); }
        if (url.size() > end.size() && url.compare(url.size() - end.size(), end.size(), end) == 0) { url.resize(url.size() - end.size()); }
        if (url.find('/', url.find("://") + 3) == std::string::npos) { url += "/v1"; }
        if (url.find_first_of("@?#") != std::string::npos) { throw std::invalid_argument("the address holds a name, a password or a question; the token stands behind it"); }
    }
    std::string & name = words[words[0] == "add" ? 3 : 1];
    if (name[0] == '@') { name.erase(0, 1); }
    static const std::regex good("[A-Za-z0-9][A-Za-z0-9_.-]*[A-Za-z0-9_]");
    if (!std::regex_match(name, good)) { throw std::invalid_argument("a name has two or more letters, digits, - . or _"); }
    return words;
}

// "ask @olmo how much is 1+1": what the last message wants to know from other models, { name, question }. The text behind a name is its question, names with only "and" or a
// comma between them share one, and a name at the end gets the whole message. known: there is a model of that name; any other @word is text
inline std::vector<std::pair<std::string, std::string>> chat_asks_of(const std::string & text, const std::function<bool(const std::string &)> & known) {
    static const std::regex name(R"((^|[\s(,])@([A-Za-z0-9][\w.-]*\w))"), joins(R"([\s,&:;]*(and|or)?[\s,&:;]*)", std::regex::icase);
    std::vector<std::pair<std::string, std::string>> res;
    std::vector<std::pair<size_t, size_t>> at; // where the name stands, with its @
    for (std::sregex_iterator it(text.begin(), text.end(), name), end; it != end; ++it) {
        if (!known((*it)[2].str())) { continue; }
        res.push_back({ (*it)[2].str(), "" });
        at.push_back({ (size_t) it->position(2) - 1, (size_t) it->position(2) + it->length(2) });
    }
    for (size_t i = res.size(); i-- > 0;) {
        const std::string behind = text.substr(at[i].second, (i + 1 < res.size() ? at[i + 1].first : text.size()) - at[i].second);
        if (!std::regex_match(behind, joins) && behind.find_first_not_of(" \t\r\n.?!") != std::string::npos) {
            res[i].second = behind.substr(behind.find_first_not_of(" \t\r\n,:;"));
        } else if (i + 1 < res.size()) {
            res[i].second = res[i + 1].second;
        } else {
            res[i].second = text;
            for (size_t k = at.size(); k-- > 0;) { res[i].second.erase(at[k].first, 1); } // no @: it asks nobody again
        }
    }
    return res;
}

// What was said between the user and one model before, "@olmo ..." and "**olmo:** ...", for the next question to it. The rest of the chat stays here
inline json chat_thread_of(const json & messages, const std::string & name) {
    json res = json::array();
    const std::string to = "@" + name, from = "**" + name + ":** ";
    for (size_t i = 0; i + 1 < messages.size(); i++) {
        const json & q = messages[i], & a = messages[i + 1];
        if (json_value(q, "role", std::string()) != "user" || json_value(a, "role", std::string()) != "assistant" || !q.contains("content") || !a.contains("content") || !q["content"].is_string() || !a["content"].is_string()) { continue; }
        const std::string ask = q["content"], said = a["content"];
        const size_t at = ask.find_first_not_of(" \t\r\n");
        if (at == std::string::npos || ask.compare(at, to.size(), to) != 0 || said.compare(0, from.size(), from) != 0) { continue; }
        const auto asks = chat_asks_of(ask, [&](const std::string & w) { return w == name; });
        if (asks.size() != 1) { continue; }
        res.push_back({ {"role", "user"}, {"content", asks[0].second} });
        res.push_back({ {"role", "assistant"}, {"content", said.substr(from.size())} });
    }
    return res;
}

// the text of the last message, nullptr when it is not from the user or has none
inline json * chat_last_text(json & body) {
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) { return nullptr; }
    json & m = body["messages"].back();
    if (json_value(m, "role", std::string()) != "user" || !m.contains("content")) { return nullptr; }
    if (m["content"].is_string()) { return &m["content"]; }
    if (m["content"].is_array()) {
        for (auto & part : m["content"]) {
            if (json_value(part, "type", std::string()) == "text" && part.contains("text") && part["text"].is_string()) { return &part["text"]; }
        }
    }
    return nullptr;
}

// "sd" alone in a message keeps the chat with that model: its short name while no later message of the user holds a command, "" = none
inline std::string chat_stays_with(const json & body, const std::function<int(const std::string &)> & named) {
    const auto messages = json_value(body, "messages", json::array());
    for (size_t i = messages.size(); i-- > 0;) {
        if (json_value(messages[i], "role", std::string()) != "user") { continue; }
        json one = { {"messages", json::array({ messages[i] })} };
        const json * at = chat_last_text(one);
        std::string text = at ? at->get<std::string>() : "", command;
        if (!chat_line_command(text, command, named)) { continue; }
        const auto words = chat_words(command);
        const bool alone = i + 1 < messages.size() && text.empty() && words.size() == 1 && !chat_is_file(words[0]) && named(words[0]) == 1;
        return alone ? words[0] : "";
    }
    return "";
}

// What a text model is told by rls NAME.: which command it writes for what. text: rules.ini, a plain file that anyone may change, with .. for the separator
// and {models} for the lines with the names of the models. "describe" and "frame" may not stand in it: they load a projector or ask for a part of a clip (chat_looks, chat_frames_asked)
inline std::string chat_rules(std::string text, const std::string & sep, const std::string & models) {
    string_replace_all(text, "\r", "");
    std::string kept; // without the lines for the reader of the file
    for (const auto & line : string_split<std::string>(text, '\n')) { if (line.empty() || line[0] != ';') { kept += line + "\n"; } }
    text = kept.substr(std::min(kept.find_first_not_of('\n'), kept.size()));
    if (!text.empty()) { text.pop_back(); }
    string_replace_all(text, "..", sep);
    if (text.find("{models}") == std::string::npos) { text += "\n{models}"; }
    string_replace_all(text, "{models}", models);
    return text.substr(0, text.find_last_not_of(" \t\n") + 1);
}

// rls far. text for a model of another server: "@far RULES text", so it stands in what is said to that model. false: something else
inline bool chat_teach_far(std::string & text, const std::string & sep, const std::function<int(const std::string &)> & named, const std::string & rules) {
    std::string rest = text, command;
    if (!chat_command_of(rest, command, sep, named)) { return false; }
    auto words = chat_words(command);
    if (!chat_is_rules(words[0])) { return false; }
    std::string name = words.back();
    if (words.size() < 2 || words.size() > 3 || named(name[0] == '@' ? name.erase(0, 1) : name) != 3) { return false; }
    text = "@" + name + " " + rules + "\n\n" + rest;
    return true;
}

// What is wrong in a command that a person wrote, and at which word of it, so nothing runs before it is right. Empty: it is right, or these are words for a model
struct chat_fault {
    std::string what, word;
    size_t at = 0; // where the word begins
};
// the name that was meant: "" = none is near enough
inline std::string chat_near(const std::string & word, const std::vector<std::string> & names) {
    std::string res;
    size_t best = word.size() < 4 ? 0 : word.size() < 7 ? 1 : 2; // letters that differ
    for (const auto & name : names) {
        std::vector<size_t> row(name.size() + 1);
        for (size_t k = 0; k <= name.size(); k++) { row[k] = k; }
        for (size_t i = 1; i <= word.size(); i++) {
            size_t before = row[0];
            row[0] = i;
            for (size_t k = 1; k <= name.size(); k++) { const size_t up = row[k]; row[k] = std::min({ row[k] + 1, row[k - 1] + 1, before + (word[i - 1] != name[k - 1]) }); before = up; }
        }
        if (row.back() > 0 && row.back() <= best) { best = row.back() - 1; res = name; }
    }
    return res;
}
// names: all short names, for the one that was meant. only_names: what stands in front of the dot can be nothing but names (-m WORD), else a word that is near none of them makes it a sentence
inline chat_fault chat_wrong(const std::string & text, const std::function<int(const std::string &)> & named, const std::vector<std::string> & names, bool only_names = false) {
    const char * space = " \t\r";
    size_t i = std::min(text.find_first_not_of(" \t\r\n"), text.size());
    if (i + 1 < text.size() && text[i] == '.' && std::isalpha((unsigned char) text[i + 1])) { i++; }
    const size_t line = std::min(text.find('\n', i), text.size());
    const auto pair_wrong = [&](const std::string & option, const std::string & value) -> std::string {
        std::string w, h;
        if (option == "-wh" || option == "--wh") { return picture_sizes(value, w, h) ? "" : "-wh takes the width and the height, 512x512"; }
        if (chat_step larger; option == "--up" || option == "-gup") {
            if (!chat_up_of(value, larger)) { return "-up takes how many times larger, the model for it, or both: 2x, up2, up2,4x"; }
            return named(larger.name + ".") == 1 ? "" : "no model is called " + larger.name + (chat_near(larger.name, names).empty() ? "" : ", is it " + chat_near(larger.name, names) + "?");
        }
        if (!chat_option_known(option)) { return option + " is no switch here"; }
        chat_state none;
        try { chat_apply(none, { option, value }); } catch (const std::exception & e) { return e.what(); }
        return "";
    };
    chat_fault unknown;
    bool first = true;
    while (i < line && text[i] != '.' && text[i] != '-') {
        const size_t from = i;
        while (i < line && !strchr(" \t\r(.", text[i])) { i++; }
        std::string name = text.substr(from, i - from);
        if (i < line && text[i] == '.' && i + 1 < line && !strchr(space, text[i + 1])) { return {}; } // a file, an address
        for (char & c : name) { c = (char) std::tolower((unsigned char) c); }
        if (!named(name + ".") && !(only_names && named(name))) {
            const std::string near = chat_near(name, names);
            if (!only_names && (first || near.empty())) { return {}; }
            if (unknown.what.empty()) { unknown = { "no model is called " + name + (near.empty() ? "" : ", is it " + near + "?"), text.substr(from, i - from), from }; }
        }
        if (i < line && text[i] == '(' && i > from) {
            chat_step step;
            const size_t end = chat_step_brackets(text, i, step, named);
            if (end == std::string::npos) { return { "the bracket ( is not closed", text.substr(from, line - from), from }; }
            if (end < line && !strchr(" \t\r.", text[end])) { return { "a space or a dot has to follow the bracket )", text.substr(from, std::min(text.find_first_of(" \t", end), line) - from), from }; }
            for (auto [key, value] : step.values) {
                if (key == "img" || key == "image" || key == "fromto") { std::replace(value.begin(), value.end(), ';', ','); }
                const std::string why = key == "fromto" && std::count(value.begin(), value.end(), ',') != 1 ? "fromto takes two pictures, A;B" : pair_wrong(key == "gup" ? "-gup" : chat_short_option("--" + key), value);
                if (!why.empty()) { return { why, text.substr(from, end - from), from }; }
            }
            i = end;
        }
        first = false;
        i = std::min(text.find_first_not_of(space, i), line);
    }
    if (!unknown.what.empty()) { return unknown; }
    if (i >= line || text[i] != '-' || (first && !only_names && !chat_option_known(chat_short_option(text.substr(i, std::min(text.find_first_of(" \t\r\n", i), line) - i))))) { return {}; } // "- a list", no command
    // the switches, each with its value, up to the dot
    while (i < line && text[i] == '-') {
        const size_t from = i;
        i = std::min(text.find_first_of(space, i), line);
        const std::string option = text.substr(from, i - from);
        if (option.size() > 1 && option.back() == '.') { const std::string bare = option.substr(0, option.size() - 1); return { chat_option_known(chat_short_option(bare)) ? bare + " needs a value" : bare + " is no switch here", bare, from }; }
        if (option != "-wh" && option != "-gup" && !chat_option_known(chat_short_option(option))) { return { option + " is no switch here", option, from }; }
        i = std::min(text.find_first_not_of(space, i), line);
        if (i == line) { return { option + " needs a value", option, from }; }
        const size_t value = i;
        bool dot = false;
        if (text[i] == '"' || text[i] == '\'') {
            i = text.find(text[i], i + 1);
            if (i == std::string::npos || i >= line) { return { "the quote is not closed", text.substr(value, line - value), value }; }
            i++;
            dot = i < line && text[i] == '.';
        } else {
            i = std::min(text.find_first_of(space, i), line);
            if (text[i - 1] == '.') { i--; dot = true; }
        }
        std::string said = text.substr(value, i - value);
        if (said.size() > 1 && (said[0] == '"' || said[0] == '\'')) { said = said.substr(1, said.size() - 2); }
        const bool two = option == "-fromto" || option == "--fromto";
        const std::string why = two && std::count(said.begin(), said.end(), ',') != 1 ? option + " takes two pictures, A,B" : pair_wrong(chat_short_option(option), said);
        if (!why.empty()) { return { why, text.substr(from, i - from), from }; }
        if (dot) { break; }
        i = std::min(text.find_first_not_of(space, i), line);
    }
    return {};
}

// -m WORD on the command line, or several words with spaces: the first one that names no model, "" when all do. Such a message must not go to a text model
inline std::string chat_word_unknown(const std::string & words, const std::function<int(const std::string &)> & named) {
    if (std::string text = words; !chat_chain_of(text, named).empty()) { return ""; }
    for (size_t i = 0; i < words.size();) {
        chat_step step;
        for (; i < words.size() && !strchr(" \t\r\n(", words[i]); i++) { step.name += words[i]; }
        for (const bool brackets = i < words.size() && words[i] == '(';;) { // its name, then the one that h= gives
            if (!step.name.empty() && !named(step.name + ".") && !named(step.name)) { return step.name; }
            if (!brackets || words[i] != '(') { break; }
            const size_t end = chat_step_brackets(words, i, step, named);
            if (end == std::string::npos) { return words.substr(i); }
            i = end;
            if (i == words.size()) { if (!named(step.name + ".") && !named(step.name)) { return step.name; } break; }
        }
        i = std::min(words.find_first_not_of(" \t\r\n", i), words.size());
    }
    return "";
}

// A message from the command line: a text model that answers it is told which command draws, speaks or looks (rls.). A message that names no model goes to
// `name`. is_text: this name or file is a text model. One that names a picture model, asks for a list or teaches by itself stays as it is
inline std::string chat_taught(const std::string & text, const std::string & sep, const std::function<int(const std::string &)> & named, const std::function<bool(const std::string &)> & is_text, const std::string & name) {
    std::string rest = text, command, model;
    if (auto chain = chat_chain_of(rest, named); !chain.empty()) {
        if (chain.size() > 1 || !is_text(chain[0].name)) { return text; } // models one after the other: the first makes a picture
        chain[0].text = rest; // q4(seed=3). text
        return chat_taught(chain[0].message(), sep, named, is_text, name);
    }
    rest = text;
    bool prompt = false;
    while (chat_command_of(rest, command, sep, named, &prompt)) {
        auto words = chat_words(command);
        if (chat_is_rules(words[0])) { return text; }
        words = chat_lists(words, named);
        for (size_t i = 0; i + 1 < words.size(); i++) {
            const char * option = chat_model_option(words[i]);
            if (option && !strcmp(option, "-m")) { model = words[i + 1]; } else if (option && (!strncmp(option, "--lora", 6) || !strncmp(option, "-lora", 5)) && model.empty()) { return text; } // its model is not known
        }
    }
    if (rest.empty() || rest[rest.find_first_not_of(" \t\r\n")] == '@' || (model.empty() ? name.empty() : !is_text(model))) { return text; }
    return model.empty() ? name + ".\nrls.\n" + text : text.substr(0, text.size() - rest.size()) + "\nrls.\n" + rest;
}

// reads the commands of a chat request and takes them out of it. named: 1 a model, 2 a LoRA, 3 a model of another server. rules: stands in front of the text behind rls NAME.
inline chat_commands chat_commands_of(json & body, chat_state start, const std::string & sep, const std::function<int(const std::string &)> & named = nullptr, const std::function<std::string()> & rules = nullptr) {
    chat_commands res;
    res.state = std::move(start);
    json kept = json::array();
    const json messages = json_value(body, "messages", json::array());
    bool teach = false;    // the next text of the user gets the rules
    bool answered = false; // the message before was nothing but commands: the server's own answer follows it
    for (size_t i = 0; i < messages.size(); i++) {
        json m = messages[i];
        m.erase("media_fork"); // written here alone
        res.state.media = json::array();
        const std::string role = json_value(m, "role", std::string());
        if (answered && role == "assistant") {
            answered = false;
            continue;
        }
        answered = false;
        const json next = i + 1 < messages.size() ? messages[i + 1] : json::object();
        const std::string reply = json_value(next, "role", std::string()) == "assistant" && next.contains("content") && next["content"].is_string() ? next["content"].get<std::string>() : "";
        const bool own = role == "user" && reply.rfind(CHAT_OWN, 0) == 0;
        if (own && reply.rfind(std::string(CHAT_OWN) + CHAT_NOT_DONE, 0) == 0) { // it changed nothing then and changes nothing now
            answered = true;
            continue;
        }
        if (role == "user" && m.contains("content")) {
            json * place = m["content"].is_string() ? &m["content"] : nullptr;
            if (m["content"].is_array()) {
                for (auto & part : m["content"]) {
                    if (json_value(part, "type", std::string()) == "text") { place = &part["text"]; break; }
                }
            }
            std::string text = place && place->is_string() ? place->get<std::string>() : "", command;
            bool found = false, sound = false, prompt = false;
            std::string cut;
            while (chat_command_of(text, command, sep, named, &prompt)) {
                found = true;
                try {
                    std::vector<std::string> words = chat_words(command);
                    if (words[0] == "stats" || words[0] == "unload") {
                        const auto names = chat_lists({ words.begin() + 1, words.end() }, nullptr);
                        if (words[0] == "unload" && names.size() != 2) { throw std::invalid_argument("unload takes the names of loaded models"); }
                        res.asked = words[0] == "unload" ? string_split<std::string>(names[1], ',') : std::vector<std::string>();
                        res.list = i + 1 == messages.size() ? words[0] : "";
                        continue;
                    }
                    if ((words[0] == "set" || words[0] == "append") && words.size() > 1 && words[1] == "audio") {
                        words.erase(words.begin() + 1);
                        if (i + 1 == messages.size()) { res.sound = words; }
                        sound = true;
                        continue;
                    }
                    if (chat_is_to(words)) {
                        if (i + 1 == messages.size()) { res.to = { words.begin() + 1, words.end() }; }
                        cut = "Make a file of the format spz of it.";
                        continue;
                    }
                    if (words[0] == "getmask" || words[0] == "setmask") { // "getmask red fox" and "getmask. red fox"
                        cut = words[0] == "getmask" ? "Make a mask of" : "Cut out";
                        std::string thing = string_join(std::vector<std::string>(words.begin() + 1, words.end()), " ");
                        if (thing.empty()) { thing = string_strip(std::exchange(text, "")); }
                        if (thing.empty() && words[0] == "getmask") { throw std::invalid_argument("getmask takes the name of what is to be cut out, or a box"); }
                        if (i + 1 == messages.size()) { res.mask = { words[0], thing }; }
                        cut += " " + (thing.empty() ? "it" : thing) + ".";
                        continue;
                    }
                    if (chat_is_rules(words[0])) { // the rest is the model
                        teach = true;
                        const bool first_form = words[0] == "teach";
                        words.erase(words.begin());
                        if (first_form && !words.empty() && words[0] == "rules") { words.erase(words.begin()); }
                        if (words.empty()) { continue; }
                        if (words[0][0] == '@') { words[0].erase(0, 1); }
                        if (words[0].empty()) { throw std::invalid_argument("rules takes the name of a model"); }
                        if (named && named(words[0]) == 3) { // chat_teach_far told it; the models here see who was spoken to
                            teach = false;
                            if (!text.empty()) { text = "@" + words[0] + " " + text; }
                            continue;
                        }
                    }
                    if (words[0] == "add" || words[0] == "remove") {
                        if (i + 1 == messages.size()) { res.remote = chat_remote_of(words); }
                        continue;
                    }
                    if (words[0] == "models" || words[0] == "loras") {
                        if (words.size() > 2) { throw std::invalid_argument(words[0] + " takes folders with commas between them"); }
                        res.asked = words.size() > 1 ? string_split<std::string>(words[1], ',') : std::vector<std::string>();
                        res.folders.insert(res.folders.end(), res.asked.begin(), res.asked.end());
                        res.list = i + 1 == messages.size() ? words[0] : "";
                        continue;
                    }
                    if (words[0] == "s") { // show the frame that the answer before names
                        std::vector<std::string> named;
                        for (size_t k = kept.size(); k-- > 0;) {
                            const std::string said = json_value(kept[k], "role", std::string()) == "assistant" && kept[k]["content"].is_string() ? kept[k]["content"].get<std::string>() : "";
                            if (!said.empty() && said.compare(0, 2, "![") != 0) { // not a frame shown before
                                named = chat_frames_named(said);
                                break;
                            }
                        }
                        if (named.empty()) { throw std::invalid_argument("the last answer names no frame"); }
                        words[0] = "frame";
                        words.insert(words.begin() + 1, named[0]);
                    }
                    if (words[0] == "reload") { // the model as it is in its files
                        words[0] = "--lora";
                        words.insert(words.begin() + 1, "none");
                    } else if (words[0] == "extract" || words[0] == "frame") {
                        words[0] = "--" + words[0];
                    }
                    words = chat_lists(words, named);
                    chat_apply(res.state, words);
                } catch (const std::exception &) {
                    if (i + 1 == messages.size()) { throw; } // a wrong one of before was answered then
                }
            }
            res.any = res.any || found;
            if (!cut.empty() && text.empty()) { text = cut; }
            if (sound && text.empty()) { text = "Put the sound on the clip."; } // the models see the new clip below it
            if (found && text.empty() && !own && reply.find(MEDIA_PAGE) != std::string::npos) { text = "Go on with the last one."; } // "up2." alone made something: that is the last picture of the chat now
            if (found && text.empty() && res.state.media.empty() && (m["content"].is_string() || m["content"].size() == 1)) {
                answered = true;
                res.only = i + 1 == messages.size();
                continue;
            }
            const auto & media = res.state.media;
            if (found && text.empty() && media.size() == 1 && media[0][1].get<std::string>()[0] == '#' && media[0][0] == "extract") { // the server shows it, the models see both
                const std::string number = media[0][1].get<std::string>().substr(1);
                text = "Show frame " + number + " of the clip.";
                res.state.media = json::array();
                if (i + 1 == messages.size()) { res.frame = std::atoll(number.c_str()); }
            }
            if (own) {
                answered = true;
                continue;
            }
            if (teach && !text.empty()) {
                teach = false;
                if (rules) { text = rules() + "\n\n" + text; found = true; }
            }
            if (found && place) { *place = text; }
            if (!res.state.media.empty()) { m["media_fork"] = res.state.media; } // last: a new field moves the others, place too
        }
        kept.push_back(std::move(m));
    }
    if (body.contains("params") && body["params"].is_string()) {
        chat_apply(res.state, chat_words(body["params"].get<std::string>()));
        if (!res.state.media.empty() && !kept.empty()) { kept.back()["media_fork"] = res.state.media; }
        res.any = true;
    }
    body.erase("params");
    if (body.contains("messages")) { body["messages"] = std::move(kept); }
    for (const auto & [k, v] : res.state.fields.items()) { body[k] = v; }
    return res;
}

// a page of another web site, open in a browser of this computer, may not give commands. Programs send no Origin
inline bool chat_from_own_page(const std::map<std::string, std::string> & headers) {
    std::string origin, host;
    for (const auto & [k, v] : headers) {
        const auto is = [&k = k](const char * name) { return k.size() == strlen(name) && std::equal(k.begin(), k.end(), name, [](char a, char b) { return std::tolower((unsigned char) a) == b; }); };
        if (is("origin")) { origin = v; }
        if (is("host"))   { host = v; }
    }
    const size_t at = origin.find("://");
    return origin.empty() || (at != std::string::npos && origin.substr(at + 3) == host);
}

inline bool chat_reached_from_elsewhere(const std::vector<std::string> & hostnames) {
    return !std::all_of(hostnames.begin(), hostnames.end(), [](const std::string & h) {
        return h == "localhost" || h == "::1" || h.rfind("127.", 0) == 0 || (h.size() > 5 && h.compare(h.size() - 5, 5, ".sock") == 0);
    });
}

// a file that a chat names may be read: any on this computer's own server, else those of the given folders
inline bool chat_media_allowed(const std::string & file, bool local, const std::vector<std::string> & folders) {
    if (local) { return true; }
    std::error_code ec;
    const auto real = std::filesystem::weakly_canonical(std::filesystem::u8path(file), ec);
    for (const auto & folder : folders) {
        if (folder.empty()) { continue; }
        const auto inside = real.lexically_relative(std::filesystem::weakly_canonical(std::filesystem::u8path(folder), ec));
        if (!inside.empty() && *inside.begin() != "..") { return true; }
    }
    return false;
}

// the last words of a start: where the chat page is. Other computers reach it only when the server listens for them (--host 0.0.0.0)
inline std::string chat_page_told(const std::vector<std::string> & addresses, const std::string & prefix, bool quiet, const std::string & network, const std::string & own_key = "") { // network: this computer's address there. own_key: what the server chose itself
    const std::string key = own_key.empty() ? "" : "?apikey=" + own_key;
    for (std::string a : addresses) {
        if (a.compare(0, 4, "http") == 0) {
            std::string far_line;
            for (const char * any : { "://0.0.0.0:", "://[::]:" }) { // "every address": a browser wants one
                if (const size_t at = a.find(any); at != std::string::npos) {
                    if (!network.empty()) { far_line = "On your phone: " + std::string(a).replace(at, std::string(any).size(), "://" + network + ":") + prefix + "/" + key + "\n"; }
                    a.replace(at, std::string(any).size(), "://localhost:");
                }
            }
            return "\nSparky is a performance-optimized llama.cpp fork that mostly added other model types, hoping to boost them too.\n\nChat page: " + a + prefix + "/" + key + "\n" + far_line + (quiet ? "To see the log, start with -lv 3\n\n" : "\n");
        }
    }
    return "";
}

// the files a chat names must be on the drive, and in the folder of the models when others than this computer reach the server. Empty: all right
inline std::string chat_files_refused(const chat_state & state, bool local, const std::vector<std::string> & folders) {
    namespace fs = std::filesystem;
    for (const char * key : { "-m", "--mmproj", "--lora", "--lora-scaled", "-lorah", "-loral", "-md" }) {
        const bool is_lora = std::find(std::begin(CHAT_LORAS), std::end(CHAT_LORAS), std::string(key)) != std::end(CHAT_LORAS);
        const auto it = state.model.find(key);
        if (it == state.model.end() || it->second == "none") { continue; }
        for (std::string path : string_split<std::string>(it->second, ',')) {
            if (is_lora && strcmp(key, "--lora")) { path = path.substr(0, path.size() - chat_lora_scale(path).size()); }
            std::error_code ec;
            const fs::path real = fs::weakly_canonical(path, ec);
            if (!chat_media_allowed(path, local, folders)) {
                return path + " is not in the folder of the models. This server is open to other computers, so a chat loads files of --models-dir only";
            }
            bool there = fs::is_regular_file(real, ec);
            for (const char * end : { ".safetensors", ".gguf" }) { there = there || (is_lora && fs::is_regular_file(real.string() + end, ec)); }
            if (!there) { return "there is no file " + path; }
        }
    }
    return "";
}

inline std::vector<std::string> chat_model_args(const chat_state & state) {
    std::vector<std::string> res;
    for (const auto & [k, v] : state.model) {
        if (v != "none") { res.push_back(k); res.push_back(v); } // --lora none
    }
    return res;
}

// what the chat has not said comes from the start of the server or from the model that the request names
inline void chat_fill(chat_state & state, const std::map<std::string, std::string> & base) {
    if (state.model.count("-m")) { return; }
    const bool lora = chat_has_loras(state.model);
    for (const auto & [k, v] : base) {
        if (!(lora && std::find(std::begin(CHAT_LORAS), std::end(CHAT_LORAS), k) != std::end(CHAT_LORAS))) { state.model.emplace(k, v); }
    }
}

// the answer of the server itself, for a request with and without "stream"
inline std::string chat_event(const std::string & model, const json & delta) {
    return "data: " + safe_json_to_str({ {"id", "chatcmpl-sparky"}, {"object", "chat.completion.chunk"}, {"created", std::time(nullptr)}, {"model", model},
        {"choices", json::array({ { {"index", 0}, {"finish_reason", nullptr}, {"delta", delta} } })} }) + "\n\n";
}

// The answer of a model that another model's command asked goes on while it is made: its text, and beside it (no part of the text) its thoughts, steps and how far it has read.
// "Not done" waits for the end: the help behind the reason is for the user of that model
struct chat_live {
    std::string rest, text; // a line that is not complete, all of the text
    size_t sent = 0;
    std::string take(const std::string & piece, bool end, const std::string & shown) {
        std::string out;
        rest += piece;
        for (size_t eol; (eol = rest.find('\n')) != std::string::npos || (end && !rest.empty());) {
            std::string line = rest.substr(0, eol);
            rest.erase(0, eol == std::string::npos ? eol : eol + 1);
            const size_t open = line.find('{');
            if (open == std::string::npos || (open > 0 && line.compare(0, 6, "data: ") != 0)) { continue; }
            const json one = json::parse_no_throw(line.substr(open));
            if (!one.is_object()) { continue; }
            if (one.contains("error")) { text = CHAT_NOT_DONE + json_value(one["error"], "message", std::string("the model gave up")) + "."; sent = 0; continue; }
            if (one.contains("prompt_progress")) { out += chat_event(shown, { {"progress", one["prompt_progress"]} }); }
            if (!one.contains("choices") || !one["choices"].is_array() || one["choices"].empty()) { continue; }
            const json & choice = one["choices"][0];
            const json delta = json_value(choice, choice.contains("delta") ? "delta" : "message", json::object());
            for (const char * key : { "reasoning_content", "progress" }) { if (delta.contains(key) && !delta[key].is_null()) { out += chat_event(shown, { {key, delta[key]} }); } }
            std::string more = json_value(delta, "content", std::string());
            string_replace_all(more, CHAT_OWN, "");
            text += more;
        }
        const std::string wrong = CHAT_NOT_DONE;
        const bool hold = text.compare(0, std::min(text.size(), wrong.size()), wrong, 0, std::min(text.size(), wrong.size())) == 0;
        if (hold && !end) { return out; }
        if (hold && text.size() >= wrong.size()) { text = text.substr(0, text.find("\n\n")); }
        if (sent < text.size()) { out += chat_event(shown, { {"content", text.substr(sent)} }); }
        sent = text.size();
        return out;
    }
};

inline void chat_answer(server_http_res & res, const json & body, const std::string & model, const std::string & text, const json & more = json::object()) {
    const bool stream = json_value(body, "stream", false);
    json choice = { {"index", 0}, {"finish_reason", "stop"} };
    choice[stream ? "delta" : "message"] = { {"role", "assistant"}, {"content", text} };
    json answer = { {"id", gen_chatcmplid()}, {"object", stream ? "chat.completion.chunk" : "chat.completion"}, {"created", std::time(nullptr)}, {"model", model}, {"choices", json::array({ choice })} };
    for (const auto & [k, v] : more.items()) { answer[k] = v; }
    res.status = 200;
    res.data = stream ? "data: " + safe_json_to_str(answer) + "\n\ndata: [DONE]\n\n" : safe_json_to_str(answer);
    if (stream) { res.content_type = "text/event-stream"; }
}
