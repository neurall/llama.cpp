#pragma once
// fork: options inside a chat message, .. -m other.gguf --lora style .. (-ssep names another separator; user 2026-12-29: "so we can send them via llama ui or any openai chat api ... without them
// needing to add support"). On with -sint only. A chat program sends its whole history with each request, so the commands of the earlier messages are read again:
// what a chat has set stays for that chat and nothing is kept on the server. The model never sees them. The request field "params" is read as a last command

#include "server-common.h"
#include "server-http.h"
#include "server-picture-request-fork.h"

#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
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
    std::string list;                 // "models" or "loras": the last message asks for the files
    std::vector<std::string> folders; // that the chat named behind it, in all its messages
    std::vector<std::string> asked;   // and in the last one
};

// options of the model's start that a chat may give. Nothing here writes a file, opens a port or downloads
inline const char * chat_model_option(const std::string & arg) {
    static const std::map<std::string, const char *> known = {
        { "-m", "-m" }, { "--model", "-m" }, { "-mm", "--mmproj" }, { "--mmproj", "--mmproj" }, { "--lora", "--lora" }, { "--lora-scaled", "--lora-scaled" },
        { "-md", "-md" }, { "--model-draft", "-md" }, { "--spec-type", "--spec-type" }, { "-c", "-c" }, { "--ctx-size", "-c" }, { "-dev", "-dev" }, { "--device", "-dev" },
    };
    const auto it = known.find(arg);
    return it == known.end() ? nullptr : it->second;
}

// files for a model that sees or hears, as llama-cli takes them, and the frames of the last clip as pictures
inline bool chat_media_option(const std::string & arg) {
    return arg == "--image" || arg == "--audio" || arg == "--video" || arg == "--extract" || arg == "extract" || arg == "--frame" || arg == "frame";
}

inline const std::map<std::string, std::string> & chat_number_options() {
    static const std::map<std::string, std::string> res = {
        { "--temp", "temperature" }, { "--temperature", "temperature" }, { "--top-p", "top_p" }, { "--min-p", "min_p" }, { "--repeat-penalty", "repeat_penalty" },
        { "--top-k", "top_k" }, { "-s", "seed" }, { "--seed", "seed" }, { "-n", "max_tokens" }, { "--predict", "max_tokens" }, { "--n-predict", "max_tokens" },
    };
    return res;
}

// "..." and '...' hold spaces; a backslash is a backslash, for the paths of Windows
inline std::vector<std::string> chat_words(const std::string & line) {
    std::vector<std::string> res;
    std::string word;
    char quote = 0;
    bool open = false;
    for (const char c : line) {
        if (quote ? c == quote : c == '"' || c == '\'') {
            quote = quote ? 0 : c;
            open  = true;
        } else if (!quote && (c == ' ' || c == '\t')) {
            if (open) { res.push_back(word); }
            word.clear();
            open = false;
        } else {
            word += c;
            open = true;
        }
    }
    if (quote) { throw std::invalid_argument("a quote is not closed"); }
    if (open)  { res.push_back(word); }
    return res;
}

inline void chat_apply(chat_state & state, std::vector<std::string> words) {
    words.insert(words.begin(), "chat");
    std::vector<char *> argv;
    for (auto & w : words) { argv.push_back(w.data()); }
    argv.push_back(nullptr);
    int argc = (int) words.size();
    chat_state now;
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
            for (const auto & file : string_split<std::string>(argv[i + 1], ',')) { now.media.push_back(json::array({ arg.substr(2), file })); }
            continue;
        }
        const auto number = chat_number_options().find(arg);
        if (!name && number == chat_number_options().end()) { throw std::invalid_argument(arg + " cannot be given in a chat"); }
        if (i + 1 >= argc)                                  { throw std::invalid_argument(arg + " needs a value"); }
        const std::string value = argv[i + 1];
        if (name) {
            now.model[name] = value;
            continue;
        }
        const json v = json::parse_no_throw(value);
        const bool whole = number->second == "top_k" || number->second == "seed" || number->second == "max_tokens";
        if (!v.is_number() || (whole && !v.is_number_integer())) { throw std::invalid_argument(arg + " needs a " + (whole ? "whole number" : "number") + ", got '" + value + "'"); }
        now.fields[number->second] = v;
    }
    for (const auto & file : now.media) { state.media.push_back(file); }
    if (now.model.count("-m")) {
        now.media = state.media;
        state = now; // another model: LoRAs and settings of the one before do not fit it
        return;
    }
    if (now.model.count("--lora") || now.model.count("--lora-scaled")) {
        state.model.erase("--lora");
        state.model.erase("--lora-scaled");
    }
    for (const auto & [k, v] : now.model) { state.model[k] = v; }
    for (const auto & [k, v] : now.fields.items()) { state.fields[k] = v; }
}

// a text that begins with the separator and an option: its command, and the text without it. A table, a pipe of a shell or <|im_start|> is none
// named: a word without a switch is the short name of a model, the same as -m WORD
inline bool chat_command_of(std::string & text, std::string & command, const std::string & sep, const std::function<bool(const std::string &)> & named = nullptr) {
    const char * space = " \t\r\n";
    const size_t start = text.find_first_not_of(space);
    if (start == std::string::npos || text.compare(start, sep.size(), sep) != 0) { return false; }
    size_t from = start + sep.size();
    if (sep != "|") { from = std::min(text.find_first_not_of(" \t", from), text.size()); } // "| -n | 5 |" is a table
    if (from >= text.size()) { return false; }
    // it ends at a separator with a space or nothing behind it: ../models/x.gguf holds none
    const auto ends = [&](size_t i) { return text.compare(i, sep.size(), sep) == 0 && (i + sep.size() == text.size() || strchr(space, text[i + sep.size()])); };
    size_t word_end = from;
    while (word_end < text.size() && !strchr(space, text[word_end]) && !ends(word_end)) { word_end++; }
    const std::string word = text.substr(from, word_end - from);
    bool plain = false;
    if (word[0] != '-') { // extract 25%, models, loras or a model, with nothing but switches behind it: no other words
        const size_t next = std::min(text.find_first_not_of(" \t", word_end), text.size());
        const bool alone = next >= text.size() || ends(next) || text[next] == '-';
        if (word == "extract" || word == "frame") {
            plain = frames_share(text.substr(next, text.find_first_not_of("0123456789%", next) - next)).second != 0;
        } else {
            plain = word == "reload" || word == "s" ? alone : word == "models" || word == "loras" ? alone || text[next] == '/' || text[next] == '"' || text.compare(next + 1, 1, ":") == 0 : alone && word.size() > 1 && named && named(word);
        }
        if (!plain) { return false; }
    }
    char * argv[] = { nullptr, const_cast<char *>(word.c_str()), const_cast<char *>("1"), nullptr };
    int argc = 3;
    bool picture = false;
    try { picture_flags_of(argc, argv); picture = argc == 1; } catch (const std::exception &) { picture = true; }
    if (!plain && !picture && !chat_model_option(word) && !chat_media_option(word) && !chat_number_options().count(word)) { return false; }
    char quote = 0;
    for (size_t i = from; i < text.size() && text[i] != '\n'; i++) {
        const char c = text[i];
        if (quote) { quote = c == quote ? 0 : quote; }
        else if (c == '"' || c == '\'') { quote = c; }
        else if (ends(i)) {
            command = text.substr(from, i - from);
            const size_t rest = text.find_first_not_of(space, i + sep.size());
            text = rest == std::string::npos ? "" : text.substr(rest);
            return true;
        }
    }
    return false;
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

inline bool chat_is_url(const std::string & word) { return word.compare(0, 8, "https://") == 0 || word.compare(0, 7, "http://") == 0; }

// A model file of the web: { where to load it from, its name }. The page of a file on Hugging Face (/blob/) means the file.
// Throws when it is no model file or its name could leave the folder
inline std::pair<std::string, std::string> chat_url_file(std::string url) {
    url = url.substr(0, url.find_first_of("?#"));
    if (const size_t at = url.find("/blob/"); at != std::string::npos && url.compare(0, 23, "https://huggingface.co/") == 0) { url.replace(at, 6, "/resolve/"); }
    const size_t end = url.rfind('/');
    const std::string name = end == std::string::npos || end < url.find("://") + 3 ? "" : url.substr(end + 1);
    const auto ends = [&](const std::string & e) { return name.size() > e.size() && name.compare(name.size() - e.size(), e.size(), e) == 0; };
    if ((!ends(".gguf") && !ends(".safetensors")) || name[0] == '.' || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.+") != std::string::npos) {
        throw std::invalid_argument(url + " is not the address of a .gguf or .safetensors file");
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
// Later questions get no picture by themselves, .. s .. shows it. After chat_commands_of: a command alone in between does not count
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

    std::string take(const std::string & piece, bool last) {
        rest += piece;
        std::string out;
        for (size_t end; (end = rest.find("\n\n")) != std::string::npos;) {
            const std::string event = rest.substr(0, end + 2);
            rest.erase(0, end + 2);
            json data = event.compare(0, 7, "data: {") == 0 && !done ? json::parse_no_throw(event.substr(6)) : json();
            if (data.is_object() && data.contains("choices") && data["choices"].is_array() && !data["choices"].empty()) {
                json & choice = data["choices"][0];
                const json delta = json_value(choice, "delta", json::object());
                said += json_value(delta, "content", std::string());
                if (choice.contains("finish_reason") && !choice["finish_reason"].is_null()) {
                    done = true;
                    if (const std::string text = more(said); !text.empty()) {
                        choice["finish_reason"] = nullptr;
                        choice["delta"] = { {"content", text} };
                        data.erase("timings");
                        data.erase("usage");
                        out += "data: " + safe_json_to_str(data) + "\n\n";
                    }
                }
            }
            out += event;
        }
        if (last) { out += std::exchange(rest, ""); }
        return out;
    }
};

// reads the commands of a chat request and takes them out of it
inline chat_commands chat_commands_of(json & body, chat_state start, const std::string & sep, const std::function<bool(const std::string &)> & named = nullptr) {
    chat_commands res;
    res.state = std::move(start);
    json kept = json::array();
    const json messages = json_value(body, "messages", json::array());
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
            bool found = false;
            while (chat_command_of(text, command, sep, named)) {
                found = true;
                try {
                    std::vector<std::string> words = chat_words(command);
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
                    } else if (words[0][0] != '-' && words[0] != "extract" && words[0] != "frame") { words.insert(words.begin(), "-m"); }
                    chat_apply(res.state, words);
                } catch (const std::exception &) {
                    if (i + 1 == messages.size()) { throw; } // a wrong one of before was answered then
                }
            }
            res.any = res.any || found;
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

// the files a chat names must be on the drive, and in the folder of the models when others than this computer reach the server. Empty: all right
inline std::string chat_files_refused(const chat_state & state, bool local, const std::vector<std::string> & folders) {
    namespace fs = std::filesystem;
    for (const char * key : { "-m", "--mmproj", "--lora", "--lora-scaled", "-md" }) {
        const auto it = state.model.find(key);
        if (it == state.model.end() || it->second == "none") { continue; }
        for (std::string path : string_split<std::string>(it->second, ',')) {
            if (!strcmp(key, "--lora-scaled")) { path = path.substr(0, path.rfind(':')); }
            std::error_code ec;
            const fs::path real = fs::weakly_canonical(path, ec);
            if (!chat_media_allowed(path, local, folders)) {
                return path + " is not in the folder of the models. This server is open to other computers, so a chat loads files of --models-dir only";
            }
            bool there = fs::is_regular_file(real, ec);
            for (const char * end : { ".safetensors", ".gguf" }) { there = there || (std::string(key).rfind("--lora", 0) == 0 && fs::is_regular_file(real.string() + end, ec)); }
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
    const bool lora = state.model.count("--lora") || state.model.count("--lora-scaled");
    for (const auto & [k, v] : base) {
        if (!(lora && k.rfind("--lora", 0) == 0)) { state.model.emplace(k, v); }
    }
}

// the answer of the server itself, for a request with and without "stream"
inline std::string chat_event(const std::string & model, const json & delta) {
    return "data: " + safe_json_to_str({ {"id", "chatcmpl-sparky"}, {"object", "chat.completion.chunk"}, {"created", std::time(nullptr)}, {"model", model},
        {"choices", json::array({ { {"index", 0}, {"finish_reason", nullptr}, {"delta", delta} } })} }) + "\n\n";
}

inline void chat_answer(server_http_res & res, const json & body, const std::string & model, const std::string & text) {
    const bool stream = json_value(body, "stream", false);
    json choice = { {"index", 0}, {"finish_reason", "stop"} };
    choice[stream ? "delta" : "message"] = { {"role", "assistant"}, {"content", text} };
    const json answer = { {"id", gen_chatcmplid()}, {"object", stream ? "chat.completion.chunk" : "chat.completion"}, {"created", std::time(nullptr)}, {"model", model}, {"choices", json::array({ choice })} };
    res.status = 200;
    res.data = stream ? "data: " + safe_json_to_str(answer) + "\n\ndata: [DONE]\n\n" : safe_json_to_str(answer);
    if (stream) { res.content_type = "text/event-stream"; }
}
