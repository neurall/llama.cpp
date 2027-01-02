// What a chat request asks of a picture model: the prompt and the options of the picture. Checked here, they come from outside.
#pragma once

#include "server-step-fork.h"
#include "base64.hpp"
#include "server-common.h"
// the picture library names its own log macros the same: the server keeps those of common/log.h
#pragma push_macro("LOG_TRC")
#undef LOG_TRC
#pragma push_macro("LOG_DBG")
#undef LOG_DBG
#pragma push_macro("LOG_INF")
#undef LOG_INF
#pragma push_macro("LOG_WRN")
#undef LOG_WRN
#pragma push_macro("LOG_ERR")
#undef LOG_ERR
#pragma push_macro("LOG_CNT")
#undef LOG_CNT
#include "gen-image-run-fork.h"
#pragma pop_macro("LOG_TRC")
#pragma pop_macro("LOG_DBG")
#pragma pop_macro("LOG_INF")
#pragma pop_macro("LOG_WRN")
#pragma pop_macro("LOG_ERR")
#pragma pop_macro("LOG_CNT")

#include <cmath>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <regex>
#include <thread>

// the text of the last message of the user
inline std::string picture_prompt_of(const json & body) {
    if (body.contains("prompt")) {
        return body.at("prompt").get<std::string>();
    }
    std::string res;
    for (const auto & m : body.at("messages")) {
        if (json_value(m, "role", std::string()) != "user") {
            continue;
        }
        res.clear();
        const json & content = m.at("content");
        if (content.is_string()) {
            res = content.get<std::string>();
            continue;
        }
        for (const auto & part : content) {
            if (json_value(part, "type", std::string()) == "image_url" || json_value(part, "of_chat", false)) { continue; } // picture_inputs_of, and the names of files
            if (json_value(part, "type", std::string()) != "text") {
                throw std::invalid_argument("a picture model reads text and pictures, not " + json_value(part, "type", std::string()));
            }
            res += part.at("text").get<std::string>();
        }
    }
    if (res.empty()) {
        throw std::invalid_argument("no message of the user");
    }
    return res;
}

// the sound that the last message itself gives, as base64: the voice a speaking model copies, "" = none
inline std::string voice_of(const json & body) {
    const json content = body.at("messages").back().at("content");
    if (!content.is_array()) { return ""; }
    for (const auto & part : content) {
        if (json_value(part, "type", std::string()) != "input_audio" || json_value(part, "of_chat", false)) { continue; }
        const std::string data = json_value(part.at("input_audio"), "data", std::string());
        return data.rfind("data:", 0) == 0 ? data.substr(data.find(',') + 1) : data;
    }
    return "";
}

// takes the picture options out of the arguments of the server, as the request fields they mean: they are what a request without that field gets
inline json picture_flags_of(int & argc, char ** argv) {
    const auto & fields = picture_flag_fields();
    json res = json::object();
    int n = 1;
    for (int i = 1; i < argc; i++) {
        const auto it = fields.find(argv[i]);
        if (it == fields.end()) {
            argv[n++] = argv[i];
            continue;
        }
        const std::string flag = argv[i];
        if (++i == argc) {
            throw std::invalid_argument(flag + " needs a value");
        }
        const std::string value = argv[i];
        if (it->second == "sampling_method" || it->second == "scheduler" || it->second == "negative_prompt" || it->second == "up") {
            res[it->second] = value;
            continue;
        }
        const bool whole = it->second != "cfg_scale" && it->second != "flow_shift" && it->second != "strength" && it->second != "seconds";
        size_t end = 0;
        double number = 0.0;
        try {
            number = std::stod(value, &end);
        } catch (const std::exception &) {
            end = 0;
        }
        if (end == 0 || end != value.size() || !(std::fabs(number) < 1e6) || (whole && number != std::floor(number))) {
            throw std::invalid_argument(flag + " needs a " + (whole ? "whole number" : "number") + ", got '" + value + "'");
        }
        if (whole) {
            res[it->second] = (int) number;
        } else {
            res[it->second] = number;
        }
    }
    argc = n;
    argv[n] = nullptr;
    return res;
}

inline gen_image_options picture_options_of(const json & body, gen_image_options o) {
    auto within = [&](const char * key, int now, int hi) {
        const int v = json_value(body, key, now);
        if (body.contains(key) && (v < 1 || v > hi)) {
            throw std::invalid_argument(std::string(key) + " is not from 1 to " + std::to_string(hi));
        }
        return v;
    };
    if (const std::string size = json_value(body, "size", std::string()); !size.empty()) {
        if (std::sscanf(size.c_str(), "%dx%d", &o.width, &o.height) != 2 || o.width < 1 || o.height < 1 || o.width > 16384 || o.height > 16384) {
            throw std::invalid_argument("size is not WIDTHxHEIGHT");
        }
    }
    o.width     = within("width",        o.width,    16384);
    o.height    = within("height",       o.height,   16384);
    o.n_steps   = within("steps",        o.n_steps,  1000);
    o.n_frames  = within("video_frames", o.n_frames, 10000);
    o.fps       = within("fps",          o.fps,      1000);
    o.seconds   = json_value(body, "seconds", o.seconds);
    if (body.contains("seconds") && !(o.seconds >= 0.1f && o.seconds <= 600)) { throw std::invalid_argument("seconds is not from 0.1 to 600"); }
    o.scale     = within("scale",        o.scale,    4);
    o.strength   = json_value(body, "strength",   o.strength);
    o.cfg_scale  = json_value(body, "cfg_scale",  o.cfg_scale);
    o.flow_shift = json_value(body, "flow_shift", o.flow_shift);
    o.sampler    = json_value(body, "sampling_method", o.sampler);
    o.schedule   = json_value(body, "scheduler",       o.schedule);
    o.seed       = json_value(body, "seed",            o.seed);
    if (body.contains("negative_prompt")) {
        o.negative_prompt = body.at("negative_prompt").get<std::string>();
        o.negative_given  = true;
    }
    return o;
}

// a chat shows what a picture, video or speech model made: the answer is a link to /media with the file's name below, and the history that comes back with the
// next message holds both
static constexpr const char * MEDIA_PAGE = "/media?file=";

// "image", "audio", "video" or "object" for a name that was made here, nullptr for every other: no folder, no other file. The random end keeps the names from being
// guessed, the page asks for no key: words of the prompt are allowed in front of a time and such an end alone
inline const char * media_kind(const std::string & name) {
    static const std::regex middle("[0-9a-f-]+|(?:[0-9a-z-]{1,80}-)?[0-9]{8}-[0-9]{6}-[0-9a-f]{8}(-[0-9]{1,4}|_[0-9a-z]{1,16}){0,24}");   // behind the random end: what was done to it, _x2_up2_nobg_t3d
    static const std::vector<std::array<const char *, 3>> known = { { "picture-", ".png", "image" }, { "picture-", ".jpg", "image" }, { "clip-", ".mp4", "video" }, { "clip-", ".gif", "preview" }, { "sound-", ".wav", "audio" }, { "mask-", ".png", "mask" }, { "object-", ".glb", "object" }, { "object-", ".ply", "object" }, { "object-", ".spz", "object" },
        { "picture-", ".glb", "object" }, { "picture-", ".ply", "object" }, { "picture-", ".spz", "object" } };   // made from that picture
    for (const auto & [start, end, kind] : known) {
        const size_t a = std::strlen(start), b = std::strlen(end);
        if (name.size() > a + b && name.compare(0, a, start) == 0 && name.compare(name.size() - b, b, end) == 0 &&
                std::regex_match(name.substr(a, name.size() - a - b), middle) && (std::strcmp(start, "picture-") || std::strcmp(kind, "object") || name.find('_') != std::string::npos)) {
            return kind;
        }
    }
    return nullptr;
}

// What a file or a link that was dropped on the page is, by how it begins: "image", "audio", "video", "text", "" for everything else. said: what the browser or the web server calls it
inline std::string given_kind(const std::string & data, const std::string & said = "") {
    const auto at = [&](size_t i, const char * what) { return data.compare(i, std::strlen(what), what) == 0; };
    const auto byte = [&](size_t i) { return i < data.size() ? (unsigned char) data[i] : 0; };
    if (at(0, "\x89PNG") || at(0, "\xff\xd8\xff") || at(0, "GIF8") || (at(0, "RIFF") && data.size() > 12 && at(8, "WEBP"))) { return "image"; }
    if (data.size() > 12 && at(4, "ftyp")) { return at(8, "avif") || at(8, "heic") || at(8, "mif1") ? "image" : at(8, "M4A") || said.rfind("audio/", 0) == 0 ? "audio" : "video"; }
    if (at(0, "\x1a\x45\xdf\xa3")) { return said.rfind("audio/", 0) == 0 ? "audio" : "video"; }
    if (at(0, "RIFF") && data.size() > 12) { return at(8, "WAVE") ? "audio" : at(8, "AVI ") ? "video" : ""; }
    if (at(0, "ID3") || at(0, "fLaC") || at(0, "OggS") || (byte(0) == 0xff && (byte(1) & 0xe0) == 0xe0 && (byte(1) & 0x06) != 0)) { return said.rfind("video/", 0) == 0 ? "video" : "audio"; }
    const std::string start = data.substr(0, 512);
    const bool page = start.find("<html") != std::string::npos || start.find("<!doctype html") != std::string::npos || start.find("<!DOCTYPE html") != std::string::npos;
    return data.empty() || page || data.find('\0') != std::string::npos || !is_valid_utf8(data) ? "" : "text";
}

// the address of a page, and nothing that a program could take for an option or a second argument
inline bool given_page(const std::string & url) {
    static const std::regex known("https?://[A-Za-z0-9.-]+(:[0-9]+)?/[A-Za-z0-9_?=&%./~+#:,@-]+", std::regex::icase);
    return url.size() < 2000 && std::regex_match(url, known);
}

// clips and sounds that came with a message: sound-given-WORDS-TIME-END.wav
static constexpr const char * MEDIA_GIVEN = "given";
inline bool media_given(const std::string & name) {
    return name.find(std::string("-") + MEDIA_GIVEN + "-") != std::string::npos && media_kind(name);
}

// what is shown, and the name below it. A chat page draws no video in a text: a clip moves as a .gif, its name leads to the clip
inline std::string media_answer(const std::string & url, const std::string & name, bool preview = false) {
    const std::string kind = media_kind(name), link = "[" + name + "](" + url + name + ")";
    return kind == "image" ? "![picture](" + url + name + ")\n\n" + link : preview ? "![clip](" + url + name.substr(0, name.size() - 4) + ".gif)\n\n" + link : link;
}

// a file that is still being made has a FILE.part beside it: waits until it is there, at most so long
static constexpr const char * MEDIA_PART = ".part";
inline void media_wait(const std::string & path, double seconds) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    std::error_code ec;
    while (std::filesystem::exists(std::filesystem::u8path(path + MEDIA_PART), ec) && std::chrono::steady_clock::now() < until) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }
}

inline std::string media_read(const std::string & path) {
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

// links to what was made here become the bare names
inline std::string media_unlink(std::string text) {
    for (size_t at = 0; (at = text.find(MEDIA_PAGE, at)) != std::string::npos;) {
        const size_t name_at = at + std::strlen(MEDIA_PAGE), end = text.find(')', name_at), open = text.rfind('[', at);
        const std::string name = end == std::string::npos ? "" : text.substr(name_at, end - name_at);
        const char * kind = media_kind(name);
        if (open == std::string::npos || !kind) {
            at = name_at;
            continue;
        }
        const size_t from = open > 0 && text[open - 1] == '!' ? open - 1 : open;
        size_t to = end + 1;
        const bool shown = from < open && text.compare(to, 3, "\n\n[") == 0; // the name follows below
        if (shown) { to += 2; }
        const std::string instead = shown ? "" : name;
        text.replace(from, to - from, instead);
        at = from + instead.size();
    }
    return text;
}

inline std::vector<std::string> media_names(const std::string & text, bool objects = false) { // objects: these too, which no text or picture model reads
    std::vector<std::string> res;
    const char * in = "abcdefghijklmnopqrstuvwxyz0123456789-_.";
    for (size_t at = 0; (at = text.find_first_of(in, at)) != std::string::npos;) {
        const size_t end = std::min(text.find_first_not_of(in, at), text.size());
        std::string word = text.substr(at, end - at);
        while (!word.empty() && word.back() == '.') { word.pop_back(); } // end of a sentence
        const std::string kind = media_kind(word) ? media_kind(word) : "";
        if (kind == "image" || kind == "video" || kind == "audio" || (objects && kind == "object")) { res.push_back(word); } // what a model can be given
        at = end;
    }
    return res;
}

// the sound that the last message itself gives by its name: the voice a speaking model copies, "" = none
inline std::string given_voice(const json & body) {
    std::string res;
    const json messages = json_value(body, "messages", json::array());
    const json content = messages.empty() ? json() : json_value(messages.back(), "content", json());
    for (const auto & part : content.is_array() ? content : json::array()) {
        for (const auto & name : media_names(json_value(part, "text", std::string()))) { if (media_given(name) && !std::strcmp(media_kind(name), "audio")) { res = name; } }
    }
    return res;
}

// "3": the first, the middle and the last frame, "1" the first alone. "25%": every fourth, "100%": all. {n, 1} for a number, {n, 100} for a share, {0, 0}: neither
inline std::pair<int, int> frames_share(const std::string & spec) {
    const size_t digits = std::min(spec.find_first_not_of("0123456789"), spec.size());
    const bool share = digits + 1 == spec.size() && spec[digits] == '%';
    if (digits == 0 || digits > 6 || (digits != spec.size() && !share)) { return { 0, 0 }; }
    const int n = std::stoi(spec.substr(0, digits));
    return n < 1 || (share && n > 100) ? std::pair<int, int> { 0, 0 } : std::pair<int, int> { n, share ? 100 : 1 };
}

// a frame is taken where frame * first / second passes a whole number, and the first one always. A number of frames reaches from the first to the last one
inline std::pair<long long, long long> frames_step(const std::string & spec, long long total) {
    const auto [n, of] = frames_share(spec);
    if (of == 100) { return { n, 100 }; }
    return { std::min<long long>(n, std::max(1LL, total)) - 1, std::max(1LL, total - 1) };
}

inline bool frame_taken(const std::string & spec, long long frame, long long total) {
    if (spec[0] == '#') { return frame + 1 == std::atoll(spec.c_str() + 1); } // this one alone, counted from 1
    const auto [n, all] = frames_step(spec, total);
    return frame == 0 || frame * n / all > (frame - 1) * n / all;
}

// the same rule for ffmpeg
inline std::string frames_filter(const std::string & spec, long long total) {
    if (spec[0] == '#') { return "select='eq(n," + std::to_string(std::atoll(spec.c_str() + 1) - 1) + ")'"; }
    const auto [n, all] = frames_step(spec, total);
    return "select='eq(n,0)+gt(floor(n*" + std::to_string(n) + "/" + std::to_string(all) + "),floor((n-1)*" + std::to_string(n) + "/" + std::to_string(all) + "))'";
}

struct clip_frame {
    long long number = 0; // in its clip, from 1
    std::string data;
};

// A text model that is asked for a game, an app or a page is told how it runs in the chat and which files of the chat it may use. "" for every other question
// about: what is to be known of an object before it is used, "" for nothing
inline std::string media_page_rules(const json & body, const std::function<std::string(const std::string &)> & about = nullptr) {
    std::string asked;
    std::vector<std::string> files;
    const auto look = [&](const std::string & text) {
        static const std::regex name("(picture|clip|sound|object)-[0-9a-z_-]+\\.[0-9a-z]+");
        for (auto it = std::sregex_iterator(text.begin(), text.end(), name); it != std::sregex_iterator(); ++it) {
            const std::string file = it->str(), kind = media_kind(file) ? media_kind(file) : "";
            if (!kind.empty() && kind != "preview" && std::find(files.begin(), files.end(), file) == files.end()) { files.push_back(file); }
        }
    };
    for (const auto & m : json_value(body, "messages", json::array())) {
        const json content = json_value(m, "content", json());
        asked.clear();
        if (content.is_string()) { asked = content.get<std::string>(); }
        if (content.is_array())  { for (const auto & part : content) { asked += json_value(part, "text", std::string()) + "\n"; } }
        if (asked.size() < (1 << 20)) { look(asked); }
    }
    static const std::regex wanted("\\b(games?|apps?|html|web ?(page|site)|three\\.js)\\b", std::regex::icase);
    if (asked.size() >= (1 << 20) || !std::regex_search(asked, wanted)) { return ""; }
    std::string res = "How a game, an app or a page runs here: write one complete HTML page, from <!DOCTYPE html> to </html>, in one ```html block. It is shown at once in a frame of this chat that has no network. "
        "three.js is there: <script type=\"module\"> with import * as THREE from 'three'; and, only when needed, GLTFLoader, OrbitControls or PointerLockControls from 'three/addons/loaders/GLTFLoader.js', 'three/addons/controls/OrbitControls.js', "
        "'three/addons/controls/PointerLockControls.js'. No other library and no other address. Fit the canvas to innerWidth and innerHeight and follow resize. Move and draw in renderer.setAnimationLoop(() => { ...; renderer.render(scene, camera); }), it runs once for each frame. Sounds, music and clips with sound start at the first click or key, not before.";
    if (!files.empty()) {
        res += " These files are there, each is loaded by its bare name as the address, exactly as written here; use the ones that fit:";
        bool mesh = false, splats = false;
        for (const auto & file : files) {
            const std::string end = file.substr(file.rfind('.')), more = about ? about(file) : "";
            mesh   = mesh || end == ".glb";
            splats = splats || end == ".spz" || end == ".ply";
            res += "\n" + file + (more.empty() ? "" : ": " + more);
        }
        res += "\nA picture: const texture = new THREE.TextureLoader().load(NAME); texture.colorSpace = THREE.SRGBColorSpace; A sound: const sound = new Audio(NAME); music with sound.loop = true; "
            "A clip on a screen in the scene: const video = document.createElement('video'); video.src = NAME; video.loop = video.muted = video.playsInline = true; video.play(); const film = new THREE.VideoTexture(video); film.colorSpace = THREE.SRGBColorSpace; "
            "An object: new GLTFLoader().load(NAME, o => scene.add(o.scene));";
        if (mesh)   { res += " For objects there is also 'three/addons/utils/SkeletonUtils.js'."; }
        if (splats) { res += " For scenes of Gaussians (.spz, .ply) there is '@sparkjsdev/spark' with SplatMesh and SparkRenderer."; }
    }
    return res;
}

// Makes every voice about as loud as the others: a .wav of 16 bits, its spoken parts at -18 dB of the loudest that there is, and no value past the end. Anything else and silence stay as they are
inline void wav_even(std::string & wav) {
    const auto number = [&](size_t at, int n) { uint32_t v = 0; for (int i = 0; i < n; i++) { v |= (uint32_t) (uint8_t) wav[at + i] << 8 * i; } return v; };
    if (wav.size() < 44 || wav.compare(0, 4, "RIFF") != 0 || wav.compare(8, 4, "WAVE") != 0) { return; }
    size_t at = 12, from = 0, n = 0, part = 0;
    for (; at + 8 <= wav.size() && !from; at += 8 + (size_t) number(at + 4, 4) + number(at + 4, 4) % 2) {
        if (wav.compare(at, 4, "fmt ") == 0 && at + 24 <= wav.size()) {
            if (number(at + 8, 2) != 1 || number(at + 22, 2) != 16) { return; }
            part = std::max<size_t>(1, (size_t) number(at + 12, 4) * number(at + 10, 2) / 50); // 20 ms of all channels
        } else if (wav.compare(at, 4, "data") == 0) {
            from = at + 8;
            n = std::min<size_t>(number(at + 4, 4), wav.size() - from) / 2; // a stream does not know its length
        }
    }
    if (!part || !n) { return; }
    const auto value = [&](size_t i) { return (int16_t) number(from + 2 * i, 2) / 32768.0; };
    std::vector<double> loud;
    double most = 0, sum = 0;
    for (size_t i = 0; i < n; i++) {
        if (i % part == 0) { loud.push_back(0); }
        const double v = value(i);
        loud.back() += v * v / part;
        most = std::max(most, std::fabs(v));
    }
    const double top = *std::max_element(loud.begin(), loud.end());
    size_t n_spoken = 0;
    for (const double v : loud) { if (v > top / 300) { sum += v; n_spoken++; } } // not the pauses: 25 dB below the loudest part
    if (most < 1e-3) { return; }
    const double gain = std::min(0.97 / most, std::pow(10, -18 / 20.0) / std::sqrt(sum / n_spoken));
    for (size_t i = 0; i < n; i++) {
        const int v = (int) std::lround(value(i) * gain * 32768);
        wav[from + 2 * i] = (char) (v & 255);
        wav[from + 2 * i + 1] = (char) (v >> 8 & 255);
    }
}

// a data: address that holds a .glb, whatever it calls itself: the command line says "image" of every file
inline bool media_is_mesh(const std::string & url) { return url.find(";base64,Z2xURg") != std::string::npos; } // "glTF"

// a picture, clip or .glb inside a part of a message: { kind, data: }, as the command line and programs send them. Both "" = none
inline std::pair<std::string, std::string> media_in_part(const json & part) {
    const auto at = [&](const char * key, const char * name) { return json_value(json_value(part, key, json::object()), name, std::string()); };
    if (std::string clip = at("input_video", "data"); !clip.empty()) { // base64 alone is allowed too
        return { "video", clip.compare(0, 5, "data:") == 0 || clip.find("://") != std::string::npos ? clip : "data:video/any;base64," + clip };
    }
    const std::string url = at("image_url", "url");
    if (url.empty()) { return {}; }
    return { media_is_mesh(url) ? "object" : "image", url };
}

// the last clip ("video") or sound ("audio") of a chat and whether it was made here. Before media_feed, which takes the links out
inline std::pair<std::string, bool> media_last(const json & body, const char * kind) {
    std::pair<std::string, bool> res;
    for (const auto & m : json_value(body, "messages", json::array())) {
        for (const auto & given : json_value(m, "media_fork", json::array())) {
            if (given.at(0) == kind) { res = { given.at(1).get<std::string>(), false }; }
        }
        const json content = json_value(m, "content", json());
        const auto look = [&](const std::string & text) {
            for (const auto & name : media_names(text, true)) { if (std::strcmp(media_kind(name), kind) == 0) { res = { name, true }; } }
        };
        if (content.is_string()) { look(content.get<std::string>()); }
        if (content.is_array())  {
            for (const auto & part : content) {
                look(json_value(part, "text", std::string()));
                if (const auto in = media_in_part(part); in.first == kind) { res = { in.second, false }; }
            }
        }
    }
    return res;
}

// what an upscaler makes larger: the last picture or clip of a chat, { its name, a path or data:, whether it was made here }. Before media_feed
inline std::pair<std::string, bool> media_to_enlarge(const json & body) {
    std::pair<std::string, bool> res;
    const auto look = [&](const std::string & text) {
        for (const auto & name : media_names(text)) { const std::string kind = media_kind(name); if (kind == "image" || kind == "video") { res = { name, true }; } } // no mask
    };
    for (const auto & m : json_value(body, "messages", json::array())) {
        for (const auto & given : json_value(m, "media_fork", json::array())) {
            const std::string kind = given.at(0).get<std::string>(), file = given.at(1).get<std::string>();
            if (kind == "image" || kind == "video") { res = { file, media_kind(file) != nullptr }; }
        }
        const json content = json_value(m, "content", json());
        if (content.is_string()) { look(content.get<std::string>()); }
        if (!content.is_array()) { continue; }
        for (const auto & part : content) {
            look(json_value(part, "text", std::string()));
            if (const auto in = media_in_part(part); in.first == "image" || in.first == "video") { res = { in.second, false }; }
        }
    }
    return res;
}
// the last mask of a chat that has these words (media_words) and no others in front of -DATE-TIME-RANDOM.png, "" = none
inline std::string media_last_mask(const json & body, const std::string & words) {
    std::string res;
    static const std::regex names("mask-[0-9a-z-]+\\.png");
    for (const auto & m : json_value(body, "messages", json::array())) {
        const json content = json_value(m, "content", json());
        if (!content.is_string()) { continue; }
        const std::string text = content.get<std::string>();
        for (std::sregex_iterator it(text.begin(), text.end(), names), end; it != end; ++it) {
            const std::string name = it->str();
            const char * kind = media_kind(name);
            if (kind && !std::strcmp(kind, "mask") && (words.empty() || (name.compare(5, words.size() + 1, words + "-") == 0 && name.size() == 5 + words.size() + 29))) { res = name; }
        }
    }
    return res;
}

inline std::pair<std::string, bool> media_last_clip(const json & body) { return media_last(body, "video"); }

// what is made from clip-X.mp4 or from clip-X-2.mp4: the next number that is not there
inline std::string media_next_name(const std::string & name, const std::function<bool(const std::string &)> & there) {
    const size_t dot = name.rfind('.'), dash = name.rfind('-', dot);
    const bool counted = dash != std::string::npos && dot - dash < 6; // the random end has 8 digits
    const std::string start = name.substr(0, counted ? dash : dot);
    for (int n = 2;; n++) {
        const std::string next = start + "-" + std::to_string(n) + name.substr(dot);
        if (!there(next)) { return next; }
    }
}

// what a model made of a file of this folder has that file's name and what was done to it: picture-X.png, picture-X_x2_up2.png, picture-X_x2_up2_nobg.png, picture-X_x2_up2_nobg_t3d.glb.
// "": the file has no name of this folder, or the new one gets too long
inline std::string media_made_of(const std::string & from, const std::string & done, const std::string & end, const std::function<bool(const std::string &)> & there) {
    const std::string name = from.substr(0, from.rfind('.')) + done + end;
    if (!media_kind(from) || !media_kind(name) || name.size() > 200) { return ""; }
    return there(name) ? media_next_name(name, there) : name;
}
// the short name of the model that a request was sent to, for the name of its file, "" = none that can stand there
inline std::string media_by(const json & body) {
    const std::string by = json_value(body, "by", std::string());
    return !by.empty() && by.size() <= 16 && by.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyz") == std::string::npos ? "_" + by : "";
}

// Gives a model the files of a chat: what was made here (its name stands in the text) and what --image, --audio and --video of a message named (field "media_fork",
// written by chat_commands_of alone). Each file once, with the user's message that named it or came after it.
// takes: the kinds the model reads. read: the file, empty when it is not there or not allowed
// the pictures that media_feed or a program put into a request to a picture model. One that changes pictures takes those of the last message, else the last one of
// the chat. The others start only from what the last message gives
inline std::vector<std::string> picture_inputs_of(const json & body, bool changes) {
    std::vector<std::string> given;
    std::string before;
    const json messages = json_value(body, "messages", json::array());
    for (size_t i = 0; i < messages.size(); i++) {
        const json content = json_value(messages[i], "content", json());
        if (!content.is_array()) { continue; }
        for (const auto & part : content) {
            const std::string url = json_value(json_value(part, "image_url", json::object()), "url", std::string());
            if (url.empty() || media_is_mesh(url)) { continue; } // no picture: an object that waits for its motion, media_last
            if (i + 1 == messages.size() && !json_value(part, "of_chat", false)) { given.push_back(url); } else { before = url; }
        }
    }
    return given.empty() && changes && !before.empty() ? std::vector<std::string> { before } : given;
}

// do these words change a picture ("make the fox white", "add a hat") or describe a new one ("a white fox", "make a picture of a fox")? For a network that does both
// shortcut: English verbs at the beginning; words of another language draw a new picture, and one that is attached is changed by any words
inline bool picture_words_change(const std::string & prompt) {
    static const std::regex does("^\\s*(please\\s+|now\\s+|then\\s+|and\\s+)*(make|turn|give|let|put|add|remove|delete|erase|replace|change|swap|recolor|recolour|color|colour|move|rotate|flip|crop|fix|keep|dress|blur|brighten|darken)\\s+(\\S+)", std::regex::icase);
    std::smatch m;
    if (!std::regex_search(prompt, m, does)) { return false; }
    const auto low = [](std::string s) { for (auto & c : s) { c = (char) std::tolower((unsigned char) c); } return s; };
    const std::string verb = low(m[2]), next = low(m[3]);
    return verb != "make" || !(next == "a" || next == "an" || next == "me" || next == "some" || next == "another" || next == "one"); // make a fox: a new one
}

// the last picture of a chat, no frame of a clip: a clip without a picture of its own starts from it, and words that change something change it. After media_feed, "" = none
inline std::string picture_before(const json & body) {
    std::string res;
    for (const auto & m : json_value(body, "messages", json::array())) {
        const json content = json_value(m, "content", json());
        if (!content.is_array()) { continue; }
        for (const auto & part : content) {
            const std::string url = json_value(json_value(part, "image_url", json::object()), "url", std::string());
            if (!url.empty() && !media_is_mesh(url) && !json_value(part, "frame", false)) { res = url; }
        }
    }
    return res;
}

inline void media_feed(json & body, const std::vector<std::string> & takes, const std::function<std::string(const std::string & file, bool made_here)> & read,
        const std::function<std::vector<clip_frame>(const std::string & file, bool made_here, const std::string & spec)> & frames = nullptr) {
    if (!body.contains("messages") || !body["messages"].is_array()) {
        return;
    }
    std::vector<std::string> seen;
    json waiting = json::array();
    std::string clip;       // the last one of the chat
    bool clip_here = false;
    size_t clip_from = 0, clip_to = 0; // its place in waiting
    auto extract = [&](const std::string & spec, bool must) {
        const bool can = std::find(takes.begin(), takes.end(), "image") != takes.end();
        const auto pictures = can && frames && !clip.empty() ? frames(clip, clip_here, spec) : std::vector<clip_frame>();
        if (pictures.empty()) {
            if (must) { throw std::invalid_argument(clip.empty() ? "there is no clip in this chat to take frames from" : !can ? "this model does not read image files" : spec[0] == '#' ? clip + " has no frame " + spec.substr(1) : "no frames came out of " + clip + ", is ffmpeg installed?"); }
            return;
        }
        json now = json::array();
        for (size_t i = 0; i < waiting.size(); i++) { if (i < clip_from || i >= clip_to) { now.push_back(waiting[i]); } } // the frames instead of the clip
        clip_from = now.size();
        now.push_back({ {"type", "text"}, {"text", clip.substr(clip.find_last_of("/\\") + 1) + ", " + std::to_string(pictures.size()) + (pictures.size() == 1 ? " frame:" : " frames in order, a frame is called frame and its number:")}, {"of_chat", true} });
        for (const auto & [number, data] : pictures) { // its number, so that the model can name one
            now.push_back({ {"type", "text"}, {"text", "\nframe " + std::to_string(number) + ":\n"}, {"of_chat", true} });
            now.push_back({ {"type", "image_url"}, {"image_url", { {"url", "data:image/any;base64," + base64::encode(data)} }}, {"of_chat", true}, {"frame", true} });
        }
        now.push_back({ {"type", "text"}, {"text", "\n"}, {"of_chat", true} });
        clip_to = now.size();
        waiting = std::move(now);
    };
    auto add = [&](const std::string & file, const std::string & kind, bool made_here, bool must, bool given = false) { // given: it came with the last message
        if (std::find(seen.begin(), seen.end(), file) != seen.end()) { return; }
        if (kind == "video") { clip = file; clip_here = made_here; clip_from = clip_to = waiting.size(); }
        const bool can = std::find(takes.begin(), takes.end(), kind) != takes.end();
        if (kind == "video" && made_here) { // a clip of this chat: all its frames, unless the message says extract
            // shortcut: 64 frames of a clip from elsewhere, which may be an hour long; `extract 25%.` asks for others
            extract(media_given(file) ? "64" : "100%", false);
            if (clip_to > clip_from) {
                seen.push_back(file);
                return;
            }
        }
        const std::string data = can ? read(file, made_here) : "";
        if (data.empty() && must) { throw std::invalid_argument(can ? "there is no file " + file : "this model does not read " + kind + " files"); }
        seen.push_back(file);
        const std::string name = file.substr(file.find_last_of("/\\") + 1);
        waiting.push_back({ {"type", "text"}, {"text", name + (!can ? " (" + kind + ", this model cannot read it)" : data.empty() ? " (the file is gone)" : ":") + "\n"}, {"of_chat", true} });
        if (kind == "video") { clip_to = clip_from + 1; }
        if (data.empty()) { return; }
        const std::string uri = "data:" + kind + "/any;base64," + base64::encode(data);
        if (kind == "image")      { waiting.push_back({ {"type", "image_url"},   {"image_url",   { {"url",  uri} }}, {"of_chat", !must && !given} }); }
        else if (kind == "audio") { waiting.push_back({ {"type", "input_audio"}, {"input_audio", { {"data", uri} }}, {"of_chat", !must && !given} }); }
        else                      { waiting.push_back({ {"type", "input_video"}, {"input_video", { {"data", uri} }} }); }
        waiting.push_back({ {"type", "text"}, {"text", "\n"}, {"of_chat", true} });
        if (kind == "video") { clip_to = waiting.size(); }
    };
    for (size_t i = 0; i < body["messages"].size(); i++) {
        json & m = body["messages"][i];
        const bool user = json_value(m, "role", std::string()) == "user", last = i + 1 == body["messages"].size();
        const json own = json_value(m, "media_fork", json::array());
        m.erase("media_fork");
        for (const auto & given : own) {
            const std::string kind = given.at(0).get<std::string>(), file = given.at(1).get<std::string>();
            if (kind == "mask") { // a file, a box or a word: of this message alone
                if (!last) { continue; }
                if (std::find(takes.begin(), takes.end(), "image") == takes.end()) { throw std::invalid_argument("--mask is for a model that makes pictures"); }
                const bool here = media_kind(file) != nullptr, name = here || file.find_first_of("./\\") != std::string::npos;
                const std::string data = !name || file.find('%') != std::string::npos || file.find(',') != std::string::npos ? "" : read(file, here);
                if (data.empty() && name && file.find(',') == std::string::npos) { throw std::invalid_argument("there is no file " + file); }
                body["mask"] = data.empty() ? file : "data:image/any;base64," + base64::encode(data);
                continue;
            }
            if (kind != "extract") {
                const bool taken_apart = kind == "video" && own.back().at(0).get<std::string>() == "extract"; // its frames are read, the clip need not be
                add(file, kind, media_kind(file) != nullptr, last && !taken_apart);
            }
        }
        if (!m.contains("content")) { continue; }
        auto text_of = [&](json & text) {
            text = media_unlink(text.get<std::string>());
            for (const auto & name : media_names(text.get<std::string>())) { add(name, media_kind(name), true, false, last && media_given(name)); }
        };
        if (m["content"].is_string()) {
            text_of(m["content"]);
        } else if (m["content"].is_array()) {
            for (auto & part : m["content"]) {
                if (json_value(part, "type", std::string()) == "text" && part.contains("text") && part["text"].is_string()) { text_of(part["text"]); }
                // what an earlier message gave to another model is no fault of this one; in the last message it stays an error
                for (const auto & [type, kind] : { std::make_pair("image_url", "image"), std::make_pair("input_audio", "audio"), std::make_pair("input_video", "video") }) {
                    if (last || takes.empty() || json_value(part, "type", std::string()) != type || std::find(takes.begin(), takes.end(), kind) != takes.end()) { continue; }
                    part = { {"type", "text"}, {"text", std::string("(") + kind + ", this model cannot read it)\n"}, {"of_chat", true} };
                    break;
                }
            }
        }
        for (const auto & given : own) {
            if (given.at(0).get<std::string>() == "extract") { extract(given.at(1).get<std::string>(), last); }
        }
        if (user && !waiting.empty()) {
            if (m["content"].is_string()) {
                if (!m["content"].get<std::string>().empty()) { waiting.push_back({ {"type", "text"}, {"text", m["content"]} }); }
            } else {
                for (const auto & part : m["content"]) { waiting.push_back(part); }
            }
            m["content"] = std::move(waiting);
            waiting = json::array();
            clip_from = clip_to = 0;
        }
    }
}
