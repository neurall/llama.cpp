// What a chat request asks of a picture model: the prompt and the options of the picture. Checked here, they come from outside.
#pragma once

#include "server-common.h"
#include "gen-image-run-fork.h"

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
            if (json_value(part, "type", std::string()) != "text") {
                throw std::invalid_argument("a picture model reads text, not " + json_value(part, "type", std::string()));
            }
            res += part.at("text").get<std::string>();
        }
    }
    if (res.empty()) {
        throw std::invalid_argument("no message of the user");
    }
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
