// fork: speech written down inside this process, on the CPU. For TinyASR files (72 MB): no card, no process of its own, no other model has to leave for it.
// The network is that of audio.cpp (Apache 2.0, ShugoAI LLC), written again on ggml
#pragma once

#include <memory>
#include <string>
#include <vector>

struct hear_model_fork;

bool                     hear_reads_fork(const std::string & path);                 // is this file such a model
std::shared_ptr<hear_model_fork> hear_load_fork(const std::string & path);          // throws std::runtime_error
std::vector<std::string> hear_languages_fork(const hear_model_fork & model);        // en, ru, uk
// pcm: 16 kHz, one channel, -1..1. language: a tag as a browser says it (uk-UA); one the model does not know is read as its first
std::string              hear_fork(hear_model_fork & model, const std::vector<float> & pcm, const std::string & language);
