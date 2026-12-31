#pragma once

#include "common.h"
#include "server-http.h"
#include "server-models.h"

#include <functional>

// a picture model in -m: takes --steps and the other picture options out of the arguments, they are the defaults of the requests. false: one is wrong, told
bool server_take_picture_flags_fork(int & argc, char ** argv);

// GET /media?file=NAME: a picture or clip that was made here, and the address a chat gets for it
server_http_res_ptr media_page_fork(const common_params & params, const server_http_req & req);
json server_moe_stats_fork(); // what the memory cache of this process tells, and its process id
std::string media_new_name(const char * start, const char * end, const std::string & words = ""); // start, words of media_words, the time, a random number, end
// frames of a clip as pictures (frames_share), empty when ffmpeg is not there or cannot read it
bool run_ffmpeg(const std::vector<std::string> & cmd, std::string & said); // any program: what it printed
std::string media_with_sound(const std::string & clip, const std::string & sound, const std::string & to, bool mix); // mix: with the clip's own, half and half. "" or what went wrong
struct clip_frame; // server-picture-request-fork.h
std::vector<clip_frame> media_frames(const std::string & clip, const std::string & spec);
std::string media_url_fork(const common_params & params, const server_http_req & req);

// -m names a picture or video model
bool server_makes_pictures_fork(const common_params & params);

int server_run_pictures_fork(common_params & params, server_role & role, std::function<void(int)> & shutdown_handler, const std::function<void()> & install_signals,
        server_http_context::handler_t (*wrap)(server_http_context::handler_t));
