#pragma once

#include "common.h"
#include "server-http.h"
#include "server-models.h"

#include <array>
#include <functional>

// a picture model in -m: takes --steps and the other picture options out of the arguments, they are the defaults of the requests. false: one is wrong, told
bool server_take_picture_flags_fork(int & argc, char ** argv);

// GET /media?file=NAME: a picture or clip that was made here, and the address a chat gets for it
server_http_res_ptr media_page_fork(const common_params & params, const server_http_req & req);
json server_moe_stats_fork(); // what the memory cache of this process tells, and its process id
std::string media_new_name(const char * start, const char * end, const std::string & words = ""); // start, words of media_words, the time, a random number, end
// A file or a link that was dropped on the page of a chat becomes one that a message can name: { kind, name } in the media folder, { kind: "text", text, title }, or { kind: "" } for a link
// that nothing here can read. Throws what is wrong with it
json media_take(const common_params & params, std::string data, const std::string & title, const std::string & said);
// the program that config.ini names with this key, dl for files and dlv for clips. "" = none
std::string media_downloader(const char * key);
// it fetches something: PROGRAM WHAT -o FILE. The file, which may have got another ending, "" = it did not work, why says so
std::string media_download_by(const std::string & program, const std::string & what, const std::string & to, const std::function<bool()> & should_stop, std::string & why);
json media_take_link(const common_params & params, const std::string & url, const std::function<bool()> & should_stop);
bool run_ffmpeg(const std::vector<std::string> & cmd, std::string & said); // any program: what it printed
std::string media_with_sound(const std::string & clip, const std::string & sound, const std::string & to, bool mix); // mix: with the clip's own, half and half. "" or what went wrong
// a mask of what stands in the boxes (pixels) of a picture, by the model that cuts out; and the picture with that mask as its transparency. "" or what went wrong
std::pair<int, int> media_size(const std::string & picture); // of a file's bytes, 0 x 0: not a picture
std::string media_mask(const std::string & model, const std::string & picture, const std::vector<std::array<double, 4>> & boxes, const std::string & to);
std::string media_cut(const std::string & picture, const std::string & mask, const std::string & to);
struct clip_frame; // server-picture-request-fork.h
// frames of a clip as pictures (frames_share), empty when ffmpeg is not there or cannot read it
std::vector<clip_frame> media_frames(const std::string & clip, const std::string & spec);
std::string media_url_fork(const common_params & params, const server_http_req & req);
std::string media_about_fork(const std::string & path); // of an object: how large it is, where it stands, its motions

// -m names a picture or video model
bool server_makes_pictures_fork(const common_params & params);

int server_run_pictures_fork(common_params & params, server_role & role, std::function<void(int)> & shutdown_handler, const std::function<void()> & install_signals,
        server_http_context::handler_t (*wrap)(server_http_context::handler_t));
