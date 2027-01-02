#pragma once

#include "common.h"

#include "cli-client.h"
#include "cli-server.h"
#include "cli-commands-fork.h"

void cli_open(const std::string & file); // fork: in the program that the system has for such a file, and does not wait for it

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <fstream>

struct cli_timings {
    double prompt_per_second    = 0.0;
    double predicted_per_second = 0.0;
    std::string tuning;   // MoE cache state, tuned knobs, threads and batch sizes (one line), empty when the engine sent none
};

struct cli_context_impl;

struct cli_context {
    common_params params;

    cli_client client;                // always initialized
    std::optional<cli_server> server; // only set when no --server-base is given

    // properties of the connected server
    // will be populated by fetch_server_props()
    std::string model_name;
    std::string model_ftype;
    std::string build_info;
    bool has_vision = false;
    bool has_audio  = false;
    bool has_video  = false;

    std::optional<std::ofstream> output_file;

    bool opens = false, opens_last = false; // fork: -opn, each file that is made opens in the program the system has for it, -opn1: only the last one, for no system can take the one before it away
    std::vector<cli_message> jobs; // fork: several commands in one line, one after the other
    std::vector<std::string> server_args; // fork: not empty: one message with chat commands, the server starts with these

    cli_context(const common_params & params);
    ~cli_context();

    // connect to --server-base or spawn a local llama-server child;
    // argc/argv are needed to forward the server-relevant args to the child
    bool init();

    // run the interactive chat loop, returns the process exit code
    int run();

    // stop the local server child (if any)
    void shutdown();

    // set by the SIGINT handler; cleared once the interrupt has been handled
    static std::atomic<bool> & interrupted();

private:
    int run_message();
    int run_job(const cli_message & job);
    bool written_right();
    std::string last_file; // what was made last
    std::vector<std::pair<std::string, std::string>> made; // name in the line, file
    std::vector<std::pair<int, std::string>> pictures; // the last one of each job, and of which command: a clip starts from them when it is given none
    std::vector<std::string> before_job;               // of them, for the job that runs: those of the command before it
    cli_names names;
    std::string command; // of the job
    std::string name_of(const std::string & file);
    std::vector<std::string> copied; // have the name of -o too, and go at the end
    cli_media_text media;

    struct generated_content {
        std::string reasoning;
        std::string content;
    };
    bool generate_completion(generated_content & content_out, cli_timings & timings);
    void fetch_server_props();
    void add_system_prompt();
    void push_user_message(const std::string & text);

    // check if server have multiple models (router mode)
    // if yes, list them then ask; do nothing otherwise
    bool list_and_ask_models();

    // read a file and stage it as a multimodal content part; type is one of
    // "image", "audio", "video"; returns false if the file cannot be read
    bool stage_media_file(const std::string & fname, const std::string & type);

    // no-op if output file is not set
    void write_output_file(const std::string & content);

    std::unique_ptr<cli_context_impl> impl;
};
