#pragma once
// fork: the opening of the draft start check (server-context.cpp, spec_start_check_fork). A draft is judged where the server uses it, in an answer: the model is
// asked through its own chat template to repeat the text. Read as plain text, a chat model would have written 3 of 15 words itself (Gemma 4 31B, 2026-12-23:
// 4 of 15 drafts right there, 69% accepted in its answers) and its draft was unloaded at every start.
#include "chat.h"

#include <exception>
#include <string>

// the prompt with the answer's start behind it; empty: no template, or it failed (`err`): the check reads its text plain
inline std::string spec_start_prompt_fork(const common_chat_templates * tmpls, bool use_jinja, const std::string & prose, std::string & err) {
    err.clear();
    if (!tmpls) { return ""; }
    try {
        common_chat_templates_inputs in;
        in.use_jinja       = use_jinja;
        in.enable_thinking = false;   // the text to repeat follows at once
        common_chat_msg msg;
        msg.role    = "user";
        msg.content = "Repeat this text word for word, and write nothing else:\n\n" + prose;
        in.messages = { msg };
        return common_chat_templates_apply(tmpls, in).prompt.str();
    } catch (const std::exception & e) { err = e.what(); }
    return "";
}
