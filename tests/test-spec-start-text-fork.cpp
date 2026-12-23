// fork: the draft start check asks through the model's chat template (common/spec-start-text-fork.h). It read its text plain, and Gemma 4 31B's draft was
// unloaded at every start: 4 of 15 drafts right there, 69% accepted in its answers (2026-12-23).
#include "spec-start-text-fork.h"

#include <cstdio>

static int bad = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static bool ends_with(const std::string & s, const std::string & e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }

int main() {
    const std::string prose = "The harbour was quiet when the last ferry came in.";
    const std::string turns = "{%- for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{%- endfor %}"
                              "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and enable_thinking is false %}"
                              "{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}";
    std::string err;
    {
        const auto tmpls = common_chat_templates_init(nullptr, turns);
        const std::string p = spec_start_prompt_fork(tmpls.get(), true, prose, err);
        CHECK(err.empty());
        CHECK(p.find("<|im_start|>user\n") != std::string::npos);        // the old check: the bare text, no turn around it
        CHECK(p.find(prose) != std::string::npos);
        CHECK(p.find(prose) == p.rfind(prose));                          // asked for once, the answer is fed behind the prompt
        CHECK(ends_with(p, "<|im_start|>assistant\n<think>\n\n</think>\n\n"));   // the answer begins here, its thinking already closed
    }
    {   // a template that refuses the message: plain text and a reason, no crash at server start
        const auto tmpls = common_chat_templates_init(nullptr, "{%- if messages[0]['role'] == 'user' and messages[0]['content'] | length > 20 %}{{ raise_exception('no') }}{%- endif %}x");
        CHECK(spec_start_prompt_fork(tmpls.get(), true, prose, err).empty());
        CHECK(!err.empty());
    }
    CHECK(spec_start_prompt_fork(nullptr, true, prose, err).empty());
    CHECK(err.empty());
    if (!bad) { printf("ok\n"); }
    return bad ? 1 : 0;
}
