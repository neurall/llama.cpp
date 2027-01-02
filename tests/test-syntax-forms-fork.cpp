// Every form of a command, in a terminal and in a chat, and what it means. All examples of the README have to be among them
#include "cli-commands-fork.h"
#include "server-commands-fork.h"

#undef NDEBUG
#include <cassert>
#include <fstream>
#include <map>
#include <set>

static std::string all_of(const char * file) { std::ifstream f(file); return { std::istreambuf_iterator<char>(f), {} }; }

static std::set<std::string> words() { // the short names and the tasks that are shipped
    std::set<std::string> res;
    std::string part;
    for (const auto & line : string_split<std::string>(all_of(KNOWN_MODELS_FILE), '\n')) {
        if (!line.empty() && line[0] == '[') { part = line.substr(1, line.find(']') - 1); res.insert(part); continue; }
        if (part == "alias" && line.find('=') != std::string::npos && line[0] != ';') { for (const auto & one : string_split<std::string>(line, ';')) { res.insert(string_strip(one.substr(0, one.find('=')))); } }
    }
    return res;
}

static std::string joined(const std::vector<std::string> & all) { std::string res; for (const auto & a : all) { res += " " + a; } return res; }

// MESSAGE [files] {switches} > out, one for each job. +: it goes on with what the jobs before it made
static std::string terminal(const std::string & line) {
    std::string why, res;
    const auto jobs = cli_cells(line, why);
    if (!why.empty()) { return "refused"; }
    for (const auto & j : jobs) {
        res += (res.empty() ? "" : " ; ") + std::string(j.goes_on ? "+" : "") + j.text + (j.media.empty() ? "" : " [" + joined(j.media).substr(1) + "]") + (j.server.empty() ? "" : " {" + joined(j.server).substr(1) + "}") + (j.out.empty() ? "" : " > " + j.out);
    }
    return res;
}

// MODEL(text) key=value + MODEL ... | text
static std::string chat(const std::string & message) {
    static const std::set<std::string> known = words();
    const auto named = [](std::string w) { if (!w.empty() && w.back() == '.') { w.pop_back(); } return w == "pixel" ? 2 : known.count(w) ? 1 : 0; };
    std::string text = message, res;
    for (const auto & e : chat_chain_of(text, named)) {
        res += (res.empty() ? "" : " + ") + e.name + (e.text.empty() ? "" : "(" + e.text + ")");
        for (const auto & [k, v] : e.values) { res += " " + k + "=" + v; }
    }
    if (!res.empty()) { return res + " | " + text; }
    json body = { {"messages", json::array({ { {"role", "user"}, {"content", message} } })} };
    const auto c = chat_commands_of(body, {}, common_chat_separator_fork(), named);
    for (const auto & [k, v] : c.state.model) { res += (k == "-m" ? "" : k + " ") + v + " "; }
    for (const auto & [k, v] : c.state.fields.items()) { res += k + "=" + (v.is_string() ? v.get<std::string>() : v.dump()) + " "; }
    for (const auto & m : c.state.media) { res += m.dump() + " "; }
    if (!c.list.empty()) { res += "list " + c.list + " "; }
    const json & left = body["messages"];
    return res + "| " + (left.empty() || !left.back()["content"].is_string() ? "" : left.back()["content"].get<std::string>());
}

typedef std::vector<std::pair<std::string, std::string>> forms;

// "": the line is as in llama.cpp, no words for a model. refused: a file, which the terminal takes and the chat does not take from a pasted line
static const forms TERMINAL = {
    { "sp", "" },
    { "sp -m model.gguf", "refused" },
    { "sp -m model.gguf -p \"write a story\"", "refused" },
    { "sp -m model.gguf --port 8080", "refused" },
    { "sp -m q4 -p \"write a story\"", "q4. write a story" },
    { "sp -m img -p \"a red fox sitting in the snow\" -o fox", "img. a red fox sitting in the snow > fox" },
    { "sp -m fl2 -p \"a red fox sitting in the snow\" -o fox", "fl2. a red fox sitting in the snow > fox" },
    { "sp -m \"img(fl2, w=512, h=512)\" -p \"a red fox sitting in the snow\" -o fox", "img(fl2, w=512, h=512). a red fox sitting in the snow > fox" },
    { "sp -m fl2 -img fox -p \"make the fox white\" -o white", "fl2. make the fox white [fox] > white" },
    { "sp -m fl2 -img fox,robot -p \"both sit side by side on a green sofa\" -o both", "fl2. both sit side by side on a green sofa [fox,robot] > both" },
    { "sp -m upscale -img fox -o big", "upscale [fox] > big" },
    { "sp -m removebg -img fox -o cut", "removebg [fox] > cut" },
    { "sp -m t3d -img fox -o fox", "t3d [fox] > fox" },
    { "sp -m vid -p \"a red fox runs through deep snow\" -o run", "vid. a red fox runs through deep snow > run" },
    { "sp -m w22t -img fox -p \"the fox stands up and walks away\" -o walk", "w22t. the fox stands up and walks away [fox] > walk" },
    { "sp -m ltx25 -fromto fox,summer -p \"the fox stands up and walks, the snow melts\"", "ltx25. the fox stands up and walks, the snow melts [fox,summer]" },
    { "sp -m mus -p \"calm piano with soft rain\" -o rain", "mus. calm piano with soft rain > rain" },
    { "sp -m fx -p \"a door creaks open, then footsteps\" -o door", "fx. a door creaks open, then footsteps > door" },
    { "sp -m tts -p \"The red fox sits in the snow.\" -o fox", "tts. The red fox sits in the snow. > fox" },
    { "sp -m fl2 -p \"a red fox sitting in the snow\" -opn", "fl2. a red fox sitting in the snow" },
    { "sp -m fl2 -p cat,dog -img cat,dog -p \"the cat chases the dog\"", "fl2. cat ; fl2. dog ; fl2. the cat chases the dog [cat,dog]" },
    { "sp -m \"fl2 upscale removebg t3d rig\" -p \"red toy robot\"", "fl2 upscale removebg t3d rig. red toy robot" },
    { "sp -m \"fl2 upscale removebg t3d rig vid(a man does a kung fu kick, full body) ani\" -p \"red toy robot\"", "fl2 upscale removebg t3d rig vid(a man does a kung fu kick, full body) ani. red toy robot" },
    { "sp -m fl2 cat,dog", "fl2. cat ; fl2. dog" },
    { "sp -m fl2 -p \"happy cat\",dog", "fl2. happy cat ; fl2. dog" },
    { "-m fl2 cat", "fl2. cat" },
    { "sp -m fl2 -p a -p b", "fl2. a ; fl2. b" },
    { "sp -m fl2 -p cat -m dog1 -p x", "fl2. cat ; dog1. x" },
    { "sp -m kr2 \"scary castle room sofa\" -m fl2 cat,dog -m ltx25 \"cat chases dog on sofa\"", "kr2. scary castle room sofa ; fl2. cat ; fl2. dog ; ltx25. cat chases dog on sofa" },
    { "sp -m fl2 -p \"a, b\"", "fl2. a, b" },
    { "sp -m \"fl2(seed=3, a red fox)\"", "fl2(seed=3, a red fox)" },
    { "sp -m \"vid(a cat jumps, seconds=3)\"", "vid(a cat jumps, seconds=3)" },
    { "sp -m \"vid(fromto=a;b, it melts)\"", "vid(fromto=a;b, it melts)" },
    { "sp -m \"fl2(img=a;b, both)\"", "fl2(img=a;b, both)" },
    { "sp -m fl2 -img a.png,n:\\b.jpg -p both", "fl2. both [a.png,n:\\b.jpg]" },
    { "sp -m gs -img room", "gs [room]" },
    { "sp -m ani -img robot,kick", "ani [robot,kick]" },
    { "sp -m \"ani(walk)\" -img robot", "ani(walk) [robot]" },
    { "sp -m \"ani(hym, 1walk 3stop)\" -img robot", "ani(hym, 1walk 3stop) [robot]" },
    { "sp -m fx -p hit --seconds 1.5 -o hit", "fx. hit {--seconds 1.5} > hit" },
    { "sp -m fl2 -p fox --seed 3 --steps 8 --width 512", "fl2. fox {--seed 3 --steps 8 --width 512}" },
    { "sp -m fl2 -p fox -m removebg -m t3d -o fox -m rig", "fl2. fox ; +removebg ; +t3d > fox ; +rig" },
    { "sp -m fl2 -p fox -opn1", "fl2. fox" },
    { "sparky.exe -m fl2 -p fox", "fl2. fox" },
    { "./sp -m fl2 -p fox", "fl2. fox" },
    { "sp -m fl2 -p 'a fox' # remark", "fl2. a fox" },
    { "sp -m fl2 \\\n -p fox", "fl2. fox" },
    { "sp -m fl2 -p fox\nsp -m upscale -img fox", "fl2. fox ; upscale [fox]" },
    { "sp --models-dir /m -m fl2 -p fox", "fl2. fox {--models-dir /m}" },
    { "sp -m fl2 -p \"a fox", "" },
    { "a fox", "" },
    { "fl2. a fox", "" },
};

static const forms CHAT = {
    { "mls", "list models | " },
    { "q4. write a story", "q4 | write a story" },
    { "and now a shorter one", "| and now a shorter one" },
    { "fl2. a red fox sitting in the snow", "fl2 | a red fox sitting in the snow" },
    { "fl2(w=512, h=512). a red fox sitting in the snow", "fl2 width=512 height=512 | a red fox sitting in the snow" },
    { "fl2. make the fox white", "fl2 | make the fox white" },
    { "upscale", "upscale | " },
    { "removebg", "removebg | " },
    { "t3d", "t3d | " },
    { "rig", "rig | " },
    { "vid. the fox stands up and walks away", "vid | the fox stands up and walks away" },
    { "ani", "ani | " },
    { "mus. calm piano with soft rain", "mus | calm piano with soft rain" },
    { "fx. a door creaks open, then footsteps", "fx | a door creaks open, then footsteps" },
    { "tts. The red fox sits in the snow.", "tts | The red fox sits in the snow." },
    { "fl2 upscale removebg t3d rig. red toy robot", "fl2 + upscale + removebg + t3d + rig | red toy robot" },
    { "-m /models/model.gguf. Hello", "/models/model.gguf | Hello" },
    { "https://huggingface.co/….gguf. Hello", "https://huggingface.co/….gguf | Hello" },
    { ".fl2 a fox", "fl2 | a fox" },
    { "fl2\na fox", "fl2 | a fox" },
    { "Fl2. a fox", "fl2 | a fox" },
    { "fl2 --width 512 --seed 3. a fox", "fl2 width=512 seed=3 | a fox" },
    { "fl2 -img a.png. make it white", "fl2 [\"image\",\"a.png\"] | make it white" },
    { "fl2 -img a.png,b.png. both", "fl2 [\"image\",\"a.png\"] [\"image\",\"b.png\"] | both" },
    { "fl2(img=a;b). both", "fl2 img=a;b | both" },
    { "ltx25 -fromto a.png,b.png. it melts", "ltx25 [\"image\",\"a.png\"] [\"image\",\"b.png\"] | it melts" },
    { "vid(fromto=a;b). it melts", "vid fromto=a;b | it melts" },
    { "img(fl2, w=512, h=512). a fox", "fl2 width=512 height=512 | a fox" },
    { "fl2(seed=3, a red fox)", "fl2 seed=3 | a red fox" },
    { "vid(a cat jumps, seconds=3)", "vid seconds=3 | a cat jumps" },
    { "fl2 vid(a man kicks, full body) ani. red robot", "fl2 + vid(a man kicks, full body) + ani | red robot" },
    { "ani(hym, 1walk 3stop 1turnheadleft45deg)", "hym | 1walk 3stop 1turnheadleft45deg" },
    { "ani(walk)", "ani | walk" },
    { "fl2(\"a fox (small), red\")", "fl2 | a fox (small), red" },
    { "fl2 removebg\nred robot", "fl2 + removebg | red robot" },
    { "fl2(w=512", "| fl2(w=512" },
    { "fl2 pixel. a fox", "--lora pixel fl2 | a fox" },
    { "-m fl2 --width 512. a fox", "fl2 width=512 | a fox" },
    { "q4 --temp 0.5. hi", "q4 temperature=0.5 | hi" },
    { ".models", "list models | " },
    { "fl2. a fox. in snow.", "fl2 | a fox. in snow." },
    { "a fox, fl2. x", "| a fox, fl2. x" },
    { "fl2.a fox", "fl2 | a fox" },
    { "hello", "| hello" },
};

int main() {
    int bad = 0;
    std::set<std::string> tested;
    const auto check = [&](const forms & all, std::string (*is)(const std::string &)) {
        for (const auto & [form, means] : all) {
            tested.insert(form);
            if (const std::string got = is(form); got != means) { printf("WRONG %s\n   is  %s\n   not %s\n", form.c_str(), got.c_str(), means.c_str()); bad++; }
        }
    };
    check(TERMINAL, terminal);
    check(CHAT, chat);
    const std::string readme = all_of(README_FILE);
    size_t shown = 0;
    for (const char * part : { "## Command line examples", "## Chat examples" }) { // the blocks up to the next part
        const size_t from = readme.find(part), to = readme.find("\n## ", from + 1);
        assert(from != std::string::npos);
        bool code = false;
        for (std::string line : string_split<std::string>(readme.substr(from, to - from), '\n')) {
            if (line.rfind("```", 0) == 0) { code = !code; continue; }
            if (!code || line.empty()) { continue; }
            line = line.substr(0, line.find("  ")); // what it does stands behind
            shown++;
            if (!tested.count(line)) { printf("WRONG the README shows a form that no test has: %s\n", line.c_str()); bad++; }
        }
    }
    assert(shown > 40);
    printf(bad ? "%d wrong\n" : "ok\n", bad);
    return bad ? 1 : 0;
}
