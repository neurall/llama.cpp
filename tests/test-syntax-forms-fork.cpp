// Every form of a command, in a terminal and in a chat, and what it means. All examples of the README have to be among them
#include "cli-download-fork.h"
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
    const auto type = [](const std::string & w) { return std::string(w == "fl2" || w == "img" || w == "vid" || w == "kr2" ? "Pictures and clips" : w == "upscale" || w == "up2" ? "Larger pictures and clips" : "3D objects"); };
    for (const auto & e : chat_with_larger(chat_chain_of(text, named), type)) {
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

// WHAT @ WORD, "" = nothing is wrong
static std::string wrong(const std::string & text, bool only_names) {
    static const std::set<std::string> known = words();
    const auto named = [](std::string w) { if (!w.empty() && w.back() == '.') { w.pop_back(); } return w == "pixel" ? 2 : known.count(w) ? 1 : 0; };
    const auto f = chat_wrong(text, named, { known.begin(), known.end() }, only_names);
    assert(f.what.empty() ? f.word.empty() : text.compare(f.at, f.word.size(), f.word) == 0);
    return f.what.empty() ? "" : f.what + " @ " + f.word;
}
static std::string wrong_in_chat(const std::string & text) { return wrong(text, false); }
static std::string wrong_behind_m(const std::string & text) { return wrong(text, true); }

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
    { "sp -m img -p \"a red fox sitting in the snow\" -opn", "img. a red fox sitting in the snow" },
    { "sp -m fl2 -p cat,dog -img cat,dog -p \"the cat chases the dog\"", "fl2. cat ; fl2. dog ; fl2. the cat chases the dog [cat,dog]" },
    { "sp -m img -p cat,dog -img cat,dog -p \"the cat chases the dog\"", "img. cat ; img. dog ; img. the cat chases the dog [cat,dog]" },
    { "sp -m \"fl2 upscale removebg t3d rig\" -p \"red toy robot\"", "fl2 upscale removebg t3d rig. red toy robot" },
    { "sp -m \"img upscale removebg t3d rig\" -p \"red toy robot\"", "img upscale removebg t3d rig. red toy robot" },
    { "sp -m \"fl2 upscale removebg t3d rig vid(a man does a kung fu kick, full body) ani\" -p \"red toy robot\"", "fl2 upscale removebg t3d rig vid(a man does a kung fu kick, full body) ani. red toy robot" },
    { "sp -m \"img upscale removebg t3d rig vid(a man does a kung fu kick, full body) ani\" -p \"red toy robot\"", "img upscale removebg t3d rig vid(a man does a kung fu kick, full body) ani. red toy robot" },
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
    { "sp -m fl3 -img fox -edit \"make it white\"", "fl3(edit=\"make it white\") [fox]" },
    { "sp -m ed -img fox -p \"make the fox white\" -o white", "ed. make the fox white [fox] > white" },
    { "sp -m ed -img family,man -p \"add the man in the red jacket to the family, five people\" -o all", "ed. add the man in the red jacket to the family, five people [family,man] > all" },
    { "sp -m ani -img robot,kick", "ani [robot,kick]" },
    { "sp -m \"ani(walk)\" -img robot", "ani(walk) [robot]" },
    { "sp -m \"ani(hym, 1walk 3stop)\" -img robot", "ani(hym, 1walk 3stop) [robot]" },
    { "sp -m fx -p hit --seconds 1.5 -o hit", "fx(seconds=1.5). hit > hit" },
    { "sp -m fl2 -p fox --seed 3 --steps 8 --width 512", "fl2(steps=8, width=512). fox {--seed 3}" },
    { "sp -m fl2 -p fox -m removebg -m t3d -o fox -m rig", "fl2. fox ; +removebg ; +t3d > fox ; +rig" },
    { "sp -m fl2 -p fox -opn1", "fl2. fox" },
    { "sp -m \"img(fl2, seed=3)\" -W 512 -p fox", "img(fl2, seed=3, width=512). fox" },
    { "sp -m \"fl2 removebg\" --width 512 -p fox", "fl2(width=512) removebg. fox" },
    { "sp -m fl2 fox -m upscale --scale 4 -m t3d", "fl2. fox ; +upscale(scale=4) ; +t3d" },
    { "sp -m fl2 cat --width 512 -p dog -m upscale", "fl2(width=512). cat ; fl2(width=512). dog ; +upscale" },
    { "sp -m fl2 --width 512 cat", "fl2(width=512). cat" },
    { "sp -m fl2 -wh 512x512 -p \"a red fox sitting in the snow\" -o fox", "fl2(width=512, height=512). a red fox sitting in the snow > fox" },
    { "sp -m img -wh 512x512 -p \"a red fox sitting in the snow\" -o fox", "img(width=512, height=512). a red fox sitting in the snow > fox" },
    { "sp -m fl2 -w 512 -h 512 -p \"a red fox sitting in the snow\" -o fox", "fl2(width=512, height=512). a red fox sitting in the snow > fox" },
    { "sp -m fl2 -cfg 3.5 -steps 20 -seed 7 cat", "fl2(cfg-scale=3.5, steps=20, seed=7). cat" },
    { "-m fl2 -w 512. a fox", "" },
    { "sp -m fl2 cat -m kr2 -seed 5 dog -m fl2 fox -gseed 3", "fl2. cat {--seed 3} ; kr2(seed=5). dog {--seed 3} ; fl2. fox {--seed 3}" },
    { "sp -gw 512 -gh 512 -m fl2 cat -m kr2 -w 768 dog", "fl2(width=512, height=512). cat ; kr2(width=768, height=512). dog" },
    { "sp -m \"fl2 upscale(scale=4) removebg\" -gscale 2 -steps 8 -p robot", "fl2(steps=8, scale=2) upscale(scale=4) removebg(scale=2). robot" },
    { "sp -m img cat,dog -wh 100,300 -w 100 -h 200 -m fl2 car -wh 300x500", "img(width=100, height=200). cat ; img(width=100, height=200). dog ; fl2(width=300, height=500). car" },
    { "sp -m fl2 cat -m kr2 dog -gwh 512x768", "fl2(width=512, height=768). cat ; kr2(width=512, height=768). dog" },
    { "sp -m img cat -up 2x -m fl2 dog", "img(up=2x). cat ; fl2. dog" },
    { "sp -m img cat,dog -m vid \"it runs\" -gup 2x", "img(gup=2x). cat ; img(gup=2x). dog ; vid(gup=2x). it runs" },
    { "sp -m img cat -up 4x -m vid \"it runs\" -gup up2,2x", "img(up=4x). cat ; vid(gup=\"up2,2x\"). it runs" },
    { "sp -m q4 -seed 3 -p hi", "q4(seed=3). hi" },
    { "sp -m upscale -img fox -scale 4", "upscale(scale=4) [fox]" },
    { "sp -m fl2 --negative-prompt \"grey, dull\" -p fox", "fl2(negative-prompt=\"grey, dull\"). fox" },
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
    { "img. a red fox sitting in the snow", "img | a red fox sitting in the snow" },
    { "fl2(w=512, h=512). a red fox sitting in the snow", "fl2 width=512 height=512 | a red fox sitting in the snow" },
    { "ed. make the fox white", "ed | make the fox white" },
    { "ed. add the man in the red jacket to the family, five people", "ed | add the man in the red jacket to the family, five people" },
    { "fl3 -edit \"make the fox white\"", "fl3 [\"edit\",\"make the fox white\"] | " },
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
    { "img upscale removebg t3d rig. red toy robot", "img + upscale + removebg + t3d + rig | red toy robot" },
    { "-m /models/model.gguf. Hello", "/models/model.gguf | Hello" },
    { "https://huggingface.co/….gguf. Hello", "https://huggingface.co/….gguf | Hello" },
    { "fl2 -wh 512x512. a red fox sitting in the snow", "fl2 width=512 height=512 | a red fox sitting in the snow" },
    { "img -wh 512x512. a red fox sitting in the snow", "img width=512 height=512 | a red fox sitting in the snow" },
    { "fl2 -w 512 -h 512. a red fox sitting in the snow", "fl2 width=512 height=512 | a red fox sitting in the snow" },
    { "fl2 -cfg 3.5 -steps 20 -seed 7. a fox", "fl2 cfg_scale=3.5 steps=20 seed=7 | a fox" },
    { "fl2 -wh 300x500. a fox", "fl2 width=300 height=500 | a fox" },
    { "fl2 -wh 300,500. a fox", "fl2 width=300 height=500 | a fox" },
    { "fl2(wh=300x500). a fox", "fl2 width=300 height=500 | a fox" },
    { "fl2 -up 2x. a fox", "fl2 + upscale scale=2 | a fox" },
    { "fl2 -gup up2 -w 512. a fox", "fl2 width=512 + up2 | a fox" },
    { "fl2(up=2x). a fox", "fl2 + upscale scale=2 | a fox" },
    { "fl2(gup=\"up2,4x\"). a fox", "fl2 + up2 scale=4 | a fox" },
    { "fl2(gup=2x) removebg(gup=2x) t3d(gup=2x). robot", "fl2 + upscale scale=2 + removebg + t3d | robot" },
    { "fl2(gup=2x) upscale(gup=2x). robot", "fl2 + upscale | robot" },
    { "fl2 -img a.png,b.png -up 2x. both", "fl2 image=a.png;b.png + upscale scale=2 | both" },
    { "upscale -scale 4", "upscale scale=4 | " },
    { "fl2(cfg=3, scale=2). a fox", "fl2 cfg-scale=3 scale=2 | a fox" },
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

static const forms WRONG = {
    { "fl2(w=512. a fox", "the bracket ( is not closed @ fl2(w=512. a fox" },
    { "fl2 upscale(a. x", "the bracket ( is not closed @ upscale(a. x" },
    { "fl2(w=512)x. a fox", "a space or a dot has to follow the bracket ) @ fl2(w=512)x." },
    { "fl2(widht=512). a fox", "--widht is no switch here @ fl2(widht=512)" },
    { "fl2(w=big). a fox", "--width needs a whole number, got 'big' @ fl2(w=big)" },
    { "fl2 vid(a man kicks, seconds=x) ani. robot", "--seconds needs a number, got 'x' @ vid(a man kicks, seconds=x)" },
    { "vid(fromto=a). it melts", "fromto takes two pictures, A;B @ vid(fromto=a)" },
    { "fl2 upscal removebg. robot", "no model is called upscal, is it upscale? @ upscal" },
    { "fl2 upscale remvebg\nrobot", "no model is called remvebg, is it removebg? @ remvebg" },
    { "fl2 --widht 512. a fox", "--widht is no switch here @ --widht" },
    { "fl2 --width big. a fox", "--width needs a whole number, got 'big' @ --width big" },
    { "fl2 --width. a fox", "--width needs a value @ --width" },
    { "fl2 -h big. a fox", "--height needs a whole number, got 'big' @ -h big" },
    { "fl2 -wh 300. a fox", "-wh takes the width and the height, 512x512 @ -wh 300" },
    { "fl2 -up big2big!. a fox", "-up takes how many times larger, the model for it, or both: 2x, up2, up2,4x @ -up big2big!" },
    { "fl2(up=upscal). a fox", "no model is called upscal, is it upscale? @ fl2(up=upscal)" },
    { "fl2 --width", "--width needs a value @ --width" },
    { "fl2 -img \"a b.png. make it white", "the quote is not closed @ \"a b.png. make it white" },
    { "ltx25 -fromto a. it melts", "-fromto takes two pictures, A,B @ -fromto a" },
    { "-m fl2 --widht 512. a fox", "--widht is no switch here @ --widht" },
};
// a sentence is none, whatever stands in it
static const char * SENTENCES[] = { "a fox (small", "fl2 is a model. why", "what does f(x, y) give", "- a list\n- of things", "-5 degrees. cold", "img(", "hello", "", "the quote \"is open", "fox upscal. x", "music and fx. what is that", "q4. f(x) = \"2", "fl2. a (b", "see a.txt (new" };

// -dl: what is left of the line, a file that a command waits for is FILE, and what is fetched
static std::string downloads(const std::vector<std::string> & line) {
    std::vector<std::string> args = line;
    std::string why, res;
    const auto all = cli_downloads_of(args, why);
    if (!why.empty()) { return "! " + why; }
    for (const auto & one : all) { if (one.file != std::string::npos) { args[one.file] = "FILE"; } }
    for (const auto & a : args) { res += (res.empty() ? "" : " ") + a; }
    for (const auto & one : all) { res += " < " + one.url + (one.name.empty() ? "" : " as " + one.name); }
    return res;
}

int main() {
    int bad = 0;
#ifndef _WIN32
    { // curl before wget, whatever the order of the folders
        namespace fs = std::filesystem;
        const fs::path a = "test-fetch-a", b = "test-fetch-b";
        fs::create_directories(a); fs::create_directories(b);
        const std::string path = a.string() + "::" + b.string();
        const std::string none = cli_fetcher(path);
        std::ofstream(a / "wget").put(' ');
        const std::string wget = cli_fetcher(path);
        std::ofstream(b / "curl").put(' ');
        const std::string curl = cli_fetcher(path);
        fs::remove_all(a); fs::remove_all(b);
        if (!none.empty() || wget != "wget -nv" || curl != "curl -fsSL") { printf("WRONG fetcher: '%s' '%s' '%s'\n", none.c_str(), wget.c_str(), curl.c_str()); bad++; }
    }
#endif
    const std::string u = "https://a.example/b/cat.png?x=1";
    const std::vector<std::pair<std::string, std::string>> fetched = {
        { downloads({ "sp", "-dl", u }), "sp < " + u },
        { downloads({ "sp", "-dl", u, "cat" }), "sp < " + u + " as cat" },
        { downloads({ "sp", "-dl", u, "cat", "-opn" }), "sp -opn < " + u + " as cat" },
        { downloads({ "sp", "-dl", u, "cat", "-m", "upscale" }), "sp -img FILE -m upscale < " + u + " as cat" },
        { downloads({ "sp", "-dl", u, "-dl", u, "b", "-m", "removebg" }), "sp -img FILE -img FILE -m removebg < " + u + " < " + u + " as b" },
        { downloads({ "sp", "-dl", u, "cat", "-m", "fl2", "-img", "cat", "-p", "a hat" }), "sp -m fl2 -img cat -p a hat < " + u + " as cat" },
        { downloads({ "sp", "-m", "fl2", "dog", "-dl", u, "cat", "-m", "upscale" }), "sp -m fl2 dog -img FILE -m upscale < " + u + " as cat" },
        { downloads({ "sp", "-dl", "a robot that dances", "dance" }), "sp < a robot that dances as dance" },
        { downloads({ "sp", "-dl", "-m", "fl2" }), "! -dl needs an address" },
        { downloads({ "sp", "-dl" }), "! -dl needs an address" },
        { downloads({ "sp", "-dlv", u, "cat", "-m", "ani" }), "sp -img FILE -m ani < " + u + " as cat" },
        { cli_download_name(u, ""), "cat.png" }, { cli_download_name(u, "my"), "my.png" }, { cli_download_name(u, "my.jpg"), "my.jpg" }, { cli_download_name("https://a.example/get?id=7", "my"), "my" },
        { cli_download_name("https://a.example/", ""), "download" }, { cli_download_name("https://a.example/%2e%2e%2fx%2Fy.mp4", ""), "_x_y.mp4" }, { cli_download_name("a robot", "dance"), "dance" },
        { picture_flag_wrong({ "sp", "-m", "fl2", "-widht", "512", "cat" }), "-widht is no switch here, is it -width?" }, { picture_flag_wrong({ "sp", "-m", "fl2", "-width", "512", "-lv", "3", "cat" }), "" },
    };
    for (const auto & [is, should] : fetched) { if (is != should) { printf("WRONG -dl\n   is  %s\n   not %s\n", is.c_str(), should.c_str()); bad++; } }
    std::set<std::string> tested;
    const auto check = [&](const forms & all, std::string (*is)(const std::string &)) {
        for (const auto & [form, means] : all) {
            tested.insert(form);
            if (const std::string got = is(form); got != means) { printf("WRONG %s\n   is  %s\n   not %s\n", form.c_str(), got.c_str(), means.c_str()); bad++; }
        }
    };
    check(TERMINAL, terminal);
    check(CHAT, chat);
    for (const auto & [form, means] : WRONG) { if (const std::string got = wrong_in_chat(form); got != means) { printf("WRONG %s\n   is  %s\n   not %s\n", form.c_str(), got.c_str(), means.c_str()); bad++; } }
    for (const std::string words : SENTENCES) { if (const std::string got = wrong_in_chat(words); words != "img(" && !got.empty()) { printf("WRONG %s is a sentence, not: %s\n", words.c_str(), got.c_str()); bad++; } }
    for (const auto & [form, means] : CHAT) { if (const std::string got = wrong_in_chat(form); form != "fl2(w=512" && !got.empty()) { printf("WRONG %s is right, not: %s\n", form.c_str(), got.c_str()); bad++; } }
    for (const auto & [form, means] : TERMINAL) {
        std::string why;
        for (const auto & j : cli_cells(form, why)) { if (const std::string got = wrong_behind_m(j.text); !got.empty() && form.find("dog1") == std::string::npos) { printf("WRONG %s is right, not: %s\n", form.c_str(), got.c_str()); bad++; } }
    }
    assert(wrong_behind_m("nosuchmodel. x") == "no model is called nosuchmodel @ nosuchmodel" && wrong_behind_m("fl2 is. x") == "no model is called is @ is");
    const std::string readme = all_of(README_FILE);
    size_t shown = 0;
    for (const char * part : { "## Command line examples", "## Chat examples" }) { // the blocks up to the next part
        const size_t from = readme.find(part), to = readme.find("\n## ", from + 1);
        assert(from != std::string::npos);
        bool code = false;
        for (std::string line : string_split<std::string>(readme.substr(from, to - from), '\n')) {
            if (line.rfind("```", 0) == 0) { code = !code; continue; }
            if (!code || line.empty() || line[0] == '#') { continue; } // # alone: a note to the next line
            line = line.substr(0, line.find("  ")); // what it does stands behind
            shown++;
            if (!tested.count(line)) { printf("WRONG the README shows a form that no test has: %s\n", line.c_str()); bad++; }
        }
    }
    assert(shown > 40);
    printf(bad ? "%d wrong\n" : "ok\n", bad);
    return bad ? 1 : 0;
}
