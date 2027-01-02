// options inside a chat message (tools/server/server-commands-fork.h), no model needed
#include "server-commands-fork.h"
#include "server-read-fork.h"
#include "cli-commands-fork.h"
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <fstream>

static json chat(std::vector<std::pair<std::string, std::string>> m) {
    json res = { {"messages", json::array()} };
    for (auto & [role, text] : m) { res["messages"].push_back({ {"role", role}, {"content", text} }); }
    return res;
}
static chat_commands read(json & b, chat_state s = {}, const std::string & sep = "..") { return chat_commands_of(b, s, sep); }
static bool refused(const std::string & text) {
    try { json b = chat({ {"user", text} }); read(b); } catch (const std::exception &) { return true; }
    return false;
}

#define AS_TEXT(...) #__VA_ARGS__
#define EXPANDED(...) AS_TEXT(__VA_ARGS__)

int main() {
    {   // the language of a speaking model
        chat_state state;
        chat_apply(state, { "--tts-lang", "german" });
        assert(state.fields.at("lang") == "german");
        chat_apply(state, { "--audio", "/x/anna.wav" }); // stays for the next messages, until another model is named
        chat_apply(state, { "--seed", "3" });
        assert(state.fields.at("voice_file") == "/x/anna.wav");
        chat_apply(state, { "-m", "/x/other.gguf" });
        assert(!state.fields.contains("voice_file"));
    }
    // the picture library names its own log macros the same: a server file that sees them prints nothing at the normal level
    for (const char * line : { EXPANDED(LOG_TRC("a")), EXPANDED(LOG_DBG("a")), EXPANDED(LOG_INF("a")), EXPANDED(LOG_WRN("a")), EXPANDED(LOG_ERR("a")), EXPANDED(LOG_CNT("a")) }) {
        assert(strstr(line, "common_log_add"));
    }

    {   // a command before the text: taken out, the settings go into the request
        json b = chat({ {"user", ".. -m \"/a b/x.gguf\" --lora style --steps 8 --temp 0.5 .. a red fox"} });
        const auto c = read(b);
        assert(c.any && !c.only && c.state.model.at("-m") == "/a b/x.gguf" && c.state.model.at("--lora") == "style");
        assert(b["steps"] == 8 && b["temperature"] == 0.5 && b["messages"][0]["content"] == "a red fox");
        assert(chat_model_args(c.state) == (std::vector<std::string> { "--lora", "style", "-m", "/a b/x.gguf" }));
    }
    {   // the whole chat is sent again: the setting holds, the command and the server's own answer are gone, the rest reaches the new model
        json b = chat({ {"system", "s"}, {"user", "my name is Ada"}, {"assistant", "hello Ada"}, {"user", ".. -m other.gguf .."}, {"assistant", "loaded"}, {"user", "what is my name?"} });
        const auto c = read(b);
        assert(c.any && !c.only && c.state.model.at("-m") == "other.gguf" && b["messages"].size() == 4);
        assert(b["messages"][2]["content"] == "hello Ada" && b["messages"][3]["content"] == "what is my name?");
    }
    {   // nothing but a command: the server answers
        json b = chat({ {"user", "hi"}, {"assistant", "hi"}, {"user", " .. --lora x .. "} });
        assert(read(b).only && b["messages"].size() == 2);
    }
    {   // the two networks of a model, and their LoRAs
        json b = chat({ {"user", ".. -m /m/vae.st -mh /m/a.st -ml /m/b.st -lorah x:0.5, y -loral z .. a fox"} });
        auto c = read(b);
        assert(c.state.model.at("-m") == "/m/vae.st,/m/a.st,/m/b.st" && c.state.model.at("-mh") == "/m/a.st" && c.state.model.at("-ml") == "/m/b.st" && c.state.model.at("-lorah") == "x:0.5,y" && c.state.model.at("-loral") == "z");
        b = chat({ {"user", ".. -m n.gguf -lorah a .. x"}, {"assistant", "y"}, {"user", ".. --lora b .. x"} });
        c = read(b);
        assert(!c.state.model.count("-lorah") && c.state.model.at("--lora") == "b");
        chat_state none; none.model["-loral"] = "b";
        chat_fill(none, { { "-m", "first.gguf" }, { "-lorah", "start" } });
        assert(none.model.at("-m") == "first.gguf" && !none.model.count("-lorah"));
        assert(chat_lora_scale("C:\\x\\a.safetensors").empty() && chat_lora_scale("C:\\x\\a.safetensors:-0.5") == ":-0.5" && chat_lora_scale("https://h.org/a.st").empty());
    }
    {   // a later one replaces, another model drops LoRA and settings, --lora none too
        chat_state start; start.model["-m"] = "first.gguf";
        json b = chat({ {"user", ".. --lora a --steps 4 .. x"}, {"assistant", "y"}, {"user", ".. --lora-scaled b:0.5 .. x"} });
        auto c = read(b, start);
        assert(c.state.model.at("-m") == "first.gguf" && !c.state.model.count("--lora") && c.state.model.at("--lora-scaled") == "b:0.5" && b["steps"] == 4);
        b = chat({ {"user", ".. --lora a --steps 4 .. x"}, {"assistant", "y"}, {"user", ".. -m n.gguf .. x"} });
        c = read(b, start);
        assert(c.state.model.size() == 1 && c.state.model.at("-m") == "n.gguf" && !b.contains("steps"));
        b = chat({ {"user", ".. --lora a .. x"}, {"assistant", "y"}, {"user", ".. --lora none .. x"} });
        c = read(b, {});
        chat_fill(c.state, { { "-m", "first.gguf" }, { "--lora", "start" } });
        assert(chat_model_args(c.state) == (std::vector<std::string> { "-m", "first.gguf" }));
        chat_state none;
        chat_fill(none, { { "-m", "first.gguf" }, { "--lora", "start" } });
        assert(none.model.size() == 2);
        chat_fill(none = [] { chat_state s; s.model["-m"] = "n.gguf"; return s; }(), { { "-m", "first.gguf" }, { "--lora", "start" } });
        assert(none.model.size() == 1);
    }
    {   // the field "params", and content in parts
        json b = chat({ {"user", "x"} }); b["params"] = "--steps 3";
        assert(read(b).any && b["steps"] == 3 && !b.contains("params"));
        b = json::parse(R"({"messages":[{"role":"user","content":[{"type":"text","text":".. --steps 5 .. look"},{"type":"image_url","image_url":{"url":"u"}}]}]})");
        assert(read(b).any && b["steps"] == 5 && b["messages"][0]["content"][0]["text"] == "look" && b["messages"][0]["content"].size() == 2);
    }
    {   // files for the model that sees or hears: with their own message each time the chat is sent, not with later ones; a message of files alone goes to the model
        json b = chat({ {"user", ".. --image /a/x.png,/a/y.png .. what?"}, {"assistant", "a fox"}, {"user", ".. --audio s.wav .."} });
        b["messages"][1]["media_fork"] = json::array({ json::array({ "image", "/etc/passwd" }) }); // a sender cannot write it
        const auto c = read(b);
        assert(c.any && !c.only && b["messages"].size() == 3 && b["messages"][0]["media_fork"] == json::parse(R"([["image","/a/x.png"],["image","/a/y.png"]])"));
        assert(!b["messages"][1].contains("media_fork") && b["messages"][2]["media_fork"] == json::parse(R"([["audio","s.wav"]])") && b["messages"][2]["content"] == "");
        for (const char * text : { ".. extract 25% .. what happens?", "..extract 25%.. what happens?", ".. --extract 25% .. what happens?" }) {
            b = chat({ {"user", text} });
            assert(read(b, {}, "..").any && b["messages"][0]["media_fork"] == json::parse(R"([["extract","25%"]])") && b["messages"][0]["content"] == "what happens?");
        }
        for (const char * text : { ".. frame 450 ..", "..frame 450..", ".. --frame 450 .." }) {
            json b = chat({ {"user", text} });
            const auto c = read(b, {}, "..");
            assert(c.frame == 450 && !c.only && b["messages"][0]["content"] == "Show frame 450 of the clip." && !b["messages"][0].contains("media_fork"));
        }
        using named = std::vector<std::string>;
        assert(chat_frames_named("450") == named { "450" } && chat_frames_named("**12**.\n") == named { "12" } && chat_frames_named("**Frame 12** is the best, frame 3 the worst") == (named { "12", "3" }));
        assert(chat_frames_named("Of 33 frames, frame #7. In frame 7 it jumps") == named { "7" } && chat_frames_named("In frames 1, 17 and 33 it runs") == (named { "1", "17", "33" }));
        assert(chat_frames_named("clip-2026-1a.mp4 has it at 4.5 s").empty() && chat_frames_named("The frame rate is 24").empty() && chat_frames_named("").empty());
        const std::string clip = "![clip](http://h/media?file=clip-1-a.gif)\n\n[clip-1-a.mp4](http://h/media?file=clip-1-a.mp4)";
        assert(chat_frames_asked(chat({ {"user", "a fox"}, {"assistant", clip}, {"user", "In which Frame is it largest?"} })) == "clip-1-a.mp4");
        for (const json & no : { chat({ {"user", "a fox"}, {"assistant", clip}, {"user", "What happens?"} }), chat({ {"user", "a fox"}, {"assistant", clip}, {"user", "how many frames?"} }),
                chat({ {"user", "a fox"}, {"assistant", clip}, {"user", "which frame?"}, {"assistant", "9"}, {"user", "and the worst frame?"} }), chat({ {"user", "which frame?"} }) }) { assert(chat_frames_asked(no).empty()); }
        const auto kinds = [](const std::string & w) { return w == "gemma" || w == "olmoe" ? 1 : w == "pixel" || w == "balloon" ? 2 : 0; };
        const auto model = [&](const std::string & text) {
            json b = chat({ {"user", text} });
            const auto c = chat_commands_of(b, {}, "..", kinds);
            return c.any ? string_join(chat_model_args(c.state), " ") : "none";
        };
        for (const char * text : { ".. gemma olmoe pixel balloon .. hi", ".. gemma, olmoe, pixel, balloon .. hi", ".. gemma\nolmoe\npixel\nballoon .. hi", ".. -m gemma olmoe --lora pixel, balloon .. hi", "..\ngemma,olmoe\n--lora pixel balloon\n.." }) {
            assert(model(text) == "--lora pixel,balloon -m gemma,olmoe");
        }
        assert(model(".. gemma /m/x.gguf https://h.org/y.gguf --temp 1 .. hi") == "-m gemma,/m/x.gguf,https://h.org/y.gguf" && model(".. pixel ..") == "--lora pixel" && model(".. gemma is nice .. hi") == "none");
        json ask = chat({ {"user", ".. unload gemma, olmoe .."} });
        auto told = chat_commands_of(ask, {}, "..", kinds);
        assert(told.list == "unload" && told.asked == (std::vector<std::string> { "gemma", "olmoe" }) && told.state.model.empty());
        ask = chat({ {"user", ".. stats .."} });
        assert(chat_commands_of(ask, {}, "..", kinds).list == "stats");
        ask = chat({ {"user", ".. unload the car .. hi"} });
        assert(!chat_commands_of(ask, {}, "..", kinds).any);
        assert(chat_looks(chat({ {"user", "Describe the picture"}, {"assistant", "a fox"}, {"user", "which colour?"} })) && !chat_looks(chat({ {"user", "Hello"}, {"assistant", "I describe"} })));
        ask = chat({ {"user", ".. gemma --image /x/a.png .. what is it?"} });
        chat_commands_of(ask, {}, "..", kinds);
        assert(chat_looks(ask));
        using pair = std::pair<std::string, std::string>;
        assert(chat_url_file("https://huggingface.co/a-b/c.d-GGUF/blob/main/x-Q4_K_M.gguf?download=true") == pair("https://huggingface.co/a-b/c.d-GGUF/resolve/main/x-Q4_K_M.gguf", "x-Q4_K_M.gguf"));
        assert(chat_url_file("http://h.org:80/x.safetensors").second == "x.safetensors");
        for (const char * bad : { "https://h.org", "https://h.org/", "https://h.org/x.exe", "https://h.org/.gguf", "https://h.org/a/..%2Fx.gguf", "https://x.gguf", "https://h.org/a b.gguf" }) {
            bool told = false;
            try { chat_url_file(bad); } catch (const std::invalid_argument &) { told = true; }
            assert(told);
        }
        const std::string full = "\xe2\x96\x88", none = "\xe2\x96\x91", half = string_repeat(full, 10) + string_repeat(none, 10);
        assert(chat_download_line(1ull << 29, 1ull << 30, 1ull << 28, 4) == half + " 50 % of 1.0 GiB, 67 MB/s, 0:08 left" && chat_download_line(0, 1ull << 28, 0, 0) == string_repeat(none, 20) + " 0 % of 256 MiB");
        json web = chat({ {"user", ".. -m https://h.org/a/x.gguf .. hi"} });
        assert(read(web, {}, "..").state.model.at("-m") == "https://h.org/a/x.gguf" && web["messages"][0]["content"] == "hi");
        // a streamed answer cut anywhere: the text goes before the event that ends it, the rest stays as it is
        const std::string a1 = "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"content\":\"fra\"}}],\"id\":\"1\"}\n\n", b1 = "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"content\":\"me 9\"}}]}\n\n",
            e = "data: {\"choices\":[{\"finish_reason\":\"stop\",\"index\":0,\"delta\":{}}],\"timings\":{\"x\":1}}\n\ndata: [DONE]\n\n", all = a1 + b1 + e;
        for (size_t cut = 1; cut < all.size(); cut++) {
            chat_stream_more add { [](const std::string & said) { return said == "frame 9" ? " SEE" : ""; } };
            const std::string got = add.take(all.substr(0, cut), false) + add.take(all.substr(cut), true);
            const size_t at = got.find(" SEE");
            assert(at != std::string::npos && got.compare(0, a1.size() + b1.size(), a1 + b1) == 0 && got.compare(got.size() - e.size(), e.size(), e) == 0 && got.find("timings") > at);
            chat_stream_more nothing { [](const std::string &) { return ""; } };
            assert(nothing.take(all.substr(0, cut), false) + nothing.take(all.substr(cut), true) == all);
        }
        // "sd" alone keeps the chat with that model until the next command
        {
            const auto names = [](const std::string & w) { return w == "sd" || w == "sd." || w == "g4" || w == "g4." ? 1 : 0; };
            const std::vector<std::pair<std::string, std::string>> start = { {"user", "sd"}, {"assistant", "Ready"}, {"user", "a red fox"} };
            auto more = start;
            assert(chat_stays_with(chat(start), names) == "sd");
            more.insert(more.end(), { {"assistant", "x"}, {"user", "a blue one"} });
            assert(chat_stays_with(chat(more), names) == "sd");
            more.insert(more.end(), { {"assistant", "x"}, {"user", "g4. Hello"}, {"assistant", "x"}, {"user", "a cat"} });
            assert(chat_stays_with(chat(more), names).empty() && chat_stays_with(chat({ {"user", "sd"} }), names).empty() && chat_stays_with(chat({ {"user", "sd. a fox"}, {"assistant", "x"}, {"user", "What is it?"} }), names).empty());
        }
        // a thing is cut out of the last picture: its name may stand on either side of the dot, of a model's command too
        for (const char * text : { "getmask red fox", "getmask red fox.", "getmask. red fox" }) {
            json b = chat({ {"user", text} });
            const auto c = read(b, {}, "..");
            assert(c.mask == (std::vector<std::string> { "getmask", "red fox" }) && !c.only && b["messages"][0]["content"] == "Make a mask of red fox.");
        }
        // the last file in another format; "to" alone begins a sentence
        for (const char * text : { "to spz", "To SPZ.", ".to spz" }) { json b = chat({ {"user", text} }); const auto c = read(b, {}, ".."); assert(c.to == std::vector<std::string> { "spz" } || c.to == std::vector<std::string> { "SPZ" }); assert(!c.only); }
        { json b = chat({ {"user", "to spz /x/dog.v2.ply."} }); assert(read(b, {}, "..").to == (std::vector<std::string> { "spz", "/x/dog.v2.ply" })); }
        for (const char * text : { "to be honest. I like it", "To spz or not to spz", "to", "to spz dog" }) { json b = chat({ {"user", text} }); const auto c = read(b, {}, ".."); assert(c.to.empty() && !c.any && b["messages"][0]["content"] == text); }
        { json b = chat({ {"user", "to spz."}, {"assistant", "x"}, {"user", "Hello"} }); assert(read(b, {}, "..").to.empty() && b["messages"].size() == 3); }
        { json b = chat({ {"user", "getmask 10%,20%,60.5%,90%."} }); assert(read(b, {}, "..").mask[1] == "10%,20%,60.5%,90%"); }
        { json b = chat({ {"user", "setmask"} }); assert(read(b, {}, "..").mask == (std::vector<std::string> { "setmask", "" })); }
        { json b = chat({ {"user", "getmask"} }); bool told = false; try { read(b, {}, ".."); } catch (const std::exception &) { told = true; } assert(told); }
        { json b = chat({ {"user", "getmask fox."}, {"assistant", "x"}, {"user", "Hello"} }); assert(read(b, {}, "..").mask.empty() && b["messages"].size() == 3); }
        {
            const auto two = mask_boxes("```json\n[{\"bbox_2d\": [100, 0, 500, 1000], \"label\": \"fox\"}, {\"bbox_2d\": [ 600.5, 200, 1200, 400 ]}, {\"bbox_2d\": [5, 5, 5, 5]}]", 800, 400);
            assert(two.size() == 2 && two[0] == (std::array<double, 4> { 80, 0, 400, 400 }) && two[1][2] == 800 && two[1][3] == 160);
            assert(mask_boxes("[{\"bbox_2d\": [10, 190, 400, 630}]", 1000, 1000).size() == 1);
            assert(mask_boxes("[]", 800, 400).empty() && mask_boxes("[1, 2, 3]", 800, 400).empty());
        }
        // the last sound of the chat, or a named one, goes on its last clip
        for (const auto & [text, asks] : { std::pair { ".. set audio ..", std::vector<std::string> { "set" } }, std::pair { ".. append audio sound-1-a.wav clip-2-b.mp4 ..", std::vector<std::string> { "append", "sound-1-a.wav", "clip-2-b.mp4" } } }) {
            json b = chat({ {"user", text} });
            const auto c = read(b, {}, "..");
            assert(c.sound == asks && !c.only && b["messages"][0]["content"] == "Put the sound on the clip.");
            b = chat({ {"user", text}, {"assistant", "clip-2-b-2.mp4"}, {"user", "and now?"} }); // done then, seen now
            assert(read(b, {}, "..").sound.empty() && b["messages"].size() == 3);
        }
        { json b = chat({ {"user", ".. set audio \"/my music/a b.mp3\" .."} }); assert(read(b, {}, "..").sound == (std::vector<std::string> { "set", "/my music/a b.mp3" })); }
        for (const char * text : { ".. set audio louder please ..", ".. set the table ..", ".. append .." }) { json b = chat({ {"user", text} }); assert(!read(b, {}, "..").any); }
        json best = chat({ {"user", "which is best?"}, {"assistant", "17"}, {"user", ".. s .."} });
        assert(read(best, {}, "..").frame == 17 && best["messages"][2]["content"] == "Show frame 17 of the clip.");
        best = chat({ {"user", "which is best?"}, {"assistant", "17"}, {"user", ".. s .."}, {"assistant", "![picture](http://h/media?file=picture-1-a.jpg)"}, {"user", ".. s .. what is good in it?"} });
        assert(!read(best, {}, "..").frame && best["messages"][4]["media_fork"] == json::parse(R"([["extract","#17"]])"));
        json shown = chat({ {"user", ".. frame 45 .. what is wrong here?"}, {"assistant", "a"}, {"user", ".. frame 9 .."}, {"assistant", "picture-1-a.jpg"}, {"user", "and now?"} });
        const auto after = read(shown, {}, "..");
        assert(!after.frame && shown["messages"].size() == 5 && shown["messages"][0]["media_fork"] == json::parse(R"([["extract","#45"]])") && shown["messages"][3]["content"] == "picture-1-a.jpg");
        assert(refused(".. --frame 25% .. x") && refused(".. --frame 0 .. x"));
        for (const char * text : { ".. extract the names .. x", ".. extract 1", ".. extract 0 .. x", ".. extracts 1 .. x" }) {
            b = chat({ {"user", text} });
            assert(!read(b, {}, "..").any && b["messages"][0]["content"] == text);
        }
        assert(refused(".. --extract all .. x"));
        b = chat({ {"user", ".. --image /a/x.png -m n.gguf .. what?"} });
        assert(read(b).state.model.at("-m") == "n.gguf" && b["messages"][0]["media_fork"].size() == 1);
    }
    {   // short names: a model by its word, with switches alone behind it
        const auto named = [](const std::string & w) { return w == "olmo" || w == "gemma"; };
        for (const char * text : { ".. olmo .. hi", "..olmo.. hi", ".. olmo --temp 0.5 .. hi" }) {
            json b = chat({ {"user", text} });
            const auto c = chat_commands_of(b, {}, "..", named);
            assert(c.any && c.state.model.at("-m") == "olmo" && b["messages"][0]["content"] == "hi");
        }
        for (const char * text : { ".. so .. hi", ".. olmo is a model .. hi", ".. olmo", ".. modelsx .. hi", ".. models of things .. hi", ".. lora x .. hi" }) {
            json b = chat({ {"user", text} });
            assert(!chat_commands_of(b, {}, "..", named).any);
        }
        json b = chat({ {"user", ".. models /m,/n .."}, {"assistant", "a table"}, {"user", ".. gemma .. hi"}, {"assistant", "ho"}, {"user", ".. loras .."} });
        const auto c = chat_commands_of(b, {}, "..", named);
        assert(c.only && c.list == "loras" && c.folders == (std::vector<std::string> { "/m", "/n" }) && c.state.model.at("-m") == "gemma" && b["messages"].size() == 2);
        b = chat({ {"user", ".. models .."}, {"assistant", "a table"}, {"user", "hi"} });
        json r = chat({ {"user", ".. gemma --lora-scaled a:0.5 .. hi"}, {"assistant", "ho"}, {"user", ".. reload .."} });
        const auto e = chat_commands_of(r, {}, "..", named);
        assert(e.only && chat_model_args(e.state) == (std::vector<std::string> { "-m", "gemma" }));
        r = chat({ {"user", ".. reload the page .. hi"} });
        assert(!chat_commands_of(r, {}, "..", named).any);
        const auto d = chat_commands_of(b, {}, "..", named);
        assert(!d.only && d.list.empty() && b["messages"].size() == 1);
    }
    // text that is no command stays as it is
    for (const char * text : { "| a | b |\n|---|---|\n| 1 | 2 |", "|---|---|", "|--|", "| -n | 5 |", "|-m x| y", "<|im_start|>", "ls | grep -m 1 x | wc", ".. -x 1 .. y", ".. -m without an end", "a |-m x| b", "" }) {
        json b = chat({ {"user", text} });
        const json before = b;
        assert(!read(b).any && b == before);
    }
    // the default separator: with and without spaces, a path may go up, the end stands before a space
    for (const char * text : { ".. -m ../a/x.gguf --steps 5 .. a fox", "..-m ../a/x.gguf --steps 5.. a fox", " .. -m \"../a/x.gguf\" --steps 5 ..\na fox" }) {
        json b = chat({ {"user", text} });
        const auto c = read(b, {}, "..");
        assert(c.any && c.state.model.at("-m") == "../a/x.gguf" && b["steps"] == 5 && b["messages"][0]["content"] == "a fox");
    }
    for (const char * text : { "... -m x .. y", ".. and so on", ".. - one .. two", "..", ".. ", ".. -x 1 .. y", ".. -m ../x", "cd .. -m x .. y", "../run -m x .. y" }) {
        json b = chat({ {"user", text} });
        const json before = b;
        assert(!read(b, {}, "..").any && b == before);
    }
    {
        json b = chat({ {"user", ":: --lora x ::"} });
        assert(read(b, {}, "::").only);
    }
    {   // what the server itself said and what it was asked for reach no model; a command that failed then does not hold now
        const std::string own = CHAT_OWN;
        json b = chat({ {"user", "Hello"}, {"assistant", own + "No model is loaded. These are here: a long table"}, {"user", ".. -m a.gguf .. hi"}, {"assistant", "hi"},
            {"user", ".. -m none.gguf .. what?"}, {"assistant", own + CHAT_NOT_DONE + "there is no file none.gguf"}, {"user", "go on"} });
        const auto c = read(b);
        assert(c.state.model.at("-m") == "a.gguf" && b["messages"].size() == 3 && b["messages"][0]["content"] == "hi" && b["messages"][2]["content"] == "go on");
        b = chat({ {"user", "x"}, {"assistant", "Not done: a model may say so"}, {"user", "y"} });
        assert(!read(b).any && b["messages"].size() == 3);
    }
    {   // one model asks another
        const auto known = [](const std::string & w) { return w == "olmo" || w == "gemma-4"; };
        using asks = std::vector<std::pair<std::string, std::string>>;
        assert((chat_asks_of("ask @olmo how much is 1+1", known) == asks { { "olmo", "how much is 1+1" } }));
        assert((chat_asks_of("@olmo, @gemma-4 and @olmo: a colour?", known) == asks { { "olmo", "a colour?" }, { "gemma-4", "a colour?" }, { "olmo", "a colour?" } }));
        assert((chat_asks_of("ask @olmo 1+1? and\n@gemma-4 2+2?", known) == asks { { "olmo", "1+1? and\n" }, { "gemma-4", "2+2?" } }));
        assert((chat_asks_of("Is 7 prime? Ask @olmo.", known) == asks { { "olmo", "Is 7 prime? Ask olmo." } }));
        assert(chat_asks_of("mail me@olmo or @someone, @", known).empty() && chat_asks_of("", known).empty());
        json b = chat({ {"user", "a"}, {"assistant", "@olmo x"} });
        assert(!chat_last_text(b));
        b = chat({ {"user", "a"} });
        assert(*chat_last_text(b) == "a");
    }
    {   // models of other servers
        using words = std::vector<std::string>;
        const auto last = [&](const std::string & text) { json b = chat({ {"user", text} }); return read(b).remote; };
        assert((last(".. add oai https://api.x.com/v1/ sk-1 gpt ..") == words { "add", "https://api.x.com/v1", "sk-1", "gpt", "" }));
        assert((last(".. add oai http://10.0.0.2:8080 none @box big ..") == words { "add", "http://10.0.0.2:8080/v1", "", "box", "big" }));
        assert((last(".. add oai https://x/v1/chat/completions gpt ..") == words { "add", "https://x/v1", "", "gpt", "" }));
        assert((last(".. remove gpt ..") == words { "remove", "gpt" }) && last(".. remove hats .. from the picture").empty());
        for (const char * text : { ".. add oai gpt ..", ".. add oai https://x/v1 t g;x ..", ".. add oai https://x/v1 \"a\nb\" gpt ..", ".. add oai https://me:pw@x/v1 t gpt .." }) { assert(refused(text)); }
        // an old one is not done again and the token reaches no model
        json b = chat({ {"user", ".. add oai https://x/v1 sk-1 gpt .."}, {"assistant", std::string(CHAT_OWN) + "`gpt` is"}, {"user", "hi"} });
        assert(read(b).remote.empty() && b.dump().find("sk-1") == std::string::npos);
        b = chat({ {"user", "secret"}, {"assistant", "yes"}, {"user", "@gpt 1+1"}, {"assistant", "**gpt:** 2"}, {"user", "ask @gpt x"}, {"assistant", "**gpt:** y"}, {"user", "@gpt and 2+2"} });
        assert((chat_thread_of(b["messages"], "gpt") == chat({ {"user", "1+1"}, {"assistant", "2"} })["messages"]));
        chat_stream_more m { [](const std::string &) { return std::string(); } };
        m.shown = "sparky";
        const std::string out = m.take("data: {\"model\":\"far\",\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\r\n\r\ndata: [DONE]\r\n\r\n", true);
        assert(out.find("far") == std::string::npos && out.find("sparky") != std::string::npos && out.find("data: [DONE]\n\n") != std::string::npos);
    }
    {   // a line that begins with a short name: "sd.fox"
        const auto known = [](const std::string & w) { return w == "sd." || w == "sd" || w == "35b." || w == "35b" ? 1 : w == "px." || w == "px" ? 2 : w == "stable" ? 1 : 0; }; // part of a name: without the dot only
        const auto line = [&](std::string text) { std::string command; const int kind = chat_line_command(text, command, known); return kind ? std::to_string(kind) + "[" + command + "]" + text : "-" + text; };
        assert(line("sd.fox") == "2[sd]fox" && line("sd. a fox. It runs.") == "2[sd]a fox. It runs." && line("  Sd.fox") == "2[sd]fox" && line("35b.hi") == "2[35b]hi");
        assert(line("sd") == "1[sd]" && line("sd.") == "1[sd]" && line("sd\ncat") == "1[sd]cat" && line("sd.\r\n\r\ncat") == "1[sd]cat" && line("sd px. a fox") == "2[sd px]a fox" && line("sd px.fox") == "2[sd px]fox");
        assert(line("sd --seed 7.fox") == "2[sd --seed 7]fox" && line("sd --cfg-scale 3.5. fox") == "2[sd --cfg-scale 3.5]fox" && line("sd --mask 5%,7%,9%,9%.fox") == "2[sd --mask 5%,7%,9%,9%]fox");
        {   // -fromto: the pictures that a clip goes from and to. In brackets a ; between the files
            chat_state st;
            chat_apply(st, chat_words("-fromto a,b.jpg"));
            assert(st.media == json::parse(R"([["image","a"],["image","b.jpg"]])"));
            std::string chain = "vid(fromto=a;b, a fox runs)";
            const auto steps = chat_chain_of(chain, [](const std::string & w) { return w == "vid." ? 1 : 0; });
            assert(steps.size() == 1 && steps[0].message().find("--fromto a,b") != std::string::npos);
            const char * args[] = { "sparky", "-p", "x", "-fromto", "c,d" };
            const auto told = cli_message_of(5, args);
            assert(told.media == std::vector<std::string> { "c,d" });
        }
        assert(line("sd -img a.png,n:\\d\\b.jpg. a fox") == "2[sd -img a.png,n:\\d\\b.jpg]a fox"); // several pictures, one of them from a Windows drive
        assert(line("sd --image /a/b.png. a fox") == "2[sd --image /a/b.png]a fox" && line("sd --image ../b.v2.png. a fox") == "2[sd --image ../b.v2.png]a fox" && line("--image \"/a. b/c.png\". What?") == "2[--image \"/a. b/c.png\"]What?");
        assert(line("--temp 0.2. hi") == "2[--temp 0.2]hi" && line("-m /m/x-1.5.gguf. Hello") == "2[-m /m/x-1.5.gguf]Hello" && line("https://h.co/a/x.gguf. Hello") == "2[https://h.co/a/x.gguf]Hello");
        // text that only looks like one
        for (const char * text : { "35b is a size. ok", "sd... hmm", "stable. as a rock", "Hello. How are you?", "sd fox", "--temp is a flag. why?", "- sd. x", "https://h.co/a/x.gguf", "https://h.co/a/x.gguf is broken.", "", "\n", ". sd", "| sd. | x |", "don't. sd" }) { assert(line(text) == "-" + std::string(text)); }
        // a dot in front: a command follows, long names count and a model's text needs no second dot
        assert(line(".models") == "1[models]" && line(".mls") == "1[models]" && line(".Models.") == "1[models]" && line(".set audio") == "1[set audio]" && line(".frame") == "1[s]" && line(".extract 25%. What?") == "2[extract 25%]What?");
        assert(line(".sd a fox") == "2[sd]a fox" && line(".Sd a fox's hat. It runs.") == "2[sd]a fox's hat. It runs." && line(".sd. a fox") == "2[sd]a fox" && line(".sd --seed 7. a fox") == "2[sd --seed 7]a fox" && line(".sd") == "1[sd]");
        for (const char * text : { ".gitignore is a file", ".NET. What is it?", "...models", ". models", ".modelsx", "models", ".5 is a half" }) { assert(line(text) == "-" + std::string(text)); }
        // the server's own
        assert(line(".models n:\\m") == "1[models n:\\m]" && line(".models D:\\models.") == "1[models D:\\models]" && line(".models /home/me/models") == "1[models /home/me/models]");
        assert(line("mls") == "1[models]" && line("mls /m,/n.") == "1[models /m,/n]" && line("frm") == "1[s]" && line("frm 12.") == "1[frame 12]" && line("xtr 25%.What?") == "2[extract 25%]What?" && line("sau.") == "1[set audio]");
        assert(line("rls 35b. a book") == "2[rules 35b]a book" && line("rma https://api.x.com/v1 sk.a-1 gpt") == "1[add oai https://api.x.com/v1 sk.a-1 gpt]" && line("models") == "-models" && line("set audio") == "-set audio");
        const auto chats = [&](json b) { const auto c = chat_commands_of(b, {}, "..", known); return std::pair { c, b["messages"] }; };
        auto [c1, m1] = chats(chat({ {"user", "sd --steps 8.fox"}, {"assistant", "x"}, {"user", "cat"} })); // the next message stays with the model
        assert(c1.state.model.at("-m") == "sd" && c1.state.fields.at("steps") == 8 && m1[0]["content"] == "fox" && m1[2]["content"] == "cat" && !c1.only);
        auto [c2, m2] = chats(chat({ {"user", "sd.\n--seed 7. 35b. fox"} })); // one command a line, behind its dot all is prompt
        assert(c2.state.model.at("-m") == "sd" && c2.state.fields.at("seed") == 7 && m2[0]["content"] == "35b. fox");
        assert(chats(chat({ {"user", "35b"} })).first.only && !chats(chat({ {"user", "Hello there. sd. x"} })).first.any);
        bool told = false;
        try { chats(chat({ {"user", "sd --steps x. a"} })); } catch (const std::exception &) { told = true; }
        assert(told);
    }
    {   // commands in the answer of a model
        const auto known = [](std::string w) { if (!w.empty() && w.back() == '.') { w.pop_back(); } return w == "sdxl" || w == "olmo" ? 1 : w == "pixel" ? 2 : 0; };
        const auto in = [&](const std::string & said) { std::string res; for (const auto & [c, why] : chat_commands_in(said, known)) { res += "[" + c + (why.empty() ? "" : "|no") + "]"; } return res; };
        assert(in("Sure!\n\nsdxl --steps 8. a red fox\n\nThen:\n\nolmo. Name a fruit.\nDone.") == "[sdxl --steps 8. a red fox][olmo. Name a fruit.]");
        assert(in("sdxl. a fox\nolmo. What is it?\n\n**sts.**") == "[sdxl. a fox][olmo. What is it?][sts.]"); // the first line, and one right behind another
        assert(in("I like\nsdxl. a fox").empty() && in("I like sdxl. a fox").empty() && in("\n\nsdxl\n\nsdxl draws. well\n\nolmo is slow\n\n`sdxl. a fox`").empty());
        assert(in("```\n\nsdxl. a fox\n\n```\nwell ... and so on.").empty() && in("sdxl. a fox\n\nsdxl. a fox\n\nsdxl. a fox") == "[sdxl. a fox]");
        assert(in("```\nsdxl --steps 8 a red fox, sitting\n\nolmo Hello there. Well.\n```\n\n```html\n<p>\nsdxl a\n```\n\nolmo Write it: a fox.") == "[sdxl --steps 8. a red fox, sitting][olmo. Hello there. Well.][olmo. Write it: a fox.]");
        assert(in("```\nsdxl a fox\nls -l\n```").empty() && in("```\nsdxl a fox\n```\n\nolmo is slow").empty() && in("```\nsdxl. a fox\nolmo --seed 7. b\n```") == "[sdxl. a fox][olmo --seed 7. b]");
        assert(in("```\nsdxl a fox\n\nolmo b\n\n```html\nolmo c\n\nsdxl d\n```") == "[sdxl. a fox][olmo. b]"); // the first block was never closed
        assert(chat_without_commands("Now:\n```\nsdxl a fox\nolmo b\n```", chat_commands_in("```\nsdxl a fox\nolmo b\n```", known)) == "Now:\n```\n\n\n```");
        assert(in("sdxl --image /etc/passwd. x\n\nrma https://e.org/v1 t n.\n\nrmd gpt.\n\nrls olmo. x") == "[sdxl --image /etc/passwd. x|no][rma https://e.org/v1 t n.|no][rmd gpt.|no][rls olmo. x|no]" && in("-m /m/a.gguf. x\n\n/m/a.gguf. x").find("no") != std::string::npos);
        const std::string acted = "Look:\n\nsdxl. a fox\n\n`sdxl. a fox`\n\npicture-1-a.png";
        assert(chat_without_commands(acted, chat_commands_in(acted, known)) == "Look:\n\n\n\n\n\npicture-1-a.png" && chat_without_commands("I like sdxl. a fox", chat_commands_in(acted, known)) == "I like sdxl. a fox");
        const auto taught = [&](json b) { const auto c = chat_commands_of(b, {}, "..", known, [] { return std::string("RULES"); }); return std::pair { c, b["messages"] }; };
        auto [c1, m1] = taught(chat({ {"user", ".. rules @olmo .. a book"}, {"assistant", "x"}, {"user", "more"} }));
        assert(c1.state.model.at("-m") == "olmo" && m1[0]["content"] == "RULES\n\na book" && m1[2]["content"] == "more");
        auto [c2, m2] = taught(chat({ {"user", ".. rules @olmo --temp 0.5 .."}, {"assistant", std::string(CHAT_OWN) + "Ready"}, {"user", "a book"} })); // the rules wait for the first text
        assert(c2.state.fields["temperature"] == 0.5 && m2.size() == 1 && m2[0]["content"] == "RULES\n\na book");
        auto [c3, m3] = taught(chat({ {"user", "hi"}, {"assistant", "x"}, {"user", ".. rules .. a book"} }));
        assert(!c3.state.model.count("-m") && m3[2]["content"] == "RULES\n\na book" && in("rls @olmo. x") == "[rls @olmo. x|no]");
        assert(!taught(chat({ {"user", ".. teach the kids .. x"} })).first.any && !taught(chat({ {"user", ".. rules of chess .. x"} })).first.any);
        assert(taught(chat({ {"user", ".. teach rules @olmo .. a book"} })).second == taught(chat({ {"user", ".. rules @olmo .. a book"} })).second); // its first form stays
        const auto distant = [](const std::string & w) { return w == "far" ? 3 : w == "olmo" ? 1 : 0; };
        std::string to_far = ".. rules @far .. a book";
        assert(chat_teach_far(to_far, "..", distant, "RULES") && to_far == "@far RULES\n\na book" && !chat_teach_far(to_far, "..", distant, "RULES"));
        to_far = ".. rules @olmo .. a book";
        assert(!chat_teach_far(to_far, "..", distant, "RULES"));
        json b4 = chat({ {"user", ".. rules @far .. a book"}, {"assistant", "**far:** x"}, {"user", "hi"} });
        const auto c4 = chat_commands_of(b4, {}, "..", distant, [] { return std::string("RULES"); });
        assert(c4.state.model.empty() && b4["messages"][0]["content"] == "@far a book" && b4["messages"][2]["content"] == "hi");
        const std::string about = "\nSparky is a performance-optimized llama.cpp fork that mostly added other model types, hoping to boost them too.\n\n";
        assert(chat_page_told({ "unix:///tmp/a", "http://localhost:9931" }, "", true, "10.0.0.2") == about + "Chat page: http://localhost:9931/\nTo see the log, start with -lv 3\n\n");
        assert(chat_page_told({ "http://0.0.0.0:80" }, "/a", false, "10.0.0.2") == about + "Chat page: http://localhost:80/a/\nOn your phone: http://10.0.0.2:80/a/\n\n");
        assert(chat_page_told({ "http://0.0.0.0:80" }, "", false, "10.0.0.2", "abcd") == about + "Chat page: http://localhost:80/?apikey=abcd\nOn your phone: http://10.0.0.2:80/?apikey=abcd\n\n");
        assert(chat_page_told({ "http://0.0.0.0:80" }, "", false, "") == about + "Chat page: http://localhost:80/\n\n");
        assert(chat_page_told({ "http://0.0.0.0:80" }, "", false, "") == about + "Chat page: http://localhost:80/\n\n" && chat_page_told({ "unix:///tmp/a" }, "", true, "").empty());
        { // the preview of a clip comes after the answer: who asks for it early gets it, not an error, and a file that nobody makes is not waited for
            const std::string gif = "test-clip-1.gif";
            std::ofstream(gif + MEDIA_PART).close();
            std::thread maker([&] { std::this_thread::sleep_for(std::chrono::milliseconds(60)); std::ofstream(gif + MEDIA_PART) << "moves"; std::filesystem::rename(gif + MEDIA_PART, gif); });
            media_wait(gif, 10.0);
            maker.join();
            assert(media_read(gif) == "moves");
            std::filesystem::remove(gif);
            const auto t0 = std::chrono::steady_clock::now();
            media_wait(gif, 10.0);
            assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
        }
        { // the answer to a command goes on while it is made, cut anywhere
            const std::string made = chat_event("m", { {"reasoning_content", "step 1 of 4\n"} }) + chat_event("m", { {"content", "one "} }) + chat_event("m", { {"content", std::string(CHAT_OWN) + "two"} }) + "data: [DONE]\n\n";
            for (size_t cut = 0; cut <= made.size(); cut++) {
                chat_live live;
                const std::string out = live.take(made.substr(0, cut), false, "x") + live.take(made.substr(cut), true, "x");
                assert(live.text == "one two" && out.find("step 1 of 4") != std::string::npos && out.find("DONE") == std::string::npos);
            }
            chat_live wrong; // the help behind the reason is left out, and nothing of it is shown before
            assert(wrong.take(chat_event("m", { {"content", std::string(CHAT_OWN) + "Not done: no"} }), false, "x").empty() && !wrong.take(chat_event("m", { {"content", " room.\n\nhelp"} }), true, "x").empty() && wrong.text == "Not done: no room.");
            chat_live all_at_once, gave_up;
            all_at_once.take("{\"choices\":[{\"message\":{\"content\":\"No\"}}]}", true, "x");
            gave_up.take("data: {\"error\":{\"message\":\"full\"}}\n\n", true, "x");
            assert(all_at_once.text == "No" && gave_up.text == "Not done: full.");
            assert(chat_live().take("data: {\"choices\":[],\"prompt_progress\":{\"total\":9}}\n", false, "x").find("\"progress\":{\"total\":9}") != std::string::npos);
        }
        const std::string file = media_read(TEACH_RULES_FILE), all = chat_rules(file, "..", "Text: olmo");
        assert(all.find("\nNAME. TEXT\n") != std::string::npos && all.find("..") == std::string::npos && all.rfind("\n\nText: olmo") == all.size() - 12 && all.find("{models}") == std::string::npos);
        assert(chat_rules("a .. b", "##", "Text: olmo") == "a ## b\nText: olmo");
        assert(chat_rules("; for you\r\n;x\r\n\r\na\r\n; y\nb {models}\n", "..", "olmo") == "a\nb olmo" && all.rfind("You can use the other models", 0) == 0 && all.find("; ") > all.find("command"));
        const json told = chat({ {"user", all}, {"assistant", "clip-1-aaaaaaaa.mp4"}, {"user", all} });
        assert(!chat_looks(told) && chat_frames_asked(told).empty());
        chat_stream_more h { [](const std::string &) { return std::string(); } };
        h.hold = true;
        const std::string a = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n", e = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n", d = "data: [DONE]\n\n";
        assert(h.take(a + e + d, true) == a && h.held == e + d && h.said == "a");
        // a picture: its answer and the end are one event, the next model of a chain answers between them
        chat_stream_more one;
        one.more = [](const std::string &) { return std::string(); };
        one.hold = true;
        const std::string now = one.take("data: {\"choices\":[{\"delta\":{\"content\":\"pic\"},\"finish_reason\":\"stop\"}]}\n\n" + d, true);
        assert(now.find("pic") != std::string::npos && now.find("stop") == std::string::npos && one.held.find("pic") == std::string::npos && one.held.find("stop") != std::string::npos && one.said == "pic");
    }
    // told, not swallowed
    for (const char * text : { ".. --steps 0 ..", ".. --steps x .. a", ".. -m ..", ".. -m x --port 80 ..", ".. -m x --log-file /etc/x ..", ".. --temp warm ..", ".. -m \"x ..\"" }) {
        if (std::string(text) == ".. -m \"x ..\"") { continue; } // the quote holds the end, no command
        assert(refused(text));
    }
    assert(chat_from_own_page({ { "Host", "localhost:9931" } }) && chat_from_own_page({ { "Host", "localhost:9931" }, { "Origin", "http://localhost:9931" } }));
    assert(!chat_from_own_page({ { "Host", "localhost:9931" }, { "origin", "https://example.org" } }) && !chat_from_own_page({ { "Host", "localhost:9931" }, { "Origin", "null" } }));
    assert(!chat_from_own_page({ { "Host", "localhost:9931" }, { "Origin", "http://localhost:3000" } }));
    {   // files
        const std::string dir = std::filesystem::temp_directory_path().string() + "/test-server-commands-fork-" + std::to_string(std::time(nullptr)), in = dir + "/models";
        std::filesystem::create_directories(in);
        for (const std::string & f : { in + "/m.gguf", in + "/l.safetensors", dir + "/out.gguf" }) { std::ofstream(f) << "x"; }
        auto why = [&](std::map<std::string, std::string> model, bool local, const std::string & folder) { chat_state s; s.model = std::move(model); return chat_files_refused(s, local, { folder }); };
        assert(why({ { "-m", in + "/m.gguf" }, { "--lora", in + "/l" } }, true, "").empty());
        assert(!why({ { "-m", in + "/none.gguf" } }, true, "").empty());
        assert(why({ { "-m", in + "/m.gguf" }, { "--lora-scaled", in + "/l:0.5" } }, false, in).empty());
        assert(!why({ { "-m", in + "/../out.gguf" } }, false, in).empty());
        assert(!why({ { "-m", in + "/m.gguf," + dir + "/out.gguf" } }, false, in).empty());
        assert(!why({ { "-m", in + "/m.gguf" } }, false, "").empty());
        assert(chat_media_allowed(dir + "/out.gguf", true, {}) && chat_media_allowed(in + "/m.gguf", false, { "", in }) && !chat_media_allowed(in + "/../out.gguf", false, { "", in }) && !chat_media_allowed(dir + "/out.gguf", false, {}));
        std::filesystem::remove_all(dir);
    }
    {   // a message from the command line: the text model that answers is told how to draw
        const auto named = [](std::string w) { if (!w.empty() && w.back() == '.') { w.pop_back(); } return w == "sd" || w == "olmo" || w == "35b" ? 1 : w == "pixel" ? 2 : 0; };
        const auto taught = [&](const std::string & text, const std::string & name = "35b") { return chat_taught(text, "..", named, [](const std::string & w) { return w == "olmo" || w == "35b" || w == "/m/a.gguf"; }, name); };
        const auto stays = [&](const std::string & text) { return taught(text) == text; };
        assert(chat_word_unknown("sd olmo", named).empty() && chat_word_unknown("sd nosuch olmo", named) == "nosuch" && chat_word_unknown("wan22hl", named) == "wan22hl");
        assert(taught("draw a fox") == "35b.\nrls.\ndraw a fox" && taught("draw a fox", "") == "draw a fox");
        assert(taught("olmo. draw a fox") == "olmo. \nrls.\ndraw a fox" && taught(".. olmo .. draw a fox") == ".. olmo .. \nrls.\ndraw a fox");
        assert(taught("--temp 0.5. a fox") == "35b.\nrls.\n--temp 0.5. a fox" && taught("well .. ok") == "35b.\nrls.\nwell .. ok");
        assert(stays("sd.fox") && stays("sd --steps 8. a fox") && stays(".. sd .. draw a fox") && stays("pixel. a fox") && stays("rls olmo. a book") && stays("mls") && stays("@olmo hi"));
        assert(taught("olmo(seed=3). draw a fox") == ".. -m olmo --seed 3.. \nrls.\ndraw a fox" || taught("olmo(seed=3). draw a fox").find("rls.") != std::string::npos);
        assert(stays("sd sd. a cyborg") && stays("sd sd\na cyborg")); // a chain: the first one draws
        for (const char * text : { "olmo. draw a fox", ".. olmo .. draw a fox" }) { // read back: the rules reach that model
            json b = chat({ {"user", taught(text)} });
            const auto c = chat_commands_of(b, {}, "..", named, [] { return std::string("RULES"); });
            assert(c.state.model.at("-m") == "olmo" && b["messages"][0]["content"] == "RULES\n\ndraw a fox");
        }
        json b = chat({ {"user", taught("draw a fox")} });
        const auto c = chat_commands_of(b, {}, "..", named, [] { return std::string("RULES"); });
        assert(c.state.model.at("-m") == "35b" && b["messages"][0]["content"] == "RULES\n\ndraw a fox");
    }
    {   // what a name alone made stays in the chat: the next one goes on with it. The server's own answers do not
        const auto made = [](const char * file) { return media_answer(std::string("http://127.0.0.1:1") + MEDIA_PAGE, file); };
        const auto names = [](const std::string & w) { return w == "up2" || w == "up2." || w == "rmb" || w == "rmb." ? 1 : 0; };
        json b = chat({ {"user", "a fox"}, {"assistant", made("picture-1.png")}, {"user", "rmb."}, {"assistant", made("picture-2.png")}, {"user", "up2."}, {"assistant", made("picture-3.png")}, {"user", "up2."} });
        const auto c = chat_commands_of(b, {}, "..", names);
        assert(c.only && b["messages"].size() == 6 && b["messages"][3]["content"] == made("picture-2.png") && b["messages"][5]["content"] == made("picture-3.png"));
        b = chat({ {"user", "a fox"}, {"assistant", made("picture-1.png")}, {"user", "up2."}, {"assistant", (std::string(CHAT_OWN) + "up2 answers now").c_str()}, {"user", "a cat"} });
        chat_commands_of(b, {}, "..", names);
        assert(b["messages"].size() == 3);
    }
    {   // several names: one after the other, the first one gets the text
        const auto named = [](const std::string & w) { return w == "kr2." || w == "up2." || w == "t3d." ? 1 : w == "pixel." ? 2 : 0; };
        const auto chain = [&](std::string text) {
            std::string all;
            for (const auto & e : chat_chain_of(text, named)) { all += (all.empty() ? "" : "+") + e.name + (e.text.empty() ? "" : "(" + e.text + ")"); for (const auto & [k, v] : e.values) { all += " " + k + "=" + v; } }
            return all + "|" + text;
        };
        assert(chain("kr2 up2 t3d(\"walk, then sit. Slowly (twice)\"). a cyborg") == "kr2+up2+t3d(walk, then sit. Slowly (twice))|a cyborg" && chain("kr2 t3d(walk)") == "kr2+t3d(walk)|" && chain("kr2 t3d('a b') up2\nx") == "kr2+t3d(a b)+up2|x");
        assert(chain("kr2(\"a fox\")") == "kr2|a fox" && chain("kr2(\"a fox\") up2. in snow") == "kr2+up2|a fox in snow" && chain("kr2 t3d()") == "kr2+t3d|");
        assert(chat_word_unknown("kr2 t3d(\"walk fast\")", named).empty() && chat_word_unknown("kr2 foo(\"walk fast\")", named) == "foo" && chat_word_unknown("kr2 foo", named) == "foo");
        assert(chain("kr2 up2(t3d, 1walk 3stop 1turnheadleft45deg)") == "kr2+t3d(1walk 3stop 1turnheadleft45deg)|" && chain("kr2 up2('don't walk, run', seed=3)") == "kr2+up2(don't walk, run) seed=3|" && chain("kr2 up2(T3D)") == "kr2+t3d|");
        assert(chain("kr2(up2, w=512,h=256). a fox") == "up2 width=512 height=256|a fox" && chain("up2(w=512, h=512, a fox, in snow)") == "up2 width=512 height=512|a fox, in snow" && chain("kr2('up2')") == "kr2|up2" && chain("kr2(a fox, up2)") == "kr2|a fox, up2");
        assert(chain("kr2 up2(seed=3, steps=\"8\", walk, then sit)") == "kr2+up2(walk, then sit) seed=3 steps=8|" && chain("kr2 up2(nobody, x)") == "kr2+up2(nobody, x)|");
        { std::string t = "kr2 up2(seed=3, 'walk')"; const auto c = chat_chain_of(t, named); assert(c[0].message() == "kr2." && c[1].message() == std::string(common_chat_separator_fork()) + "-m up2 --seed 3" + common_chat_separator_fork() + " walk"); }
        for (const char * none : { "kr2 t3d(\"walk", "kr2 (walk)", "kr2 t3d(walk)x", "foo(\"x\")", "kr2 t3d(\"a\nb\")" }) { assert(chain(none) == std::string("|") + none); }
        assert(chain("kr2 up2 t3d. a cyborg. Blue.") == "kr2+up2+t3d|a cyborg. Blue." && chain(".Kr2  up2\na cyborg") == "kr2+up2|a cyborg" && chain("up2 t3d") == "up2+t3d|");
        for (const char * none : { "kr2. a cyborg", "kr2 a cyborg. up2", "kr2 pixel. a cyborg", "kr2 --seed 3 up2. x", "kr2 up2.x", "", "kr2,up2. x" }) { assert(chain(none) == std::string("|") + none); }
    }
    {   // -m with a short name: a message, or a model for a chat and a server; files stay files
        size_t at = 0;
        const auto word = [&](std::vector<std::string> a) { a.insert(a.begin(), "sparky"); return cli_model_word(a, at); };
        assert(word({ "-m", "q4" }) == "q4" && word({ "--port", "8080", "-m", "q4" }) == "q4" && at == 3 && word({ "-m", "q4.gguf" }).empty() && word({ "-m", "/m/q4" }).empty());
        assert(word({ "-p", "-m", "x" }).empty() && word({ "-m" }).empty() && word({ "-m", "kr2 up2" }) == "kr2 up2" && word({ "-m", "a,b" }).empty() && word({ "-m", "kr2 ani(aam, walk, then sit.)" }) == "kr2 ani(aam, walk, then sit.)");
        typedef std::vector<std::string> list;
        assert(cli_word_message({ "sparky", "-m", "fl2", "-p", "a fox", "-o", "f.png" }, 1) == (list { "sparky", "-o", "f.png", "-p", "fl2. a fox" }));
        assert(chat_words("-img a.png") == (list { "--image", "a.png" }) && cli_word_message({ "sparky", "-m", "hat", "-img", "f.png" }, 1) == (list { "sparky", "--image", "f.png", "-p", "hat" }) && cli_word_message({ "sparky", "-m", "q4" }, 1).empty());
    }
    {   // several jobs in one line
        typedef std::vector<std::string> list;
        std::string why;
        const auto of = [&](list a) { a.insert(a.begin(), "sparky"); why.clear(); return cli_messages_of(a, why); };
        auto m = of({ "--models-dir", "/m", "-m", "fl2", "-p", "cat", "-p", "dog", "-m", "kr2", "-img", "cat,dog", "-p", "cat chases dog" });
        assert(m.size() == 3 && m[0].text == "fl2. cat" && m[1].text == "fl2. dog" && m[1].media.empty() && m[2].text == "kr2. cat chases dog" && m[2].media == (list { "cat,dog" }) && m[2].server == (list { "--models-dir", "/m" }));
        m = of({ "-m", "fl2", "-p", "a", "-o", "x", "-img", "x", "-p", "b", "-img", "y", "-m", "up2", "-m", "rmb", "-o", "z" }); // the picture behind the last prompt of a model is its own
        assert(m.size() == 4 && m[0].out == "x" && m[0].media.empty() && m[1].media == (list { "x", "y" }) && m[2].goes_on && m[2].text == "up2" && m[3].goes_on && m[3].out == "z");
        m = of({ "-m", "up2", "-img", "a", "-m", "vid", "-img", "b", "-p", "runs" });
        assert(m.size() == 2 && m[0].text == "up2" && m[0].media == (list { "a" }) && !m[0].goes_on && m[1].text == "vid. runs" && m[1].media == (list { "b" }));
        { // a line for the terminal in the chat: a message for each job
            auto c = cli_cells("sp -m fl2 -p cat,dog -img cat,dog -p \"the cat chases the dog\"   # a remark, with -m\n", why);
            assert(c.size() == 3 && c[0].text == "fl2. cat" && c[1].text == "fl2. dog" && c[1].media.empty() && c[2].text == "fl2. the cat chases the dog" && c[2].media == (list { "cat,dog" }) && c[0].command == c[2].command);
            c = cli_cells("-m fl2 cat,dog -opn -opn1", why);
            assert(c.size() == 2 && c[1].text == "fl2. dog");
            c = cli_cells("$ ./sparky -m kr2 -p \"a castle\" \\\n  -o castle -m fl2 -img castle -p \"a # of it\"\n\nN:\\dev\\latest\\sp.exe -m up2 -img castle\nsp -m \"fl2 up2 t3d\" -p \"red toy robot\"", why);
            assert(c.size() == 4 && c[0].out == "castle" && c[1].text == "fl2. a # of it" && c[2].text == "up2" && !c[2].goes_on && c[3].text == "fl2 up2 t3d. red toy robot" && c[3].command > c[2].command && c[2].command > c[1].command);
            c = cli_cells("sp -m \"vid(seconds=3)\" -img robot.png -p \"it kicks\" -m \"ani(kick)\" -img robot.glb", why);
            assert(c.size() == 2 && c[1].goes_on && c[1].text == "ani(kick)" && c[1].media == (list { "robot.glb" }) && why.empty());
            for (const char * words : { "a fox", "sp is what?", "fl2. a fox", "what does sp -m fl2 do?", "sp -m fl2 -p \"a fox", "", "sp -m fl2 -p a\nand more", "-m fl2 --w 512. a fox", "-m fl2. a fox", "-m a.gguf -p x" }) { assert(cli_cells(words, why).empty() && why.empty()); }
            assert(cli_cells("sp -m model.gguf -p x", why).empty() && !why.empty());
            why.clear();
        }
        const auto bare = [](list a) { a.insert(a.begin(), "sparky"); a = cli_bare_prompts(a); a.erase(a.begin()); return a; };
        assert(bare({ "-m", "fl2", "cat,dog", "-m", "ltx25", "-img", "x", "a b" }) == (list { "-m", "fl2", "-p", "cat,dog", "-m", "ltx25", "-img", "x", "-p", "a b" }));
        for (const list & same : { list { "-m", "q4", "--port", "80" }, list { "-m", "a.gguf", "x" }, list { "-m", "q4", "-p", "x" }, list { "--models-dir", "/m" }, list { "-m" } }) { assert(bare(same) == same); }
        m = of(bare({ "-m", "kr2", "a castle", "-m", "fl2", "cat,dog", "-m", "ltx25", "it runs" }));
        assert(m.size() == 4 && m[0].command == 1 && m[1].command == 2 && m[2].command == 2 && m[3].command == 3 && m[3].text == "ltx25. it runs");
        m = of({ "-m", "fl2", "-img", "x", "-p", "happy cat,dog", "-o", "last" });
        assert(m.size() == 2 && m[0].text == "fl2. happy cat" && m[1].text == "fl2. dog" && m[0].media == (list { "x" }) && m[1].media == (list { "x" }) && m[0].out.empty() && m[1].out == "last");
        for (const char * one : { "a man kicks, full body", "{\"a\":1,\"b\":2}", "1,2", "cat,", "a\nb,c", "say x.y,z" }) { assert(cli_prompts_of(one) == list { one }); }
        assert(of({ "-m", "a.gguf", "-p", "cat,dog" }).empty() && why.empty() && of({ "-p", "fl2. cat,dog" }).empty() && why.empty());
        m = of({ "-m", "fl2(a fox)", "-m", "ani(walk)" });
        assert(m.size() == 2 && !m[0].goes_on && m[1].goes_on && m[1].text == "ani(walk)");
        m = of({ "-m", "ltx25", "-img", "a", "-p", "it kicks", "-m", "ani(kick)", "-img", "b", "-m", "up2", "-img", "c", "-p", "x" }); // the clip is from before, the object is its own
        assert(m.size() == 3 && !m[0].goes_on && m[1].goes_on && m[1].text == "ani(kick)" && m[1].media == (list { "b" }) && !m[2].goes_on);
        assert(of({ "-m", "fl2", "-p", "cat", "-img", "a" }).empty() && why.empty() && of({ "-m", "a.gguf", "-p", "x" }).empty() && why.empty()); // one job
        assert(of({ "-m", "a.gguf", "-p", "x", "-p", "y" }).empty() && !why.empty() && of({ "-m", "up2", "-m", "fl2", "-p", "y" }).empty() && !why.empty());
        cli_names names;
        std::vector<std::string> disk;
        const auto name = [&](const std::string & file, const std::string & by) { return names.of(file, by, [&](const std::string & start) { return std::find(disk.begin(), disk.end(), start) != disk.end(); }); };
        assert(name("picture-cat-1024x1024-20270102-101149-9f6ad9ab_fl2.png", "fl2") == "fl2_1_cat.png" && name("picture-red-dog-1024x1024-20270102-101150-9f6ad9ac_fl2.png", "fl2") == "fl2_2_red-dog.png");
        assert(name("picture-red-dog-1024x1024-20270102-101150-9f6ad9ac_fl2_x2_up2_nobg.png", "x") == "fl2_2_red-dog_x2_up2_nobg.png" && name("clip-runs-768x512-20270102-100106-f4fccc54_vid.mp4", "vid") == "vid1_runs.mp4");
        disk = { "kr2_1_cat" };
        assert(name("picture-cat-20270102-101149-9f6ad9ab.png", "kr2") == "kr2_1_cat_2.png" && name("sound-20270102-101149-9f6ad9ab.wav", "mus") == "mus1.wav" && name("mine.png", "x") == "mine.png");
        assert(media_named("fl2_2_red-dog", "fl2_2") == 2 && media_named("fl2_2_red-dog", "Red dog") == 2 && media_named("fl2_2_red-dog", "dog") == 1 && media_named("fl2_12_cat", "fl2_1") == 0 && media_named("fl2_1_cat_2", "fl2_2") == 0);
        assert(media_named("fl2_1_hot-dogs", "dog") == 0 && media_named("fox", "fox") == 3);
        const std::vector<std::pair<std::string, std::string>> line_made = { { "", "fl2_1_cat.png" }, { "cat", "fl2_1_cat.png" }, { "", "fl2_2_red-dog.png" }, { "red dog", "fl2_2_red-dog.png" } };
        const std::vector<std::pair<std::string, std::string>> chain_made = { { "", "fl2_1_toy-robot.png" }, { "", "fl2_1_toy-robot_nobg.png" }, { "", "fl2_1_toy-robot_nobg_t3d_rig.glb" } };
        assert(cli_made_of(chain_made, "fl2_1_toy-robot") == "fl2_1_toy-robot.png" && cli_made_of(chain_made, "robot") == "fl2_1_toy-robot_nobg.png" && cli_made_of(chain_made, "robot", "glb") == "fl2_1_toy-robot_nobg_t3d_rig.glb" && cli_made_of(chain_made, "rig") == "fl2_1_toy-robot_nobg_t3d_rig.glb");
        assert(cli_made_of(line_made, "fl2_2") == "fl2_2_red-dog.png" && cli_made_of(line_made, "fl2_1") == "fl2_1_cat.png" && cli_made_of(line_made, "dog") == "fl2_2_red-dog.png");
        assert(cli_made_of({ { "cat", "1.png" }, { "cat", "2.png" } }, "cat") == "2.png" && cli_made_of({}, "cat") == "cat");
    }
    {   // its options and what the terminal shows of the answer
        const auto of = [](std::vector<const char *> args) { args.insert(args.begin(), "sparky"); return cli_message_of((int) args.size(), args.data()); };
        assert(!of({ "-m", "a.gguf", "-p", "x" }).on && !of({ "--server-base", "http://x", "-p", "x" }).on && !of({ "-o", "x" }).on && !of({ "-p" }).on);
        const auto m = of({ "--models-dir", "/m", "-p", "-m", "--image", "a.png", "-o", "b.png", "-st" });
        assert(m.on && m.text == "-m" && m.out == "b.png" && m.media == std::vector<std::string> { "a.png" } && m.server == (std::vector<std::string> { "--models-dir", "/m" }));
        const std::string said = std::string(CHAT_OWN) + "Here [1] it is! \xe2\x9c\x93\n" + media_answer(std::string("http://127.0.0.1:1") + MEDIA_PAGE, "picture-1.png") + "\n\nseed 7, see [this](https://e.org) and [open";
        for (const size_t n : { (size_t) 1, (size_t) 2, (size_t) 7, said.size() }) { // however it is cut
            cli_media_text t;
            std::string got;
            for (size_t i = 0; i < said.size(); i += n) { got += t.take(said.substr(i, n)); }
            got += t.take("", true);
            assert(got == "Here [1] it is! \xe2\x9c\x93\npicture-1.png\n\nseed 7, see [this](https://e.org) and [open" && t.files == std::vector<std::string> { "picture-1.png" });
        }
        assert(cli_file_for({ "a.png", "b.png", "c.wav" }, "x/fox.png") == "b.png" && cli_file_for({ "a.png" }, "fox.mp4").empty() && cli_file_for({ "a.png", "b.png" }, "../fox") == "b.png" && cli_file_for({}, "fox").empty()); // without an ending: what was made last
    }
    {   // what a model or a person writes never makes the search for commands fail: each text of up to 5 of these pieces, where no word, some words or every word is a name
        const std::vector<std::string> pieces = { "sd", "\"", "'", ". ", ".", " ", "\n\n", "Hi", "--seed", "-n 7", "mls", "https://e.org/a.gguf", ",", "\\" };
        const std::vector<std::function<int(const std::string &)>> names = { nullptr, [](const std::string & w) { return w == "sd" || w == "sd."; }, [](const std::string & w) { return !w.empty() && w.back() == '.'; } };
        size_t n = 1;
        for (int k = 0; k < 5; k++) { n *= pieces.size(); }
        for (size_t i = 0; i < n; i++) {
            std::string text;
            for (size_t k = 0, v = i; k < 5; k++, v /= pieces.size()) { text += pieces[v % pieces.size()]; }
            for (const auto & named : names) {
                try {
                    if (named) { chat_without_commands(text, chat_commands_in(text, named)); }
                    std::string rest = text, command;
                    for (bool prompt = false; chat_command_of(rest, command, "..", named, &prompt);) { chat_words(command); }
                } catch (const std::exception & e) { printf("'%s' fails: %s\n", text.c_str(), e.what()); return 1; }
            }
        }
        std::string text = "\"Hello\" said Tom. He left.", command;
        assert(chat_line_command(text, command, names[2]) == 0 && text == "\"Hello\" said Tom. He left.");
    }
    { // .read
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / ("test-read-fork-" + std::to_string(std::time(nullptr)));
        fs::create_directories(dir / "in" / "deep");
        const auto put = [](const fs::path & to, const std::string & data) { std::ofstream(to, std::ios::binary) << data; };
        put(dir / "A Victor 1.TXT", "first book");
        put(dir / "victor.lst", std::string("\xFF\xFEs\0e\0c\0o\0n\0d\0", 14));
        put(dir / "other.txt", "other");
        put(dir / "victor.bin", "x");
        put(dir / "in" / "deep" / "my victor.txt", "caf\xE9");
        put(dir / "none.dat", std::string("a\0b", 3));
        const std::string at = dir.u8string();
        const auto names = [&](const std::string & line) {
            read_asked asked;
            std::string before, rest, res;
            assert(read_command(line, asked, before, rest));
            for (const auto & f : read_found(asked)) { res += f.filename().u8string() + ","; }
            return res;
        };
        assert(names(".read " + at + " *victor*.txt|lst") == "A Victor 1.TXT,victor.lst,");
        assert(names(".read -r " + at + " *victor*.txt|lst") == "A Victor 1.TXT,my victor.txt,victor.lst,");
        assert(names(".READ " + at + "/*.txt") == "A Victor 1.TXT,other.txt,");
        assert(names(".read " + at + "/i*/d??p/*.txt") == "my victor.txt,");
        assert(names(".read \"" + at + "/A Victor 1.TXT\". Who is it?") == "A Victor 1.TXT,");
        assert(names(".read " + at + "/nothing*") == "");

        read_asked asked;
        std::string before, rest;
        assert(read_command(".read -r n:\\books *victor*.txt|lst. Who is Victor?", asked, before, rest) && asked.deep && asked.path == "n:\\books" && asked.patterns == (std::vector<std::string> { "*victor*.txt", "*victor*.lst" }) && rest == "Who is Victor?");
        assert(read_command("q36.\n.read ../a.txt\nAnd now?", asked, before, rest) && before == "q36.\n" && asked.path == "../a.txt" && rest == "And now?");
        assert(!read_command("read me a book. Please.", asked, before, rest) && !read_command("See:\nthis\n.read x", asked, before, rest) && !read_command(".readme", asked, before, rest));

        const auto any = [](const std::string &) { return true; };
        const auto user = [](const std::string & text) { return json { {"role", "user"}, {"content", text} }; };
        json body = { {"messages", json::array({ user(".read " + at + "/*.lst. What is it?") })} };
        assert(read_into(body, any) == "");
        std::string text = body["messages"][0]["content"];
        assert(text.find("second") != std::string::npos && text.find("What is it?") != std::string::npos && text.find(".read") == std::string::npos);

        // only read: the server answers, and the next message still knows the text
        body = { {"messages", json::array({ user(".read -r " + at + " my*") })} };
        const std::string told = read_into(body, any);
        assert(told.rfind("Read 1 file,", 0) == 0);
        body = { {"messages", json::array({ user(".read -r " + at + " my*"), { {"role", "assistant"}, {"content", CHAT_OWN + told} }, user("And?") })} };
        assert(read_into(body, any) == "");
        chat_commands_of(body, {}, "..");
        assert(body["messages"].size() == 3);
        text = body["messages"][0]["content"];
        assert(text.find("caf\xC3\xA9") != std::string::npos);

        // not allowed, no text, not there: told at the last message, no stop for a later one
        for (const auto & [path, ok] : { std::pair<std::string, bool> { "/other.txt", false }, { "/none.dat", true }, { "/gone.txt", true } }) {
            body = { {"messages", json::array({ user(".read " + at + path) })} };
            bool refused = false;
            try { read_into(body, [&, ok = ok](const std::string &) { return ok; }); } catch (const std::exception &) { refused = true; }
            assert(refused);
        }
        body = { {"messages", json::array({ user(".read " + at + "/gone.txt. What?"), user("And?") })} };
        assert(read_into(body, any) == "");
        fs::remove_all(dir);
    }
    printf("ok\n");
}
