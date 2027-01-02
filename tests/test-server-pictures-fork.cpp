// What the server reads from a chat request for a picture, and the PNG it writes. No GPU, no model.

#include "server-picture-request-fork.h"

#undef NDEBUG
#include <set>
#include <cassert>
#include <fstream>
#include <iterator>

static bool refused(const std::string & body) {
    try {
        const json j = json::parse(body);
        picture_prompt_of(j);
        picture_options_of(j, {});
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

int main() {
    assert(picture_side(1080, 32) == 1088 && picture_side(1920, 32) == 1920 && picture_side(500, 64) == 512 && picture_side(3, 32) == 32); // a size that a chat asks for

    // the newest message of the user counts: a chat program sends the whole chat again
    const json chat = json::parse(R"({"messages":[{"role":"system","content":"s"},{"role":"user","content":"a dog"},{"role":"assistant","content":"picture-1.png"},
        {"role":"user","content":[{"type":"text","text":"a red "},{"type":"text","text":"fox"}]}],"size":"640x368","steps":4,"seed":7,"negative_prompt":""})");
    assert(picture_prompt_of(chat) == "a red fox");
    const auto o = picture_options_of(chat, {});
    {   // the same words make the same picture: seed 0 when none is given, -1 draws one, and a mesh is no picture to start from
        const json both = json::parse(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/any;base64,r"}},{"type":"image_url","image_url":{"url":"data:image/any;base64,s"}},{"type":"text","text":"a kick"}]}]})");
        assert((picture_inputs_of(both, true) == std::vector<std::string> { "data:image/any;base64,r", "data:image/any;base64,s" }));
        const std::string at = (std::filesystem::temp_directory_path() / "sparky-ending").u8string();
        std::ofstream(at + ".jpg") << "x";
        assert(media_on_disk(at) == at + ".jpg" && media_on_disk(at + ".jpg") == at + ".jpg" && media_on_disk(at + "-none") == at + "-none");
        std::filesystem::remove(at + ".jpg");
        const auto folder = std::filesystem::temp_directory_path() / "sparky-names";
        std::filesystem::create_directories(folder);
        for (const char * f : { "fl2_1_cat.png", "fl2_2_dog.png", "fl2_2_dog.mp4", "fl2_2_dog.txt" }) { std::ofstream(folder / f) << "x"; }
        const auto found = [&](const char * said) { return std::filesystem::u8path(media_on_disk((folder / said).u8string())).filename().u8string(); };
        assert(found("fl2_2") == "fl2_2_dog.png" && found("cat") == "fl2_1_cat.png" && found("dog.mp4") == "fl2_2_dog.mp4" && found("bird") == "bird");
        std::ofstream(folder / "fl2_2_dog.glb") << "x";
        const auto kind = [&](const char * said, const char * reads) { return std::filesystem::u8path(media_on_disk((folder / said).u8string(), reads)).filename().u8string(); };
        assert(kind("dog", "glb") == "fl2_2_dog.glb" && kind("fl2_2", "mp4 glb") == "fl2_2_dog.mp4" && kind("cat", "glb") == "cat" && kind("fl2_2_dog", "") == "fl2_2_dog.png" && kind("dog.mp4", "glb") == "fl2_2_dog.mp4");
        std::filesystem::remove_all(folder);
        const json none = json::parse(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:model/gltf-binary;base64,Z2xURg=="}},{"type":"text","text":"a kick"}]}]})");
        assert(picture_options_of(none, {}).seed == 0 && picture_inputs_of(none, true).empty());
    }
    assert(o.width == 640 && o.height == 368 && o.n_steps == 4 && o.seed == 7);
    assert(o.negative_given && o.negative_prompt.empty()); // an empty one is not the model's own

    { // a square start picture makes a square clip of as many pixels as the usual wide one, a tall one a tall clip
        const auto side = [](double w, double h, bool tall) { return picture_side((tall ? h : w) * picture_scale(w, h, 768, 512), 32); };
        assert(side(1024, 1024, false) == side(1024, 1024, true) && std::abs(side(1024, 1024, false) - 627) <= 32 && side(1536, 1024, false) == 768 && side(1536, 1024, true) == 512 && side(512, 1024, true) > side(512, 1024, false));
    }
    { // a quiet voice and a loud one come out alike, a pause counts for nothing, nothing goes past the end
        const auto voice = [](double high, bool click) {
            std::string w("RIFF....WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\xff\xff\xff\xff", 44);
            for (int i = 0; i < 16000; i++) { const int v = i < 8000 ? (int) std::lround(32000 * (click && i == 99 ? 1 : high * std::sin(i * 0.3))) : 0; w += (char) (v & 255); w += (char) (v >> 8 & 255); }
            return w;
        };
        const auto loud = [](const std::string & w, double & most) {
            double sum = 0; most = 0;
            for (int i = 0; i < 8000; i++) { const double v = (int16_t) ((uint8_t) w[44 + 2 * i] | (uint8_t) w[45 + 2 * i] << 8) / 32768.0; sum += v * v; most = std::max(most, std::fabs(v)); }
            return 10 * std::log10(sum / 8000);
        };
        double most = 0;
        for (const double high : { 0.02, 0.2, 0.9 }) { auto w = voice(high, false); wav_even(w); assert(std::fabs(loud(w, most) + 18) < 0.3 && most < 0.98); }
        auto w = voice(0.02, true); wav_even(w); loud(w, most); assert(most < 0.98);
        for (std::string same : { voice(0, false), std::string("RIFF"), std::string("{}"), std::string() }) { auto x = same; wav_even(x); assert(x == same); }
    }
    { // a sound may be shorter than a second
        char self[] = "x", flag[] = "--seconds", value[] = "1.5", * argv[] = { self, flag, value, nullptr };
        int argc = 3;
        const json half = picture_flags_of(argc, argv);
        assert(argc == 1 && picture_options_of(half, {}).seconds == 1.5f && sound_samples(88200, 44100, 1.5f) == 66150 && sound_samples(88200, 44100, 0) == 88200 && sound_samples(100, 44100, 1.5f) == 100);
        assert(refused(R"({"prompt":"a","seconds":0})") && refused(R"({"prompt":"a","seconds":601})"));
    }

    // links to what was made here
    assert(!strcmp(media_kind("picture-20261229-101500-0a1b2c3d.png"), "image") && !strcmp(media_kind("clip-20261229-101500-0a1b2c3d.mp4"), "video") && !strcmp(media_kind("sound-1-a.wav"), "audio"));
    for (const char * bad : { "", "picture-.png", "../picture-1.png", "picture-../../etc/x.png", "picture-1/2.png", "picture-1.mp4", "key.png", "picture-1.png.txt", "picture-1\\2.png", "object-1.png", "picture-1.glb" }) { assert(!media_kind(bad)); }
    { // a text model that writes a game is told the files of the chat, once each, and nothing for another question
        const std::string song = "sound-calm-song-20261231-145300-0a1b2c3d.wav";
        json chat = { {"messages", json::array({ { {"role", "assistant"}, {"content", "[" + song + "](/media?file=" + song + ") clip-1-a.gif key.png"} }, { {"role", "user"}, {"content", "Write a game with " + song} } })} };
        const std::string told = media_page_rules(chat);
        assert(told.find("\n" + song + "\n") != std::string::npos && told.find("\n" + song + "\n", told.find(song) + 9) == std::string::npos);
        assert(told.find("clip-1-a") == std::string::npos && told.find("key.png") == std::string::npos);
        chat["messages"].push_back({ {"role", "user"}, {"content", "What is the capital of France?"} });
        assert(media_page_rules(chat).empty());
        // an object comes with what it can do; a library is named only when there is a file for it
        const std::string robot = "object-robot-20261231-145300-0a1b2c3d.glb", room = "picture-room-20261231-145300-0a1b2c3d_gs.spz";
        assert(media_kind(robot) && media_kind(room) && told.find("SkeletonUtils") == std::string::npos && told.find("SplatMesh") == std::string::npos);
        chat["messages"].push_back({ {"role", "user"}, {"content", "Write a game with " + robot + " in " + room} });
        const std::string more = media_page_rules(chat, [&](const std::string & file) { return file == robot ? std::string("motions: 'kick'") : ""; });
        assert(more.find("\n" + robot + ": motions: 'kick'\n") != std::string::npos && more.find("\n" + room + "\n") != std::string::npos && more.find("SkeletonUtils") != std::string::npos && more.find("SplatMesh") != std::string::npos);
    }
    { // what is dropped on the page is known by how it begins, not by its name
        const auto box = [](const char * brand) { return std::string("\0\0\0\x20", 4) + "ftyp" + brand + std::string(8, '\0'); };
        assert(given_kind("\x89PNG\r\n") == "image" && given_kind("\xff\xd8\xff\xe0") == "image" && given_kind("RIFF1234WEBPVP8 ") == "image" && given_kind("RIFF1234WAVEfmt ") == "audio");
        assert(given_kind(box("isom")) == "video" && given_kind(box("M4A ")) == "audio" && given_kind(box("isom"), "audio/mp4") == "audio" && given_kind(box("avif")) == "image");
        assert(given_kind("ID3\x04") == "audio" && given_kind("\xff\xfb\x90") == "audio" && given_kind("\x1a\x45\xdf\xa3") == "video");
        assert(given_kind("A fox.\n") == "text" && given_kind("") == "" && given_kind("<!doctype html><html>") == "" && given_kind(std::string("MZ\0\x01", 4)) == "" && given_kind("\xfe\x01\x02") == "");
        for (const char * good : { "https://clips.example/watch?v=dQw4w9WgXcQ&t=3s", "http://m.clips.example/short/abc_-1" }) { assert(given_page(good)); }
        for (const char * bad : { "--exec=https://clips.example/1", "https://clips.example/1 --exec rm", "https://clips.example/1;ls", "file:///clips.example/1", "https://clips.example@evil.org/1", "https://clips.example" }) { assert(!given_page(bad)); }
        const std::string sound = "sound-given-my-voice-20270101-160000-0a1b2c3d.wav", clip = "clip-given-20270101-160000-0a1b2c3d.mp4";
        assert(media_given(sound) && media_given(clip) && !media_given("sound-1-a.wav") && !media_given("sound-given-x.txt"));
        const json told = { {"messages", json::array({ { {"role", "user"}, {"content", json::array({ { {"type", "text"}, {"text", "Say it."} }, { {"type", "text"}, {"text", sound + "\n"}, {"of_chat", true} } })} } })} };
        assert(given_voice(told) == sound && picture_prompt_of(told) == "Say it.");
        json ears = told, eyes = told;
        media_feed(ears, { "text", "audio" }, [](const std::string &, bool) { return std::string("DATA"); });
        assert(!voice_of(ears).empty()); // it came with the message, as if it had been sent as data
        eyes["messages"][0]["content"][1]["text"] = clip;
        std::string asked;
        media_feed(eyes, { "text", "image" }, [](const std::string &, bool) { return std::string(); }, [&](const std::string &, bool, const std::string & spec) { asked = spec; return std::vector<clip_frame>{ { 1, "F" } }; });
        assert(asked == "64"); // a clip from elsewhere may be long
    }
    // words of the prompt in a name, but only in front of the time and the random end: a file that the user put there is not given away
    assert(media_words("A red fox, sitting in THE snow!", "512x512") == "red-fox-sitting-in-snow-512x512" && media_words("", "8x8") == "8x8" && media_words("\xc5\xa1", "") == "");
    assert(media_words("seamless grass texture, top view, video game ground") == "seamless-grass-texture-top-view-video");
    assert(!strcmp(media_kind("picture-red-fox-512x512-20261231-145300-0a1b2c3d.png"), "image") && !strcmp(media_kind("clip-tv-show-20261231-145300-0a1b2c3d-2.mp4"), "video"));
    for (const char * bad : { "picture-my-holiday.png", "picture-red-fox-512x512.png", "picture-red/fox-20261231-145300-0a1b2c3d.png", "picture-..-20261231-145300-0a1b2c3d.png" }) { assert(!media_kind(bad)); }
    assert(!strcmp(media_kind("object-1-a.glb"), "object") && !strcmp(media_kind("object-1-a.ply"), "object") && !strcmp(media_kind("object-1-a.spz"), "object"));
    // made of a file that came from outside: no words in the name, yet what was done to it
    for (const auto & [name, kind] : std::vector<std::pair<std::string, std::string>>{ { "picture-20270102-003350-4a17ee8e_nobg.png", "image" }, { "picture-20270102-003404-b0bf6546_x2_up2.png", "image" }, { "clip-20270102-003404-b0bf6546_x2_up2.mp4", "video" }, { "object-20270102-003404-b0bf6546_t3d.glb", "object" } }) {
        assert(media_kind(name) && media_kind(name) == kind && !media_answer("/media/", name).empty());
    }
    {   // each step of a chain keeps the name of the file it began with and adds what it did; the same step again counts up
        std::set<std::string> files;
        const auto there = [&](const std::string & n) { return files.count(n) > 0; };
        const auto step = [&](const std::string & from, const char * done, const char * end) { const auto n = media_made_of(from, done, end, there); files.insert(n); return n; };
        const std::string made = "picture-cyborg-1024x1024-20270102-001500-0a1b2c3d_kr2", a = step(made + ".png", "_x2_up2", ".png"), b = step(a, "_nobg", ".png"), c = step(b, "_t3d", ".glb"), d = step(c, "_rig", ".glb");
        assert(a == made + "_x2_up2.png" && b == made + "_x2_up2_nobg.png" && c == made + "_x2_up2_nobg_t3d.glb" && d == made + "_x2_up2_nobg_t3d_rig.glb");
        assert(!strcmp(media_kind(b), "image") && !strcmp(media_kind(d), "object") && step(a, "_nobg", ".png") == made + "_x2_up2_nobg-2.png" && media_kind(made + "_x2_up2_nobg-2_t3d.glb"));
        assert(step("holiday.png", "_nobg", ".png").empty() && media_by({ {"by", "t3d"} }) == "_t3d" && media_by({ {"by", "../x"} }).empty() && media_by(json::object()).empty());
        const json chat = { {"messages", json::array({ { {"role", "assistant"}, {"content", b + " " + c} } })} };
        assert(media_last(chat, "object").first == c && media_to_enlarge(chat).first == b);
        // the command line calls every file an image: a mesh is known by what it holds, and kept as .glb
        const std::string mesh = "data:image/unknown;base64,Z2xURgIAAAA=";
        assert(media_is_mesh(mesh) && media_is_mesh("data:model/gltf-binary;base64,Z2xURgIAAAA=") && !media_is_mesh("data:image/png;base64,iVBORw0KGgo=") && !media_is_mesh("picture-1-a_t3d.glb"));
        assert(media_in_part({ {"type", "image_url"}, {"image_url", { {"url", mesh} }} }).first == "object");
    }
    assert((media_names("object-1-a.glb and picture-1-a.png") == std::vector<std::string>{ "picture-1-a.png" })); // no model reads an object
    {
        const std::string url = "http://h:1/media?file=", fox = media_answer(url, "picture-1-a.png"), clip = media_answer(url, "clip-1-a.mp4", true), sound = media_answer(url, "sound-1-a.wav");
        assert(fox == "![picture](http://h:1/media?file=picture-1-a.png)\n\n[picture-1-a.png](http://h:1/media?file=picture-1-a.png)");
        assert(media_unlink("see " + fox + " and " + clip + ", " + sound + ".") == "see picture-1-a.png and clip-1-a.mp4, sound-1-a.wav.");
        const json chat = { {"messages", json::array({ { {"role", "user"}, {"content", "a fox"} }, { {"role", "assistant"}, {"content", fox} }, { {"role", "user"}, {"content", "describe picture-1-a.png"} },
            { {"role", "assistant"}, {"content", clip + "\n" + sound} }, { {"role", "user"}, {"content", "x"} } })} };
        int reads = 0;
        const auto read = [&](const std::string & name, bool here) { reads++; return here || name == "/a/b.wav" ? "DATA" : ""; };
        json all = chat, eyes = chat, blind = chat, gone = chat;
        media_feed(all, { "text", "image", "audio", "video" }, read);
        const json & second = all["messages"][2]["content"], & third = all["messages"][4]["content"];
        assert(reads == 3 && all["messages"][1]["content"] == "picture-1-a.png"); // once each, though named twice
        assert(second[0]["text"] == "picture-1-a.png:\n" && second[1]["image_url"]["url"] == "data:image/any;base64,REFUQQ==" && second.back()["text"] == "describe picture-1-a.png");
        assert(third[1]["type"] == "input_video" && third[4]["type"] == "input_audio" && third.back()["text"] == "x");
        media_feed(eyes, { "text", "image" }, read);
        assert(eyes["messages"][2]["content"][1]["type"] == "image_url" && eyes["messages"][4]["content"][0]["text"] == "clip-1-a.mp4 (video, this model cannot read it)\n");
        media_feed(blind, { "text" }, read);
        for (const auto & m : blind["messages"]) { if (m["content"].is_array()) { for (const auto & part : m["content"]) { assert(part["type"] == "text"); } } }
        media_feed(gone, { "image" }, [](const std::string &, bool) { return std::string(); });
        assert(gone["messages"][2]["content"][0]["text"] == "picture-1-a.png (the file is gone)\n");
        // a picture that came with an earlier message: a model without eyes is told of it, one with eyes gets it, and in the last message it stays
        const json seen = json::array({ { {"type", "text"}, {"text", "what is it"} }, { {"type", "image_url"}, {"image_url", { {"url", "data:image/png;base64,QQ=="} }} } });
        const json was = { {"messages", json::array({ { {"role", "user"}, {"content", seen} }, { {"role", "assistant"}, {"content", "a fox"} }, { {"role", "user"}, {"content", "and now"} } })} }, is = { {"messages", json::array({ was["messages"][0] })} };
        json was_blind = was, was_eyes = was, is_blind = is;
        media_feed(was_blind, { "text" }, read);
        media_feed(was_eyes, { "text", "image" }, read);
        media_feed(is_blind, { "text" }, read);
        assert(was_blind["messages"][0]["content"][0] == seen[0] && was_blind["messages"][0]["content"][1]["text"] == "(image, this model cannot read it)\n");
        assert(was_eyes == was && is_blind == is);
        // a file of --audio: in an earlier message it may be gone, in the last one that is told
        json given = { {"messages", json::array({ { {"role", "user"}, {"content", "listen"}, {"media_fork", json::array({ json::array({ "audio", "/a/b.wav" }) })} } })} }, missing = given, deaf = given;
        media_feed(given, { "audio" }, read);
        assert(given["messages"][0]["content"][0]["text"] == "b.wav:\n" && given["messages"][0]["content"][1]["input_audio"]["data"] == "data:audio/any;base64,REFUQQ==" && !given["messages"][0].contains("media_fork"));
        for (auto * bad : { &missing, &deaf }) {
            bool told = false;
            try { media_feed(*bad, { bad == &deaf ? "image" : "audio" }, [](const std::string &, bool) { return std::string(); }); } catch (const std::exception &) { told = true; }
            assert(told);
        }
        // frames of the last clip instead of it, for this message and again when the chat is sent the next time
        assert(frames_share("1") == std::make_pair(1, 1) && frames_share("25%") == std::make_pair(25, 100) && frames_share("100%").first == 100);
        for (const char * bad : { "", "0", "0%", "101%", "%", "-1", "1.5", "1%%", "all", "9999999" }) { assert(frames_share(bad).second == 0); }
        for (const auto & [spec, total, want] : std::vector<std::tuple<std::string, int, int>> { { "1", 33, 1 }, { "5", 33, 5 }, { "50", 33, 33 }, { "100%", 33, 33 }, { "25%", 33, 9 }, { "1%", 33, 1 } }) {
            int got = 0;
            for (long long f = 0; f < total; f++) { got += frame_taken(spec, f, total); }
            assert(got == want);
        }
        assert(frames_filter("5", 33) == "select='eq(n,0)+gt(floor(n*4/32),floor((n-1)*4/32))'");
        for (const int total : { 2, 3, 33, 121 }) { assert(frame_taken("3", 0, total) && frame_taken("3", total - 1, total) && !frame_taken("1", total - 1, total)); }
        assert(frame_taken("#33", 32, 33) && !frame_taken("#33", 31, 33) && !frame_taken("#34", 32, 33) && frames_filter("#450", 0) == "select='eq(n,449)'");
        // --mask: a name of the chat, a box or a word goes with the last message alone, a mask is no picture of the chat
        for (const auto & [given, sent] : { std::pair { "mask-1-a.png", "data:image/any;base64,TQ==" }, { "10,20,30,40", "10,20,30,40" }, { "12.5%,0,50%,100%", "12.5%,0,50%,100%" }, { "auto", "auto" } }) {
            json b = { {"messages", json::array({ { {"role", "user"}, {"content", "a hat"}, {"media_fork", json::array({ json::array({ "mask", given }) })} } })} };
            media_feed(b, { "text", "image" }, [](const std::string &, bool here) { return std::string(here ? "M" : ""); });
            assert(b["mask"] == sent && b["messages"][0]["content"] == "a hat");
        }
        assert(media_names("mask: mask-1-a.png").empty());
        assert(media_next_name("clip-20261229-1a2b3c4d.mp4", [](const std::string &) { return false; }) == "clip-20261229-1a2b3c4d-2.mp4");
        assert(media_next_name("clip-20261229-1a2b3c4d-2.mp4", [](const std::string & n) { return n == "clip-20261229-1a2b3c4d-2.mp4"; }) == "clip-20261229-1a2b3c4d-3.mp4");
        assert(media_last({ {"messages", json::array({ { {"role", "assistant"}, {"content", "[sound-1-a.wav](/media?file=sound-1-a.wav), clip-2-b.mp4"} } })} }, "audio") == std::make_pair(std::string("sound-1-a.wav"), true));
        assert(media_last_clip({ {"messages", json::array({ { {"role", "assistant"}, {"content", "[clip-1-a.mp4](/media?file=clip-1-a.mp4) and clip-2-b.mp4."} } })} }) == std::make_pair(std::string("clip-2-b.mp4"), true));
        assert(frame_taken("3", 16, 33) && !frame_taken("3", 15, 33) && !frame_taken("3", 17, 33));
        const auto cut = [](const std::string & file, bool, const std::string & spec) { return file == "clip-1-a.mp4" && spec == "2" ? std::vector<clip_frame> { { 1, "A" }, { 33, "B" } } : std::vector<clip_frame>(); };
        json apart = chat;
        apart["messages"][4]["media_fork"] = json::array({ json::array({ "extract", "2" }) });
        const json none = { {"messages", json::array({ { {"role", "user"}, {"content", "x"}, {"media_fork", json::array({ json::array({ "extract", "2" }) })} } })} };
        json sees = apart, hears = apart, empty = none;
        media_feed(sees, { "image", "video" }, read, cut);
        const json & parts = sees["messages"][4]["content"];
        assert(parts[0]["text"] == "sound-1-a.wav (audio, this model cannot read it)\n" && parts[1]["text"] == "clip-1-a.mp4, 2 frames in order, a frame is called frame and its number:" && parts[2]["text"] == "\nframe 1:\n" && parts[3]["type"] == "image_url" && parts[4]["text"] == "\nframe 33:\n" && parts[5]["type"] == "image_url" && parts.back()["text"] == "x");
        for (const auto & part : parts) { assert(part["type"] != "input_video"); }
        // without a word about it: all frames
        json all_frames = chat;
        media_feed(all_frames, { "image", "video" }, read, [](const std::string &, bool here, const std::string & spec) { return here && spec == "100%" ? std::vector<clip_frame>(33, { 1, "A" }) : std::vector<clip_frame>(); });
        int pictures = 0;
        for (const auto & part : all_frames["messages"][4]["content"]) { pictures += part["type"] == "image_url"; assert(part["type"] != "input_video"); }
        assert(pictures == 33);
        for (auto * bad : { &hears, &empty }) {
            bool told = false;
            try { media_feed(*bad, { bad == &hears ? "audio" : "image" }, read, cut); } catch (const std::exception &) { told = true; }
            assert(told);
        }
        json other = { {"messages", json::array({ { {"role", "user"}, {"content", "see http://h/media?file=../x) and [a](http://h/media?file=/etc/passwd) picture-x.png"} } })} };
        const json before = other;
        media_feed(other, { "image" }, read);
        assert(other == before);
    }

    // options at the start are what a request without that field gets
    {
        std::vector<std::string> args = { "server", "-m", "a,b", "--steps", "8", "-W", "512", "--cfg-scale", "1.5", "--negative-prompt", "--blur", "--port", "8080" };
        std::vector<char *> argv;
        for (auto & a : args) { argv.push_back(a.data()); }
        argv.push_back(nullptr);
        int argc = (int) args.size();
        const auto start = picture_options_of(picture_flags_of(argc, argv.data()), {});
        assert(argc == 5 && std::string(argv[1]) == "-m" && std::string(argv[4]) == "8080" && !argv[5]);
        assert(start.n_steps == 8 && start.width == 512 && start.cfg_scale == 1.5f && start.negative_given && start.negative_prompt == "--blur");
        const auto asked = picture_options_of(json::parse(R"({"messages":[],"steps":4})"), start);
        assert(asked.n_steps == 4 && asked.width == 512);
        for (std::vector<std::string> bad : std::vector<std::vector<std::string>> { { "s", "--steps" }, { "s", "--steps", "x" }, { "s", "--steps", "4.5" }, { "s", "--steps", "0" }, { "s", "--cfg-scale", "nan" } }) {
            std::vector<char *> v;
            for (auto & a : bad) { v.push_back(a.data()); }
            v.push_back(nullptr);
            int n = (int) bad.size();
            bool threw = false;
            try { picture_options_of(picture_flags_of(n, v.data()), {}); } catch (const std::exception &) { threw = true; }
            assert(threw);
        }
    }

    const gen_image_options own;
    const auto same = picture_options_of(json::parse(R"({"messages":[]})"), own);
    assert(same.width == own.width && same.n_steps == own.n_steps && same.n_frames == own.n_frames && !same.negative_given);

    const std::string ask = R"({"messages":[{"role":"user","content":"x"}])";
    assert(!refused(ask + "}"));
    for (const char * bad : { R"("width":0)", R"("width":-8)", R"("height":100000)", R"("steps":0)", R"("video_frames":99999)", R"("size":"big")", R"("size":"0x8")", R"("fps":0)" }) {
        assert(refused(ask + "," + bad + "}"));
    }
    assert(refused(R"({"messages":[]})"));
    assert(refused(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})"));

    // the bytes zlib and Pillow read as 2x1, red and half transparent blue
    const unsigned char rgba[] = { 255, 0, 0, 255, 0, 0, 255, 128 };
    const std::string path = "test-server-pictures-fork.png";
    assert(write_png(path, 2, 1, rgba, "a fox\nSeed: 7"));
    assert(media_read(path).find(std::string("iTXtparameters\0\0\0\0\0a fox\nSeed: 7", 32)) != std::string::npos);
    assert(write_png(path, 2, 1, rgba));
    std::string file;
    {
        std::ifstream f(path, std::ios::binary);
        file.assign(std::istreambuf_iterator<char>(f), {});
    }
    std::remove(path.c_str());
    std::string hex;
    for (const char c : file) {
        char b[3];
        std::snprintf(b, sizeof(b), "%02x", (unsigned char) c);
        hex += b;
    }
    if (hex != "89504e470d0a1a0a0000000d4948445200000002000000010806000000f4227f8a00000014494441547801010900f6ff00ff0000ff0000ff800f7a037e4a6e700c0000000049454e44ae426082") {
        std::printf("%s\n", hex.c_str());
        return 1;
    }
    {   // one feed for all models: a picture model gets what the last message gives, one that changes pictures else the last one of the chat, the prompt is the user's own words
        const auto read = [](const std::string & file, bool) { return file; };
        const auto uri = [](const std::string & file) { return "data:image/any;base64," + base64::encode(file); };
        json b = { {"messages", json::array({ { {"role", "user"}, {"content", "a fox"} }, { {"role", "assistant"}, {"content", media_answer("http://h/media?file=", "picture-1-a.png")} }, { {"role", "user"}, {"content", "remove the ball"} } })} };
        json with = b;
        with["messages"][2]["media_fork"] = json::array({ json::array({ "image", "/x/hat.png" }) });
        media_feed(b, { "text", "image" }, read);
        assert(picture_prompt_of(b) == "remove the ball" && picture_inputs_of(b, true) == std::vector<std::string> { uri("picture-1-a.png") } && picture_inputs_of(b, false).empty());
        media_feed(with, { "text", "image" }, read);
        assert(picture_prompt_of(with) == "remove the ball" && picture_inputs_of(with, true) == std::vector<std::string> { uri("/x/hat.png") } && picture_inputs_of(with, false).size() == 1);
    }
    {   // -edit: its words are the prompt, also when the message says nothing else, and it is of its own message alone
        json b = { {"messages", json::array({ { {"role", "user"}, {"content", ""}, {"media_fork", json::array({ json::array({ "edit", "make it white, please" }) })} } })} }, later = b;
        later["messages"].push_back({ {"role", "user"}, {"content", "a cat"} });
        for (json * one : { &b, &later }) { media_feed(*one, { "text", "image" }, [](const std::string & file, bool) { return file; }); }
        json chat = { {"messages", json::array({ { {"role", "user"}, {"content", "a fox"} }, { {"role", "assistant"}, {"content", media_answer("http://h/media?file=", "picture-1-a.png")} }, b["messages"][0] })} };
        chat["messages"][2] = { {"role", "user"}, {"content", ""}, {"media_fork", json::array({ json::array({ "edit", "make it green" }) })} };
        media_feed(chat, { "text", "image" }, [](const std::string & file, bool) { return file; });
        assert(picture_before(chat) == "data:image/any;base64," + base64::encode(std::string("picture-1-a.png")) && picture_prompt_asked(chat) == "make it green");
        chat["messages"][2] = { {"role", "user"}, {"content", "a hat"}, {"media_fork", json::array({ json::array({ "mask", "ball" }) })} };
        chat["messages"][1] = { {"role", "assistant"}, {"content", media_answer("http://h/media?file=", "picture-1-a.png")} };
        chat.erase("edit");
        media_feed(chat, { "text", "image" }, [](const std::string & file, bool) { return file; });
        assert(!picture_before(chat).empty() && chat.at("mask") == "ball" && picture_prompt_of(chat) == "a hat");
        assert(picture_prompt_asked(b) == "make it white, please" && !later.contains("edit") && picture_prompt_asked(later) == "a cat");
    }
    {   // a clip starts from the last picture of the chat and not from a frame of the clip behind it
        const auto said = [](const char * role, const std::string & content) { return json { {"role", role}, {"content", content} }; };
        json b = { {"messages", json::array({ said("user", "a man"), said("assistant", media_answer("http://h/media?file=", "picture-1-a.png")), said("user", "he kicks"),
            said("assistant", media_answer("http://h/media?file=", "clip-2-b.mp4", true)), said("user", "he punches") })} };
        assert(picture_before(b).empty());
        media_feed(b, { "text", "image" }, [](const std::string & file, bool) { return file; }, [](const std::string &, bool, const std::string &) { return std::vector<clip_frame> { { 1, "one" }, { 2, "two" } }; });
        assert(picture_before(b) == "data:image/any;base64," + base64::encode(std::string("picture-1-a.png")) && picture_inputs_of(b, false).empty());
    }
    {   // a model that speaks: a sound made before in the chat is not its input, one the message gives is the voice
        json b = { {"messages", json::array({ { {"role", "user"}, {"content", "one"} }, { {"role", "assistant"}, {"content", media_answer("http://h/media?file=", "sound-1-a.wav")} }, { {"role", "user"}, {"content", "two"} } })} };
        json with = b;
        with["messages"][2]["media_fork"] = json::array({ json::array({ "audio", "/x/anna.wav" }) });
        const auto read = [](const std::string & file, bool) { return file; };
        media_feed(b, { "text", "audio" }, read);
        assert(voice_of(b).empty());
        media_feed(with, { "text", "audio" }, read);
        assert(voice_of(with) == base64::encode(std::string("/x/anna.wav")));
    }
    {   // an upscaler takes the last picture or clip of the chat, whoever brought it; a sound is none
        const auto said = [](const char * role, const json & content) { return json { {"role", role}, {"content", content} }; };
        json b = { {"messages", json::array({ said("user", "a fox") })} };
        assert(media_to_enlarge(b).first.empty());
        b["messages"].push_back(said("assistant", "![x](http://h/media?file=picture-1-a.png)"));
        assert(media_to_enlarge(b) == std::make_pair(std::string("picture-1-a.png"), true));
        b["messages"].push_back(said("assistant", media_answer("http://h/media?file=", "clip-2-b.mp4", true) + "\n" + media_answer("http://h/media?file=", "sound-3-c.wav")));
        assert(media_to_enlarge(b) == std::make_pair(std::string("clip-2-b.mp4"), true));
        b["messages"].push_back(said("user", json::array({ { {"type", "image_url"}, {"image_url", { {"url", "data:image/png;base64,AA"} }} } })));
        assert(media_to_enlarge(b) == std::make_pair(std::string("data:image/png;base64,AA"), false));
        { // a mask is no picture to go on with; it is found by the words in its name
            const std::string fox = "mask-red-fox-20261231-152200-0a1b2c3d.png", hat = "mask-hat-20261231-152201-0a1b2c3e.png";
            json one = { {"messages", json::array({ { {"role", "assistant"}, {"content", "[picture-1-a.png](/media?file=picture-1-a.png)"} }, { {"role", "assistant"}, {"content", "[" + fox + "](/media?file=" + fox + ")"} }, { {"role", "assistant"}, {"content", "[" + hat + "](/media?file=" + hat + ")"} } })} };
            assert(media_to_enlarge(one).first == "picture-1-a.png");
            assert(media_last_mask(one, "") == hat && media_last_mask(one, media_words("the red fox")) == fox && media_last_mask(one, "red").empty() && media_last_mask(one, "cat").empty());
        }
        b["messages"].push_back(said("user", ""));
        b["messages"].back()["media_fork"] = json::array({ json::array({ "video", "/x/clip.mkv" }), json::array({ "extract", "1" }) });
        assert(media_to_enlarge(b) == std::make_pair(std::string("/x/clip.mkv"), false));
        {   // as the command line sends a clip and a .glb: inside the message, a clip as base64 alone
            const auto one = [&](const char * type, const char * name, const char * data) {
                return json{ {"messages", json::array({ { {"role", "user"}, {"content", json::array({ { {"type", type}, {type, { {name, data} }} }, { {"type", "text"}, {"text", "gem."} } })} } })} };
            };
            const json clip = one("input_video", "data", "AAAA"), thing = one("image_url", "url", "data:image/unknown;base64,Z2xURgIA");
            assert(media_last(clip, "video") == std::make_pair(std::string("data:video/any;base64,AAAA"), false) && media_to_enlarge(clip) == media_last(clip, "video"));
            assert(media_last(thing, "object") == std::make_pair(std::string("data:image/unknown;base64,Z2xURgIA"), false) && media_to_enlarge(thing).first.empty() && media_last(clip, "object").first.empty());
        }
    }
    std::printf("ok\n");
    return 0;
}
