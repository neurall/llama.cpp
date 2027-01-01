// the draft a start uses (common/spec-auto-fork.h): which files beside a target are its drafts, and the measured pick
#include "../common/spec-auto-fork.h"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    spec_auto_meta tgt; tgt.arch = "qwen3next"; tgt.n_embd = 2048; tgt.n_vocab = 151936; tgt.bytes = 18ull << 30;

    spec_auto_meta head; head.arch = "qwen4exp"; head.n_embd = 2048; head.n_vocab = 151936; head.bytes = 2ull << 30; head.mtp = true;
    CHECK(spec_auto_compatible(tgt, head));                         // a shared MTP head (Qwen3.8 Flash-Next, 1.9 GB)

    spec_auto_meta big = head; big.bytes = 16ull << 30; big.n_embd = 5120;
    CHECK(!spec_auto_compatible(tgt, big));                         // Qwen3.8-27B with its own MTP layers in the same directory: another model

    spec_auto_meta wide = head; wide.n_embd = 4096;
    CHECK(!spec_auto_compatible(tgt, wide));                        // an MTP head of another width

    // Gemma 4 31B and its assistant: 1024 wide itself, made for a target 5376 wide, 4 of its 4 layers are MTP layers
    spec_auto_meta gem; gem.arch = "gemma4"; gem.n_embd = 5376; gem.n_vocab = 262144; gem.bytes = 18822970304ull;
    spec_auto_meta ast; ast.arch = "gemma4-assistant"; ast.n_embd = 1024; ast.n_embd_out = 5376; ast.n_vocab = 262144; ast.bytes = 514687104ull; ast.mtp = spec_auto_all_mtp(4, 4);
    CHECK(spec_auto_compatible(gem, ast));
    spec_auto_meta ast2 = ast; ast2.n_embd_out = 2560;
    CHECK(!spec_auto_compatible(gem, ast2));                        // the assistant of another Gemma 4 size
    CHECK(!spec_auto_all_mtp(60, 0) && !spec_auto_all_mtp(49, 1) && !spec_auto_all_mtp(0, 0));   // a full model, one with a built-in head, unknown

    spec_auto_meta dsp; dsp.arch = "dflash"; dsp.n_embd = 1024; dsp.n_vocab = 151936; dsp.bytes = 1ull << 30; dsp.dflash = true;
    CHECK(spec_auto_compatible(tgt, dsp));                          // DSpark: its own width is fine

    spec_auto_meta voc = dsp; voc.n_vocab = 129280;
    CHECK(!spec_auto_compatible(tgt, voc));                         // another vocabulary

    spec_auto_meta plain = head; plain.mtp = false;
    CHECK(!spec_auto_compatible(tgt, plain));                       // a small plain model: not a kind the engine drafts with by itself

    // the pick: never measured first, in the order given
    const std::vector<std::string> names = { "mtp-a.gguf", "dspark.gguf", "none" };
    CHECK(spec_auto_pick(names, { {}, {}, {} }) == 0);
    CHECK(spec_auto_pick(names, { { 10.0, 2 }, {}, {} }) == 1);
    CHECK(spec_auto_pick(names, { { 10.0, 2 }, { 12.0, 1 }, {} }) == 2);
    // all measured: the lowest time per token (a draft slower than none loses)
    CHECK(spec_auto_pick(names, { { 10.0, 2 }, { 12.0, 1 }, { 9.0, 3 } }) == 2);
    CHECK(spec_auto_pick(names, { { 8.0, 2 }, { 12.0, 1 }, { 9.0, 3 } }) == 0);
    // a free draft (the target's own MTP layers) before an unmeasured none: the start drafts per request, request 1 measures none
    const std::vector<std::string> nm = { "none", "head.gguf", "mtp" };
    CHECK(spec_auto_pick(nm, { {}, {}, {} }, { false, false, true }) == 2);
    CHECK(spec_auto_pick(nm, { {}, {}, {} }, { false, false, false }) == 0);           // no free draft: none first, as before
    CHECK(spec_auto_pick(nm, { {}, {}, {} }) == 0);
    CHECK(spec_auto_pick(nm, { { 18.0, 1 }, {}, { 15.9, 1 } }, { false, false, true }) == 1);   // none measured: the file draft's turn
    CHECK(spec_auto_pick(nm, { { 18.0, 1 }, { 19.0, 1 }, { 15.9, 1 } }, { false, false, true }) == 2);

    // the start checks the draft itself: a draft at the first start, none never by its record (the start check and the answers unload a loser)
    CHECK(spec_auto_pick(nm, { {}, {}, {} }, { false, false, true }, true) == 1);
    CHECK(spec_auto_pick(nm, { { 9.0, 3 }, { 19.0, 1 }, {} }, { false, false, true }, true) == 2);
    CHECK(spec_auto_pick(nm, { { 9.0, 3 }, { 19.0, 1 }, { 15.9, 1 } }, {}, true) == 2);
    CHECK(spec_auto_pick(nm, { { 9.0, 3 }, { 1e6, 1 }, { 15.9, 1 } }, {}, true) == 2);   // a file that did not load
    CHECK(spec_auto_pick({ "none" }, { {} }, {}, true) == 0);
    {   // a DFlash family draft for another model of the same vocabulary: its input width or its layers do not match
        spec_auto_meta t = tgt; t.n_layer = 48;
        spec_auto_meta d = dsp; d.n_in = 2048; d.last_in = 46;
        CHECK(spec_auto_compatible(t, d));
        d.n_in = 5120;                CHECK(!spec_auto_compatible(t, d));
        d.n_in = 2048; d.last_in = 61; CHECK(!spec_auto_compatible(t, d));
        d.last_in = 48;               CHECK(spec_auto_compatible(t, d));
        CHECK(spec_auto_layers(24, 6, 18, 3) == 48);        // Inkling 2 Mini: its DSpark reads layer 48 of 24 + 2 x 12
        CHECK(spec_auto_layers(48, -1, -1, -1) == 48);      // no loop keys
        CHECK(spec_auto_layers(24, 6, 18, 1) == 24 && spec_auto_layers(24, 6, 30, 3) == 24 && spec_auto_layers(0, 0, 1, 3) == 0);
    }

    // records
    spec_auto_rec r = spec_auto_rec_parse("10.5 3");
    CHECK(r.n == 3 && r.ms_tok > 10.49 && r.ms_tok < 10.51);
    r = spec_auto_rec_add(r, 6.5);
    CHECK(r.n == 4 && r.ms_tok > 9.49 && r.ms_tok < 9.51);
    CHECK(spec_auto_rec_parse(spec_auto_rec_str(r).c_str()).n == 4);
    CHECK(spec_auto_rec_parse(nullptr).n == 0);
    CHECK(spec_auto_rec_add({}, 0.0).n == 0);

    // KV room: the 8 GB laptop 8 GB Qwen3.8 (bug-log 31): q4_0 8960+57000 tokens without the head, f16 4352+..., 1.8 GiB head: refused under a 262144 context
    spec_auto_cap q38; q38.k4 = 65000; q38.f16 = 25000; q38.row_f16 = 65536.0;
    CHECK(!spec_auto_room_ok(q38, 1808ull << 20, 262144));
    // the two-card machine 24 GB: capacity past the model's maximum with and without the draft: allowed
    spec_auto_cap pc1; pc1.k4 = 900000; pc1.f16 = 300000; pc1.row_f16 = 65536.0;
    CHECK(spec_auto_room_ok(pc1, 1808ull << 20, 262144));
    CHECK(spec_auto_room_ok(pc1, 1808ull << 20, 0));                  // judged against the f16 range, not the model maximum
    // Inkling 2 Mini on 8 GB: DSpark takes 37538 of 427776 q4_0 tokens, f16 holds 120000 without it: fits (was out under "no loss up to 1M")
    spec_auto_cap ink; ink.k4 = 427776; ink.f16 = 120000; ink.row_f16 = 65536.0;
    CHECK(spec_auto_room_ok(ink, (uint64_t) (37538.0 * ink.row_f16 * (double) ink.f16 / (double) ink.k4), 1048576));
    spec_auto_cap q38w; q38w.k4 = 130816; q38w.f16 = 36000; q38w.row_f16 = 65536.0;   // the 8 GB laptop Qwen3.8: 10650 left with the head, below the f16 range
    CHECK(!spec_auto_room_ok(q38w, (uint64_t) (120166.0 * q38w.row_f16 * (double) q38w.f16 / (double) q38w.k4), 262144));
    CHECK(spec_auto_room_ok(pc1, 0, 0));                              // the target's own MTP layers: no extra bytes
    CHECK(!spec_auto_room_ok(spec_auto_cap{}, 1, 262144));             // none never measured: no draft yet
    CHECK(spec_auto_room_ok(spec_auto_cap{}, 0, 262144));              // the target's own MTP layers: no measurement needed
    CHECK(spec_auto_cap_parse(spec_auto_cap_str(pc1).c_str()).k4 == 900000);
    CHECK(spec_auto_room_ok(spec_auto_cap_parse("nopool"), 1808ull << 20, 262144));   // no expert pool: the load's fit decides
    CHECK(spec_auto_room_lost(q38, 1808ull << 20) > 50000);

    // a request too long for the KV beside the draft: the draft goes only when that makes it fit
    CHECK(spec_auto_room_after(q38, 1808ull << 20, 100000, 262144));       // 65000 beside the draft, 50000+ more without it
    CHECK(!spec_auto_room_after(q38, 1808ull << 20, 200000, 262144));      // too long either way
    CHECK(!spec_auto_room_after(q38, 1808ull << 20, 300000, 262144));      // over the model's context
    CHECK(spec_auto_room_after(spec_auto_cap{}, 1808ull << 20, 100000, 262144));   // nothing measured: tried

    // drafting per request: winners and losers against the median without the draft, by bracket (context length, in/out ratio)
    {
        spec_req_ring g; int k = 9;
        CHECK(spec_req_bracket(12000, 1000) == spec_req_bracket(13000, 1024));
        CHECK(spec_req_bracket(12000, 1000) != spec_req_bracket(200, 60));
        CHECK(!spec_req_decide(g, 12000, 1000));                        // no pace yet: without the draft first
        bool sample = false;
        CHECK(spec_req_decide(g, 12000, 1000, nullptr, &sample) && sample);       // a long answer measures it in its first tokens and drafts the rest
        CHECK(!spec_req_decide(g, 12000, 100, nullptr, &sample) && !sample);      // too short for that
        {   // slow first tokens and single hiccups do not count
            spec_pace_sample s; bool full = false;
            for (int i = 0; i < s.N; ++i) { CHECK(!full); full = s.add(i < 20 ? 30.0 : i % 16 == 0 ? 80.0 : 9.0 + 0.01 * (i % 3)); }
            CHECK(full); CHECK(s.value() >= 9.0 && s.value() < 9.1);
        }
        spec_req_add(g, false, 12000, 1000, 900, 28.0, &k); CHECK(k == 0);
        CHECK(spec_req_decide(g, 12000, 1000));                         // then the draft
        const spec_req_rec r = spec_req_add(g, true, 12000, 1000, 900, 25.2, &k);
        CHECK(k == 1 && r.median == 28.0);                              // 10% faster than the median without: a winning decision
        for (int i = 0; i < 25; ++i) { CHECK(spec_req_decide(g, 12500, 1000)); spec_req_add(g, true, 12500, 1000, 900, 25.0 + 0.01 * (i % 3)); }
        CHECK(g.win.size() == 10 && g.lose.empty());                    // it keeps running while it wins, no timer
        // short chats, their own bracket: the draft loses there
        CHECK(spec_req_decide(g, 200, 60) == spec_req_decide(g, 12000, 1000));   // never seen: the nearest seen bracket's lists
        spec_req_add(g, false, 200, 60, 60, 30.0);
        spec_req_add(g, true, 200, 60, 60, 40.0, &k); CHECK(k == -1);
        CHECK(!spec_req_decide(g, 210, 64));
        CHECK(spec_req_decide(g, 12000, 1000));                         // the long bracket is untouched
        for (int i = 0; i < 9; ++i) { spec_req_add(g, false, 200, 60, 60, 30.0); CHECK(!spec_req_decide(g, 200, 60)); }
        spec_req_add(g, false, 200, 60, 60, 30.0);
        CHECK(spec_req_decide(g, 200, 60));                             // 10 requests without it since the loss: tried again
        spec_req_add(g, true, 200, 60, 60, 29.0, &k); CHECK(k == 1);
        CHECK(spec_req_decide(g, 200, 60));                             // 1 won, 1 lost: with
        const uint64_t n = g.seq;
        spec_req_add(g, true, 1, 1, 0, 5.0, &k); CHECK(k == 3); spec_req_add(g, true, 1, 1, 5, 0.0);
        CHECK(g.seq == n);                                              // empty answers are no sample
        spec_req_add(g, true, 90000, 100, 100, 5.0, &k); CHECK(k == 2); // drafted in a bracket with no pace: not judged
        std::string why; spec_req_decide(g, 12000, 1000, &why);
        CHECK(why.find("median without the draft 28.000") != std::string::npos && why.find("won") != std::string::npos);
    }
    {   // drafting source runs by token position: a change is reported once, runs close at the token before the change, the end closes the last
        spec_src_track t;
        CHECK(t.step("off", 0));
        CHECK(!t.step("off", 5));
        CHECK(t.step("ngram", 120));
        CHECK(!t.step("ngram", 124));
        CHECK(t.step("mtp", 302));
        CHECK(t.done(1023) == "off 0-119, ngram 120-301, mtp 302-1023");
        CHECK(t.done(10).empty());                       // a new request starts empty
        CHECK(t.step("off", 0) && t.done(0) == "off 0-0");
        spec_src_track u;                                // a request with no generated token: nothing
        CHECK(u.done(-1).empty());
        spec_src_track v;                                // the first drafting round late in the reply: the tokens before it were off
        CHECK(!v.step("off", 875));
        CHECK(v.step("ngram-mod", 987));
        CHECK(v.done(1023) == "off 0-986, ngram-mod 987-1023");
    }
    if (g_fail == 0) { printf("test-spec-auto-fork: all passed\n"); }
    return g_fail == 0 ? 0 : 1;
}
