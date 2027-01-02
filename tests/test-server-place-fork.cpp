// several models of a chat server at once: which go, and with what share a new one starts
#include "server-place-fork.h"
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
    const std::vector<double> cards = { 24, 24 };
    const auto sum = [](const std::vector<double> & v) { double s = 0; for (double x : v) { s += x; } return s; };
    // nothing runs: all of the cards
    assert(place_for(cards, {}, { 20, 20, 0 }).share.empty() && place_for(cards, {}, { 20, 20, 0 }).unload.empty());
    // the first change: both fit, the first one held the cards alone and goes once more, the new one leaves it its place
    place_model gemma { "gemma", 1, false, { 11, 12 }, {} };
    auto p = place_for(cards, { gemma }, { 7, 7, 0 });
    assert(p.unload == std::vector<std::string> { "gemma" } && sum(p.share) > 7 && 48 - sum(p.share) > 23 && p.share[0] <= 13 && p.share[1] <= 12);
    // back: the first one fits beside it, nobody goes
    place_model sdxl { "sdxl", 2, false, { 7, 0 }, p.share };
    auto q = place_for(cards, { sdxl }, { 23, 23, 0 });
    assert(q.unload.empty() && q.share.empty());
    // a third that does not fit beside both: the oldest goes
    gemma.last_used = 1;
    q = place_for(cards, { gemma, sdxl }, { 30, 30, 0 });
    assert(q.unload[0] == "gemma");
    // too large for company: everything goes, all of the cards for it. A busy one stays
    q = place_for(cards, { gemma, sdxl }, { 100, 100, 0 });
    assert(q.unload.size() == 2 && q.share.empty());
    gemma.busy = true;
    q = place_for(cards, { gemma }, { 100, 100, 0 });
    assert(q.unload.empty());
    // --models-max 1: one at a time
    gemma.busy = false;
    q = place_for(cards, { gemma }, { 7, 7, 0 }, 1e9, 0);
    assert(q.unload.size() == 1 && q.share.empty());
    // a clip model streams its layers: it finds its place beside a model that leaves little, and gets more than it must have where there is room
    place_model large { "large", 1, false, { 21, 20 }, {}, 30 };
    q = place_for(cards, { large }, { PLACE_STREAMED, 15, 28 }, 100);
    assert(q.unload == std::vector<std::string> { "large" } && sum(q.share) > PLACE_STREAMED && 48 - sum(q.share) >= 41); // it comes back beside it
    // a model that fills the cards has none left for it: it goes
    large.need = { 23, 24 };
    q = place_for(cards, { large }, { PLACE_STREAMED, 15, 28 }, 100);
    assert(q.unload.size() == 1 && q.share.empty());
    // room on the cards but none in the RAM
    gemma.share = { 12, 12 };
    gemma.ram   = 60;
    q = place_for(cards, { gemma }, { 7, 7, 50 }, 20);
    assert(q.unload.size() == 1 && q.share.empty());
    q = place_for(cards, { gemma }, { 7, 7, 50 }, 80);
    assert(q.unload.empty());
    // measured: Gemma 4 31B holds the rest beside SD XL's share, a small model comes: only Gemma goes, and finds its place again
    const std::vector<double> two = { 23.6, 23.6 };
    place_model g { "gemma", 2, false, { 10.9, 11.8 }, {}, 1.7 }, x { "sd-xl", 1, false, { 1.5, 1.5 }, { 4, 4 }, 0 };
    q = place_for(two, { g, x }, { 4.3, 4.3, 0 }, 220);
    assert(q.unload == std::vector<std::string> { "gemma" } && sum(q.share) >= 4.3 && 47.2 - 8 - sum(q.share) >= 22.7);
    // no room beside what SD XL holds: it goes too and comes back smaller
    x.share = { 11, 11 };
    q = place_for(two, { g, x }, { 4.3, 4.3, 0 }, 220);
    assert(q.unload.size() == 2 && sum(q.share) >= 4.3);
    // measured: beside Gemma a clip model found 1.7 and 1.5 GiB, enough only when added up, and failed: Gemma goes
    g.need = g.share = { 21.9, 22.1 };
    q = place_for(two, { g }, { PLACE_STREAMED, 25.6, 25.6, PLACE_STREAMED }, 210);
    assert(q.unload == std::vector<std::string> { "gemma" } && q.share.empty());
    // a clip is computed on the first card: with room there the other one stays, and the share of that card is large enough. Room on the second alone is none
    g.need = { 23, 18 };
    g.share = {};
    q = place_for(two, { g }, { PLACE_STREAMED, 4, 4, PLACE_STREAMED }, 210);
    assert(q.unload == std::vector<std::string> { "gemma" } && q.share.empty());
    g.need = { 20, 23 };
    g.share = {};
    q = place_for(two, { g }, { PLACE_STREAMED, 4, 4, PLACE_STREAMED }, 210);
    assert(q.unload == std::vector<std::string> { "gemma" } && q.share.size() == 2 && q.share[0] >= PLACE_STREAMED);
    // measured, a chain of six models: an upscaler and a 3D model waited with 14.3 and 2.7 GiB of the first card, LTX 2.5 (38.8 GiB) was started with 2.4 there and did not come up
    place_model up { "up2", 1, false, { 1.5, 1.5 }, { 14.3, 14.3 }, 5 }, solid { "trl2", 2, false, { 1.5, 1.5 }, { 2.7, 4.0 }, 13 };
    const auto ltx = place_need_of(38.8, true, 0, 0, 47.2);
    q = place_for(two, { up, solid }, ltx, 208);
    assert(q.unload[0] == "up2" && !q.share.empty() && q.share[0] >= 11.8);
    // back in turn: it finds enough beside LTX and nobody goes
    place_model clip { "ltx", 3, false, { 1.5, 1.5 }, q.share, 38 };
    q = place_for(two, { clip, solid }, place_need_of(4.9, true, 0, 0, 47.2), 170);
    printf("the upscaler beside LTX: %zu go, share of %zu cards\n", q.unload.size(), q.share.size());
    // measured: Kokoro held 22 of 24 GiB, the model that listens was started with 1.2 GiB for 0.8 GiB of files and had no room for its context
    const std::vector<double> one = { 23.6 };
    const auto hears = place_need_of(0.8, false, 0, 0, 23.6);
    assert(hears.vram >= 0.8 + 1.4 && hears.ram == 0);
    place_model kokoro { "kokoro", 2, false, { 0.6 }, { 22.6 } }, cohere { "cohere", 1, false, { 2.9 }, { 2.9 } };
    q = place_for(one, { kokoro, cohere }, hears);
    assert(!q.unload.empty() && sum(q.share) >= hears.vram);
    // with a voice that takes only what it needs nobody goes
    kokoro.share = kokoro.need;
    assert(place_for(one, { kokoro, cohere }, hears).unload.empty());
    // measured: the background remover (0.6 GiB of files) and the distances of a Gaussian scene (1.4) were started with just that on a card where others waited, and computed on the CPU
    for (const double files : { 0.6, 1.4 }) {
        place_model draws { "fl2", 1, false, { 1.5, 1.5 }, { 11.2, 13.4 }, 8 }, moves { "gem", 2, false, { 1.5, 1.5 }, { 3.7, 2.5 } }, clips { "ltx", 3, false, { 1.5, 1.5 }, { 15.4, 16.2 }, 38 };
        q = place_for(two, { draws, moves, clips }, place_need_of(files, true, 0, 0, 47.2), 182);
        assert(!q.unload.empty() && !q.share.empty() && q.share[0] >= PLACE_STREAMED + PLACE_BESIDE - 0.1);
    }
    // the first card is full of models that wait, the second has room: it computes there and nobody goes
    {
        place_model clips { "ltx", 2, false, { 1.5, 1.5 }, { 21, 10 }, 38 };
        q = place_best(two, { clips }, place_need_of(1.4, true, 0, 0, 47.2), 182);
        assert(q.first == 1 && q.unload.empty());
        clips.share = { 10, 21 };
        q = place_best(two, { clips }, place_need_of(1.4, true, 0, 0, 47.2), 182);
        assert(q.first == 0 && q.unload.empty());
        assert(place_best(two, {}, place_need_of(1.4, true, 0, 0, 47.2), 182).first == 0); // alone: the first one
        clips.share = { 21, 10 };
        q = place_best(two, { clips }, place_need_of(5, false, 0, 0, 47.2), 182);
        assert(q.only && q.first == 1); // text that fits there
    }
    { // 40 layers of 20 GiB: a copy in RAM of what may leave the card, 15 on the card; half in RAM and a quarter on the card: the last quarter is on the drive
        auto w = place_layers({ 20, 15, 0 }, 20, 40);
        assert(w.size() == 4 && w[0].layers == 40 && w[1].layers == 30 && w[2].layers == 0 && w[3].gib == 0 && w[3].layers == 0);
        w = place_layers({ 10, 5 }, 20, 40);
        assert(w[0].layers == 20 && w[1].layers == 10 && w[2].gib == 5 && w[2].layers == 10);
        w = place_layers({ 0.1, 3 }, 0, 0); // it does not tell its size
        assert(w[1].gib == 3 && w[1].layers == 0 && w[2].gib == 0);
    }
    // text beside makers of pictures that wait: it fits on one card and takes that alone, the one with more room; the next picture model then computes on the other
    {
        place_model rests { "fl2", 2, false, { 1.5, 0.8 }, { 1.5, 0.8 }, 8 };
        q = place_best(two, { rests }, place_need_of(19.9, false, 0, 0, 47.2), 200);
        assert(q.only && q.first == 1 && q.unload.empty() && q.share[0] == 0 && q.share[1] > 21);
        place_model text { "q36", 3, false, { 0, 20 }, q.share };
        q = place_best(two, { rests, text }, place_need_of(38.8, true, 0, 0, 47.2), 200);
        assert(!q.only && q.first == 0 && q.unload.empty());
        // the text has filled the second card: a clip model that started and looked at it ended, out of memory
        assert(place_full(two, { rests, text }, {}) == std::vector<size_t> { 1 } && place_full(two, { rests, text }, { "q36" }).empty() && place_full(two, { rests }, {}).empty());
        place_model both { "both", 4, true, { 23, 23 }, { 23.5, 23.5 } };
        assert(place_full(two, { both }, {}).empty()); // all full: nothing to choose
        assert(!place_best(two, { rests }, place_need_of(30, false, 0, 0, 47.2), 200).only); // too large for one
        assert(!place_best(two, {}, place_need_of(19.9, false, 0, 0, 47.2), 200).only);      // alone
    }
    // the one used least goes: many uses keep a model longer than one that was asked for once a little later
    place_model often { "often", 1000, false, { 10, 10 }, { 11, 11 }, 0, 20 }, once { "once", 50000, false, { 10, 10 }, { 11, 11 }, 0, 1 };
    q = place_for(two, { often, once }, { 20, 20, 0 }, 200, -1, 60000);
    assert(!q.unload.empty() && q.unload[0] == "once");
    once.uses = often.uses; // the same number of uses: the older one
    assert(place_for(two, { often, once }, { 20, 20, 0 }, 200, -1, 60000).unload[0] == "often");
    assert(place_no_room("E NO ROOM ON THE CARD beside other models for the work memory of the distances") && !place_no_room("CPU FALLBACK: slow"));
    // out of memory twice: it needs the whole card, everybody goes and it gets no share, which means all
    auto more = place_need_of(1.4, true, 0, 0, 47.2);
    more.vram = more.card = 24;
    q = place_for(two, { often, once }, more);
    assert(q.unload.size() == 2 && q.share.empty());
    // what a model took the last time counts more than its files; a picture network streams
    assert(place_need_of(20, false, 7, 1, 23.6).vram == 7 && place_need_of(20, true, 7, 1, 23.6).card == PLACE_STREAMED + PLACE_BESIDE && place_need_of(30, false, 0, 0, 23.6).ram > 6);
    printf("ok\n");
}
