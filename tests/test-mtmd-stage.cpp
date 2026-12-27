#include "testing.h"

#include "mtmd-stage.h"

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr size_t MiB = 1024 * 1024;

static mtmd_stage make_stage(const char * name, size_t weights, const std::vector<size_t> & layers, size_t work, size_t kept = 0, int n_calls = 1, size_t work_min = 0) {
    mtmd_stage s;
    s.name     = name;
    s.weights  = weights * MiB;
    s.work     = work * MiB;
    s.work_min = work_min * MiB;
    s.kept     = kept * MiB;
    s.n_calls  = n_calls;
    for (size_t b : layers) {
        s.layers.push_back(b * MiB);
    }
    return s;
}

static mtmd_stage_plan decide(const mtmd_stage & s, size_t room, size_t draft, size_t held) {
    return mtmd_stage_decide(s, [&](size_t bytes) { return bytes <= room; }, draft, held);
}

static std::vector<size_t> equal_layers(size_t n, size_t bytes) { return std::vector<size_t>(n, bytes); }

// bytes in the MiB of the files; the work memory of Wan is that of 121 frames of 1280 x 704, the other work sizes are round numbers for the arithmetic
static const mtmd_stage wan_text    = make_stage("text encoder", 1064, equal_layers(24, 196), 100);
static const mtmd_stage wan_network = make_stage("network", 172, equal_layers(30, 167), 2160, 0, 4);
static const mtmd_stage wan_decoder = make_stage("decoder", 500, { 355, 300, 150, 24 }, 5060, 3067);
static const mtmd_stage qwen_network = make_stage("network", 215, equal_layers(32, 181), 600, 200, 40);
static const mtmd_stage kokoro      = make_stage("sound decoder", 199, {}, 300);
static const mtmd_stage cohere      = make_stage("sound encoder", 7, equal_layers(48, 42), 500);

static void test_decide(testing & t) {
    auto check = [&](const std::string & name, const mtmd_stage & s, size_t room, size_t draft, size_t held, mtmd_stage_mode mode, bool draft_leaves = false, int n_stay = 0) {
        const auto p = decide(s, room * MiB, draft * MiB, held * MiB);
        t.assert_equal(name + ": mode", (int) mode, (int) p.mode);
        t.assert_equal(name + ": draft leaves", draft_leaves, p.draft_leaves);
        t.assert_equal(name + ": layers that stay", n_stay, p.n_stay);
    };
    // a card of 24 GB: 22000 MiB for the pool
    check("Wan network beside the text encoder", wan_network, 22000, 0, 5768, MTMD_STAGE_STAY);
    check("Wan decoder beside the network", wan_decoder, 22000, 0, 5182, MTMD_STAGE_STAY);
    check("Wan decoder beside both", wan_decoder, 22000, 0, 5768 + 5182 + 2000, MTMD_STAGE_OVERWRITE);
    // the draft stays while the stage fits beside it, the weights of the stages before leave first
    check("Wan network, draft stays", wan_network, 10000, 2000, 5768, MTMD_STAGE_OVERWRITE);
    check("Wan network, draft leaves", wan_network, 8000, 2000, 0, MTMD_STAGE_STAY, true);
    check("Wan network, both leave", wan_network, 8000, 2000, 5768, MTMD_STAGE_OVERWRITE, true);
    // 8 GB: 7342 MiB are needed
    check("Wan network fits exactly", wan_network, 7342, 0, 0, MTMD_STAGE_STAY);
    // one MiB less: a layer more would need the place of the ring
    // 7341 - 2160 - 172 - 2 * 167 = 4675 = 27.99 layers; of 30 at least 3 are streamed
    check("Wan network, one MiB short", wan_network, 7341, 0, 0, MTMD_STAGE_STREAM, false, 27);
    // 6 GB: (5500 - 2160 - 172 - 334) / 167 = 16.97
    check("Wan network, 6 GB", wan_network, 5500, 0, 0, MTMD_STAGE_STREAM, false, 16);
    // 4 GB: (3500 - 2666) / 167 = 4.99
    check("Wan network, 4 GB", wan_network, 3500, 500, 0, MTMD_STAGE_STREAM, true, 4);
    check("Wan network, only the ring fits", wan_network, 2666, 0, 0, MTMD_STAGE_STREAM, false, 0);
    check("Wan network, nothing fits", wan_network, 2665, 0, 0, MTMD_STAGE_CPU);
    check("Wan network, 2 GB", wan_network, 1700, 0, 0, MTMD_STAGE_CPU);
    // Qwen-Image: 215 + 32 * 181 + 800 = 6807
    check("Qwen-Image network, 8 GB", qwen_network, 7300, 0, 4900, MTMD_STAGE_OVERWRITE);
    // (5500 - 1015 - 362) / 181 = 22.8
    check("Qwen-Image network, 6 GB", qwen_network, 5500, 0, 0, MTMD_STAGE_STREAM, false, 22);
    check("Qwen-Image network, 2 GB", qwen_network, 1700, 0, 0, MTMD_STAGE_STREAM, false, 1);
    // small models fit everywhere
    check("Kokoro, 2 GB", kokoro, 1700, 0, 60, MTMD_STAGE_STAY);
    check("Cohere, 4 GB", cohere, 3500, 0, 160, MTMD_STAGE_STAY);
    check("Cohere, 2 GB", cohere, 1700, 0, 160, MTMD_STAGE_STREAM, false, 26);

    // layers of different sizes: the ring holds the largest one that passes through, not the mean
    const auto uneven = make_stage("levels", 0, { 10, 100, 10, 50, 50 }, 0);
    check("uneven layers", uneven, 219, 0, 0, MTMD_STAGE_STREAM, false, 0);
    t.assert_equal("uneven layers: ring", 200 * MiB, decide(uneven, 219 * MiB, 0, 0).ring);
    check("uneven layers, too small for the ring", uneven, 199, 0, 0, MTMD_STAGE_CPU);

    // smaller pieces only when nothing else helps
    auto pieces = wan_decoder;
    pieces.layers.clear();
    pieces.work_min = 1000 * MiB;
    t.assert_true("large pieces", !decide(pieces, 8627 * MiB, 0, 0).small_work);
    const auto small = decide(pieces, 8626 * MiB, 0, 0);
    t.assert_true("small pieces", small.small_work && small.mode == MTMD_STAGE_STAY);
    t.assert_equal("too small for any piece", (int) MTMD_STAGE_CPU, (int) decide(pieces, 4000 * MiB, 0, 0).mode);

    // whatever is decided fits into the room
    for (const auto * s : { &wan_text, &wan_network, &wan_decoder, &qwen_network, &kokoro, &cohere }) {
        for (size_t room = 100; room <= 24000; room += 100) {
            for (size_t draft : { 0, 700 }) {
                const size_t held = 1500;
                const auto p = decide(*s, room * MiB, draft * MiB, held * MiB);
                size_t need = p.draft_leaves ? 0 : draft * MiB;
                if (p.mode == MTMD_STAGE_CPU) {
                    continue;
                }
                need += (p.small_work ? s->work_min : s->work) + s->kept + s->weights + p.ring + (p.mode == MTMD_STAGE_STAY ? held * MiB : 0);
                for (size_t i = p.mode == MTMD_STAGE_STREAM ? s->layers.size() - p.n_stay : 0; i < s->layers.size(); i++) {
                    need += s->layers[i];
                }
                if (need > room * MiB) {
                    t.assert_true(std::string(s->name) + " does not fit into " + std::to_string(room) + " MiB", false);
                }
            }
        }
    }
}

static void test_from_drive(testing & t) {
    const std::vector<mtmd_stage> wan = { wan_text, wan_network, wan_decoder }; // 5768, 5182 and 1329 MiB
    using plan = std::vector<bool>;
    t.assert_true("all in RAM",                   mtmd_stage_from_drive(wan, 12279 * MiB) == plan({ false, false, false }));
    t.assert_true("the text encoder is read",     mtmd_stage_from_drive(wan, 12278 * MiB) == plan({ true,  false, false }));
    t.assert_true("the decoder too",              mtmd_stage_from_drive(wan,  6510 * MiB) == plan({ true,  false, true  }));
    t.assert_true("the network keeps its copy",   mtmd_stage_from_drive(wan,  5182 * MiB) == plan({ true,  false, true  }));
    t.assert_true("no room for it either",        mtmd_stage_from_drive(wan,  1000 * MiB) == plan({ true,  true,  true  }));
}

// every room from 0 bytes up: more room never makes a stage slower, and what is laid out always fits
static void test_lay(testing & t) {
    const size_t weights = 5182, kept = 200, work = 285, work_ram = 450;
    int before = 0; // 0: not on the card, 1: a part of its weights is copied for each graph, 2: all are there
    for (size_t room = 0; room <= 6000; room++) {
        mtmd_stage_layout l;
        const bool ok = mtmd_stage_lay(room, weights, kept, work, work_ram, l);
        const int  now = !ok ? 0 : l.whole ? 2 : 1;
        if (now < before || (ok && l.front + (l.whole ? weights : 0) > room) || (ok && l.front < kept + (l.whole ? work : work_ram))) {
            t.assert_true("room of " + std::to_string(room), false);
        }
        if (now != before) {
            t.assert_equal("room where the way changes", now == 1 ? kept + work_ram : kept + work + weights, room);
        }
        before = now;
    }
    t.assert_equal("all on the card at the end", 2, before);
}

// a card that writes down what is done with it
struct fake_card : mtmd_stage_memory {
    size_t room;
    std::map<std::string, size_t> sizes;
    std::vector<std::string> taken;
    std::vector<std::string> log;
    std::string refuse;     // has no place although it fits
    std::string breaks;     // reading it fails

    explicit fake_card(size_t room) : room(room) {}

    size_t used() const {
        size_t res = 0;
        for (const auto & t : taken) {
            res += sizes.at(t);
        }
        return res;
    }
    bool fits(size_t bytes) override { return used() + bytes <= room; }
    bool take(const std::string & what) override {
        if (what == breaks) {
            throw std::runtime_error("read error");
        }
        if (what == refuse || !fits(sizes.at(what))) {
            log.push_back("!" + what);
            return false;
        }
        taken.push_back(what);
        log.push_back("+" + what);
        return true;
    }
    void give_back() override {
        log.push_back("-" + taken.at(taken.size() - 1));
        taken.pop_back();
    }
    std::string history() {
        std::string res;
        for (const auto & l : log) {
            res += (res.empty() ? "" : " ") + l;
        }
        log.clear();
        return res;
    }
};

static mtmd_stage sized(const char * name, size_t weights, size_t work, size_t kept) {
    mtmd_stage s;
    s.name = name; s.weights = weights; s.work = work; s.kept = kept;
    return s;
}

static void test_manager(testing & t) {
    // encoder 10 + work 20 + state 5, network 50 + 20 + 10, decoder 20 + 30 + 15
    const auto encoder = sized("enc", 10, 20, 5), network = sized("net", 50, 20, 10), decoder = sized("dec", 20, 30, 15);
    auto card = [&](size_t room) {
        fake_card c(room);
        c.sizes = { { "enc", 10 }, { "net", 50 }, { "dec", 20 }, { "enc.kept", 5 }, { "net.kept", 10 }, { "dec.kept", 15 } };
        return c;
    };
    auto run = [&](mtmd_stage_manager & m) { // two pictures of one prompt
        const auto enc = m.enter(encoder, "enc.kept").mode;
        std::vector<mtmd_stage_mode> modes = { enc };
        for (int i = 0; i < 2; i++) {
            modes.push_back(m.enter(network, "net.kept").mode);
            m.leave();
            modes.push_back(m.enter(decoder, "dec.kept").mode);
            m.leave();
        }
        return modes;
    };
    using modes = std::vector<mtmd_stage_mode>;
    const auto STAY = MTMD_STAGE_STAY, OVER = MTMD_STAGE_OVERWRITE, CPU = MTMD_STAGE_CPU;
    {
        // all weights and the largest work: 80 + 45
        auto c = card(125);
        mtmd_stage_manager m(c);
        t.assert_true("large card: all stay", run(m) == modes({ STAY, STAY, STAY, STAY, STAY }));
        t.assert_equal("large card: each weight is copied once",
            std::string("+enc +enc.kept -enc.kept +net +net.kept -net.kept +dec +dec.kept -dec.kept +net.kept -net.kept +dec.kept -dec.kept"), c.history());
        t.assert_equal("large card: weights wait", (size_t) 80, c.used());
        m.end();
        t.assert_equal("large card: all given back", (size_t) 0, c.used());
        t.assert_equal("large card: in the opposite order", std::string("-dec -net -enc"), c.history());
        m.end();
        t.assert_equal("large card: a second end does nothing", std::string(), c.history());
    }
    {
        // network and decoder fit together (70 + 45) once the encoder has left
        auto c = card(115);
        mtmd_stage_manager m(c);
        t.assert_true("middle card", run(m) == modes({ STAY, STAY, OVER, STAY, STAY }));
        m.end();
        t.assert_equal("middle card: all given back", (size_t) 0, c.used());
    }
    {
        // exactly the network
        auto c = card(80);
        mtmd_stage_manager m(c);
        t.assert_true("small card: each takes the place of the other", run(m) == modes({ STAY, OVER, OVER, OVER, OVER }));
        t.assert_equal("small card: order",
            std::string("+enc +enc.kept -enc.kept -enc +net +net.kept -net.kept -net +dec +dec.kept -dec.kept -dec +net +net.kept -net.kept -net +dec +dec.kept -dec.kept"), c.history());
        m.end();
        t.assert_equal("small card: all given back", (size_t) 0, c.used());
    }
    {
        auto c = card(79);
        mtmd_stage_manager m(c);
        t.assert_true("too small for the network", run(m) == modes({ STAY, CPU, STAY, CPU, STAY }));
        m.end();
        t.assert_equal("too small for the network: all given back", (size_t) 0, c.used());
    }
    {
        // the weights at the front keep their place when only those behind them have to leave
        auto c = card(200);
        mtmd_stage_manager m(c);
        m.enter(network, "net.kept");
        m.enter(decoder, "dec.kept");
        t.assert_true("others are seen", m.has_others("net") && m.has_others("dec"));
        c.history();
        t.assert_equal("alone", (int) STAY, (int) m.enter(network, "net.kept", true).mode);
        t.assert_equal("alone: no second copy", std::string("-dec.kept -dec +net.kept"), c.history());
        t.assert_true("alone: no others, its own state does not count", !m.has_others("net"));
    }
    {
        // the pool rounds up and says no although the sum fits
        auto c = card(125);
        mtmd_stage_manager m(c);
        m.enter(network, "net.kept");
        c.refuse = "dec.kept";
        c.history();
        t.assert_equal("refused twice", (int) CPU, (int) m.enter(decoder, "dec.kept").mode);
        t.assert_equal("refused twice: order", std::string("-net.kept +dec !dec.kept -dec -net +dec !dec.kept -dec"), c.history());
        t.assert_equal("refused twice: nothing is left", (size_t) 0, c.used());
    }
    // a run that ends in the middle: a prediction that says no, and an exception from the drive
    for (size_t room : { 80, 115, 125 }) {
        auto c = card(room);
        [&]() {
            mtmd_stage_manager m(c);
            m.enter(encoder, "enc.kept");
            m.enter(network, "net.kept");
            return false; // cancelled in a step
        }();
        t.assert_equal("cancelled: all given back", (size_t) 0, c.used());
        for (const char * where : { "enc", "enc.kept", "net", "net.kept", "dec", "dec.kept" }) {
            auto broken = card(room);
            broken.breaks = where;
            bool thrown = false;
            try {
                mtmd_stage_manager m(broken);
                run(m);
            } catch (const std::runtime_error &) {
                thrown = true;
            }
            t.assert_true(std::string("error at ") + where + " comes through", thrown);
            t.assert_equal(std::string("error at ") + where + ": all given back", (size_t) 0, broken.used());
        }
    }
}

int main() {
    testing t(std::cout);
    t.test("what a stage does with the card", test_decide);
    t.test("what is read from the drive", test_from_drive);
    t.test("a stage whose weights may wait in RAM", test_lay);
    t.test("the order in which stages take and give memory", test_manager);
    return t.summary();
}
