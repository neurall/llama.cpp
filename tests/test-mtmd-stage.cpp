#include "testing.h"

#include "mtmd-stage.h"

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
        const auto p = mtmd_stage_decide(s, room * MiB, draft * MiB, held * MiB);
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
    t.assert_equal("uneven layers: ring", 200 * MiB, mtmd_stage_decide(uneven, 219 * MiB, 0, 0).ring);
    check("uneven layers, too small for the ring", uneven, 199, 0, 0, MTMD_STAGE_CPU);

    // smaller pieces only when nothing else helps
    auto pieces = wan_decoder;
    pieces.layers.clear();
    pieces.work_min = 1000 * MiB;
    t.assert_true("large pieces", !mtmd_stage_decide(pieces, 8627 * MiB, 0, 0).small_work);
    const auto small = mtmd_stage_decide(pieces, 8626 * MiB, 0, 0);
    t.assert_true("small pieces", small.small_work && small.mode == MTMD_STAGE_STAY);
    t.assert_equal("too small for any piece", (int) MTMD_STAGE_CPU, (int) mtmd_stage_decide(pieces, 4000 * MiB, 0, 0).mode);

    // whatever is decided fits into the room
    for (const auto * s : { &wan_text, &wan_network, &wan_decoder, &qwen_network, &kokoro, &cohere }) {
        for (size_t room = 100; room <= 24000; room += 100) {
            for (size_t draft : { 0, 700 }) {
                const size_t held = 1500;
                const auto p = mtmd_stage_decide(*s, room * MiB, draft * MiB, held * MiB);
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
    t.assert_true("the network keeps its copy",   mtmd_stage_from_drive(wan,  1000 * MiB) == plan({ true,  false, true  }));
}

int main() {
    testing t(std::cout);
    t.test("what a stage does with the card", test_decide);
    t.test("what is read from the drive", test_from_drive);
    return t.summary();
}
