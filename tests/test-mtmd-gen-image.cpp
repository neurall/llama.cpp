#include "testing.h"

#include "mtmd-gen-image.h"

#include <cmath>
#include <stdexcept>
#include <vector>

// the expected noise levels are the formulas of the reference (stable-diffusion.cpp, FluxScheduler with the values of Qwen-Image-2.1),
// computed in double precision with python: see the comment of each case

static void test_sigmas(testing & t) {
    auto near = [&](const std::string & name, const std::vector<float> & got, const std::vector<double> & want) {
        t.assert_equal(name + ": size", want.size(), got.size());
        for (size_t i = 0; i < want.size() && i < got.size(); i++) {
            t.assert_true(name + " " + std::to_string(i), std::fabs(got[i] - want[i]) < 2e-6);
        }
    };
    // 512 x 512 pixels in 4 steps: shift = exp(1024 * 0.4 / 7936 + 0.5 - 256 * 0.4 / 7936), stretched to end at 0.02
    near("512 x 512 pixels in 4 steps", mtmd_gen_image_sigmas(4, 1024), { 1.0000000, 0.7492683, 0.4325880, 0.0200000, 0.0000000 });
    // 1024 x 1024 pixels in 20 steps: shift = exp(4096 * 0.4 / 7936 + 0.5 - 256 * 0.4 / 7936), stretched to end at 0.02
    near("1024 x 1024 pixels in 20 steps", mtmd_gen_image_sigmas(20, 4096), { 1.0000000, 0.9722365, 0.9430112, 0.9122054, 0.8796874, 0.8453105, 0.8089103, 0.7703031, 0.7292817, 0.6856123, 0.6390301, 0.5892336, 0.5358782, 0.4785681, 0.4168468, 0.3501847, 0.2779637, 0.1994582, 0.1138107, 0.0200000, 0.0000000 });
    near("one step", mtmd_gen_image_sigmas(1, 1024), { 1.0, 0.0 });
}

static void test_layout(testing & t) {
    // 3 text tokens, then a picture of 2 rows and 4 columns: time stays, rows and columns count from the middle
    const auto l = mtmd_gen_image_layout_build({ 0, 0, 0 }, { { 2, 4 } });
    t.assert_equal("prefix", 3, l.n_prefix);
    t.assert_equal("tokens", 11, l.n_tokens());
    t.assert_equal("segments", (size_t) 2, l.segments.size());
    t.assert_true("time",   l.pos[0] == std::vector<int32_t>({ 0, 1, 2,  3,  3,  3, 3,  3,  3,  3, 3 }));
    t.assert_true("row",    l.pos[1] == std::vector<int32_t>({ 0, 1, 2, -1, -1, -1, -1, 0,  0,  0, 0 }));
    t.assert_true("column", l.pos[2] == std::vector<int32_t>({ 0, 1, 2, -2, -1,  0, 1, -2, -1,  0, 1 }));

    // an odd side has its extra token before the middle
    t.assert_true("odd", mtmd_gen_image_layout_build({ 0 }, { { 1, 3 } }).pos[2] == std::vector<int32_t>({ 0, -2, -1, 0 }));

    // an input picture of 2 x 4 latent tokens stands in the place of 2 rows of the text encoder and moves the time by its longer side
    const auto e = mtmd_gen_image_layout_build({ 0, 1, 1, 0 }, { { 2, 4 }, { 2, 2 } });
    t.assert_equal("edit: prefix", 10, e.n_prefix);
    t.assert_equal("edit: tokens", 14, e.n_tokens());
    t.assert_equal("edit: segments", (size_t) 4, e.segments.size());
    t.assert_equal("edit: second text starts at row", 3, e.segments[2].text_start);
    t.assert_equal("edit: time of the second text", 5, e.pos[0][9]);
    t.assert_equal("edit: time of the new picture", 6, e.pos[0][10]);

    auto throws = [&](const std::string & name, const std::vector<int32_t> & slots, const std::vector<std::pair<int, int>> & sizes) {
        bool thrown = false;
        try {
            mtmd_gen_image_layout_build(slots, sizes);
        } catch (const std::runtime_error &) {
            thrown = true;
        }
        t.assert_true(name, thrown);
    };
    throws("picture without a slot", { 0 },       { { 2, 4 }, { 2, 2 } });
    throws("slot without a picture", { 0, 1, 1 }, { { 2, 2 } });
    throws("slot of a wrong size",   { 1 },       { { 2, 4 }, { 2, 2 } });
}

static void test_fit_size(testing & t) {
    using size = std::pair<int, int>;
    t.assert_true("same picture",   mtmd_gen_image_fit_size(1024, 1024, 1024 * 1024) == size(1024, 1024));
    t.assert_true("wide picture",   mtmd_gen_image_fit_size(1920, 1080, 1024 * 1024) == size(1376, 768));  // 1365.3 x 768
    t.assert_true("narrow picture", mtmd_gen_image_fit_size(10, 160, 64 * 64) == size(32, 256));           // 16 x 256
}

static void test_philox(testing & t) {
    // the published first values of torch.randn on a CUDA card with seed 0; Philox4x32-10 computed in python gives the same
    const std::vector<float> want = { -0.924663f, -0.425344f, -2.643846f, 0.145184f, -0.120867f, -0.579726f, -0.622851f, -0.328387f, -1.074542f, -0.363144f, -1.671051f, 2.265505f };
    const auto got = mtmd_gen_image_philox(0, want.size());
    for (size_t i = 0; i < want.size(); i++) {
        t.assert_true("seed 0, value " + std::to_string(i), std::fabs(got[i] - want[i]) < 5e-6f);
    }
    t.assert_true("seed 42", std::fabs(mtmd_gen_image_philox(42, 2)[1] - 2.161374f) < 5e-6f);
}

static void test_pack(testing & t) {
    t.assert_true("channels of a token lie together",
            mtmd_gen_image_pack({ 1, 2, 3, 10, 20, 30 }, 2) == std::vector<float>({ 1, 10, 2, 20, 3, 30 }));
}

int main(int argc, char ** argv) {
    testing t(std::cout);
    if (argc > 1) {
        t.set_filter(argv[1]);
    }
    t.test("noise levels", test_sigmas);
    t.test("sequence layout", test_layout);
    t.test("size of an input picture", test_fit_size);
    t.test("noise", test_philox);
    t.test("latent packing", test_pack);
    return t.summary();
}
